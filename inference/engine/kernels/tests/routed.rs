//! Routed (mixture-of-experts) entries: the portable bodies define the
//! contract; native implementations are checked against them.

#![allow(
    clippy::disallowed_methods,
    reason = "a test starts threads of its own"
)]

mod common;
mod decision;
mod declared;

use common::bound::{self, Float, Form, Library, Products};
use seismic::BackendName;

use magnitude_kernels::{
    SlotTable, constants, routed_combine, routed_copy, routed_down, routed_down_project, routed_down_sited,
    routed_expand,
    gated_delta_project, routed_experts, routed_experts_up, routed_gate_up, routed_gate_up_part, routed_group,
    routed_land, routed_list_grid, routed_output, routed_pass_map, routed_round,
    routed_route, routed_route_shared, routed_route_streamed, routed_scratch_grids, routed_scratch_request,
    routed_seed_commit, routed_select, routed_select_streamed, routed_stage_host, routed_step, routed_up,
};
use seismic_lang::{
    checked::CheckedModule,
    entry::ElementBindings,
    failure::SourceTermination,
    interp::{Arg, Interpreter, OracleOutcome, OutcomeValue, TensorData},
    reference_math::ReferenceScalar,
    registry,
    types::DType,
};

mod mapped;
mod operands;
mod packed;
mod streaming_words;

use mapped::Mapped;
use streaming_words::{map_words, step_words};

const H: usize = 64;
const E: usize = 32;
const K: usize = 4;

enum Input {
    Tensor(DType, Vec<usize>, Vec<f64>),
    F32(f32),
    I32(i32),
}

fn floats(shape: &[usize], values: &[f32]) -> Input {
    Input::Tensor(
        DType::F32,
        shape.to_vec(),
        values.iter().map(|v| f64::from(*v)).collect(),
    )
}

fn ints(shape: &[usize], values: &[i32]) -> Input {
    Input::Tensor(
        DType::I32,
        shape.to_vec(),
        values.iter().map(|v| f64::from(*v)).collect(),
    )
}

fn interpret(
    module: &CheckedModule,
    name: &str,
    bindings: &[(&str, DType)],
    inputs: Vec<Input>,
) -> OracleOutcome {
    let elements = bindings
        .iter()
        .fold(ElementBindings::new(), |elements, (name, dtype)| {
            elements.bind(name, registry::dense(*dtype))
        });
    let logical = module
        .entry(module.entry_named(name).unwrap(), &elements)
        .unwrap();
    let mut interpreter = Interpreter::new(&logical);
    let arguments = inputs
        .into_iter()
        .map(|input| match input {
            Input::Tensor(dtype, shape, values) => {
                Arg::Tensor(interpreter.add_tensor(TensorData::dense(dtype, shape, values)))
            }
            Input::F32(value) => Arg::Scalar(ReferenceScalar::F32(value.to_bits())),
            Input::I32(value) => Arg::Scalar(ReferenceScalar::I32(value)),
        })
        .collect::<Vec<_>>();
    let outcome = interpreter
        .run(&arguments)
        .unwrap_or_else(|error| panic!("{name} interpreter error: {error}"));
    if let SourceTermination::Failed(failure) = outcome.termination() {
        panic!("{name} failed: {failure:?}");
    }
    outcome
}

fn result(outcome: &OracleOutcome, index: usize) -> Vec<f64> {
    let result = outcome.results().nth(index).unwrap();
    let OutcomeValue::Tensor(tensor) = result.value() else {
        panic!("tensor result")
    };
    (0..tensor.element_count())
        .map(|i| tensor.read(i).unwrap())
        .collect()
}

/// Final contents of the tensor argument at parameter ordinal `ordinal`.
fn input(outcome: &OracleOutcome, ordinal: usize) -> Vec<f64> {
    let input = outcome
        .inputs()
        .find(|input| input.ordinal() == ordinal)
        .unwrap();
    let tensor = input.tensor();
    (0..tensor.element_count())
        .map(|i| tensor.read(i).unwrap())
        .collect()
}

/// Deterministic values in [-scale, scale).
fn pattern(count: usize, seed: u32, scale: f32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            ((state >> 8) as f32 / (1u32 << 24) as f32 * 2.0 - 1.0) * scale
        })
        .collect()
}

struct RouteCase {
    rows: usize,
    experts: usize,
    residual: Vec<f32>,
    norm: Vec<f32>,
    router: Vec<f32>,
    shared_router: Vec<f32>,
    normalize: i32,
}

impl RouteCase {
    /// Router rows 5 and `experts - 11` (21 at 32 experts) are identical, so
    /// their probabilities tie exactly and the higher expert must rank
    /// first. Residuals are positive and the tied rows a positive constant,
    /// so the pair is always selected. Rows 9 and `experts - 2` tie too,
    /// without being forced into the top K.
    fn new(rows: usize, normalize: i32, experts: usize) -> Self {
        let mut router = pattern(experts * H, 7, 0.25);
        router[5 * H..6 * H].fill(0.3);
        router.copy_within(5 * H..6 * H, (experts - 11) * H);
        router.copy_within(9 * H..10 * H, (experts - 2) * H);
        Self {
            rows,
            experts,
            residual: pattern(rows * H, 3, 1.0)
                .into_iter()
                .map(|v| v + 1.5)
                .collect(),
            norm: pattern(H, 11, 0.5).into_iter().map(|v| v + 1.0).collect(),
            router,
            shared_router: pattern(H, 13, 0.2),
            normalize,
        }
    }

    fn portable(
        &self,
        module: &CheckedModule,
        activation: DType,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        self.portable_scaled(module, activation, &[])
    }

    /// (normalized, coefficient, routes, scores) with per-expert score
    /// scales `expert_scale` (none when empty: the absent port).
    fn portable_scaled(
        &self,
        module: &CheckedModule,
        activation: DType,
        expert_scale: &[f32],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let rows = self.rows;
        let outcome = interpret(
            module,
            "routed_route",
            &[("NW", DType::F32), ("RW", DType::F32), ("SRW", DType::F32), ("A", activation)],
            vec![
                floats(&[rows, H], &self.residual),
                floats(&[H], &self.norm),
                floats(&[self.experts, H], &self.router),
                floats(&[H], &self.shared_router),
                ints(&[rows, K], &vec![0; rows * K]),
                floats(&[rows, K], &vec![0.0; rows * K]),
                Input::F32(1e-6),
                Input::I32(self.normalize),
                floats(&[expert_scale.len()], expert_scale),
            ],
        );
        (
            result(&outcome, 0),
            result(&outcome, 1),
            input(&outcome, 4),
            input(&outcome, 5),
        )
    }
}

#[test]
fn portable_route_ranks_by_probability_with_ties_to_the_higher_expert() {
    let module = crate::common::kernels();
    let case = RouteCase::new(3, 0, E);
    let (_, _, routes, scores) = case.portable(&module, DType::F32);
    for row in 0..case.rows {
        let routes = &routes[row * K..(row + 1) * K];
        let scores = &scores[row * K..(row + 1) * K];
        // Ascending-probability slot order; equal probabilities put the
        // higher expert in the later slot (it ranks first).
        for slot in 1..K {
            assert!(
                scores[slot - 1] <= scores[slot],
                "row {row} slot order {scores:?}"
            );
            if scores[slot - 1] == scores[slot] {
                assert!(
                    routes[slot - 1] < routes[slot],
                    "row {row} tie order {routes:?}"
                );
            }
        }
        // The amplified tied pair is always selected, 21 ranked above 5.
        let five = routes
            .iter()
            .position(|&e| e == 5.0)
            .expect("expert 5 selected");
        let twenty_one = routes
            .iter()
            .position(|&e| e == 21.0)
            .expect("expert 21 selected");
        assert_eq!(scores[five], scores[twenty_one]);
        assert_eq!(twenty_one, five + 1, "row {row}: {routes:?}");
    }
    let (_, _, _, normalized_scores) = RouteCase::new(3, 1, E).portable(&module, DType::F32);
    for row in 0..3 {
        let total: f64 = normalized_scores[row * K..(row + 1) * K].iter().sum();
        assert!(
            (total - 1.0).abs() < 1e-6,
            "row {row} normalized sum {total}"
        );
    }
}

fn read_f32(tensor: &seismic::Tensor) -> Vec<f32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn read_i32(tensor: &seismic::Tensor) -> Vec<i32> {
    tensor
        .read_to_host()
        .unwrap()
        .chunks_exact(4)
        .map(|bytes| i32::from_le_bytes(bytes.try_into().unwrap()))
        .collect()
}

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let mant = u32::from(bits & 0x3ff);
    if exp == 0 {
        if mant == 0 {
            f32::from_bits(sign)
        } else {
            let val = (mant as f32) * 2f32.powi(-24);
            if sign != 0 { -val } else { val }
        }
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (mant << 13))
    } else {
        f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
    }
}

fn read_activation(tensor: &seismic::Tensor, dtype: DType) -> Vec<f32> {
    let bytes = tensor.read_to_host().unwrap();
    match dtype {
        DType::F32 => read_f32(tensor),
        DType::BF16 => bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16))
            .collect(),
        DType::F16 => bytes
            .chunks_exact(2)
            .map(|b| f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect(),
        other => panic!("unsupported activation {other:?}"),
    }
}

fn f32_tensor(device: &seismic::Device, shape: &[u64], values: &[f32]) -> seismic::Tensor {
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), seismic::Element::f32(), shape, &bytes).unwrap()
}

/// A gated expansion's host port `glu_limit` without a clamp: `[0, LB]` at
/// LB = 0.
fn no_limit(device: &seismic::Device) -> seismic::Tensor {
    i32_tensor(device, &[0, 0], &[])
}

/// A grouped expansion's host port `chunk_div` at `CD = 1`: `[0, 1]` i32.
fn no_chunk_div(device: &seismic::Device) -> seismic::Tensor {
    i32_tensor(device, &[0, 1], &[])
}

/// An absent scale port (`[0] f32`): an unscaled weight's.
fn absent(device: &seismic::Device) -> seismic::Tensor {
    scale_port(device, &[])
}

/// An absent map (`[0, MAP_WORDS] i32`): every expert read from its stacks
/// by index.
fn absent_map(device: &seismic::Device) -> seismic::Tensor {
    i32_tensor(device, &[0, constants::MAP_WORDS], &[])
}

/// The step port beside an absent map (`[0] i32`, QS 0).
fn absent_step(device: &seismic::Device) -> seismic::Tensor {
    i32_tensor(device, &[0], &[])
}

/// A resident decode entry's sources of `rows` rows of `choices` choices:
/// none (`XS` 0), each choice reading its expert's stack row
/// (`decode_source`).
fn no_sources(device: &seismic::Device, rows: u64, choices: u64) -> seismic::Tensor {
    i32_tensor(device, &[0, rows, choices], &[])
}

/// A decode step's sources `[SOURCE_ROWS, rows, choices]` (`resolve`'s
/// snapshot): each choice's record for the GPU (`records`, row-major; a
/// bank record, -2 - t for tier record t, or -1), none the CPU's.
fn decode_sources(device: &seismic::Device, rows: u64, choices: u64, records: &[i32]) -> seismic::Tensor {
    assert_eq!(records.len(), (rows * choices) as usize, "a record a choice");
    i32_tensor(device, &[constants::SOURCE_ROWS, rows, choices], &magnitude_kernels::source_words(records, &vec![-1; records.len()]))
}

/// A decode entry's host tier records of `stack`'s tensor where it has no
/// tier: a view of none of its records (`TR` 0).
fn no_tier(stack: &seismic::Tensor) -> seismic::Tensor {
    stack.slice_leading(0, 0).unwrap()
}

/// A per-expert scale port holding `scales` (absent when empty).
fn scale_port(device: &seismic::Device, scales: &[f32]) -> seismic::Tensor {
    f32_tensor(device, &[scales.len() as u64], scales)
}

/// Distinct per-expert second-level scales (NVFP4 `.scale`), none a power
/// of two, cycled over `experts`.
fn expert_scales(experts: usize) -> Vec<f32> {
    const SCALES: [f32; 4] = [0.4125, 0.7312, 1.3688, 0.2075];
    (0..experts)
        .map(|expert| SCALES[expert % 4] * (1.0 + 0.01 * (expert / 4) as f32))
        .collect()
}

/// The blocks B of `tile` rows that hold `choices` grouped choices when at
/// most `receivers` experts receive one (`routed_group`): a block per
/// `tile` choices, plus one partial block per receiving expert. The
/// executor's bound takes min(E, choices) receivers; E receivers pads for
/// every expert.
fn group_blocks(choices: u64, receivers: u64, tile: u64) -> u64 {
    (choices + receivers * (tile - 1)).div_ceil(tile)
}

/// The first row of a grouping of every row: row 0.
fn first_row(device: &seismic::Device) -> seismic::Tensor {
    i32_tensor(device, &[1], &[0])
}

/// A streamed layer's key records over its `experts` experts, zeroed, which
/// its every route writes.
fn key_records(device: &seismic::Device, experts: u64) -> seismic::Tensor {
    i32_tensor(device, &[FLIGHT, constants::VERIFY_ROWS, experts], &vec![0; (FLIGHT * constants::VERIFY_ROWS * experts) as usize])
}

fn i32_tensor(device: &seismic::Device, shape: &[u64], values: &[i32]) -> seismic::Tensor {
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), seismic::Element::i32(), shape, &bytes).unwrap()
}

/// Each value within `tolerance` of the portable one, relative above 1; a
/// non-finite portable value is matched exactly (NaN by NaN).
fn assert_close(name: &str, actual: &[f32], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        let actual = f64::from(*actual);
        let matched = if expected.is_finite() {
            (actual - expected).abs() <= tolerance * expected.abs().max(1.0)
        } else {
            actual == *expected || (actual.is_nan() && expected.is_nan())
        };
        assert!(
            matched,
            "{name}[{index}]: native {actual}, portable {expected}"
        );
    }
}

/// The GPU device under test: the first available of CUDA, Metal and
/// Vulkan, or the backend `SEISMIC_TEST_BACKEND` selects
/// (`seismic_native_tests::devices`).
fn native_device() -> Option<seismic::Device> {
    use seismic::BackendName::{Cuda, Metal, Vulkan};
    seismic_native_tests::devices(&[Cuda, Metal, Vulkan]).into_iter().next()
}

/// `item(index)` of every index below `count`, in index order, computed
/// across the host's cores: the host references are independent per row,
/// case and packet row.
fn parallel<T: Send>(count: usize, item: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(1, usize::from).min(count);
    let mut items = std::thread::scope(|scope| {
        let work = || {
            let mut taken = Vec::new();
            loop {
                let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if index >= count {
                    return taken;
                }
                taken.push((index, item(index)));
            }
        };
        let workers = (0..workers).map(|_| scope.spawn(work)).collect::<Vec<_>>();
        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)))
            .collect::<Vec<_>>()
    });
    items.sort_unstable_by_key(|(index, _)| *index);
    items.into_iter().map(|(_, item)| item).collect()
}

fn is_cpu(device: &seismic::Device) -> bool {
    device.backend() == seismic::BackendName::Cpu
}

/// The specialization of an entry on `device`: CPU implementations have no
/// static dimensions, only their mapping parameters.
fn specialization_on(
    device: &seismic::Device,
    statics: &[(&str, u64)],
    params: &[(&'static str, u64)],
) -> seismic::NativeSpecialization {
    if is_cpu(device) {
        return specialize(&[], params);
    }
    specialize(statics, params)
}

/// The group's specialization on `device` with `parts` (the CPU form has
/// one work item and no parameters).
fn group_specialization(
    device: &seismic::Device,
    experts: u64,
    choices: u64,
    parts: Option<u64>,
) -> seismic::NativeSpecialization {
    if is_cpu(device) {
        return seismic::NativeSpecialization::new();
    }
    let params = parts
        .map(|parts| vec![("PARTS", parts)])
        .unwrap_or_default();
    specialize(&[("E", experts), ("K", choices)], &params)
}

/// The group's parts parameter on `device`: all GPU backends derive their
/// workgroup geometry without a tuning parameter.
fn group_parts(_device: &seismic::Device) -> Vec<Option<u64>> {
    vec![None]
}

/// The group's specialization with the device's default parts.
fn default_group_specialization(
    device: &seismic::Device,
    experts: u64,
    choices: u64,
) -> seismic::NativeSpecialization {
    group_specialization(device, experts, choices, None)
}

/// The route's hidden-axis splits on the device's backend (CUDA splits its
/// router GEMM; Metal has no split parameter).
fn route_splits(device: &seismic::Device) -> Vec<u64> {
    let _ = device;
    vec![1]
}

/// The route's mapping parameters for `simdgroups` and `split` (CPU and CUDA
/// fix their ordered router mapping, so neither sweeps `SIMDGROUPS`).
fn route_mapping(
    device: &seismic::Device,
    simdgroups: u64,
    split: u64,
) -> Vec<(&'static str, u64)> {
    let _ = split;
    match device.backend() {
        seismic::BackendName::Cpu | seismic::BackendName::Cuda => Vec::new(),
        _ => vec![("SIMDGROUPS", simdgroups)],
    }
}

/// The SIMDGROUPS of `simdgroups` a route mapping sweep runs on `device`:
/// CPU and CUDA run their single fixed mapping once.
fn route_simdgroups<'a>(device: &seismic::Device, simdgroups: &'a [u64]) -> &'a [u64] {
    if is_cpu(device) || device.backend() == seismic::BackendName::Cuda {
        &simdgroups[..1]
    } else {
        simdgroups
    }
}

#[test]
fn native_route_matches_portable_body_for_every_mapping() {
    let checks = RouteCheck::all();
    for device in seismic_native_tests::every_device() {
        native_route_matches_portable_body_for_every_mapping_on(&device, &checks);
    }
}

/// Expert counts of the route checks: a multiple of 32, a small odd count
/// (one partial lane run, every lane's single register) and Nemotron 3.5
/// Bolt's smallest routed layer (240: lanes 16..31 exclude their last
/// register).
const ROUTE_EXPERTS: [usize; 3] = [E, 23, 240];

/// One route check: the activation, case and per-expert score scales, with
/// the portable body's (normalized, coefficient, routes, scores), which no
/// device changes.
struct RouteCheck {
    activation: DType,
    element: seismic::Element,
    expert_scale: Vec<f32>,
    case: RouteCase,
    portable: (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>),
}

impl RouteCheck {
    /// Every route check, each portable body interpreted once for every
    /// device.
    fn all() -> Vec<Self> {
        let checks = [
            (DType::F32, seismic::Element::f32()),
            (DType::BF16, seismic::Element::bf16()),
        ]
        .into_iter()
        .flat_map(|(activation, element)| ROUTE_EXPERTS.map(|experts| (activation, element, experts)))
        .flat_map(|(activation, element, experts)| {
            [(1usize, 1), (5, 0), (9, 1)].into_iter().flat_map(move |(rows, normalize)| {
                [Vec::new(), expert_scales(experts)].map(|expert_scale| {
                    (activation, element, expert_scale, RouteCase::new(rows, normalize, experts))
                })
            })
        })
        .collect::<Vec<_>>();
        let module = crate::common::kernels();
        let portable = parallel(checks.len(), |index| {
            let (activation, _, expert_scale, case) = &checks[index];
            case.portable_scaled(&module, *activation, expert_scale)
        });
        checks
            .into_iter()
            .zip(portable)
            .map(|((activation, element, expert_scale, case), portable)| Self {
                activation,
                element,
                expert_scale,
                case,
                portable,
            })
            .collect()
    }
}

fn native_route_matches_portable_body_for_every_mapping_on(device: &seismic::Device, checks: &[RouteCheck]) {
    let charges = seismic::Charges::tally(device);
    for RouteCheck { activation, element, expert_scale, case, portable } in checks {
        let (activation, element) = (*activation, *element);
        if !is_cpu(device) && activation == DType::F32 {
            continue;
        }
        let (rows, normalize, experts) = (case.rows, case.normalize, case.experts);
        let (normalized, coefficient, routes, scores) = portable;
        for (simdgroups, split) in route_simdgroups(device, &[8, 4, 2]).iter().copied().flat_map(|simdgroups| {
            route_splits(&device)
                .into_iter()
                .map(move |split| (simdgroups, split))
        }) {
            let specialization = specialization_on(
                device,
                &route_statics(
                    &[("H", H as u64), ("E", experts as u64), ("K", K as u64)],
                    H as u64,
                    expert_scale.len() as u64,
                ),
                &route_mapping(&device, simdgroups, split),
            );
            let kernel = declared::prepared(
                &device,
                &routed_route::native_entry_with(routed_route::Elements {
                    NW: seismic::Element::f32(),
                    RW: seismic::Element::f32(),
                    SRW: seismic::Element::f32(),
                    A: element,
                }),
                &specialization,
            )
            .unwrap();
            let mut native_routes =
                i32_tensor(&device, &[rows as u64, K as u64], &vec![-7; rows * K]);
            let mut native_scores =
                f32_tensor(&device, &[rows as u64, K as u64], &vec![-7.0; rows * K]);
            let outcome = kernel
                .call(&charges, routed_route::Args {
                    residual: &f32_tensor(&device, &[rows as u64, H as u64], &case.residual),
                    norm: &f32_tensor(&device, &[H as u64], &case.norm),
                    router: &f32_tensor(&device, &[experts as u64, H as u64], &case.router),
                    shared_router: &f32_tensor(&device, &[H as u64], &case.shared_router),
                    routes: &mut native_routes,
                    scores: &mut native_scores,
                    eps: 1e-6,
                    normalize,
                    expert_scale: &scale_port(device, &expert_scale),
                })
                .unwrap();
            let label = format!(
                "{activation:?} E {experts} ES {} rows {rows} SIMDGROUPS {simdgroups} SPLIT {split}",
                expert_scale.len()
            );
            let expected_routes = routes.iter().map(|v| *v as i32).collect::<Vec<_>>();
            assert_eq!(read_i32(&native_routes), expected_routes, "{label} routes");
            assert_close(
                &format!("{label} scores"),
                &read_f32(&native_scores),
                &scores,
                1e-5,
            );
            let rounding = if activation == DType::F32 { 1e-5 } else { 8e-3 };
            assert_close(
                &format!("{label} normalized"),
                &read_activation(&outcome.r0, activation),
                &normalized,
                rounding,
            );
            assert_close(
                &format!("{label} coefficient"),
                &read_f32(&outcome.r1),
                &coefficient,
                1e-4,
            );
        }
    }
}

/// The rows a non-finite selection check poisons: row 1 holds a NaN and row
/// 3 an infinity in its residual, so every logit of either row is NaN.
const POISONED_ROWS: [usize; 2] = [1, 3];

fn poison(residual: &mut [f32]) {
    residual[POISONED_ROWS[0] * H + 3] = f32::NAN;
    residual[POISONED_ROWS[1] * H] = f32::INFINITY;
}

/// The K highest experts of `experts` in slot order: a poisoned row's
/// choices, every ranked value -inf.
fn highest(experts: usize, choices: usize) -> Vec<i32> {
    (experts - choices..experts).map(|expert| expert as i32).collect()
}

/// A route whose poisoned rows rank every probability (NaN) as -inf, so each
/// routes to the K highest experts, distinct; with `zeros` every router row
/// but the tied pair (5, E - 11) has a -inf logit, so the other rows' last
/// two ranks are probabilities tied at 0, the highest experts first. Every
/// native routes as the portable body, in both logit classes (GEMV, GEMM).
#[test]
fn native_route_ranks_nan_as_negative_infinity() {
    let module = crate::common::kernels();
    let cases = ROUTE_EXPERTS
        .into_iter()
        .flat_map(|experts| [(5, false), (9, true)].map(|(rows, zeros)| (experts, rows, zeros)))
        .map(|(experts, rows, zeros)| {
            let mut case = RouteCase::new(rows, if zeros { 0 } else { 1 }, experts);
            poison(&mut case.residual);
            if zeros {
                for expert in (0..experts).filter(|e| *e != 5 && *e != experts - 11) {
                    case.router[expert * H] = f32::NEG_INFINITY;
                }
            }
            let portable_f32 = case.portable(&module, DType::F32);
            let portable_bf16 = case.portable(&module, DType::BF16);
            for (tag, portable) in [("f32", &portable_f32), ("bf16", &portable_bf16)] {
                let routes = portable.2.iter().map(|v| *v as i32).collect::<Vec<_>>();
                for row in 0..rows {
                    let expected = if POISONED_ROWS.contains(&row) {
                        highest(experts, K)
                    } else if zeros {
                        let e = experts as i32;
                        vec![e - 2, e - 1, 5, e - 11]
                    } else {
                        continue;
                    };
                    assert_eq!(routes[row * K..(row + 1) * K], expected, "portable {tag} E {experts} row {row}");
                }
            }
            (case, portable_f32, portable_bf16)
        })
        .collect::<Vec<_>>();
    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        for (case, portable_f32, portable_bf16) in &cases {
            let (rows, experts) = (case.rows, case.experts);
            let label = format!("{:?} E {experts} rows {rows}", device.backend());
            let (act_dtype, act_elem, (normalized, coefficient, routes, scores)) = if is_cpu(&device) {
                (DType::F32, seismic::Element::f32(), portable_f32)
            } else {
                (DType::BF16, seismic::Element::bf16(), portable_bf16)
            };
            let kernel = declared::prepared(
                &device,
                &routed_route::native_entry_with(routed_route::Elements {
                    NW: seismic::Element::f32(),
                    RW: seismic::Element::f32(),
                    SRW: seismic::Element::f32(),
                    A: act_elem,
                }),
                &specialization_on(
                    &device,
                    &route_statics(&[("H", H as u64), ("E", experts as u64), ("K", K as u64)], H as u64, 0),
                    &route_mapping(&device, 8, route_splits(&device)[0]),
                ),
            )
            .unwrap();
            let mut native_routes = i32_tensor(&device, &[rows as u64, K as u64], &vec![-7; rows * K]);
            let mut native_scores = f32_tensor(&device, &[rows as u64, K as u64], &vec![-7.0; rows * K]);
            let outcome = kernel
                .call(&charges, routed_route::Args {
                    residual: &f32_tensor(&device, &[rows as u64, H as u64], &case.residual),
                    norm: &f32_tensor(&device, &[H as u64], &case.norm),
                    router: &f32_tensor(&device, &[experts as u64, H as u64], &case.router),
                    shared_router: &f32_tensor(&device, &[H as u64], &case.shared_router),
                    routes: &mut native_routes,
                    scores: &mut native_scores,
                    eps: 1e-6,
                    normalize: case.normalize,
                    expert_scale: &absent(&device),
                })
                .unwrap();
            let expected_routes = routes.iter().map(|v| *v as i32).collect::<Vec<_>>();
            assert_eq!(read_i32(&native_routes), expected_routes, "{label} routes");
            assert_close(&format!("{label} scores"), &read_f32(&native_scores), scores, 1e-5);
            assert_close(&format!("{label} normalized"), &read_activation(&outcome.r0, act_dtype), normalized, 1e-5);
            assert_close(&format!("{label} coefficient"), &read_f32(&outcome.r1), coefficient, 1e-4);
        }
    }
}

/// The general selection ranks score + bias with a NaN as -inf: +inf biases
/// (experts 2 and 10) rank first, the higher first; then the finite ones
/// (experts 2 mod 8, biases -e, well apart), led by 18 and 26, which tie
/// (equal router rows, biases 0), the higher first; then NaN (even experts)
/// and -inf (odd) biases rank together as
/// -inf, the highest experts first (K reaches three into them). A poisoned
/// row's every score is NaN, so it routes to the K highest experts. Every
/// native routes as the portable body, in both logit classes, at a multiple
/// of 32 experts and at one whose last lanes hold an excluded entry.
#[test]
fn native_select_ranks_nan_as_negative_infinity() {
    const CLAMP: f32 = 6.103_515_6e-5;
    let module = crate::common::kernels();
    let cases = [32usize, 240]
        .into_iter()
        .flat_map(|experts| [5usize, 9].map(|rows| (experts, rows)))
        .map(|(experts, rows)| {
            let choices = experts / 8 + 3;
            let mut router = pattern(experts * H, 7, 0.25);
            router.copy_within(18 * H..19 * H, 26 * H);
            let bias = (0..experts)
                .map(|expert| match expert {
                    2 | 10 => f32::INFINITY,
                    18 | 26 => 0.0,
                    _ if expert % 8 == 2 => -(expert as f32),
                    _ if expert % 2 == 0 => f32::NAN,
                    _ => f32::NEG_INFINITY,
                })
                .collect::<Vec<_>>();
            let mut residual = pattern(rows * H, 3, 1.0).into_iter().map(|v| v + 1.5).collect::<Vec<_>>();
            poison(&mut residual);
            let norm = pattern(H, 11, 0.5).into_iter().map(|v| v + 1.0).collect::<Vec<_>>();
            let run_portable = |act: DType| {
                let bindings = [("NW", DType::F32), ("RNW", DType::F32), ("RW", DType::F32), ("A", act)];
                let outcome = interpret(
                    &module,
                    "routed_select",
                    &bindings,
                    vec![
                        floats(&[rows, H], &residual),
                        floats(&[H], &norm),
                        floats(&[H], &norm),
                        floats(&[experts, H], &router),
                        floats(&[experts], &bias),
                        floats(&[0], &[]),
                        ints(&[0], &[]),
                        floats(&[0], &[]),
                        ints(&[rows, choices], &vec![-7; rows * choices]),
                        floats(&[rows, choices], &vec![-7.0; rows * choices]),
                        Input::F32(1e-6),
                        Input::I32(1),
                        Input::I32(3),
                        Input::F32(CLAMP),
                        Input::F32(1.0),
                    ],
                );
                let routes = input(&outcome, 8).iter().map(|v| *v as i32).collect::<Vec<_>>();
                let e = experts as i32;
                for row in 0..rows {
                    let routes = &routes[row * choices..(row + 1) * choices];
                    if POISONED_ROWS.contains(&row) {
                        assert_eq!(routes, highest(experts, choices), "portable {act:?} E {experts} row {row}");
                    } else {
                        assert_eq!(routes[..3], [e - 3, e - 2, e - 1], "portable {act:?} E {experts} row {row}");
                        assert_eq!(routes[choices - 4..], [18, 26, 2, 10], "portable {act:?} E {experts} row {row}");
                    }
                }
                (routes, input(&outcome, 9), result(&outcome, 0))
            };
            let portable_f32 = run_portable(DType::F32);
            let portable_bf16 = run_portable(DType::BF16);
            (experts, rows, choices, router, bias, residual, norm, portable_f32, portable_bf16)
        })
        .collect::<Vec<_>>();
    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        for (experts, rows, choices, router, bias, residual, norm, portable_f32, portable_bf16) in &cases {
            let (experts, rows, choices) = (*experts, *rows, *choices);
            let label = format!("{:?} E {experts} rows {rows}", device.backend());
            let (act_dtype, act_elem, (routes, weights, normalized)) = if is_cpu(&device) {
                (DType::F32, seismic::Element::f32(), portable_f32)
            } else {
                (DType::BF16, seismic::Element::bf16(), portable_bf16)
            };
            let kernel = declared::prepared(
                &device,
                &routed_select::native_entry_with(routed_select::Elements {
                    NW: seismic::Element::f32(),
                    RNW: seismic::Element::f32(),
                    RW: seismic::Element::f32(),
                    A: act_elem,
                }),
                &specialization_on(
                    &device,
                    &[("H", H as u64), ("E", experts as u64), ("K", choices as u64), ("ES", 0), ("MB", 0)],
                    &route_mapping(&device, 8, route_splits(&device)[0]),
                ),
            )
            .unwrap();
            let shape = [rows as u64, choices as u64];
            let mut native_routes = i32_tensor(&device, &shape, &vec![-7; rows * choices]);
            let mut native_weights = f32_tensor(&device, &shape, &vec![-7.0; rows * choices]);
            let norm = f32_tensor(&device, &[H as u64], norm);
            let outcome = kernel
                .call(&charges, routed_select::Args {
                    residual: &f32_tensor(&device, &[rows as u64, H as u64], residual),
                    norm: &norm,
                    router_norm: &norm,
                    router: &f32_tensor(&device, &[experts as u64, H as u64], router),
                    bias: &f32_tensor(&device, &[experts as u64], bias),
                    media_bias: &absent(&device),
                    media_mask: &i32_tensor(&device, &[0], &[]),
                    expert_scale: &absent(&device),
                    routes: &mut native_routes,
                    weights: &mut native_weights,
                    epsilon: 1e-6,
                    score: 1,
                    normalization: 3,
                    normalization_epsilon: CLAMP,
                    scale: 1.0,
                })
                .unwrap();
            assert_eq!(&read_i32(&native_routes), routes, "{label} routes");
            assert_close(&format!("{label} weights"), &read_f32(&native_weights), weights, 1e-5);
            assert_close(&format!("{label} normalized"), &read_activation(&outcome.value, act_dtype), normalized, 1e-5);
        }
    }
}

struct GroupCase {
    rows: usize,
    experts: usize,
    tile: usize,
    routes: Vec<i32>,
}

impl GroupCase {
    /// Distinct experts per row, deliberately skewed so some experts fill
    /// several tiles and others none.
    fn new(rows: usize, experts: usize, tile: usize) -> Self {
        let mut routes = Vec::with_capacity(rows * K);
        for row in 0..rows {
            let mut chosen = Vec::new();
            let mut candidate = (row * 7 + row * row) % experts;
            while chosen.len() < K {
                let skewed = if row % 3 == 0 {
                    candidate % 5
                } else {
                    candidate
                };
                if !chosen.contains(&(skewed as i32)) {
                    chosen.push(skewed as i32);
                }
                candidate = (candidate + 3) % experts;
            }
            routes.extend(chosen);
        }
        Self {
            rows,
            experts,
            tile,
            routes,
        }
    }

    fn blocks(&self) -> usize {
        group_blocks((self.rows * K) as u64, self.experts as u64, self.tile as u64) as usize
    }

    /// (counts, order, inverse, blocks, used) from the portable body.
    fn portable(&self, module: &CheckedModule) -> [Vec<i32>; 5] {
        let (rows, blocks, tile) = (self.rows, self.blocks(), self.tile);
        let outcome = interpret(
            module,
            "routed_group",
            &[],
            vec![
                ints(&[1], &[0]),
                ints(&[1], &[rows as i32]),
                ints(&[rows, K], &self.routes),
                ints(&[self.experts], &vec![0; self.experts]),
                ints(&[blocks, tile], &vec![0; blocks * tile]),
                ints(&[rows, K], &vec![0; rows * K]),
                ints(&[blocks], &vec![0; blocks]),
                ints(&[1], &[0]),
            ],
        );
        [3, 4, 5, 6, 7].map(|ordinal| {
            input(&outcome, ordinal)
                .into_iter()
                .map(|v| v as i32)
                .collect()
        })
    }

    /// (counts, order, inverse, blocks, used) of the native grouping of the
    /// first `grouped` rows of a graph of `capacity` rows (the case's rows,
    /// then rows routed to expert 0).
    fn native(&self, device: &seismic::Device, parts: Option<u64>, grouped: usize, capacity: usize) -> [Vec<i32>; 5] {
        let charges = seismic::Charges::tally(device);
        let (experts, tile) = (self.experts as u64, self.tile as u64);
        let blocks = group_blocks((capacity * K) as u64, experts, tile);
        let fill = |shape: &[u64]| i32_tensor(device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);
        let mut routes = self.routes.clone();
        routes.resize(capacity * K, 0);
        let (mut counts, mut order) = (fill(&[experts]), fill(&[blocks, tile]));
        let (mut inverse, mut table, mut used) = (fill(&[capacity as u64, K as u64]), fill(&[blocks]), fill(&[1]));
        declared::prepared(device, &routed_group::native_entry(), &group_specialization(device, experts, K as u64, parts))
            .unwrap()
            .call(&charges, routed_group::Args {
                first: &first_row(device),
                rows: &i32_tensor(device, &[1], &[grouped as i32]),
                routes: &i32_tensor(device, &[capacity as u64, K as u64], &routes),
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut table,
                used: &mut used,
            })
            .unwrap();
        [counts, order, inverse, table, used].map(|tensor| read_i32(&tensor))
    }

    /// The tables of the grouping's contract by direct construction (the
    /// portable body's, at row counts its interpretation is too slow for).
    fn host(&self) -> [Vec<i32>; 5] {
        let (tile, experts) = (self.tile, self.experts);
        let blocks = self.blocks();
        let mut counts = vec![0; experts];
        for route in &self.routes {
            counts[*route as usize] += 1;
        }
        let (mut order, mut inverse, mut table) = (vec![-1; blocks * tile], vec![0; self.rows * K], vec![-1; blocks]);
        let mut next = Vec::with_capacity(experts);
        let mut block = 0;
        for (expert, count) in counts.iter().enumerate() {
            let tiles = (*count as usize).div_ceil(tile);
            next.push(block * tile);
            table[block..block + tiles].fill(expert as i32);
            block += tiles;
        }
        for (flat, route) in self.routes.iter().enumerate() {
            let position = &mut next[*route as usize];
            order[*position] = (flat / K) as i32;
            inverse[flat] = *position as i32;
            *position += 1;
        }
        [counts, order, inverse, table, vec![block as i32]]
    }

    /// The tables' contract: blocks past `used` carry none, so their `order`
    /// and `blocks` entries are dropped.
    fn contract(&self, [counts, order, inverse, blocks, used]: [Vec<i32>; 5]) -> [Vec<i32>; 5] {
        let live = used[0] as usize;
        [counts, order[..live * self.tile].to_vec(), inverse, blocks[..live].to_vec(), used]
    }

    /// Every choice maps to a tile row of its own expert holding its row,
    /// experts own contiguous ascending block ranges, and every other slot
    /// of a used block is padding.
    fn check_round_trip(&self, tables: [Vec<i32>; 5]) {
        let [counts, order, inverse, blocks, used] = &self.contract(tables);
        let tile = self.tile as i32;
        let mut claimed = vec![false; order.len()];
        for row in 0..self.rows {
            for choice in 0..K {
                let flat = row * K + choice;
                let position = inverse[flat];
                assert_eq!(
                    order[position as usize], row as i32,
                    "order of choice {flat}"
                );
                assert_eq!(
                    blocks[(position / tile) as usize],
                    self.routes[flat],
                    "expert of choice {flat}"
                );
                assert!(
                    !claimed[position as usize],
                    "position {position} claimed twice"
                );
                claimed[position as usize] = true;
            }
        }
        for (position, claimed) in claimed.iter().enumerate() {
            if !claimed {
                assert_eq!(order[position], -1, "padding at {position}");
            }
        }
        assert_eq!(used[0] as usize, blocks.len(), "used blocks");
        assert!(blocks.iter().all(|&b| b >= 0), "used blocks have experts");
        assert!(blocks.windows(2).all(|w| w[0] <= w[1]), "experts ascend");
        for expert in 0..self.experts as i32 {
            let count = self.routes.iter().filter(|&&e| e == expert).count() as i32;
            assert_eq!(counts[expert as usize], count, "count of expert {expert}");
            let tiles = blocks.iter().filter(|&&b| b == expert).count() as i32;
            assert_eq!(tiles, (count + tile - 1) / tile, "tiles of expert {expert}");
        }
    }
}

#[test]
fn portable_group_is_a_stable_expert_permutation() {
    let module = crate::common::kernels();
    for (rows, experts, tile) in [(1, 8, 4), (13, 8, 4), (37, 16, 8), (64, 32, 16)] {
        let case = GroupCase::new(rows, experts, tile);
        let tables = case.portable(&module);
        case.check_round_trip(tables.clone());
        // Stable: within an expert, flat (row, choice) order.
        let inverse = &tables[2];
        for expert in 0..experts as i32 {
            let positions = (0..rows * K)
                .filter(|&flat| case.routes[flat] == expert)
                .map(|flat| inverse[flat])
                .collect::<Vec<_>>();
            assert!(
                positions.windows(2).all(|w| w[0] < w[1]),
                "expert {expert} stable"
            );
        }
    }
}

#[test]
fn native_group_matches_portable_tables() {
    for device in seismic_native_tests::every_device() {
        native_group_matches_portable_tables_on(&device);
    }
}

fn native_group_matches_portable_tables_on(device: &seismic::Device) {
    let module = crate::common::kernels();
    for (rows, experts, tile) in [
        (1, 8, 4),
        (13, 8, 4),
        (37, 16, 8),
        (64, 32, 16),
        (200, 32, 32),
        (512, 256, 32),
    ] {
        let case = GroupCase::new(rows, experts, tile);
        let expected = case.contract(case.portable(&module));
        assert_eq!(case.contract(case.host()), expected, "host tables: rows {rows} experts {experts} tile {tile}");
        for parts in group_parts(device) {
            let actual = case.contract(case.native(device, parts, rows, rows));
            for (name, (actual, expected)) in ["counts", "order", "inverse", "blocks", "used"]
                .iter()
                .zip(actual.iter().zip(&expected))
            {
                assert_eq!(
                    actual, expected,
                    "{name}: rows {rows} experts {experts} tile {tile} parts {parts:?}"
                );
            }
        }
    }
}

#[test]
fn vulkan_group_large_expert_stable_scatter() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == BackendName::Vulkan)
    else {
        return;
    };
    for experts in [257, 512] {
        // A full batch for one expert, then mixed batches and a partial
        // final chunk. Check all positions, including duplicate choices.
        let mut case = GroupCase::new(517, experts, 32);
        case.routes[..256].fill((experts - 1) as i32);
        case.routes[256] = (experts - 1) as i32;
        let actual = case.contract(case.native(&device, None, case.rows, case.rows));
        assert_eq!(actual, case.contract(case.host()), "experts {experts}");
    }
}

/// Vulkan `routed_group` ignores route IDs outside `[0, E)` (`-1`, `E`, `E + 5`)
/// in both the `E <= 256` per-subgroup histogram path and the `E > 256` batched
/// scatter fallback, contributing no counts/placements and leaving poisoned
/// `inverse` entries untouched — matching the portable interpreter bit-for-bit.
#[test]
fn vulkan_group_ignores_out_of_range_routes_and_preserves_inverse() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == BackendName::Vulkan)
    else {
        return;
    };
    let module = crate::common::kernels();
    let charges = seismic::Charges::tally(&device);
    let poison = -77i32;
    for (rows, experts, tile) in [(64usize, 16usize, 8usize), (18usize, 260usize, 8usize)] {
        const K: usize = 4;
        let mut routes = Vec::with_capacity(rows * K);
        for i in 0..rows * K {
            let v = match i % 7 {
                0 => -1,
                1 => experts as i32,
                2 => (experts + 5) as i32,
                _ => ((i * 13 + 3) % experts) as i32,
            };
            routes.push(v);
        }
        let blocks = group_blocks((rows * K) as u64, experts as u64, tile as u64) as usize;
        let outcome = interpret(
            &module,
            "routed_group",
            &[],
            vec![
                ints(&[1], &[0]),
                ints(&[1], &[rows as i32]),
                ints(&[rows, K], &routes),
                ints(&[experts], &vec![0; experts]),
                ints(&[blocks, tile], &vec![0; blocks * tile]),
                ints(&[rows, K], &vec![poison; rows * K]),
                ints(&[blocks], &vec![0; blocks]),
                ints(&[1], &[0]),
            ],
        );
        let [exp_counts, exp_order, exp_inverse, exp_blocks, exp_used]: [Vec<i32>; 5] =
            [3, 4, 5, 6, 7].map(|ord| input(&outcome, ord).into_iter().map(|v| v as i32).collect());

        let fill = |shape: &[u64], val: i32| {
            i32_tensor(&device, shape, &vec![val; shape.iter().product::<u64>() as usize])
        };
        let (mut counts, mut order) = (fill(&[experts as u64], -9), fill(&[blocks as u64, tile as u64], -9));
        let (mut inverse, mut table, mut used) = (
            fill(&[rows as u64, K as u64], poison),
            fill(&[blocks as u64], -9),
            fill(&[1], -9),
        );
        declared::prepared(
            &device,
            &routed_group::native_entry(),
            &default_group_specialization(&device, experts as u64, K as u64),
        )
        .unwrap()
        .call(&charges, routed_group::Args {
            first: &first_row(&device),
            rows: &i32_tensor(&device, &[1], &[rows as i32]),
            routes: &i32_tensor(&device, &[rows as u64, K as u64], &routes),
            counts: &mut counts,
            order: &mut order,
            inverse: &mut inverse,
            blocks: &mut table,
            used: &mut used,
        })
        .unwrap();
        let (act_counts, act_order, act_inverse, act_blocks, act_used) = (
            read_i32(&counts),
            read_i32(&order),
            read_i32(&inverse),
            read_i32(&table),
            read_i32(&used),
        );
        let used_n = exp_used[0] as usize;
        assert_eq!(act_used, exp_used, "used mismatch for E={experts}");
        assert_eq!(act_counts, exp_counts, "counts mismatch for E={experts}");
        assert_eq!(
            &act_order[..used_n * tile],
            &exp_order[..used_n * tile],
            "order mismatch for E={experts}"
        );
        assert_eq!(
            &act_blocks[..used_n],
            &exp_blocks[..used_n],
            "blocks mismatch for E={experts}"
        );
        assert_eq!(act_inverse, exp_inverse, "inverse (incl. poisoned invalid routes) mismatch for E={experts}");
    }
}

/// The grouping spans as many chunks as its rows need (a single
/// threadgroup's memory held at most ~1,720 rows on Metal), and a graph
/// sealed at a larger capacity groups only its first rows, into the same
/// tables: the tables of 512 rows inside 16,384 are those of 512 alone.
#[test]
fn native_group_spans_chunks_and_groups_rows_below_capacity() {
    for device in seismic_native_tests::every_device() {
        for rows in [512, 4096, 16_384] {
            let case = GroupCase::new(rows, 256, 32);
            let expected = case.contract(case.host());
            for parts in group_parts(&device) {
                let actual = case.contract(case.native(&device, parts, rows, rows));
                assert_eq!(actual, expected, "rows {rows} parts {parts:?}");
            }
        }
        let case = GroupCase::new(512, 256, 32);
        let [counts, order, inverse, blocks, used] =
            case.contract(case.native(&device, group_parts(&device)[0], 512, 512));
        let [c, o, i, b, u] = case.contract(case.native(&device, group_parts(&device)[0], 512, 16_384));
        assert_eq!((c, o, b, u), (counts, order, blocks, used), "tables below capacity");
        assert_eq!(i[..512 * K], inverse[..], "inverse below capacity");
    }
}

/// A small routed block with f32 weights and activations.
struct Block {
    rows: usize,
    hidden: usize,
    experts: usize,
    choices: usize,
    features: usize,
    shared: usize,
    residual: Vec<f32>,
    norm: Vec<f32>,
    router: Vec<f32>,
    shared_router: Vec<f32>,
    expert_gate: Vec<f32>,
    expert_up: Vec<f32>,
    expert_down: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
    /// The experts' per-expert gate, up and down scales (empty: the absent
    /// ports; else one per expert).
    gate_scale: Vec<f32>,
    up_scale: Vec<f32>,
    down_scale: Vec<f32>,
}

impl Block {
    /// [`Block::new`] with distinct per-expert gate, up and down scales.
    fn scaled(rows: usize) -> Self {
        let block = Self::new(rows);
        let scales = |offset: usize| {
            let scales = expert_scales(block.experts + offset);
            scales[offset..].to_vec()
        };
        Self {
            gate_scale: scales(0),
            up_scale: scales(1),
            down_scale: scales(2),
            ..block
        }
    }

    fn new(rows: usize) -> Self {
        let (hidden, experts, choices, features, shared) = (16, 8, 3, 8, 8);
        Self {
            rows,
            hidden,
            experts,
            choices,
            features,
            shared,
            residual: pattern(rows * hidden, 21, 1.5),
            norm: pattern(hidden, 22, 0.3)
                .into_iter()
                .map(|v| v + 1.0)
                .collect(),
            router: pattern(experts * hidden, 23, 0.6),
            shared_router: pattern(hidden, 24, 0.4),
            expert_gate: pattern(experts * features * hidden, 25, 0.3),
            expert_up: pattern(experts * features * hidden, 26, 0.3),
            expert_down: pattern(experts * hidden * features, 27, 0.3),
            shared_gate: pattern(shared * hidden, 28, 0.3),
            shared_up: pattern(shared * hidden, 29, 0.3),
            shared_down: pattern(hidden * shared, 30, 0.3),
            gate_scale: Vec::new(),
            up_scale: Vec::new(),
            down_scale: Vec::new(),
        }
    }

    fn values(values: &[f64]) -> Vec<f32> {
        values.iter().map(|v| *v as f32).collect()
    }

    /// (normalized, coefficient, routes, scores)
    fn route(&self, module: &CheckedModule) -> (Vec<f32>, Vec<f32>, Vec<i32>, Vec<f32>) {
        let (m, h, e, k) = (self.rows, self.hidden, self.experts, self.choices);
        let outcome = interpret(
            module,
            "routed_route",
            &[("NW", DType::F32), ("RW", DType::F32), ("SRW", DType::F32), ("A", DType::F32)],
            vec![
                floats(&[m, h], &self.residual),
                floats(&[h], &self.norm),
                floats(&[e, h], &self.router),
                floats(&[h], &self.shared_router),
                ints(&[m, k], &vec![0; m * k]),
                floats(&[m, k], &vec![0.0; m * k]),
                Input::F32(1e-6),
                Input::I32(1),
                floats(&[self.down_scale.len()], &self.down_scale),
            ],
        );
        (
            Self::values(&result(&outcome, 0)),
            Self::values(&result(&outcome, 1)),
            input(&outcome, 4).into_iter().map(|v| v as i32).collect(),
            Self::values(&input(&outcome, 5)),
        )
    }

    fn decode(&self, module: &CheckedModule) -> Vec<f32> {
        let (m, h, e, k, f, s) = (
            self.rows,
            self.hidden,
            self.experts,
            self.choices,
            self.features,
            self.shared,
        );
        let (normalized, coefficient, routes, scores) = self.route(module);
        let expanded = interpret(
            module,
            "routed_expand",
            &[
                ("A", DType::F32),
                ("EGW", DType::F32),
                ("EUW", DType::F32),
                ("SGW", DType::F32),
                ("SUW", DType::F32),
            ],
            vec![
                floats(&[m, h], &normalized),
                ints(&[m, k], &routes),
                floats(&[e, f, h], &self.expert_gate),
                floats(&[e, f, h], &self.expert_up),
                floats(&[s, h], &self.shared_gate),
                floats(&[s, h], &self.shared_up),
                floats(&[self.gate_scale.len()], &self.gate_scale),
                floats(&[self.up_scale.len()], &self.up_scale),
            ],
        );
        let output = interpret(
            module,
            "routed_output",
            &[("A", DType::F32), ("EDW", DType::F32), ("SDW", DType::F32), ("NW", DType::F32)],
            vec![
                floats(&[m, h], &self.residual),
                floats(&[m, 0], &[]),
                floats(&[m, k, f], &Self::values(&result(&expanded, 0))),
                floats(&[m, s], &Self::values(&result(&expanded, 1))),
                ints(&[m, k], &routes),
                ints(&[0, m, k], &[]),
                floats(&[m, k], &scores),
                floats(&[m], &coefficient),
                floats(&[e, h, f], &self.expert_down),
                floats(&[0, h, f], &[]),
                floats(&[h, s], &self.shared_down),
                floats(&[0], &[]),
                Input::F32(0.0),
            ],
        );
        Self::values(&result(&output, 0))
    }

    fn prefill(&self, module: &CheckedModule, tile: usize) -> Vec<f32> {
        let (m, h, e, k, f, s) = (
            self.rows,
            self.hidden,
            self.experts,
            self.choices,
            self.features,
            self.shared,
        );
        let (normalized, coefficient, routes, scores) = self.route(module);
        let blocks = group_blocks((m * k) as u64, e as u64, tile as u64) as usize;
        let grouped = interpret(
            module,
            "routed_group",
            &[],
            vec![
                ints(&[1], &[0]),
                ints(&[1], &[m as i32]),
                ints(&[m, k], &routes),
                ints(&[e], &vec![0; e]),
                ints(&[blocks, tile], &vec![0; blocks * tile]),
                ints(&[m, k], &vec![0; m * k]),
                ints(&[blocks], &vec![0; blocks]),
                ints(&[1], &[0]),
            ],
        );
        let tables = |ordinal| {
            input(&grouped, ordinal)
                .into_iter()
                .map(|v| v as i32)
                .collect::<Vec<_>>()
        };
        let (order, inverse, block_experts, used) = (tables(4), tables(5), tables(6), tables(7));
        let experts = interpret(
            module,
            "routed_experts",
            &[
                ("A", DType::F32),
                ("EGW", DType::F32),
                ("EUW", DType::F32),
                ("EDW", DType::F32),
            ],
            vec![
                ints(&[1], &[0]),
                ints(&[1], &[m as i32]),
                floats(&[m, h], &normalized),
                ints(&[blocks, tile], &order),
                ints(&[blocks], &block_experts),
                ints(&[1], &used),
                floats(&[e, f, h], &self.expert_gate),
                floats(&[e, f, h], &self.expert_up),
                floats(&[e, h, f], &self.expert_down),
                ints(&[0, constants::MAP_WORDS as usize], &[]),
                ints(&[0], &[]),
                floats(&[e, f, h], &self.expert_gate),
                floats(&[e, f, h], &self.expert_up),
                floats(&[e, h, f], &self.expert_down),
                Input::I32(0),
                floats(&[self.gate_scale.len()], &self.gate_scale),
                floats(&[self.up_scale.len()], &self.up_scale),
                // No clamp.
                ints(&[0, 0], &[]),
                // Single chunk division (`CD = 1`).
                ints(&[0, 1], &[]),
            ],
        );
        let combined = interpret(
            module,
            "routed_combine",
            &[
                ("A", DType::F32),
                ("SGW", DType::F32),
                ("SUW", DType::F32),
                ("SDW", DType::F32),
            ],
            vec![
                floats(&[m, h], &self.residual),
                floats(&[m, 0], &[]),
                floats(&[blocks, tile, h], &Self::values(&result(&experts, 0))),
                ints(&[m, k], &inverse),
                floats(&[m, k], &scores),
                floats(&[m, h], &normalized),
                floats(&[m], &coefficient),
                floats(&[s, h], &self.shared_gate),
                floats(&[s, h], &self.shared_up),
                floats(&[h, s], &self.shared_down),
            ],
        );
        Self::values(&result(&combined, 0))
    }
}

/// With F32 activations the grouped prefill form performs the decode form's
/// exact arithmetic, so the two agree bit for bit: grouping, the expert
/// tiles and the unpermute are a permutation round trip. So do they under
/// per-expert gate, up and down scales, which move the output.
#[test]
fn portable_grouped_prefill_equals_decode_form() {
    let module = crate::common::kernels();
    let unscaled = Block::new(6).decode(&module);
    for block in [Block::new(6), Block::scaled(6)] {
        let decode = block.decode(&module);
        for tile in [1, 2, 4] {
            let prefill = block.prefill(&module, tile);
            assert_eq!(
                prefill.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                decode.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "tile {tile} scaled {}",
                !block.up_scale.is_empty()
            );
        }
        // The block is not the identity: some output moved off the residual.
        assert!(
            decode
                .iter()
                .zip(&block.residual)
                .any(|(out, residual)| (out - residual).abs() > 1e-3)
        );
        if !block.up_scale.is_empty() {
            assert_ne!(decode, unscaled, "the scales move the output");
        }
    }
}

/// `routed_route_shared` is `routed_route` followed by `routed_expand`'s
/// shared rows: with F32 activations every result and table agrees bit for
/// bit, with and without per-expert scales.
#[test]
fn portable_shared_route_equals_route_then_expand() {
    for block in [Block::new(6), Block::scaled(6)] {
        portable_shared_route_equals_route_then_expand_for(&block);
    }
}

fn portable_shared_route_equals_route_then_expand_for(block: &Block) {
    let module = crate::common::kernels();
    let (m, h, e, k, f, s) = (
        block.rows,
        block.hidden,
        block.experts,
        block.choices,
        block.features,
        block.shared,
    );
    let (normalized, coefficient, routes, scores) = block.route(&module);
    let expanded = interpret(
        &module,
        "routed_expand",
        &[
            ("A", DType::F32),
            ("EGW", DType::F32),
            ("EUW", DType::F32),
            ("SGW", DType::F32),
            ("SUW", DType::F32),
        ],
        vec![
            floats(&[m, h], &normalized),
            ints(&[m, k], &routes),
            floats(&[e, f, h], &block.expert_gate),
            floats(&[e, f, h], &block.expert_up),
            floats(&[s, h], &block.shared_gate),
            floats(&[s, h], &block.shared_up),
            floats(&[block.gate_scale.len()], &block.gate_scale),
            floats(&[block.up_scale.len()], &block.up_scale),
        ],
    );
    let shared = interpret(
        &module,
        "routed_route_shared",
        &[
            ("NW", DType::F32),
            ("RW", DType::F32),
            ("SRW", DType::F32),
            ("A", DType::F32),
            ("SGW", DType::F32),
            ("SUW", DType::F32),
        ],
        vec![
            floats(&[m, h], &block.residual),
            floats(&[h], &block.norm),
            floats(&[e, h], &block.router),
            floats(&[h], &block.shared_router),
            floats(&[s, h], &block.shared_gate),
            floats(&[s, h], &block.shared_up),
            ints(&[m, k], &vec![0; m * k]),
            floats(&[m, k], &vec![0.0; m * k]),
            Input::F32(1e-6),
            Input::I32(1),
            floats(&[block.down_scale.len()], &block.down_scale),
        ],
    );
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let tensor = |values: Vec<f64>| bits(&Block::values(&values));
    assert_eq!(tensor(result(&shared, 0)), bits(&normalized), "normalized");
    assert_eq!(
        tensor(result(&shared, 1)),
        bits(&coefficient),
        "coefficient"
    );
    assert_eq!(
        tensor(result(&shared, 2)),
        tensor(result(&expanded, 1)),
        "shared product"
    );
    assert_eq!(
        input(&shared, 6)
            .into_iter()
            .map(|v| v as i32)
            .collect::<Vec<_>>(),
        routes,
        "routes"
    );
    assert_eq!(tensor(input(&shared, 7)), bits(&scores), "scores");
}

// ---------------------------------------------------------------------------
// Host reference of the routed formulas (the portable bodies' arithmetic,
// with every published activation rounded to A by `round`).

fn silu(value: f32) -> f32 {
    value / (1.0 + (-value).exp())
}

/// The SiLU `glu` (functions.seismic) of the scaled F32 accumulators, each
/// publication rounded by `round`.
fn glu(gate: f32, up: f32, round: fn(f32) -> f32) -> f32 {
    round(round(silu(round(gate))) * round(up))
}

fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    f32::from_bits((bits.wrapping_add(0x7fff + ((bits >> 16) & 1))) & 0xffff_0000)
}

/// Weights and inputs of one routed block at real packed representations.
struct Routed {
    hidden: usize,
    choices: usize,
    features: usize,
    shared: usize,
    expert_gate: Vec<f32>,
    expert_up: Vec<f32>,
    expert_down: Vec<f32>,
    shared_gate: Vec<f32>,
    shared_up: Vec<f32>,
    shared_down: Vec<f32>,
    /// Per-expert factors of the choices' gate and up accumulators (empty:
    /// the absent ports).
    gate_scale: Vec<f32>,
    up_scale: Vec<f32>,
    /// Whether the expert and shared gate/up and down weights take their
    /// rows as NVFP4 operands (`operands::operand_rows`).
    nvfp4: Nvfp4Weights,
}

#[derive(Clone, Copy, Default)]
struct Nvfp4Weights {
    expert_gate_up: bool,
    expert_down: bool,
    shared_gate_up: bool,
    shared_down: bool,
}

impl Nvfp4Weights {
    /// The recipes of weights of the representations (expert gate, up and
    /// down; shared gate, up and down) as the registry gives them.
    fn of(representations: [&str; 6]) -> Self {
        let nvfp4 = |name: &str| {
            registry::representation_info(registry::representation(name).unwrap()).operands
                == registry::OperandRecipe::Nvfp4Rows
        };
        let pair = |gate: &str, up: &str| {
            assert_eq!(nvfp4(gate), nvfp4(up), "a gate and its up share their operands");
            nvfp4(gate)
        };
        Self {
            expert_gate_up: pair(representations[0], representations[1]),
            expert_down: nvfp4(representations[2]),
            shared_gate_up: pair(representations[3], representations[4]),
            shared_down: nvfp4(representations[5]),
        }
    }
}

/// `accumulator` times expert `expert`'s factor in `scales` (unchanged when
/// the port is absent).
fn scaled(scales: &[f32], expert: usize, accumulator: f32) -> f32 {
    scales
        .get(expert)
        .map_or(accumulator, |scale| accumulator * scale)
}

/// Per-row inputs of the projections: normalized rows, routes, scores and
/// the shared coefficient.
struct Routing {
    rows: usize,
    residual: Vec<f32>,
    normalized: Vec<f32>,
    routes: Vec<i32>,
    scores: Vec<f32>,
    coefficient: Vec<f32>,
}

fn dot(x: &[f32], w: &[f32]) -> f32 {
    x.iter()
        .zip(w)
        .fold(0.0f32, |acc, (x, w)| x.mul_add(*w, acc))
}

impl Routed {
    /// The expansions' per-expert scale statics (`GS`, `US`).
    fn expansion_statics(&self) -> [(&'static str, u64); 2] {
        [
            ("GS", self.gate_scale.len() as u64),
            ("US", self.up_scale.len() as u64),
        ]
    }

    /// The expansions' per-expert gate and up scale ports.
    fn expansion_scales(&self, device: &seismic::Device) -> [seismic::Tensor; 2] {
        [
            scale_port(device, &self.gate_scale),
            scale_port(device, &self.up_scale),
        ]
    }

    /// (expert product [M, K, F], shared product [M, S]) with `round` applied
    /// to each published product.
    fn expand(&self, routing: &Routing, round: fn(f32) -> f32) -> (Vec<f32>, Vec<f32>) {
        let (h, k, f, s) = (self.hidden, self.choices, self.features, self.shared);
        let rows = parallel(routing.rows, |m| {
            let normalized = &routing.normalized[m * h..(m + 1) * h];
            let x = operands::operand_rows(normalized, h, self.nvfp4.expert_gate_up);
            let expert = (0..k)
                .flat_map(|choice| {
                    let e = routing.routes[m * k + choice] as usize;
                    (0..f).map(move |feature| (e, feature))
                })
                .map(|(e, feature)| {
                    let row = (e * f + feature) * h;
                    let gate = scaled(&self.gate_scale, e, dot(&x, &self.expert_gate[row..row + h]));
                    let up = scaled(&self.up_scale, e, dot(&x, &self.expert_up[row..row + h]));
                    glu(gate, up, round)
                })
                .collect::<Vec<_>>();
            let x = operands::operand_rows(normalized, h, self.nvfp4.shared_gate_up);
            let shared = (0..s)
                .map(|feature| {
                    let gate = dot(&x, &self.shared_gate[feature * h..(feature + 1) * h]);
                    let up = dot(&x, &self.shared_up[feature * h..(feature + 1) * h]);
                    glu(gate, up, round)
                })
                .collect::<Vec<_>>();
            (expert, shared)
        });
        let (expert, shared): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        (expert.concat(), shared.concat())
    }

    /// Each choice's product row and each shared product row as its down
    /// projection takes it.
    fn down_rows(&self, expert: &[f32], shared: &[f32]) -> (Vec<f32>, Vec<f32>) {
        (
            operands::operand_rows(expert, self.features, self.nvfp4.expert_down),
            operands::operand_rows(shared, self.shared, self.nvfp4.shared_down),
        )
    }

    fn output(
        &self,
        routing: &Routing,
        expert: &[f32],
        shared: &[f32],
        round: fn(f32) -> f32,
    ) -> Vec<f32> {
        let (h, k, f, s) = (self.hidden, self.choices, self.features, self.shared);
        let (expert, shared) = &self.down_rows(expert, shared);
        parallel(routing.rows, |m| {
            (0..h)
                .map(|column| {
                    let mut selected = 0.0f32;
                    for choice in 0..k {
                        let e = routing.routes[m * k + choice] as usize;
                        let row = (e * h + column) * f;
                        let product = &expert[(m * k + choice) * f..(m * k + choice + 1) * f];
                        let published = round(dot(product, &self.expert_down[row..row + f]));
                        selected = routing.scores[m * k + choice].mul_add(published, selected);
                    }
                    let down = round(dot(
                        &shared[m * s..(m + 1) * s],
                        &self.shared_down[column * s..(column + 1) * s],
                    ));
                    routing.residual[m * h + column] + selected + down * routing.coefficient[m]
                })
                .collect::<Vec<_>>()
        })
        .concat()
    }

    /// The bounds of [`Routed::expand`]'s published products (expert,
    /// shared), each publication rounded to `output`, against a native that
    /// multiplies each weight in its form of `forms` over the same rows. Each
    /// gate and up sum is held to its form's bound, scaled in F32 and
    /// published; the SiLU product carries both errors through SiLU's slope,
    /// each side's evaluation, the F32 product and one more publication
    /// ([`bound::silu_product_between`]), `backend` the native's.
    fn expand_bounds(
        &self,
        routing: &Routing,
        forms: &RoutedForms,
        output: Float,
        backend: BackendName,
    ) -> (Vec<f64>, Vec<f64>) {
        let (h, k, f, s) = (self.hidden, self.choices, self.features, self.shared);
        let side = |form: Form, x: &[f32], row: &[f32], scale: Option<f32>| {
            let (acc, sums) = (dot(x, row), form.sums(&Products::of(x, row)));
            let (value, difference) = match scale {
                Some(scale) => (acc * scale, Float::F32.rounded(f64::from(scale.abs()) * sums, acc * scale)),
                None => (acc, sums),
            };
            let published = publish(output, value);
            (published, output.rounded(difference, published))
        };
        let (native, host) = (Library::of(backend), Library::of(BackendName::Cpu));
        let glu = |(g, gate): (f32, f64), (u, up): (f32, f64)| {
            let a = publish(output, silu(g));
            let value = publish(output, a * u);
            bound::silu_product_between(output, (&native, &host), (g, gate), (u, up), (a, value))
        };
        let rows = parallel(routing.rows, |m| {
            let normalized = &routing.normalized[m * h..(m + 1) * h];
            let x = operands::operand_rows(normalized, h, self.nvfp4.expert_gate_up);
            let expert = (0..k)
                .flat_map(|choice| {
                    let e = routing.routes[m * k + choice] as usize;
                    (0..f).map(move |feature| (e, feature))
                })
                .map(|(e, feature)| {
                    let row = (e * f + feature) * h;
                    glu(
                        side(forms.expert_gate, &x, &self.expert_gate[row..row + h], self.gate_scale.get(e).copied()),
                        side(forms.expert_up, &x, &self.expert_up[row..row + h], self.up_scale.get(e).copied()),
                    )
                })
                .collect::<Vec<_>>();
            let x = operands::operand_rows(normalized, h, self.nvfp4.shared_gate_up);
            let shared = (0..s)
                .map(|feature| {
                    let row = feature * h..(feature + 1) * h;
                    glu(
                        side(forms.shared_gate, &x, &self.shared_gate[row.clone()], None),
                        side(forms.shared_up, &x, &self.shared_up[row], None),
                    )
                })
                .collect::<Vec<_>>();
            (expert, shared)
        });
        let (expert, shared): (Vec<_>, Vec<_>) = rows.into_iter().unzip();
        (expert.concat(), shared.concat())
    }

    /// The bounds of [`Routed::output`], each down projection published in
    /// `output`, against a native that multiplies each weight in its form of
    /// `forms` over products within `expert_bound` and `shared_bound` of
    /// `expert` and `shared` (zero where it reads these products). Each
    /// published down projection is held to its form's bound plus its
    /// inputs' carried through the weight row; the combination
    /// `residual + Σ score·down + coefficient·shared` of K + 2 terms is an
    /// F32 sum on both sides, each within `γ_{K+2}` of the exact one.
    fn output_bounds(
        &self,
        routing: &Routing,
        (expert, shared): (&[f32], &[f32]),
        (expert_bound, shared_bound): (&[f64], &[f64]),
        forms: &RoutedForms,
        output: Float,
    ) -> Vec<f64> {
        let (h, k, f, s) = (self.hidden, self.choices, self.features, self.shared);
        // An NVFP4 down operand re-quantizes its products, which a
        // perturbation can move by a whole step: outside this model.
        assert!(
            !(self.nvfp4.expert_down && expert_bound.iter().any(|b| *b != 0.0)
                || self.nvfp4.shared_down && shared_bound.iter().any(|b| *b != 0.0)),
            "a carried product bound through an NVFP4 down operand"
        );
        let (expert, shared) = &self.down_rows(expert, shared);
        let gamma = bound::gamma(k + 2);
        let published = |form: Form, x: &[f32], row: &[f32], carried: &[f64]| {
            let value = publish(output, dot(x, row));
            let carried = row.iter().zip(carried).map(|(w, b)| f64::from(w.abs()) * b).sum::<f64>();
            (value, output.rounded(form.sums(&Products::of(x, row)) + carried, value))
        };
        parallel(routing.rows, |m| {
            (0..h)
                .map(|column| {
                    let mut magnitude = f64::from(routing.residual[m * h + column].abs());
                    let mut moved = 0.0;
                    for choice in 0..k {
                        let e = routing.routes[m * k + choice] as usize;
                        let row = (e * h + column) * f;
                        let at = (m * k + choice) * f..(m * k + choice + 1) * f;
                        let (value, difference) = published(
                            forms.expert_down,
                            &expert[at.clone()],
                            &self.expert_down[row..row + f],
                            &expert_bound[at],
                        );
                        let score = f64::from(routing.scores[m * k + choice].abs());
                        magnitude += score * f64::from(value.abs());
                        moved += score * difference;
                    }
                    let (value, difference) = published(
                        forms.shared_down,
                        &shared[m * s..(m + 1) * s],
                        &self.shared_down[column * s..(column + 1) * s],
                        &shared_bound[m * s..(m + 1) * s],
                    );
                    let coefficient = f64::from(routing.coefficient[m].abs());
                    magnitude += coefficient * f64::from(value.abs());
                    moved += coefficient * difference;
                    (1.0 + gamma) * moved + 2.0 * gamma * magnitude
                })
                .collect::<Vec<_>>()
        })
        .concat()
    }
}

/// `value` published in `output`: rounded to BF16, or held in F32.
fn publish(output: Float, value: f32) -> f32 {
    match output {
        Float::Bf16 => bf16_round(value),
        Float::F32 => value,
        Float::F16 => panic!("the routed host model publishes BF16 or F32"),
    }
}

/// The forms a device's routed natives multiply each weight in.
#[derive(Clone, Copy)]
struct RoutedForms {
    expert_gate: Form,
    expert_up: Form,
    expert_down: Form,
    shared_gate: Form,
    shared_up: Form,
    shared_down: Form,
}

impl RoutedForms {
    /// Every weight in `form`.
    fn uniform(form: Form) -> Self {
        Self {
            expert_gate: form,
            expert_up: form,
            expert_down: form,
            shared_gate: form,
            shared_up: form,
            shared_down: form,
        }
    }

    /// Each of the weights (expert gate, up, down; shared gate, up, down)
    /// in `form` of its resident element.
    fn of(weights: [&seismic::Tensor; 6], form: impl Fn(seismic::Element) -> Form) -> Self {
        let [expert_gate, expert_up, expert_down, shared_gate, shared_up, shared_down] =
            weights.map(|weight| form(weight.element()));
        Self { expert_gate, expert_up, expert_down, shared_gate, shared_up, shared_down }
    }

    /// The decode entries (`routed_expand`, `routed_output`) on `device` at
    /// `rows`: the projection family's GEMVs (`Form::projection`).
    fn decode(device: &seismic::Device, weights: [&seismic::Tensor; 6], rows: usize) -> Self {
        Self::of(weights, |weight| Form::projection(device.backend(), rows, Float::Bf16, weight))
    }

    /// The grouped entries (`routed_experts`, `routed_combine`) on `device`:
    /// the family's GEMM at every block (`Form::matrix`), or CUDA's
    /// F16-operand GEMM at `OPERAND` 1.
    fn grouped(device: &seismic::Device, weights: [&seismic::Tensor; 6], operand: u64) -> Self {
        Self::of(weights, |weight| match (device.backend(), operand) {
            (seismic::BackendName::Cuda, 1) => Form::cuda_f16_operands(Float::Bf16, weight),
            (backend, _) => Form::matrix(backend, Float::Bf16, weight),
        })
    }
}

/// Route results (scores after the softmax, the shared expert's sigmoid
/// coefficient) agree within `relative * |reference| + absolute`, with
/// `absolute` a fraction of the reference's largest magnitude.
fn assert_near(
    name: &str,
    actual: &[f32],
    expected: &[f32],
    relative: f32,
    absolute_fraction: f32,
) {
    assert_eq!(actual.len(), expected.len(), "{name} length");
    let scale = expected
        .iter()
        .fold(0.0f32, |max, value| max.max(value.abs()));
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() <= relative * expected.abs() + absolute_fraction * scale,
            "{name}[{index}]: native {actual}, reference {expected} (scale {scale})"
        );
    }
}

/// `actual` within `bound` of the host model `expected`; the INT8 form,
/// which quantizes its activations (a tuned alternative, not the same
/// arithmetic), to the tuner's relative output-norm defect guard instead.
fn assert_arithmetic(name: &str, actual: &[f32], expected: &[f32], int8: bool, bound: &[f64]) {
    if !int8 {
        return bound::assert_within(name, actual, expected, bound);
    }
    assert_eq!(actual.len(), expected.len(), "{name} length");
    let error = actual
        .iter()
        .zip(expected)
        .map(|(actual, expected)| (actual - expected).powi(2))
        .sum::<f32>();
    let scale = expected.iter().map(|value| value.powi(2)).sum::<f32>();
    assert!(
        error <= 0.05f32.powi(2) * scale + 1e-6,
        "{name}: relative error {}",
        (error / scale.max(1e-6)).sqrt()
    );
}

/// The reference agrees with the portable bodies: decode chain on the small
/// f32 block (no rounding at f32).
#[test]
fn host_reference_matches_portable_decode_body() {
    let module = crate::common::kernels();
    let block = Block::new(5);
    let (normalized, coefficient, routes, scores) = block.route(&module);
    let routed = Routed {
        hidden: block.hidden,
        choices: block.choices,
        features: block.features,
        shared: block.shared,
        expert_gate: block.expert_gate.clone(),
        expert_up: block.expert_up.clone(),
        expert_down: block.expert_down.clone(),
        shared_gate: block.shared_gate.clone(),
        shared_up: block.shared_up.clone(),
        shared_down: block.shared_down.clone(),
        gate_scale: Vec::new(),
        up_scale: Vec::new(),
        nvfp4: Nvfp4Weights::default(),
    };
    let routing = Routing {
        rows: block.rows,
        residual: block.residual.clone(),
        normalized,
        routes,
        scores,
        coefficient,
    };
    let (expert, shared) = routed.expand(&routing, |v| v);
    let reference = routed.output(&routing, &expert, &shared, |v| v);
    // Both sum in F32 and publish in F32, in their own orders.
    let forms = RoutedForms::uniform(Form::F32);
    let (expert_bound, shared_bound) = routed.expand_bounds(&routing, &forms, Float::F32, BackendName::Cpu);
    let bounds =
        routed.output_bounds(&routing, (&expert, &shared), (&expert_bound, &shared_bound), &forms, Float::F32);
    bound::assert_within("decode", &block.decode(&module), &reference, &bounds);
}

// ---------------------------------------------------------------------------
// Packed weights in the rows16 layout.

/// The resident row layout of the device's backend.
fn resident_layout(device: &seismic::Device) -> registry::Layout {
    device.backend().resident_layout()
}

/// A weight of `representation` in the device's resident row layout with
/// pseudo-random planes, and its decoded values (the registry's reference
/// recipe).
fn packed_weight(
    device: &seismic::Device,
    representation: &str,
    shape: &[u64],
    seed: u32,
) -> (seismic::Tensor, Vec<f32>) {
    let (element, bytes, values) = packed_planes(device, representation, shape, seed);
    (
        seismic::Tensor::from_host(&seismic::Charges::tally(device), element, shape, &bytes).unwrap(),
        values,
    )
}

fn packed_router_matches_dense_decoding(representation: &str, backend: seismic::BackendName) {
    let Some(device) = seismic_native_tests::devices(&[backend]).into_iter().next() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    const HIDDEN: usize = 256;
    let (packed, decoded) = packed_weight(&device, representation, &[E as u64, HIDDEN as u64], 87);
    let dense = f32_tensor(&device, &[E as u64, HIDDEN as u64], &decoded);
    let norm_values = vec![1.0f32; HIDDEN];
    let norm = f32_tensor(&device, &[HIDDEN as u64], &norm_values);
    let shared = f32_tensor(&device, &[HIDDEN as u64], &vec![0.01; HIDDEN]);
    for rows in [1usize, 9] {
        let residual_values = pattern(rows * HIDDEN, 91 + rows as u32, 0.5);
        let residual = f32_tensor(&device, &[rows as u64, HIDDEN as u64], &residual_values);
        let run = |router: &seismic::Tensor| {
            let kernel = declared::prepared(
                &device,
                &routed_route::native_entry_with(routed_route::Elements {
                    NW: seismic::Element::f32(),
                    RW: router.element(),
                    SRW: seismic::Element::f32(),
                    A: if is_cpu(&device) { seismic::Element::f32() } else { seismic::Element::bf16() },
                }),
                &specialization_on(
                    &device,
                    &route_statics(
                        &[("H", HIDDEN as u64), ("E", E as u64), ("K", K as u64)],
                        HIDDEN as u64,
                        0,
                    ),
                    &route_mapping(&device, 4, route_splits(&device)[0]),
                ),
            )
            .unwrap();
            let mut routes = i32_tensor(&device, &[rows as u64, K as u64], &vec![-7; rows * K]);
            let mut scores = f32_tensor(&device, &[rows as u64, K as u64], &vec![-7.0; rows * K]);
            let outcome = kernel
                .call(&charges, routed_route::Args {
                    residual: &residual,
                    norm: &norm,
                    router,
                    shared_router: &shared,
                    routes: &mut routes,
                    scores: &mut scores,
                    eps: 1e-6,
                    normalize: 1,
                    expert_scale: &absent(&device),
                })
                .unwrap();
            (read_i32(&routes), read_f32(&scores), read_f32(&outcome.r1))
        };
        let expected = run(&dense);
        let actual = run(&packed);
        assert_eq!(actual.0, expected.0, "{representation} rows {rows} routes");
        assert_near(
            &format!("{representation} rows {rows} scores"),
            &actual.1,
            &expected.1,
            1e-4,
            1e-4,
        );
        assert_near(
            &format!("{representation} rows {rows} gate"),
            &actual.2,
            &expected.2,
            1e-4,
            1e-4,
        );
    }
}

#[test]
fn metal_q8_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q8g32s", seismic::BackendName::Metal);
}

#[test]
fn metal_q6_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q6k", seismic::BackendName::Metal);
}

#[test]
fn metal_q4_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q4k", seismic::BackendName::Metal);
}

#[test]
fn metal_q5_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q5k", seismic::BackendName::Metal);
}

#[test]
fn metal_iq4_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("iq4xs", seismic::BackendName::Metal);
}

#[test]
fn cuda_q8_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q8g32s", seismic::BackendName::Cuda);
}

#[test]
fn cuda_q6_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q6k", seismic::BackendName::Cuda);
}

#[test]
fn cuda_q4_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q4k", seismic::BackendName::Cuda);
}

#[test]
fn cuda_q5_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q5k", seismic::BackendName::Cuda);
}

#[test]
fn cuda_iq4_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("iq4xs", seismic::BackendName::Cuda);
}

#[test]
fn vulkan_q8_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q8g32s", seismic::BackendName::Vulkan);
}

#[test]
fn vulkan_q6_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q6k", seismic::BackendName::Vulkan);
}

#[test]
fn vulkan_q4_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q4k", seismic::BackendName::Vulkan);
}

#[test]
fn vulkan_q5_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("q5k", seismic::BackendName::Vulkan);
}

#[test]
fn vulkan_iq4_router_matches_dense_decoding() {
    packed_router_matches_dense_decoding("iq4xs", seismic::BackendName::Vulkan);
}

/// The planes of one packed weight: resident element, layout bytes and
/// decoded values.
type Planes = (seismic::Element, Vec<u8>, Vec<f32>);

/// The resident element, layout bytes and decoded values of a
/// `representation` weight of `shape` with pseudo-random planes. Decoding
/// through the reference recipe is slow in a test build, so every device and
/// test shares one decoding of the packets, and every device and test of one
/// resident layout one placement of them.
fn packed_planes(
    device: &seismic::Device,
    representation: &str,
    shape: &[u64],
    seed: u32,
) -> Planes {
    type Key = (String, Vec<u64>, u32);
    static DECODED: std::sync::Mutex<Vec<(Key, Packets)>> = std::sync::Mutex::new(Vec::new());
    let key = (representation.to_owned(), shape.to_vec(), seed);
    let layout = resident_layout(device);
    let mut decoded = DECODED.lock().unwrap();
    let index = match decoded.iter().position(|(known, _)| *known == key) {
        Some(index) => index,
        None => {
            decoded.push((key, Packets::decoded(representation, shape, seed)));
            decoded.len() - 1
        }
    };
    let packets = &mut decoded[index].1;
    let rows_id = registry::storage(representation, layout).unwrap();
    let registry::RepresentationKind::PackedRows(rows) = &registry::representation_info(rows_id).kind else {
        panic!("{representation} resident storage is a row layout")
    };
    let placed = match packets.placed.iter().find(|(known, _)| *known == layout) {
        Some((_, placed)) => placed.clone(),
        None => {
            let placed = rows.place(shape, &packets.bytes);
            packets.placed.push((layout, placed.clone()));
            placed
        }
    };
    let element = seismic::Element::named(registry::representation_info(rows_id).name).unwrap();
    (element, placed, packets.values.clone())
}

/// A packed weight's pseudo-random packets, their decoded values, and their
/// placements in the resident layouts asked for so far.
struct Packets {
    bytes: Vec<u8>,
    values: Vec<f32>,
    placed: Vec<(registry::Layout, Vec<u8>)>,
}

impl Packets {
    /// The packets of a `representation` weight of `shape` from `seed`,
    /// decoded in the packet layout, whose values every row layout's
    /// placement keeps: each packet row decodes on its own, across the
    /// host's cores.
    fn decoded(representation: &str, shape: &[u64], seed: u32) -> Self {
        let packet_id = registry::storage(representation, registry::Layout::Packet).unwrap();
        let registry::RepresentationKind::Packed(packet) = &registry::representation_info(packet_id).kind else {
            panic!("{representation} is packed")
        };
        let bytes = random_packets(packet, shape, seed);
        let (&last, leading) = shape.split_last().unwrap();
        let row_bytes = bytes.len() / leading.iter().product::<u64>() as usize;
        let values = parallel(bytes.len() / row_bytes, |row| {
            TensorData::encoded(packet_id, vec![1, last as usize], bytes[row * row_bytes..(row + 1) * row_bytes].to_vec())
                .unwrap()
                .values()
                .unwrap()
        })
        .into_iter()
        .flatten()
        .map(|value| value as f32)
        .collect();
        Self { bytes, values, placed: Vec::new() }
    }
}

/// Pseudo-random packets of a weight of `shape` in `packet`'s form, with
/// GGUF-like scale magnitudes.
fn random_packets(packet: &registry::PackedPacketLayout, shape: &[u64], seed: u32) -> Vec<u8> {
    let (last, leading) = shape.split_last().unwrap();
    let packets = leading.iter().product::<u64>() * last.div_ceil(u64::from(packet.group));
    let size = packet.packet_size as usize;
    let mut bytes = vec![0u8; packets as usize * size];
    let noise = pattern(bytes.len(), seed, 1.0);
    for (index, packet_bytes) in bytes.chunks_exact_mut(size).enumerate() {
        for plane in &packet.planes {
            let start = plane.offset as usize;
            let end = start + plane.bytes_per_group as usize;
            if plane.storage_dtype == DType::F16 {
                for (field, pair) in packet_bytes[start..end].chunks_exact_mut(2).enumerate() {
                    let unit = noise[(index * size + start + 2 * field) % noise.len()].abs();
                    // GGUF-like magnitudes: decoded weights of order 0.01-0.3.
                    let factor = (1.0 + 3.0 * unit) / 4096.0;
                    pair.copy_from_slice(&registry::f16_bits(factor).to_le_bytes());
                }
            } else if plane.storage_dtype == DType::F32 {
                for (field, word) in packet_bytes[start..end].chunks_exact_mut(4).enumerate() {
                    let unit = noise[(index * size + start + 4 * field) % noise.len()].abs();
                    word.copy_from_slice(&((1.0 + 3.0 * unit) / 4096.0).to_le_bytes());
                }
            } else if plane.name == "block_scale" {
                // Floating scale codes of GGUF-like magnitudes: E8M0 2^-10 ..
                // 2^-7, UE4M3 2^-6 .. 2^-4 with every mantissa.
                for (offset, byte) in packet_bytes[start..end].iter_mut().enumerate() {
                    let unit = noise[(index * size + start + offset) % noise.len()].abs();
                    let code = (unit * 32.0) as u8 % 32;
                    *byte = match plane.encoding {
                        registry::PlaneEncoding::FloatCode {
                            format: registry::FloatCodeFormat::E8M0,
                        } => 117 + code % 4,
                        _ => (1 + code / 8) << 3 | code % 8,
                    };
                }
            } else {
                for (offset, byte) in packet_bytes[start..end].iter_mut().enumerate() {
                    let unit = noise[(index * size + start + offset) % noise.len()];
                    *byte = ((unit + 1.0) * 127.5) as u8;
                }
            }
        }
    }
    bytes
}

fn bf16_tensor(device: &seismic::Device, shape: &[u64], values: &[f32]) -> seismic::Tensor {
    let bytes = values
        .iter()
        .flat_map(|value| ((bf16_round(*value).to_bits() >> 16) as u16).to_le_bytes())
        .collect::<Vec<_>>();
    seismic::Tensor::from_host(&seismic::Charges::tally(device), seismic::Element::bf16(), shape, &bytes).unwrap()
}

/// A dense bf16 weight of `shape` with pseudo-random values of GGUF-like
/// magnitude, and its values.
fn bf16_weight(device: &seismic::Device, shape: &[u64], seed: u32) -> (seismic::Tensor, Vec<f32>) {
    let count = shape.iter().product::<u64>() as usize;
    let values = pattern(count, seed, 0.1)
        .into_iter()
        .map(bf16_round)
        .collect::<Vec<_>>();
    (bf16_tensor(device, shape, &values), values)
}

/// The expert weights of a `PackedBlock`.
#[derive(Clone, Copy, Debug)]
enum Experts {
    /// The 35B-A3B mix: gate/up q4k, down q5k.
    Packed,
    /// IQ4_XS weights, resident as iq4xs.
    Iq4,
    /// IQ4_NL weights, resident as iq4g32s, at a width not a multiple of 256
    /// (a 640-wide expert down).
    Iq4Blocks,
    /// Dense bf16 (GGUF F32/F16/BF16 experts are resident bf16).
    Bf16,
    /// Gemma / Nemotron formats: gate q4g32s (Q4_0), up mxfp4g32, down q5g32
    /// (Q5_1).
    Coded,
    /// Gate and up nvfp4g16, down q5g32s (Q5_0).
    Fp4,
    /// Fp4 calibrated for FP4 activations: gate and up nvfp4g16a4.
    Fp4A4,
    /// Vector codes: gate and down iq2xs (IQ2_XS), up iq3xxs (IQ3_XXS).
    Grid,
    /// Nemotron 3.5 Bolt's vector codes: every expert and shared weight
    /// iq2xxs (IQ2_XXS).
    Iq2Xxs,
    /// A Q2_K quant's experts: gate and up q2k, whose two runs a block each
    /// fold a min term, down q3k.
    Q2,
}

/// The 35B-A3B storage mix at reduced width: expert weights per `Experts`,
/// shared q8.
struct PackedBlock {
    routed: Routed,
    expert_gate: seismic::Tensor,
    expert_up: seismic::Tensor,
    expert_down: seismic::Tensor,
    shared_gate: seismic::Tensor,
    shared_up: seismic::Tensor,
    shared_down: seismic::Tensor,
}

impl PackedBlock {
    const HIDDEN: usize = 512;

    /// The resident weights, as [`RoutedForms::of`] takes them.
    fn weights(&self) -> [&seismic::Tensor; 6] {
        [&self.expert_gate, &self.expert_up, &self.expert_down, &self.shared_gate, &self.shared_up, &self.shared_down]
    }
    const EXPERTS: usize = 16;
    const CHOICES: usize = 4;
    const SHARED: usize = 256;

    /// Expert features: Qwen3.8 Flash Next Q2's 640 (not a multiple of 256)
    /// for IQ4_NL single-block experts, else 256.
    fn features(experts: Experts) -> usize {
        match experts {
            Experts::Iq4Blocks => 640,
            _ => 256,
        }
    }

    fn new(device: &seismic::Device, experts: Experts) -> Self {
        let features = Self::features(experts);
        let (h, e, f, s) = (
            Self::HIDDEN as u64,
            Self::EXPERTS as u64,
            features as u64,
            Self::SHARED as u64,
        );
        // The representations of gate, up and down.
        let representations = match experts {
            Experts::Packed => ["q4k", "q4k", "q5k"],
            Experts::Iq4 => ["iq4xs"; 3],
            Experts::Iq4Blocks => ["iq4g32s"; 3],
            Experts::Bf16 => ["bf16"; 3],
            Experts::Coded => ["q4g32s", "mxfp4g32", "q5g32"],
            Experts::Fp4 => ["nvfp4g16", "nvfp4g16", "q5g32s"],
            Experts::Fp4A4 => ["nvfp4g16a4", "nvfp4g16a4", "q5g32s"],
            Experts::Grid => ["iq2xs", "iq3xxs", "iq2xs"],
            Experts::Iq2Xxs => ["iq2xxs"; 3],
            Experts::Q2 => ["q2k", "q2k", "q3k"],
        };
        let expert_weight = |which: usize, shape: &[u64], seed: u32| match experts {
            Experts::Bf16 => bf16_weight(device, shape, seed),
            _ => packed_weight(device, representations[which], shape, seed),
        };
        let (expert_gate, gate) = expert_weight(0, &[e, f, h], 41);
        let (expert_up, up) = expert_weight(1, &[e, f, h], 42);
        let (expert_down, down) = expert_weight(2, &[e, h, f], 43);
        let shared = match experts {
            Experts::Iq2Xxs => "iq2xxs",
            _ => "q8g32s",
        };
        let (shared_gate, sgate) = packed_weight(device, shared, &[s, h], 44);
        let (shared_up, sup) = packed_weight(device, shared, &[s, h], 45);
        let (shared_down, sdown) = packed_weight(device, shared, &[h, s], 46);
        Self {
            routed: Routed {
                hidden: Self::HIDDEN,
                choices: Self::CHOICES,
                features,
                shared: Self::SHARED,
                expert_gate: gate,
                expert_up: up,
                expert_down: down,
                shared_gate: sgate,
                shared_up: sup,
                shared_down: sdown,
                gate_scale: Vec::new(),
                up_scale: Vec::new(),
                nvfp4: Nvfp4Weights::of([
                    representations[0],
                    representations[1],
                    representations[2],
                    shared,
                    shared,
                    shared,
                ]),
            },
            expert_gate,
            expert_up,
            expert_down,
            shared_gate,
            shared_up,
            shared_down,
        }
    }

    /// The same block with per-expert gate and up global scales, distinct
    /// per expert and between gate and up.
    fn scaled(mut self) -> Self {
        self.routed.gate_scale = expert_scales(Self::EXPERTS);
        self.routed.up_scale = self.routed.gate_scale.iter().rev().copied().collect();
        self
    }

    /// Synthetic routing of `rows` rows: distinct experts per row, skewed so
    /// some experts fill several tiles.
    fn routing(rows: usize, seed: u32) -> Routing {
        let (h, e, k) = (Self::HIDDEN, Self::EXPERTS, Self::CHOICES);
        let noise = pattern(rows * k * 3, seed, 1.0);
        let mut routes = Vec::with_capacity(rows * k);
        for row in 0..rows {
            let mut chosen = Vec::new();
            let mut index = row * k * 3;
            while chosen.len() < k {
                let pick = ((noise[index % noise.len()] + 1.0) * 0.5 * e as f32) as i32;
                let pick = if row % 2 == 0 { pick % 6 } else { pick }.min(e as i32 - 1);
                if !chosen.contains(&pick) {
                    chosen.push(pick);
                }
                index += 1;
                if index > row * k * 3 + 64 {
                    let next = (0..e as i32)
                        .find(|candidate| !chosen.contains(candidate))
                        .unwrap();
                    chosen.push(next);
                }
            }
            routes.extend(chosen);
        }
        let scores = pattern(rows * k, seed + 1, 1.0)
            .into_iter()
            .map(|v| 0.1 + 0.2 * (v + 1.0))
            .collect();
        Routing {
            rows,
            residual: pattern(rows * h, seed + 2, 2.0),
            normalized: pattern(rows * h, seed + 3, 2.0)
                .into_iter()
                .map(bf16_round)
                .collect(),
            routes,
            scores,
            coefficient: pattern(rows, seed + 4, 1.0)
                .into_iter()
                .map(|v| 0.5 + 0.4 * v)
                .collect(),
        }
    }
}

fn element(device: &seismic::Device, representation: &str) -> seismic::Element {
    element_in(representation, resident_layout(device))
}

/// The element of `representation`'s storage in `layout`.
fn element_in(representation: &str, layout: registry::Layout) -> seismic::Element {
    let id = registry::storage(representation, layout).unwrap();
    seismic::Element::named(registry::representation_info(id).name).unwrap()
}

fn read_bf16(tensor: &seismic::Tensor) -> Vec<f32> {
    read_activation(tensor, DType::BF16)
}

/// Mapping parameters of the decode entries on the device's backend.
fn decode_mappings(device: &seismic::Device) -> Vec<Vec<(&'static str, u64)>> {
    match device.backend() {
        seismic::BackendName::Cuda => vec![
            vec![("TPW", 1), ("KSPLIT", 1)],
            vec![("TPW", 2), ("KSPLIT", 1)],
            vec![("TPW", 1), ("KSPLIT", 2)],
            vec![("TPW", 2), ("KSPLIT", 4)],
        ],
        seismic::BackendName::Vulkan => vec![
            vec![("SIMDGROUPS", 2), ("ROWS", 1), ("LANES", 32)],
            vec![("SIMDGROUPS", 4), ("ROWS", 2), ("LANES", 16)],
            vec![("SIMDGROUPS", 8), ("ROWS", 4), ("LANES", 16)],
        ],
        seismic::BackendName::Cpu => vec![vec![("ROWS", 8)], vec![("ROWS", 4)], vec![("ROWS", 1)]],
        seismic::BackendName::Metal => vec![
            vec![("SIMDGROUPS", 2), ("ROWS", 1), ("LANES", 32)],
            vec![("SIMDGROUPS", 4), ("ROWS", 2), ("LANES", 32)],
            vec![("SIMDGROUPS", 4), ("ROWS", 4), ("LANES", 16)],
            vec![("SIMDGROUPS", 8), ("ROWS", 4), ("LANES", 16)],
            vec![("SIMDGROUPS", 16), ("ROWS", 1), ("LANES", 16)],
        ],
    }
}

/// The decode output's mapping beside decode mapping `index`: the Metal
/// output tiles its channels itself (ROWS channels per lane group of LANES
/// lanes); the Vulkan output takes the expansion's mapping with its own
/// LANES; elsewhere the output takes the expansion's mapping.
fn output_mapping(
    device: &seismic::Device,
    index: usize,
    mapping: &[(&'static str, u64)],
) -> Vec<(&'static str, u64)> {
    const METAL: [[(&str, u64); 2]; 5] = [
        [("ROWS", 2), ("LANES", 16)],
        [("ROWS", 4), ("LANES", 32)],
        [("ROWS", 1), ("LANES", 4)],
        [("ROWS", 2), ("LANES", 8)],
        [("ROWS", 8), ("LANES", 32)],
    ];
    match device.backend() {
        seismic::BackendName::Metal => METAL[index % METAL.len()].to_vec(),
        seismic::BackendName::Vulkan => {
            const LANES: [u64; 3] = [32, 16, 8];
            mapping
                .iter()
                .copied()
                .filter(|(name, _)| *name != "LANES")
                .chain([("LANES", LANES[index % LANES.len()])])
                .collect()
        }
        _ => mapping.to_vec(),
    }
}

/// `statics` beside those of the single residual stream that `declared`
/// (an entry's statics) holds and `statics` does not name: the streams'
/// join (`SN` 1, `IN` 0), the input's one normalized part (`PT` 1, `NM` the
/// hidden width `H`), and absent per-expert scales and limit (`ES`, `GS`,
/// `US`, `LB` 0).
fn single_stream_statics<'a>(declared: &[String], statics: &[(&'a str, u64)]) -> Vec<(&'a str, u64)> {
    let hidden = statics.iter().find(|(name, _)| *name == "H").map_or(0, |(_, value)| *value);
    let defaults = [("SN", 1), ("IN", 0), ("PT", 1), ("NM", hidden), ("ES", 0), ("GS", 0), ("US", 0), ("LB", 0)];
    statics
        .iter()
        .copied()
        .chain(defaults.into_iter().filter(|(name, _)| {
            declared.iter().any(|declared| declared == name) && !statics.iter().any(|(given, _)| given == name)
        }))
        .collect()
}

/// `mapping` where entry `E` declares each name on `device`'s backend: as an
/// entry parameter, or in every launch that scopes it. The statics are E's
/// over the single residual stream: with those of the streams' join (`SN` 1,
/// `IN` 0) and input form (`PT` 1, `NM` the hidden width) that E declares,
/// and the per-choice form of an entry with a gathered one (`GATHERED` 0)
/// where `mapping` does not name it; every launch parameter `mapping` does
/// not name at its declared default.
fn decode_specialization<E: seismic::Entry>(
    device: &seismic::Device,
    statics: &[(&str, u64)],
    mapping: &[(&'static str, u64)],
) -> seismic::NativeSpecialization {
    let implementation = seismic::generated::native_implementation::<E>(device)
        .unwrap()
        .unwrap();
    let statics = single_stream_statics(&implementation.statics, statics);
    // The per-choice decode expansion, for an entry with a gathered form
    // the mapping does not name (`GATHERED`, `MATRIX`, `GATHER_TPW`, `GATHER_KSPLIT`).
    let gather_tpw = mapping
        .iter()
        .find(|(name, _)| *name == "TPW")
        .map_or(1, |(_, value)| *value);
    let gather_ksplit = mapping
        .iter()
        .find(|(name, _)| *name == "KSPLIT")
        .map_or(1, |(_, value)| *value);
    let forms = [("GATHERED", 0), ("MATRIX", 0), ("GATHER_TPW", gather_tpw), ("GATHER_KSPLIT", gather_ksplit)]
        .into_iter()
        .filter(|(name, _)| {
        implementation.params.iter().any(|parameter| parameter.name == *name)
            && !mapping.iter().any(|(given, _)| given == name)
    });
    let mapped = mapping.iter().copied().chain(forms).collect::<Vec<_>>().iter().fold(
        specialization_on(device, &statics, &[]),
        |choice, (name, value)| {
            if implementation
                .params
                .iter()
                .any(|parameter| parameter.name == *name)
            {
                return choice.with_param(*name, *value);
            }
            let launches = implementation
                .launches
                .iter()
                .enumerate()
                .filter(|(_, launch)| {
                    launch
                        .params
                        .iter()
                        .any(|parameter| parameter.name == *name)
                })
                .map(|(index, _)| index)
                .collect::<Vec<_>>();
            assert!(
                !launches.is_empty(),
                "`{name}` is not a parameter of the entry"
            );
            launches.into_iter().fold(choice, |choice, launch| {
                choice.with_launch_param(launch, *name, *value)
            })
        },
    );
    // Each launch parameter `mapping` leaves unvalued at its declared
    // default: those of Metal's two-row and several-row launches, which
    // their row counts tune apart from the one-row launch `mapping` names.
    let mut specialization = mapped;
    if implementation.launches.iter().any(|launch| !launch.params.is_empty()) {
        let dimension = |name: &str| statics.iter().find(|(given, _)| *given == name).map(|(_, value)| *value);
        let mut defaults = implementation.parameter_defaults(&dimension).unwrap().into_iter().skip(implementation.params.len());
        for (launch, declaration) in implementation.launches.iter().enumerate() {
            for parameter in &declaration.params {
                let default = defaults.next().expect("a default for every launch parameter");
                if specialization.launch_param(launch, &parameter.name).is_none() {
                    specialization = specialization.with_launch_param(launch, parameter.name.as_str(), default);
                }
            }
        }
    }
    specialization
}

/// `mapping` of decode entry `E` at mapping `index`: where its native
/// declares a gathered form (`GATHERED`), the form alternates, per choice
/// then gathered, so a test's mappings cover both; a native of one form
/// takes `mapping` as it is.
fn gathered<E: seismic::Entry>(
    device: &seismic::Device,
    index: usize,
    mapping: &[(&'static str, u64)],
) -> Vec<(&'static str, u64)> {
    let implementation = seismic::generated::native_implementation::<E>(device)
        .unwrap()
        .unwrap();
    let form = implementation
        .params
        .iter()
        .any(|parameter| parameter.name == "GATHERED")
        .then_some(("GATHERED", (index % 2) as u64));
    mapping.iter().copied().chain(form).collect()
}

/// Mapping parameters of the grouped entries on the device's backend.
fn grouped_mappings(device: &seismic::Device) -> Vec<Vec<(&'static str, u64)>> {
    match device.backend() {
        seismic::BackendName::Cuda => vec![vec![]],
        seismic::BackendName::Cpu => vec![vec![("ROWS", 8)], vec![("ROWS", 2)]],
        // Vulkan also maps the tile onto subgroups of SUB_M x SUB_N.
        seismic::BackendName::Vulkan => vec![
            vec![
                ("TILE_M", 32),
                ("TILE_N", 128),
                ("SUB_M", 32),
                ("SUB_N", 32),
            ],
            vec![("TILE_M", 64), ("TILE_N", 128), ("SUB_M", 64), ("SUB_N", 32)],
            vec![("TILE_M", 32), ("TILE_N", 64), ("SUB_M", 32), ("SUB_N", 64)],
        ],
        _ => vec![
            vec![("TILE_M", 32), ("TILE_N", 128)],
            vec![("TILE_M", 64), ("TILE_N", 64)],
            vec![("TILE_M", 128), ("TILE_N", 64)],
            vec![("TILE_M", 32), ("TILE_N", 64)],
        ],
    }
}

fn specialize(
    statics: &[(&str, u64)],
    params: &[(&'static str, u64)],
) -> seismic::NativeSpecialization {
    let specialization = statics.iter().fold(
        seismic::NativeSpecialization::new(),
        |spec, (name, value)| spec.with_static(*name, *value),
    );
    params.iter().fold(specialization, |spec, (name, value)| {
        spec.with_param(*name, *value)
    })
}

/// The statics of a routed route over the single residual stream: `statics`
/// with its input read as one part (`PT` 1) normalized at the hidden width
/// `h` (`NM`), its scores scaled by `expert_scales` per-expert factors
/// (`ES`: 0 absent, else the expert count).
fn route_statics(
    statics: &[(&'static str, u64)],
    h: u64,
    expert_scales: u64,
) -> Vec<(&'static str, u64)> {
    [statics, &[("PT", 1), ("NM", h), ("ES", expert_scales)]].concat()
}

/// The statics of a routed output over the single residual stream: `statics`
/// with one stream (`SN` 1) joined without inject (`IN` 0).
fn joined_statics(statics: &[(&'static str, u64)]) -> Vec<(&'static str, u64)> {
    [statics, &[("SN", 1), ("IN", 0)]].concat()
}

#[test]
fn native_decode_expand_and_output_match_reference() {
    for device in seismic_native_tests::every_device() {
        native_decode_expand_and_output_match_reference_on(&device, false);
        if is_cpu(&device) {
            native_decode_expand_and_output_match_reference_on(&device, true);
        }
    }
}

/// Dense bf16 experts: each expert is one matrix of the [E, N, K] tensor at
/// its own row stride (no tile padding).
#[test]
fn native_decode_expand_and_output_match_reference_with_bf16_experts() {
    for device in seismic_native_tests::every_device() {
        native_decode_expand_and_output_match_reference_rows(
            &device,
            PackedBlock::new(&device, Experts::Bf16),
            false,
            &[1, 3, 8],
            decode_mappings(&device),
        );
    }
}

/// Routed and shared experts all IQ2_XXS (Nemotron 3.5 Bolt).
#[test]
fn native_decode_expand_and_output_match_reference_with_iq2_xxs_experts() {
    for device in seismic_native_tests::every_device() {
        native_decode_expand_and_output_match_reference_rows(
            &device,
            PackedBlock::new(&device, Experts::Iq2Xxs),
            false,
            &[1, 3, 8],
            decode_mappings(&device),
        );
    }
}

/// Experts in the representations of Q4_0, MXFP4, Q5_1, NVFP4, Q5_0, IQ2_XS
/// and IQ3_XXS.
#[test]
fn native_decode_expand_and_output_match_reference_with_coded_experts() {
    for device in seismic_native_tests::every_device() {
        for experts in [Experts::Coded, Experts::Fp4, Experts::Fp4A4, Experts::Grid] {
            native_decode_expand_and_output_match_reference_rows(
                &device,
                PackedBlock::new(&device, experts),
                false,
                &[1, 3, 8],
                decode_mappings(&device),
            );
        }
    }
}

#[test]
fn vulkan_decode_expand_and_output_match_reference_with_iq4_experts() {
    for device in seismic_native_tests::every_device()
        .into_iter()
        .filter(|device| device.backend() == seismic::BackendName::Vulkan)
    {
        native_decode_expand_and_output_match_reference_rows(
            &device,
            PackedBlock::new(&device, Experts::Iq4),
            false,
            &[1, 3, 8],
            decode_mappings(&device),
        );
    }
}

/// A decode block's routing, expansion and output, and the next block's
/// recurrent input projection, as one CPU graph, with and without the INT8
/// form: the router emits the normalized rows' operand that the expansion
/// reads, the expansion the products' that the output reads, and the output
/// the next block's operand, its hidden rows normalized under the next
/// block's input norm (and, under INT8, their Q8 blocks), which the
/// projection reads in place of its form launch: each formed once in
/// its producer's epilogue, in the forms its consumer reads. Every result
/// has the bits of the four entries called alone, which form their own
/// operands: at 1, 3 and 8 rows (the tiled projection pairs at one), every
/// CPU mapping, with experts that take the INT8 dot (the form launches left
/// out) and with NVFP4-operand experts, whose own operands the expansion's
/// and output's form launches still form.
#[test]
fn cpu_decode_reads_the_operands_its_producers_emit() {
    let Some(device) = seismic_native_tests::devices(&[seismic::BackendName::Cpu]).into_iter().next() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    for experts in [Experts::Packed, Experts::Fp4A4] {
        let block = PackedBlock::new(&device, experts);
        let (h, e, k, f, s) = (
            PackedBlock::HIDDEN as u64,
            PackedBlock::EXPERTS as u64,
            PackedBlock::CHOICES as u64,
            block.routed.features as u64,
            PackedBlock::SHARED as u64,
        );
        let activation = seismic::Element::bf16();
        let [gate_scale, up_scale] = block.routed.expansion_scales(&device);
        // The next block's recurrent input projection: one key and sixteen
        // value heads of width 32, Q8 weights, its own input norm.
        let (nk, nv, w) = (1u64, 16u64, 32u64);
        let q8 = element(&device, "q8g32s");
        let next_norm = f32_tensor(&device, &[h], &pattern(h as usize, 74, 1.0).iter().map(|v| 1.0 + 0.25 * v).collect::<Vec<_>>());
        let next_weights = [((2 * nk + nv) * w, 75), (nv * w, 76), (nv, 77), (nv, 78)]
            .map(|(n, seed)| packed_weight(&device, "q8g32s", &[n, h], seed).0);
        let next_epsilon = 1e-6f32;
        for rows in [1u64, 3, 8] {
            let residual = f32_tensor(&device, &[rows, h], &pattern((rows * h) as usize, 70 + rows as u32, 2.0));
            let norm = f32_tensor(&device, &[h], &pattern(h as usize, 71, 1.0).iter().map(|v| 1.0 + 0.25 * v).collect::<Vec<_>>());
            let router = f32_tensor(&device, &[e, h], &pattern((e * h) as usize, 72, 0.5));
            let shared_router = f32_tensor(&device, &[h], &pattern(h as usize, 73, 0.5));
            let expert_scale = absent(&device);
            let inject = no_inject(&device, rows);
            let sources = no_sources(&device, rows, k);
            let tier = no_tier(&block.expert_down);
            for (int8, mapping) in [0u64, 1].into_iter().flat_map(|int8| decode_mappings(&device).into_iter().map(move |mapping| (int8, mapping))) {
                let label = format!("{experts:?} rows {rows} INT8 {int8} mapping {mapping:?}");
                let statics = [("H", h), ("K", k), ("F", f), ("S", s)];
                let route = declared::prepared(
                    &device,
                    &routed_route::native_entry_with(routed_route::Elements { NW: seismic::Element::f32(), RW: seismic::Element::f32(), SRW: seismic::Element::f32(), A: activation }),
                    // The router's rows split over the pool: it takes no mapping.
                    &decode_specialization::<routed_route::Entry>(&device, &[("H", h), ("E", e), ("K", k)], &[]),
                )
                .unwrap();
                let expand = declared::prepared(
                    &device,
                    &routed_expand::native_entry_with(routed_expand::Elements {
                        A: activation,
                        EGW: block.expert_gate.element(),
                        EUW: block.expert_up.element(),
                        SGW: block.shared_gate.element(),
                        SUW: block.shared_up.element(),
                    }),
                    &decode_specialization::<routed_expand::Entry>(
                        &device,
                        &[statics.as_slice(), &block.routed.expansion_statics()].concat(),
                        &mapping,
                    )
                    .with_param("INT8", int8),
                )
                .unwrap();
                let output = declared::prepared(
                    &device,
                    &routed_output::native_entry_with(routed_output::Elements { A: activation, EDW: block.expert_down.element(), SDW: block.shared_down.element(), NW: seismic::Element::f32() }),
                    &decode_specialization::<routed_output::Entry>(&device, &statics, &mapping).with_param("INT8", int8),
                )
                .unwrap();
                let project = declared::prepared(
                    &device,
                    &gated_delta_project::native_entry_with(gated_delta_project::Elements { NW: seismic::Element::f32(), QW: q8, GW: q8, AW: q8, BW: q8, A: activation }),
                    &decode_specialization::<gated_delta_project::Entry>(
                        &device,
                        &[("H", h), ("NK", nk), ("NV", nv), ("W", w)],
                        &mapping,
                    )
                    .with_param("INT8", int8),
                )
                .unwrap();

                // Alone, each forms its own operands.
                let mut routes = i32_tensor(&device, &[rows, k], &vec![0; (rows * k) as usize]);
                let mut scores = f32_tensor(&device, &[rows, k], &vec![0.0; (rows * k) as usize]);
                let routed = route
                    .call(&charges, routed_route::Args {
                        residual: &residual,
                        norm: &norm,
                        router: &router,
                        shared_router: &shared_router,
                        routes: &mut routes,
                        scores: &mut scores,
                        eps: 1e-6,
                        normalize: 1,
                        expert_scale: &expert_scale,
                    })
                    .unwrap();
                let expanded = expand
                    .call(&charges, routed_expand::Args {
                        normalized: &routed.r0,
                        routes: &routes,
                        expert_gate: &block.expert_gate,
                        expert_up: &block.expert_up,
                        shared_gate: &block.shared_gate,
                        shared_up: &block.shared_up,
                        gate_scale: &gate_scale,
                        up_scale: &up_scale,
                    })
                    .unwrap();
                let alone = output
                    .call(&charges, routed_output::Args {
                        residual: &residual,
                        inject: &inject,
                        expert_product: &expanded.r0,
                        shared_product: &expanded.r1,
                        routes: &routes,
                        sources: &sources,
                        scores: &scores,
                        coefficient: &routed.r1,
                        expert_down: &block.expert_down,
                        tier_down: &tier,
                        shared_down: &block.shared_down,
                        operand_norm: &next_norm,
                        operand_epsilon: next_epsilon,
                    })
                    .unwrap()
                    .value;
                let projected = project
                    .call(&charges, gated_delta_project::Args {
                        hidden: &alone,
                        input_norm: &next_norm,
                        qkv_weight: &next_weights[0],
                        gate_weight: &next_weights[1],
                        alpha_weight: &next_weights[2],
                        beta_weight: &next_weights[3],
                        epsilon: next_epsilon,
                        qkv_bound: &expert_scale,
                        gate_bound: &expert_scale,
                    })
                    .unwrap()
                    .value;

                // In one graph, each consumer reads its producer's operand.
                let mut graph = device.native_graph();
                let mut port = |tensor: &seismic::Tensor| graph.port(tensor.element(), &tensor.extents()).unwrap();
                let [residual_port, norm_port, router_port, shared_router_port, expert_scale_port, inject_port, sources_port] =
                    [&residual, &norm, &router, &shared_router, &expert_scale, &inject, &sources].map(&mut port);
                let [gate_port, up_port, shared_gate_port, shared_up_port, gate_scale_port, up_scale_port, down_port, tier_port, shared_down_port] =
                    [
                        &block.expert_gate,
                        &block.expert_up,
                        &block.shared_gate,
                        &block.shared_up,
                        &gate_scale,
                        &up_scale,
                        &block.expert_down,
                        &tier,
                        &block.shared_down,
                    ]
                    .map(&mut port);
                let [next_norm_port, qkv_port, z_port, alpha_port, beta_port] =
                    [&next_norm, &next_weights[0], &next_weights[1], &next_weights[2], &next_weights[3]].map(&mut port);
                let graph_routes = i32_tensor(&device, &[rows, k], &vec![0; (rows * k) as usize]);
                let graph_scores = f32_tensor(&device, &[rows, k], &vec![0.0; (rows * k) as usize]);
                let mut routes_port = port(&graph_routes);
                let mut scores_port = port(&graph_scores);
                let stored = [
                    bf16_tensor(&device, &[rows, h], &vec![0.0; (rows * h) as usize]),
                    bf16_tensor(&device, &[rows, k, f], &vec![0.0; (rows * k * f) as usize]),
                    bf16_tensor(&device, &[rows, s], &vec![0.0; (rows * s) as usize]),
                    f32_tensor(&device, &[rows, h], &vec![0.0; (rows * h) as usize]),
                    seismic::Tensor::zeros(&charges, projected.element(), &projected.extents()).unwrap(),
                ];
                let stored_ports = [&stored[0], &stored[1], &stored[2], &stored[3], &stored[4]].map(&mut port);
                let routed_in_graph = graph
                    .enqueue(
                        &route,
                        routed_route::WorkflowArgs {
                            residual: residual_port.tensor().into(),
                            norm: norm_port.tensor().into(),
                            router: router_port.tensor().into(),
                            shared_router: shared_router_port.tensor().into(),
                            routes: routes_port.tensor_mut().into(),
                            scores: scores_port.tensor_mut().into(),
                            eps: seismic::Argument::from(1e-6f32),
                            normalize: seismic::Argument::from(1i32),
                            expert_scale: expert_scale_port.tensor().into(),
                        },
                    )
                    .unwrap();
                let expanded_in_graph = graph
                    .enqueue(
                        &expand,
                        routed_expand::WorkflowArgs {
                            normalized: (&routed_in_graph.r0).into(),
                            routes: routes_port.tensor().into(),
                            expert_gate: gate_port.tensor().into(),
                            expert_up: up_port.tensor().into(),
                            shared_gate: shared_gate_port.tensor().into(),
                            shared_up: shared_up_port.tensor().into(),
                            gate_scale: gate_scale_port.tensor().into(),
                            up_scale: up_scale_port.tensor().into(),
                        },
                    )
                    .unwrap();
                let value = graph
                    .enqueue(
                        &output,
                        routed_output::WorkflowArgs {
                            residual: residual_port.tensor().into(),
                            inject: inject_port.tensor().into(),
                            expert_product: (&expanded_in_graph.r0).into(),
                            shared_product: (&expanded_in_graph.r1).into(),
                            routes: routes_port.tensor().into(),
                            sources: sources_port.tensor().into(),
                            scores: scores_port.tensor().into(),
                            coefficient: (&routed_in_graph.r1).into(),
                            expert_down: down_port.tensor().into(),
                            tier_down: tier_port.tensor().into(),
                            shared_down: shared_down_port.tensor().into(),
                            operand_norm: next_norm_port.tensor().into(),
                            operand_epsilon: seismic::Argument::from(next_epsilon),
                        },
                    )
                    .unwrap()
                    .value;
                let projected_in_graph = graph
                    .enqueue(
                        &project,
                        gated_delta_project::WorkflowArgs {
                            hidden: (&value).into(),
                            input_norm: next_norm_port.tensor().into(),
                            qkv_weight: qkv_port.tensor().into(),
                            gate_weight: z_port.tensor().into(),
                            alpha_weight: alpha_port.tensor().into(),
                            beta_weight: beta_port.tensor().into(),
                            epsilon: seismic::Argument::from(next_epsilon),
                            qkv_bound: expert_scale_port.tensor().into(),
                            gate_bound: expert_scale_port.tensor().into(),
                        },
                    )
                    .unwrap()
                    .value;
                for (result, port) in [&routed_in_graph.r0, &expanded_in_graph.r0, &expanded_in_graph.r1, &value, &projected_in_graph]
                    .into_iter()
                    .zip(&stored_ports)
                {
                    graph.store(result, port).unwrap();
                }
                let plan = graph.seal().unwrap();
                let mut bindings = plan.bindings();
                let inputs = [
                    (&residual_port, &residual),
                    (&norm_port, &norm),
                    (&router_port, &router),
                    (&shared_router_port, &shared_router),
                    (&expert_scale_port, &expert_scale),
                    (&inject_port, &inject),
                    (&sources_port, &sources),
                    (&gate_port, &block.expert_gate),
                    (&up_port, &block.expert_up),
                    (&shared_gate_port, &block.shared_gate),
                    (&shared_up_port, &block.shared_up),
                    (&gate_scale_port, &gate_scale),
                    (&up_scale_port, &up_scale),
                    (&down_port, &block.expert_down),
                    (&tier_port, &tier),
                    (&shared_down_port, &block.shared_down),
                    (&next_norm_port, &next_norm),
                    (&qkv_port, &next_weights[0]),
                    (&z_port, &next_weights[1]),
                    (&alpha_port, &next_weights[2]),
                    (&beta_port, &next_weights[3]),
                    (&routes_port, &graph_routes),
                    (&scores_port, &graph_scores),
                ];
                for (port, tensor) in inputs.into_iter().chain(stored_ports.iter().zip(&stored)) {
                    bindings.set(&charges, port, tensor).unwrap();
                }
                let (_, completion) =
                    plan.new_slot(&charges).unwrap().attach(bindings, plan.new_outputs(&charges).unwrap()).unwrap().submit().unwrap();
                completion.wait().unwrap();
                let bytes = |tensor: &seismic::Tensor| tensor.read_to_host().unwrap();
                assert_eq!(bytes(&graph_routes), bytes(&routes), "{label} routes");
                assert_eq!(bytes(&stored[0]), bytes(&routed.r0), "{label} normalized");
                assert_eq!(bytes(&stored[1]), bytes(&expanded.r0), "{label} expert products");
                assert_eq!(bytes(&stored[2]), bytes(&expanded.r1), "{label} shared products");
                assert_eq!(bytes(&stored[3]), bytes(&alone), "{label} output");
                assert_eq!(bytes(&stored[4]), bytes(&projected), "{label} next block's projection");
            }
        }
    }
}

/// Three decode blocks, each its own CPU graph of its recurrent input
/// projection and its routed output, carrying the operand of each block's
/// output to the next block's projection, with and without the INT8 form:
/// the first block's projection forms its own operand and its output carries
/// out its rows normalized under the next block's input norm (and their Q8
/// blocks under INT8); the next block's projection reads that carry in place
/// of its form launch and its output carries out again; the last
/// block's projection reads the carry and its output binds no norm, so it
/// emits nothing. Every projection and output has the bits of the entries
/// called alone, which form their own operands. A carry whose forms differ
/// from the projection's at its call is refused.
#[test]
fn cpu_decode_carries_operands_across_block_graphs() {
    let Some(device) = seismic_native_tests::devices(&[seismic::BackendName::Cpu]).into_iter().next() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let block = PackedBlock::new(&device, Experts::Packed);
    let (h, e, k, f, s) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::EXPERTS as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
        PackedBlock::SHARED as u64,
    );
    // Decode: one row, where the tiled projection pairs.
    let rows = 1u64;
    let activation = seismic::Element::bf16();
    let [gate_scale, up_scale] = block.routed.expansion_scales(&device);
    let (nk, nv, w) = (1u64, 16u64, 32u64);
    let q8 = element(&device, "q8g32s");
    let epsilon = 1e-6f32;
    const BLOCKS: usize = 3;
    // Each block's input norm, projection weights and residual.
    let norms: [seismic::Tensor; BLOCKS] = std::array::from_fn(|b| {
        let values = pattern(h as usize, 80 + b as u32, 1.0).iter().map(|v| 1.0 + 0.25 * v).collect::<Vec<_>>();
        f32_tensor(&device, &[h], &values)
    });
    let widths = [(2 * nk + nv) * w, nv * w, nv, nv];
    let weights: [[seismic::Tensor; 4]; BLOCKS] = std::array::from_fn(|b| {
        std::array::from_fn(|index| packed_weight(&device, "q8g32s", &[widths[index], h], 84 + (4 * b + index) as u32).0)
    });
    let residuals: [seismic::Tensor; BLOCKS] =
        std::array::from_fn(|b| f32_tensor(&device, &[rows, h], &pattern((rows * h) as usize, 96 + b as u32, 2.0)));
    let first_hidden = f32_tensor(&device, &[rows, h], &pattern((rows * h) as usize, 99, 2.0));
    let no_norm = absent(&device);
    let expert_scale = absent(&device);
    let inject = no_inject(&device, rows);
    let sources = no_sources(&device, rows, k);
    let tier = no_tier(&block.expert_down);
    let statics = [("H", h), ("K", k), ("F", f), ("S", s)];
    for int8 in [0u64, 1] {
        let forms = seismic::OperandForms { quantized: int8 == 1, recipe: seismic::OperandRecipe::Rounded };
        let expansion = [statics.as_slice(), &block.routed.expansion_statics()].concat();
        for mapping in decode_mappings(&device) {
            let label = format!("INT8 {int8} mapping {mapping:?}");
            let route = declared::prepared(
                &device,
                &routed_route::native_entry_with(routed_route::Elements { NW: seismic::Element::f32(), RW: seismic::Element::f32(), SRW: seismic::Element::f32(), A: activation }),
                // The router's rows split over the pool: it takes no mapping.
                &decode_specialization::<routed_route::Entry>(&device, &[("H", h), ("E", e), ("K", k)], &[]),
            )
            .unwrap();
            let expand = declared::prepared(
                &device,
                &routed_expand::native_entry_with(routed_expand::Elements {
                    A: activation,
                    EGW: block.expert_gate.element(),
                    EUW: block.expert_up.element(),
                    SGW: block.shared_gate.element(),
                    SUW: block.shared_up.element(),
                }),
                &decode_specialization::<routed_expand::Entry>(&device, &expansion, &mapping),
            )
            .unwrap();
            let output = declared::prepared(
                &device,
                &routed_output::native_entry_with(routed_output::Elements {
                    A: activation,
                    EDW: block.expert_down.element(),
                    SDW: block.shared_down.element(),
                    NW: seismic::Element::f32(),
                }),
                &decode_specialization::<routed_output::Entry>(&device, &statics, &mapping).with_param("INT8", int8),
            )
            .unwrap();
            let project = declared::prepared(
                &device,
                &gated_delta_project::native_entry_with(gated_delta_project::Elements { NW: seismic::Element::f32(), QW: q8, GW: q8, AW: q8, BW: q8, A: activation }),
                &decode_specialization::<gated_delta_project::Entry>(
                    &device,
                    &[("H", h), ("NK", nk), ("NV", nv), ("W", w)],
                    &mapping,
                )
                .with_param("INT8", int8),
            )
            .unwrap();

            // The routed inputs every block's output reads, formed once.
            let mut routes = i32_tensor(&device, &[rows, k], &vec![0; (rows * k) as usize]);
            let mut scores = f32_tensor(&device, &[rows, k], &vec![0.0; (rows * k) as usize]);
            let routed = route
                .call(&charges, routed_route::Args {
                    residual: &residuals[0],
                    norm: &norms[0],
                    router: &f32_tensor(&device, &[e, h], &pattern((e * h) as usize, 100, 0.5)),
                    shared_router: &f32_tensor(&device, &[h], &pattern(h as usize, 101, 0.5)),
                    routes: &mut routes,
                    scores: &mut scores,
                    eps: epsilon,
                    normalize: 1,
                    expert_scale: &expert_scale,
                })
                .unwrap();
            let expanded = expand
                .call(&charges, routed_expand::Args {
                    normalized: &routed.r0,
                    routes: &routes,
                    expert_gate: &block.expert_gate,
                    expert_up: &block.expert_up,
                    shared_gate: &block.shared_gate,
                    shared_up: &block.shared_up,
                    gate_scale: &gate_scale,
                    up_scale: &up_scale,
                })
                .unwrap();
            // The norm each block's output forms the next block's operand
            // under: the last block's none.
            let next_norm = |b: usize| norms.get(b + 1).unwrap_or(&no_norm);
            let next_epsilon = |b: usize| if b + 1 < BLOCKS { epsilon } else { 0.0 };

            // Alone, each block's entries form their own operands.
            let mut alone: Vec<(seismic::Tensor, seismic::Tensor)> = Vec::new();
            for b in 0..BLOCKS {
                let hidden = alone.last().map_or(&first_hidden, |(_, output)| output);
                let projected = project
                    .call(&charges, gated_delta_project::Args {
                        hidden,
                        input_norm: &norms[b],
                        qkv_weight: &weights[b][0],
                        gate_weight: &weights[b][1],
                        alpha_weight: &weights[b][2],
                        beta_weight: &weights[b][3],
                        epsilon,
                        qkv_bound: &expert_scale,
                        gate_bound: &expert_scale,
                    })
                    .unwrap()
                    .value;
                let value = output
                    .call(&charges, routed_output::Args {
                        residual: &residuals[b],
                        inject: &inject,
                        expert_product: &expanded.r0,
                        shared_product: &expanded.r1,
                        routes: &routes,
                        sources: &sources,
                        scores: &scores,
                        coefficient: &routed.r1,
                        expert_down: &block.expert_down,
                        tier_down: &tier,
                        shared_down: &block.shared_down,
                        operand_norm: next_norm(b),
                        operand_epsilon: next_epsilon(b),
                    })
                    .unwrap()
                    .value;
                alone.push((projected, value));
            }

            // Each block its own graph, reading the carry the one before
            // wrote.
            let mut carried: Option<[seismic::Tensor; 2]> = None;
            let mut hidden_in = first_hidden.clone();
            for b in 0..BLOCKS {
                let block_label = format!("{label} block {b}");
                // Block `b`'s graph, its carry in read in `carry_forms` where
                // it reads one.
                let build = |carry_forms: seismic::OperandForms| {
                    let mut graph = device.native_graph();
                    let mut port = |tensor: &seismic::Tensor| graph.port(tensor.element(), &tensor.extents()).unwrap();
                    let [hidden_port, norm_port, qkv_port, z_port, alpha_port, beta_port, bound_port] = [
                        &hidden_in,
                        &norms[b],
                        &weights[b][0],
                        &weights[b][1],
                        &weights[b][2],
                        &weights[b][3],
                        &expert_scale,
                    ]
                    .map(&mut port);
                    let [residual_port, inject_port, expert_product_port, shared_product_port, routes_port, sources_port, scores_port, coefficient_port, down_port, tier_port, shared_down_port, next_norm_port] =
                        [
                            &residuals[b],
                            &inject,
                            &expanded.r0,
                            &expanded.r1,
                            &routes,
                            &sources,
                            &scores,
                            &routed.r1,
                            &block.expert_down,
                            &tier,
                            &block.shared_down,
                            next_norm(b),
                        ]
                        .map(&mut port);
                    let stored = [
                        seismic::Tensor::zeros(&charges, alone[b].0.element(), &alone[b].0.extents()).unwrap(),
                        seismic::Tensor::zeros(&charges, alone[b].1.element(), &alone[b].1.extents()).unwrap(),
                    ];
                    let stored_ports = [&stored[0], &stored[1]].map(&mut port);
                    let carry_in = (b > 0).then(|| graph.operand_carry(rows, h, activation).unwrap());
                    let carry_out = (b + 1 < BLOCKS).then(|| graph.operand_carry(rows, h, activation).unwrap());
                    let projected = graph
                        .enqueue(
                            &project,
                            gated_delta_project::WorkflowArgs {
                                hidden: hidden_port.tensor().into(),
                                input_norm: norm_port.tensor().into(),
                                qkv_weight: qkv_port.tensor().into(),
                                gate_weight: z_port.tensor().into(),
                                alpha_weight: alpha_port.tensor().into(),
                                beta_weight: beta_port.tensor().into(),
                                epsilon: seismic::Argument::from(epsilon),
                                qkv_bound: bound_port.tensor().into(),
                                gate_bound: bound_port.tensor().into(),
                            },
                        )
                        .unwrap()
                        .value;
                    let value = graph
                        .enqueue(
                            &output,
                            routed_output::WorkflowArgs {
                                residual: residual_port.tensor().into(),
                                inject: inject_port.tensor().into(),
                                expert_product: expert_product_port.tensor().into(),
                                shared_product: shared_product_port.tensor().into(),
                                routes: routes_port.tensor().into(),
                                sources: sources_port.tensor().into(),
                                scores: scores_port.tensor().into(),
                                coefficient: coefficient_port.tensor().into(),
                                expert_down: down_port.tensor().into(),
                                tier_down: tier_port.tensor().into(),
                                shared_down: shared_down_port.tensor().into(),
                                operand_norm: next_norm_port.tensor().into(),
                                operand_epsilon: seismic::Argument::from(next_epsilon(b)),
                            },
                        )
                        .unwrap()
                        .value;
                    graph.store(&projected, &stored_ports[0]).unwrap();
                    graph.store(&value, &stored_ports[1]).unwrap();
                    if let Some(carry) = &carry_in {
                        graph.carry_in(&hidden_port, carry, carry_forms, &norm_port, epsilon).unwrap();
                    }
                    if let Some(carry) = &carry_out {
                        graph.carry_out(&value, carry, forms).unwrap();
                    }
                    let inputs = [
                        (hidden_port, &hidden_in),
                        (norm_port, &norms[b]),
                        (qkv_port, &weights[b][0]),
                        (z_port, &weights[b][1]),
                        (alpha_port, &weights[b][2]),
                        (beta_port, &weights[b][3]),
                        (bound_port, &expert_scale),
                        (residual_port, &residuals[b]),
                        (inject_port, &inject),
                        (expert_product_port, &expanded.r0),
                        (shared_product_port, &expanded.r1),
                        (routes_port, &routes),
                        (sources_port, &sources),
                        (scores_port, &scores),
                        (coefficient_port, &routed.r1),
                        (down_port, &block.expert_down),
                        (tier_port, &tier),
                        (shared_down_port, &block.shared_down),
                        (next_norm_port, next_norm(b)),
                    ]
                    .into_iter()
                    .map(|(port, tensor)| (port, tensor.clone()))
                    .chain(stored_ports.into_iter().zip(stored.clone()))
                    .collect::<Vec<_>>();
                    (graph.seal(), inputs, stored, carry_in, carry_out)
                };
                // A carry in of other forms than the projection reads at
                // its call is refused.
                if b > 0 {
                    let other = seismic::OperandForms { quantized: !forms.quantized, ..forms };
                    assert!(
                        matches!(
                            build(other).0.err(),
                            Some(seismic::CallError::Workflow(seismic::WorkflowError::OperandForms { node: 0 }))
                        ),
                        "{block_label}: a carry in of other forms"
                    );
                }
                let (plan, inputs, stored, carry_in, carry_out) = build(forms);
                let plan = plan.unwrap();
                let mut bindings = plan.bindings();
                for (port, tensor) in &inputs {
                    bindings.set(&charges, port, tensor).unwrap();
                }
                if let Some(carry) = &carry_in {
                    let tensors = carried.as_ref().expect("the block before carried out");
                    bindings.set(&charges, &carry.rows, &tensors[0]).unwrap();
                    bindings.set(&charges, &carry.quantized, &tensors[1]).unwrap();
                }
                let out = carry_out.as_ref().map(|carry| carry.allocate(&charges).unwrap());
                if let (Some(carry), Some(tensors)) = (&carry_out, &out) {
                    bindings.set(&charges, &carry.rows, &tensors[0]).unwrap();
                    bindings.set(&charges, &carry.quantized, &tensors[1]).unwrap();
                }
                let (_, completion) =
                    plan.new_slot(&charges).unwrap().attach(bindings, plan.new_outputs(&charges).unwrap()).unwrap().submit().unwrap();
                completion.wait().unwrap();
                let bytes = |tensor: &seismic::Tensor| tensor.read_to_host().unwrap();
                assert_eq!(bytes(&stored[0]), bytes(&alone[b].0), "{block_label} projection");
                assert_eq!(bytes(&stored[1]), bytes(&alone[b].1), "{block_label} output");
                carried = out;
                hidden_in = stored[1].clone();
            }
        }
    }
}

fn native_decode_expand_and_output_match_reference_on(device: &seismic::Device, int8: bool) {
    let ran = native_decode_expand_and_output_match_reference_rows(
        device,
        PackedBlock::new(device, Experts::Packed),
        int8,
        &[1, 2, 3, 8, constants::VERIFY_ROWS as usize],
        decode_mappings(device),
    );
    // Every value of the Metal output's one top-level LANES, which every
    // launch reads, is checked: the decode mappings value each.
    if device.backend() == seismic::BackendName::Metal {
        let implementation = routed_output::native_implementation(device).unwrap().unwrap();
        let lanes = implementation
            .params
            .iter()
            .find(|parameter| parameter.name == "LANES")
            .expect("the output declares LANES at the top");
        let mut declared = lanes.values.clone();
        declared.sort_unstable();
        assert_eq!(ran, declared, "the decode mappings run every declared LANES");
    }
}

/// Checks the native decode expansion and output against the host reference
/// at each of `row_counts` rows and each of `mappings`, and returns the
/// output's LANES values the checks ran, sorted and distinct.
fn native_decode_expand_and_output_match_reference_rows(
    device: &seismic::Device,
    block: PackedBlock,
    int8: bool,
    row_counts: &[usize],
    mappings: Vec<Vec<(&'static str, u64)>>,
) -> Vec<u64> {
    let charges = seismic::Charges::tally(device);
    let mut ran = Vec::new();
    let (h, k, f, s) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
        PackedBlock::SHARED as u64,
    );
    for &rows in row_counts {
        let routing = PackedBlock::routing(rows, 50 + rows as u32);
        let m = rows as u64;
        let (expert, shared) = block.routed.expand(&routing, bf16_round);
        let reference = block.routed.output(&routing, &expert, &shared, bf16_round);
        // The output reads the host's products: nothing carried into it.
        let forms = RoutedForms::decode(device, block.weights(), rows);
        let (expert_bound, shared_bound) = block.routed.expand_bounds(&routing, &forms, Float::Bf16, device.backend());
        let output_bound = block.routed.output_bounds(
            &routing,
            (&expert, &shared),
            (&vec![0.0; expert.len()], &vec![0.0; shared.len()]),
            &forms,
            Float::Bf16,
        );
        let normalized = bf16_tensor(&device, &[m, h], &routing.normalized);
        let routes = i32_tensor(&device, &[m, k], &routing.routes);
        let scores = f32_tensor(&device, &[m, k], &routing.scores);
        let coefficient = f32_tensor(&device, &[m], &routing.coefficient);
        let residual = f32_tensor(&device, &[m, h], &routing.residual);
        let expert_product = bf16_tensor(&device, &[m, k, f], &expert);
        let shared_product = bf16_tensor(&device, &[m, s], &shared);
        let [gate_scale, up_scale] = block.routed.expansion_scales(device);
        for (index, mapping) in mappings.iter().enumerate() {
            let output_mapping =
                gathered::<routed_output::Entry>(device, index, &output_mapping(device, index, mapping));
            let mapping = gathered::<routed_expand::Entry>(device, index, mapping);
            let label =
                format!("rows {rows} mapping {mapping:?} output {output_mapping:?} INT8 {int8}");
            let statics = [("H", h), ("K", k), ("F", f), ("S", s)];
            let mut specialization = decode_specialization::<routed_expand::Entry>(
                device,
                &[statics.as_slice(), &block.routed.expansion_statics()].concat(),
                &mapping,
            );
            let mut output_specialization =
                decode_specialization::<routed_output::Entry>(device, &statics, &output_mapping);
            if is_cpu(device) {
                specialization = specialization.with_param("INT8", u64::from(int8));
                output_specialization = output_specialization.with_param("INT8", u64::from(int8));
            }
            let output_elements = || routed_output::Elements {
                A: seismic::Element::bf16(),
                EDW: block.expert_down.element(),
                SDW: block.shared_down.element(),
                NW: seismic::Element::f32(),
            };
            // A mapping the output's declaration does not admit at these
            // statics (a wider expert admits fewer rows per threadgroup).
            if declared::declared_at(&device, &routed_output::native_entry_with(output_elements()), &output_specialization).is_err() {
                continue;
            }
            ran.extend(output_mapping.iter().filter(|(name, _)| *name == "LANES").map(|(_, value)| *value));
            let expanded = declared::prepared(
                &device,
                &routed_expand::native_entry_with(routed_expand::Elements {
                    A: seismic::Element::bf16(),
                    EGW: block.expert_gate.element(),
                    EUW: block.expert_up.element(),
                    SGW: block.shared_gate.element(),
                    SUW: block.shared_up.element(),
                }),
                &specialization,
            )
            .unwrap()
            .call(&charges, routed_expand::Args {
                normalized: &normalized,
                routes: &routes,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                shared_gate: &block.shared_gate,
                shared_up: &block.shared_up,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            })
            .unwrap();
            assert_arithmetic(
                &format!("{label} expert product"),
                &read_bf16(&expanded.r0),
                &expert,
                int8,
                &expert_bound,
            );
            assert_arithmetic(
                &format!("{label} shared product"),
                &read_bf16(&expanded.r1),
                &shared,
                int8,
                &shared_bound,
            );
            let output_native =
                declared::prepared(&device, &routed_output::native_entry_with(output_elements()), &output_specialization).unwrap();
            let output = |sources: &seismic::Tensor, scores: &seismic::Tensor, expert_down: &seismic::Tensor| {
                let value = output_native
                    .call(&charges, routed_output::Args {
                        residual: &residual,
                        inject: &no_inject(&device, residual.extents()[0]),
                        expert_product: &expert_product,
                        shared_product: &shared_product,
                        routes: &routes,
                        sources,
                        scores,
                        coefficient: &coefficient,
                        expert_down,
                        tier_down: &no_tier(expert_down),
                        shared_down: &block.shared_down,
                        operand_norm: &absent(&device),
                        operand_epsilon: 0.0,
                    })
                    .unwrap()
                    .value;
                read_f32(&value)
            };
            let resident = output(&no_sources(device, m, k), &scores, &block.expert_down);
            assert_arithmetic(
                &format!("{label} output"),
                &resident,
                &reference,
                int8,
                &output_bound,
            );
            // Read where its sources name from a bank holding the experts
            // in reverse, the output keeps its bits, but for the choices of
            // the expert the sources name no record for (row 0's first),
            // which contribute nothing: the output whose scores for them
            // are zero. At every mapping, as the streamed launches (several
            // rows' among them) are the mapping's own.
            let experts = PackedBlock::EXPERTS;
            let unmapped = routing.routes[0];
            let stacked = block.expert_down.read_to_host().unwrap();
            let reversed =
                stacked.chunks_exact(stacked.len() / experts).rev().flatten().copied().collect::<Vec<_>>();
            let bank = seismic::Tensor::from_host(
                &charges,
                block.expert_down.element(),
                &block.expert_down.extents(),
                &reversed,
            )
            .unwrap();
            let records = routing
                .routes
                .iter()
                .map(|&expert| if expert == unmapped { -1 } else { experts as i32 - 1 - expert })
                .collect::<Vec<_>>();
            let unscored = routing
                .routes
                .iter()
                .zip(&routing.scores)
                .map(|(&expert, &score)| if expert == unmapped { 0.0 } else { score })
                .collect::<Vec<_>>();
            let bits = |values: Vec<f32>| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(output(&decode_sources(device, m, k, &records), &scores, &bank)),
                bits(output(&no_sources(device, m, k), &f32_tensor(device, &[m, k], &unscored), &block.expert_down)),
                "{label} output where its sources name"
            );
        }
    }
    ran.sort_unstable();
    ran.dedup();
    ran
}

#[test]
#[ignore]
fn cuda_scoped_routed_decode_matches_reference_for_all_code_variants() {
    let Some(device) = native_device() else {
        return;
    };
    if device.backend() != seismic::BackendName::Cuda {
        return;
    }
    let mappings = [1u64, 2]
        .into_iter()
        .flat_map(|tpw| {
            [1u64, 2, 4]
                .into_iter()
                .map(move |split| vec![("TPW", tpw), ("KSPLIT", split)])
        })
        .collect();
    native_decode_expand_and_output_match_reference_rows(
        &device,
        PackedBlock::new(&device, Experts::Packed),
        false,
        &[1],
        mappings,
    );
}

/// What these tests hold a tuned configuration to against its default: 8
/// rounding steps of the `bf16` activations, the engine's standard α.
fn tuning_requirement() -> seismic::NumericalRequirement {
    seismic::NumericalRequirement::FidelityMargin {
        margin_bits: seismic::MARGIN_BITS,
        activation: Some(seismic::DType::BF16),
        weight_noise: None,
    }
}

#[test]
#[ignore]
fn cuda_scoped_routed_expand_tunes_declared_candidates() {
    let Some(device) = native_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    if device.backend() != seismic::BackendName::Cuda {
        return;
    }
    let block = PackedBlock::new(&device, Experts::Packed);
    let (h, k, f, s) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
        PackedBlock::SHARED as u64,
    );
    let rows = [1usize, 3, 8];
    let inputs = rows
        .iter()
        .map(|rows| {
            let routing = PackedBlock::routing(*rows, 70 + *rows as u32);
            (
                bf16_tensor(&device, &[*rows as u64, h], &routing.normalized),
                i32_tensor(&device, &[*rows as u64, k], &routing.routes),
            )
        })
        .collect::<Vec<_>>();
    let unscaled = absent(&device);
    let points: Vec<_> = rows
        .iter()
        .zip(&inputs)
        .map(|(rows, (normalized, routes))| seismic::TuningPoint {
            label: format!("rows{rows}"),
            weight: 1.0,
            class: None,
            cost: 1.0,
            workload: seismic::WorkloadRotation::All,
            rotation: vec![routed_expand::Args {
                normalized,
                routes,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                shared_gate: &block.shared_gate,
                shared_up: &block.shared_up,
                gate_scale: &unscaled,
                up_scale: &unscaled,
            }],
            initialize: None,
            written: Default::default(),
        })
        .collect();
    let search = seismic::Strategy::Search(seismic::SearchPlan {
        allowance: std::time::Duration::from_secs(600),

        settings: seismic::SearchSettings { error_rate: 0.05 },
        min_sample_seconds: 0.001,
        start: Vec::new(),
    });
    let statics = specialize(
        &[("H", h), ("K", k), ("F", f), ("S", s), ("GS", 0), ("US", 0)],
        &[],
    );
    let result = routed_expand::native_tune_with(
        &charges,
        routed_expand::Elements {
            A: seismic::Element::bf16(),
            EGW: element(&device, "q4k"),
            EUW: element(&device, "q4k"),
            SGW: element(&device, "q8g32s"),
            SUW: element(&device, "q8g32s"),
        },
        &statics,
        points,
        tuning_requirement(),
        search,
    )
    .unwrap();
    assert!(matches!(
        &result.method,
        seismic::TuningMethod::Search {
            groups: 1,
            complete: true,
            ..
        }
    ));
    assert_eq!(result.rejections().count(), 0);
    println!(
        "routed_expand CUDA BF16: choice {:?}, method {:?}, time {:?}, records {}",
        result.overall.launches,
        result.method,
        result.time,
        result.configurations.len()
    );
}

#[test]
#[ignore]
fn cuda_scoped_routed_output_tunes_declared_candidates() {
    let Some(device) = native_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    if device.backend() != seismic::BackendName::Cuda {
        return;
    }
    let block = PackedBlock::new(&device, Experts::Packed);
    let (h, k, f, s) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
        PackedBlock::SHARED as u64,
    );
    let rows = [1usize, 3, 8];
    let inputs = rows
        .iter()
        .map(|rows| {
            let routing = PackedBlock::routing(*rows, 80 + *rows as u32);
            let (expert, shared) = block.routed.expand(&routing, bf16_round);
            let m = *rows as u64;
            (
                f32_tensor(&device, &[m, h], &routing.residual),
                bf16_tensor(&device, &[m, k, f], &expert),
                bf16_tensor(&device, &[m, s], &shared),
                i32_tensor(&device, &[m, k], &routing.routes),
                f32_tensor(&device, &[m, k], &routing.scores),
                f32_tensor(&device, &[m], &routing.coefficient),
                no_inject(&device, m),
                no_sources(&device, m, k),
            )
        })
        .collect::<Vec<_>>();
    let no_down_tier = no_tier(&block.expert_down);
    let no_norm = absent(&device);
    let points: Vec<_> = rows
        .iter()
        .zip(&inputs)
        .map(|(rows, input)| seismic::TuningPoint {
            label: format!("rows{rows}"),
            weight: 1.0,
            class: None,
            cost: 1.0,
            workload: seismic::WorkloadRotation::All,
            rotation: vec![routed_output::Args {
                residual: &input.0,
                inject: &input.6,
                expert_product: &input.1,
                shared_product: &input.2,
                routes: &input.3,
                sources: &input.7,
                scores: &input.4,
                coefficient: &input.5,
                expert_down: &block.expert_down,
                tier_down: &no_down_tier,
                shared_down: &block.shared_down,
                operand_norm: &no_norm,
                operand_epsilon: 0.0,
            }],
            initialize: None,
            written: Default::default(),
        })
        .collect();
    let search = seismic::Strategy::Search(seismic::SearchPlan {
        allowance: std::time::Duration::from_secs(600),

        settings: seismic::SearchSettings { error_rate: 0.05 },
        min_sample_seconds: 0.001,
        start: Vec::new(),
    });
    let statics = specialize(&[("H", h), ("K", k), ("F", f), ("S", s)], &[]);
    let result = routed_output::native_tune_with(
        &charges,
        routed_output::Elements {
            A: seismic::Element::bf16(),
            EDW: element(&device, "q5k"),
            SDW: element(&device, "q8g32s"),
            NW: seismic::Element::f32(),
        },
        &statics,
        points,
        tuning_requirement(),
        search,
    )
    .unwrap();
    assert!(matches!(
        &result.method,
        seismic::TuningMethod::Search {
            groups: 1,
            complete: true,
            ..
        }
    ));
    assert_eq!(result.rejections().count(), 0);
    println!(
        "routed_output CUDA BF16: choice {:?}, method {:?}, time {:?}, records {}",
        result.overall.launches,
        result.method,
        result.time,
        result.configurations.len()
    );
}

#[test]
fn native_grouped_prefill_matches_reference() {
    for device in seismic_native_tests::every_device() {
        native_grouped_prefill_matches_reference_on(&device, PackedBlock::new(&device, Experts::Packed), 0);
    }
}

/// NVFP4 experts in the grouped (prefill) expert GEMMs, and with per-expert
/// global scales on the gate and up weights in the decode expand and the
/// grouped GEMMs.
/// Metal 3 (`!SEISMIC_HAS_TENSOR_OPS`) admits `(TILE_M = 128, TILE_N = 64)`
/// whenever `TALL = 0, DOWN_TALL = 0` (e.g. all-NVFP4 `nvfp4g16a4@rows32`
/// routed experts on Qwen3.8-Flash-Next NVFP4). Both `routed_experts` and
/// `routed_experts_up` must compile without hitting `gemm_row_run`'s
/// `threads == TN * 2u` static_assert and match `TILE_M = 32` across both
/// low-occupancy (`live <= 8`) and 4-block coalesced (`span = 4`, 128-row)
/// tiles.
#[test]
fn metal_routed_experts_tile_m_128_nvfp4_matches_tile_m_32() {
    let Some(device) = seismic_native_tests::devices(&[seismic::BackendName::Metal]).into_iter().next() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (h, e, k, f, tile) = (256usize, 4usize, 2usize, 128usize, 32usize);
    let (gate, _) = packed_weight(&device, "nvfp4g16a4", &[e as u64, f as u64, h as u64], 801);
    let (up, _) = packed_weight(&device, "nvfp4g16a4", &[e as u64, f as u64, h as u64], 802);
    let (down, _) = packed_weight(&device, "nvfp4g16a4", &[e as u64, h as u64, f as u64], 803);
    let no_scale = f32_tensor(&device, &[0], &[]);
    let map = absent_map(&device);
    let step = absent_step(&device);

    let experts = grouped_projection(
        routed_experts::native_entry_with(routed_experts::Elements {
            A: seismic::Element::bf16(),
            EGW: gate.element(),
            EUW: up.element(),
            EDW: down.element(),
        }),
        vec![("H", h as u64), ("F", f as u64), ("T", tile as u64), ("GS", 0), ("US", 0), ("LB", 0)],
        0,
    );
    let experts_up = grouped_projection(
        routed_experts_up::native_entry_with(routed_experts_up::Elements {
            A: seismic::Element::bf16(),
            EUW: up.element(),
            EDW: down.element(),
        }),
        vec![("H", h as u64), ("F", f as u64), ("T", tile as u64), ("US", 0), ("RHT", 0)],
        0,
    );

    let tall_off = GroupedForm {
        params: vec![("TALL", 0), ("DOWN_TALL", 0)],
        quantized: false,
    };
    let m32 = [("TILE_M", 32), ("TILE_N", 64)];
    let m128 = [("TILE_M", 128), ("TILE_N", 64)];
    assert!(experts.admits(&device, Grouped { mapping: &m128, form: &tall_off }), "routed_experts admits (128, 64) for all-NVFP4");
    assert!(experts_up.admits(&device, Grouped { mapping: &m128, form: &tall_off }), "routed_experts_up admits (128, 64) for all-NVFP4");

    let k_exp_32 = experts.kernel(&device, Grouped { mapping: &m32, form: &tall_off });
    let k_exp_128 = experts.kernel(&device, Grouped { mapping: &m128, form: &tall_off });
    let k_up_32 = experts_up.kernel(&device, Grouped { mapping: &m32, form: &tall_off });
    let k_up_128 = experts_up.kernel(&device, Grouped { mapping: &m128, form: &tall_off });

    for rows in [4usize, 128usize] {
        let normalized_vals: Vec<f32> = (0..rows * h)
            .map(|i| (((i.wrapping_mul(37).wrapping_add(rows * 13)) % 101) as f32) * 0.01 - 0.5)
            .collect();
        // Route every token to experts 0 and 1 so 128 rows pack 4 consecutive
        // 32-row blocks per expert (exercising span = 4 coalescing).
        let routes: Vec<i32> = (0..rows).flat_map(|_| [0i32, 1i32]).collect();
        let blocks = group_blocks((rows * k) as u64, e as u64, tile as u64);
        let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);
        let (mut counts, mut order, mut inverse, mut table, mut used) = (
            fill(&[e as u64]),
            fill(&[blocks, tile as u64]),
            fill(&[rows as u64, k as u64]),
            fill(&[blocks]),
            fill(&[1]),
        );
        let grouped = i32_tensor(&device, &[1], &[rows as i32]);
        routed_group::native_for_device(&device, &default_group_specialization(&device, e as u64, k as u64))
            .unwrap()
            .call(&charges, routed_group::Args {
                first: &first_row(&device),
                rows: &grouped,
                routes: &i32_tensor(&device, &[rows as u64, k as u64], &routes),
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut table,
                used: &mut used,
            })
            .unwrap();
        let normalized = bf16_tensor(&device, &[rows as u64, h as u64], &normalized_vals);
        let positions = read_i32(&inverse);
        let extract = |raw: &[f32]| -> Vec<f32> {
            positions
                .iter()
                .flat_map(|&pos| {
                    let p = pos as usize;
                    raw[p * h..(p + 1) * h].iter().copied()
                })
                .collect()
        };

        let run_exp = |kernel: &seismic::NativeKernel<routed_experts::Entry>| {
            extract(&read_bf16(
                &kernel
                    .call(&charges, routed_experts::Args {
                        first: &first_row(&device),
                        rows: &grouped,
                        normalized: &normalized,
                        order: &order,
                        blocks: &table,
                        used: &used,
                        expert_gate: &gate,
                        expert_up: &up,
                        expert_down: &down,
                        map: &map,
                        step: &step,
                        records_gate: &gate,
                        records_up: &up,
                        records_down: &down,
                        gate_scale: &no_scale,
                        up_scale: &no_scale,
                        activation: 0,
                        glu_limit: &no_limit(&device),
                        chunk_div: &no_chunk_div(&device),
                    })
                    .unwrap()
                    .value,
            ))
        };
        let rht_off = i32_tensor(&device, &[0, 0], &[]);
        let run_up = |kernel: &seismic::NativeKernel<routed_experts_up::Entry>| {
            extract(&read_bf16(
                &kernel
                    .call(&charges, routed_experts_up::Args {
                        first: &first_row(&device),
                        rows: &grouped,
                        normalized: &normalized,
                        order: &order,
                        blocks: &table,
                        used: &used,
                        expert_up: &up,
                        expert_down: &down,
                        map: &map,
                        step: &step,
                        records_up: &up,
                        records_down: &down,
                        up_scale: &no_scale,
                        activation: 2,
                        chunk_div: &no_chunk_div(&device),
                        rht: &rht_off,
                        rht_seed: 0,
                        rht_layer: 0,
                    })
                    .unwrap()
                    .value,
            ))
        };

        assert_eq!(run_exp(&k_exp_128), run_exp(&k_exp_32), "routed_experts NVFP4 TILE_M=128 vs 32 at rows={rows}");
        assert_eq!(run_up(&k_up_128), run_up(&k_up_32), "routed_experts_up NVFP4 TILE_M=128 vs 32 at rows={rows}");
    }
}

/// Under bounded-window prompt streaming (`E = window_slots < X = widest`),
/// `routed_group` groups choices over all `X` experts in the layer so
/// `routed::write_ordinals` assigns ordinals up to `min(X, B) - 1`, even though
/// each window binds a `[E, ...]` scratch tier (`E < X`). Both `routed_experts`
/// (`iq3s` gate/up + `iq4xs` down, `PACK = 1`) and `routed_experts_up` (`q8g32s`
/// up/down, `PACK = 1, DOWN_PACK = 1`) must size `tables` by `min(max(E, X), B)`
/// so later windows' coefficient tables never overwrite adjacent `NativeGraph`
/// workspace buffers (`product`), matching unwindowed resident execution bit for bit.
#[test]
fn metal_windowed_routed_experts_packed_tables_match_unwindowed() {
    let Some(device) = seismic_native_tests::devices(&[seismic::BackendName::Metal]).into_iter().next() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (h, x_total, e_window, r_bank, k, f, tile, rows) =
        (256usize, 32usize, 5usize, 3usize, 4usize, 128usize, 32usize, 64usize);
    let blocks = group_blocks((rows * k) as u64, x_total as u64, tile as u64);

    // Deterministically cover all `x_total = 32` experts so `ordinal` reaches `31 >> E = 5`.
    let routes_vals: Vec<i32> = (0..rows * k).map(|i| ((i * 7 + i / k * 3) % x_total) as i32).collect();
    let normalized_vals: Vec<f32> = (0..rows * h)
        .map(|i| (((i.wrapping_mul(41).wrapping_add(17)) % 127) as f32) * 0.02 - 1.25)
        .collect();
    let routes = i32_tensor(&device, &[rows as u64, k as u64], &routes_vals);
    let normalized = bf16_tensor(&device, &[rows as u64, h as u64], &normalized_vals);
    let grouped_rows = i32_tensor(&device, &[1], &[rows as i32]);
    let first = first_row(&device);
    let no_scale = f32_tensor(&device, &[0], &[]);
    let limit = no_limit(&device);
    let cd = no_chunk_div(&device);
    let rht_off = i32_tensor(&device, &[0, 0], &[]);

    let rg_kernel =
        routed_group::native_for_device(&device, &default_group_specialization(&device, x_total as u64, k as u64))
            .unwrap();
    let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);
    let (mut counts, mut order, mut inverse, mut table, mut used) = (
        fill(&[x_total as u64]),
        fill(&[blocks, tile as u64]),
        fill(&[rows as u64, k as u64]),
        fill(&[blocks]),
        fill(&[1]),
    );
    rg_kernel
        .call(
            &charges,
            routed_group::Args {
                first: &first,
                rows: &grouped_rows,
                routes: &routes,
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut table,
                used: &mut used,
            },
        )
        .unwrap();
    let positions = read_i32(&inverse);
    let extract = |raw: &[f32]| -> Vec<u32> {
        positions
            .iter()
            .flat_map(|&pos| {
                let p = pos as usize;
                raw[p * h..(p + 1) * h].iter().map(|v| v.to_bits())
            })
            .collect()
    };

    let step_q = 19u64;
    let step_t = i32_tensor(
        &device,
        &[constants::STEP_WORDS],
        &streaming_words::step_words(step_q),
    );
    let cold_windows = (x_total - r_bank).div_ceil(e_window);
    let window_map = |w: usize, slice_start: usize, win_start: usize, win_end: usize| {
        let mut map_rows = vec![(-1i32, 0u64, 0u64); x_total];
        if w == 0 {
            for (b, item) in map_rows.iter_mut().enumerate().take(r_bank) {
                *item = (b as i32, step_q, step_q + 1);
            }
        }
        for (e, item) in map_rows.iter_mut().enumerate().take(win_end).skip(win_start) {
            *item = (-2 - (e - slice_start) as i32, step_q, step_q + 1);
        }
        i32_tensor(
            &device,
            &[x_total as u64, constants::MAP_WORDS],
            &streaming_words::map_words(&map_rows),
        )
    };

    let m32 = [("TILE_M", 32), ("TILE_N", 64)];

    // 1. `routed_experts` (`iq3s` gate/up + `iq4xs` down, `PACK = 1` / `INT8 = 1` expansion).
    {
        let (full_gate, _) = packed_weight(&device, "iq3s", &[x_total as u64, f as u64, h as u64], 911);
        let (full_up, _) = packed_weight(&device, "iq3s", &[x_total as u64, f as u64, h as u64], 912);
        let (full_down, _) = packed_weight(&device, "iq4xs", &[x_total as u64, h as u64, f as u64], 913);
        let experts = grouped_projection(
            routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: full_gate.element(),
                EUW: full_up.element(),
                EDW: full_down.element(),
            }),
            vec![("H", h as u64), ("F", f as u64), ("T", tile as u64), ("GS", 0), ("US", 0), ("LB", 0)],
            0,
        );
        let mut forms = vec![GroupedForm {
            params: vec![("TALL", 1), ("PACK", 1), ("DOWN_TALL", 0), ("DOWN_PACK", 0)],
            quantized: true,
        }];
        if device.forms_tensor_operations() {
            forms.push(GroupedForm {
                params: vec![("TALL", 1), ("INT8", 1), ("DOWN_TALL", 0), ("DOWN_INT8", 0)],
                quantized: true,
            });
        }
        for form in &forms {
            if !experts.admits(&device, Grouped { mapping: &m32, form }) {
                continue;
            }
            let kernel = experts.kernel(&device, Grouped { mapping: &m32, form });
            let resident_bits = extract(&read_bf16(
                &kernel
                    .call(
                        &charges,
                        routed_experts::Args {
                            first: &first,
                            rows: &grouped_rows,
                            normalized: &normalized,
                            order: &order,
                            blocks: &table,
                            used: &used,
                            expert_gate: &full_gate,
                            expert_up: &full_up,
                            expert_down: &full_down,
                            map: &absent_map(&device),
                            step: &absent_step(&device),
                            records_gate: &full_gate,
                            records_up: &full_up,
                            records_down: &full_down,
                            gate_scale: &no_scale,
                            up_scale: &no_scale,
                            activation: 0,
                            glu_limit: &limit,
                            chunk_div: &cd,
                        },
                    )
                    .unwrap()
                    .value,
            ));

            let mut graph = device.native_graph();
            let first_p = graph.port(seismic::Element::i32(), &[1]).unwrap();
            let rows_p = graph.port(seismic::Element::i32(), &[1]).unwrap();
            let routes_p = graph.port(seismic::Element::i32(), &[rows as u64, k as u64]).unwrap();
            let norm_p = graph.port(seismic::Element::bf16(), &[rows as u64, h as u64]).unwrap();
            let mut counts_p = graph.port(seismic::Element::i32(), &[x_total as u64]).unwrap();
            let mut inverse_p = graph.port(seismic::Element::i32(), &[rows as u64, k as u64]).unwrap();
            let eg_p = graph.port(full_gate.element(), &[e_window as u64, f as u64, h as u64]).unwrap();
            let eu_p = graph.port(full_up.element(), &[e_window as u64, f as u64, h as u64]).unwrap();
            let ed_p = graph.port(full_down.element(), &[e_window as u64, h as u64, f as u64]).unwrap();
            let rg_p = graph.port(full_gate.element(), &[r_bank as u64, f as u64, h as u64]).unwrap();
            let ru_p = graph.port(full_up.element(), &[r_bank as u64, f as u64, h as u64]).unwrap();
            let rd_p = graph.port(full_down.element(), &[r_bank as u64, h as u64, f as u64]).unwrap();
            let map_p = graph.port(seismic::Element::i32(), &[x_total as u64, constants::MAP_WORDS]).unwrap();
            let step_p = graph.port(seismic::Element::i32(), &[constants::STEP_WORDS]).unwrap();
            let scale_p = graph.port(seismic::Element::f32(), &[0]).unwrap();
            let limit_p = graph.port(seismic::Element::i32(), &[0, 0]).unwrap();
            let cd_p = graph.port(seismic::Element::i32(), &[0, 1]).unwrap();
            let out_p = graph.port(seismic::Element::bf16(), &[blocks, tile as u64, h as u64]).unwrap();

            let gdims = [
                ("M", rows as u64),
                ("E", x_total as u64),
                ("K", k as u64),
                ("B", blocks),
                ("T", tile as u64),
            ];
            let mut order_l = graph.local_for(&rg_kernel, "order", &gdims).unwrap();
            let mut blocks_l = graph.local_for(&rg_kernel, "blocks", &gdims).unwrap();
            let mut used_l = graph.local_for(&rg_kernel, "used", &gdims).unwrap();
            graph
                .enqueue(
                    &rg_kernel,
                    routed_group::WorkflowArgs {
                        first: first_p.tensor().into(),
                        rows: rows_p.tensor().into(),
                        routes: routes_p.tensor().into(),
                        counts: counts_p.tensor_mut().into(),
                        order: order_l.tensor_mut().into(),
                        inverse: inverse_p.tensor_mut().into(),
                        blocks: blocks_l.tensor_mut().into(),
                        used: used_l.tensor_mut().into(),
                    },
                )
                .unwrap();
            let exp_val = graph
                .enqueue(
                    &kernel,
                    routed_experts::WorkflowArgs {
                        first: first_p.tensor().into(),
                        rows: rows_p.tensor().into(),
                        normalized: norm_p.tensor().into(),
                        order: order_l.tensor().into(),
                        blocks: blocks_l.tensor().into(),
                        used: used_l.tensor().into(),
                        expert_gate: eg_p.tensor().into(),
                        expert_up: eu_p.tensor().into(),
                        expert_down: ed_p.tensor().into(),
                        map: map_p.tensor().into(),
                        step: step_p.tensor().into(),
                        records_gate: rg_p.tensor().into(),
                        records_up: ru_p.tensor().into(),
                        records_down: rd_p.tensor().into(),
                        activation: 0i32.into(),
                        gate_scale: scale_p.tensor().into(),
                        up_scale: scale_p.tensor().into(),
                        glu_limit: limit_p.tensor().into(),
                        chunk_div: cd_p.tensor().into(),
                    },
                )
                .unwrap()
                .value;
            graph.store(&exp_val, &out_p).unwrap();
            let plan = graph.seal().unwrap();
            let mut slot = plan.new_slot(&charges).unwrap();
            let out_tensor = seismic::Tensor::zeros(
                &charges,
                seismic::Element::bf16(),
                &[blocks, tile as u64, h as u64],
            )
            .unwrap();
            let rec_g = full_gate.slice_leading(0, r_bank as u64).unwrap();
            let rec_u = full_up.slice_leading(0, r_bank as u64).unwrap();
            let rec_d = full_down.slice_leading(0, r_bank as u64).unwrap();

            for w in 0..cold_windows {
                let win_start = r_bank + w * e_window;
                let win_end = (win_start + e_window).min(x_total);
                let slice_start = win_start.min(x_total - e_window);
                let tier_g = full_gate.slice_leading(slice_start as u64, (slice_start + e_window) as u64).unwrap();
                let tier_u = full_up.slice_leading(slice_start as u64, (slice_start + e_window) as u64).unwrap();
                let tier_d = full_down.slice_leading(slice_start as u64, (slice_start + e_window) as u64).unwrap();
                let map_t = window_map(w, slice_start, win_start, win_end);

                let mut bindings = plan.bindings();
                bindings.set(&charges, &first_p, &first).unwrap();
                bindings.set(&charges, &rows_p, &grouped_rows).unwrap();
                bindings.set(&charges, &routes_p, &routes).unwrap();
                bindings.set(&charges, &norm_p, &normalized).unwrap();
                bindings.set(&charges, &counts_p, &counts).unwrap();
                bindings.set(&charges, &inverse_p, &inverse).unwrap();
                bindings.set(&charges, &eg_p, &tier_g).unwrap();
                bindings.set(&charges, &eu_p, &tier_u).unwrap();
                bindings.set(&charges, &ed_p, &tier_d).unwrap();
                bindings.set(&charges, &rg_p, &rec_g).unwrap();
                bindings.set(&charges, &ru_p, &rec_u).unwrap();
                bindings.set(&charges, &rd_p, &rec_d).unwrap();
                bindings.set(&charges, &map_p, &map_t).unwrap();
                bindings.set(&charges, &step_p, &step_t).unwrap();
                bindings.set(&charges, &scale_p, &no_scale).unwrap();
                bindings.set(&charges, &limit_p, &limit).unwrap();
                bindings.set(&charges, &cd_p, &cd).unwrap();
                bindings.set(&charges, &out_p, &out_tensor).unwrap();

                let (_, completion) = slot
                    .attach(bindings, plan.new_outputs(&charges).unwrap())
                    .unwrap()
                    .submit()
                    .unwrap();
                completion.wait().unwrap();
            }
            let windowed_bits = extract(&read_bf16(&out_tensor));
            assert_eq!(
                windowed_bits, resident_bits,
                "windowed routed_experts {:?} with E={e_window} < X={x_total} must match unwindowed bit for bit",
                form.params
            );
        }
    }

    // 2. `routed_experts_up` (`q8g32s` up/down, `PACK = 1, DOWN_PACK = 1`).
    {
        let (full_up, _) = packed_weight(&device, "q8g32s", &[x_total as u64, f as u64, h as u64], 921);
        let (full_down, _) = packed_weight(&device, "q8g32s", &[x_total as u64, h as u64, f as u64], 922);
        let experts_up = grouped_projection(
            routed_experts_up::native_entry_with(routed_experts_up::Elements {
                A: seismic::Element::bf16(),
                EUW: full_up.element(),
                EDW: full_down.element(),
            }),
            vec![("H", h as u64), ("F", f as u64), ("T", tile as u64), ("US", 0), ("RHT", 0)],
            0,
        );
        let mut forms = vec![GroupedForm {
            params: vec![("TALL", 1), ("PACK", 1), ("DOWN_TALL", 1), ("DOWN_PACK", 1)],
            quantized: true,
        }];
        if device.forms_tensor_operations() {
            forms.push(GroupedForm {
                params: vec![("TALL", 1), ("INT8", 1), ("DOWN_TALL", 1), ("DOWN_INT8", 1)],
                quantized: true,
            });
        }
        let m32_128 = [("TILE_M", 32), ("TILE_N", 128)];
        for form in &forms {
            if !experts_up.admits(&device, Grouped { mapping: &m32_128, form }) {
                continue;
            }
            let kernel = experts_up.kernel(&device, Grouped { mapping: &m32_128, form });
            let resident_bits = extract(&read_bf16(
                &kernel
                    .call(
                        &charges,
                        routed_experts_up::Args {
                            first: &first,
                            rows: &grouped_rows,
                            normalized: &normalized,
                            order: &order,
                            blocks: &table,
                            used: &used,
                            expert_up: &full_up,
                            expert_down: &full_down,
                            map: &absent_map(&device),
                            step: &absent_step(&device),
                            records_up: &full_up,
                            records_down: &full_down,
                            up_scale: &no_scale,
                            activation: 0,
                            chunk_div: &cd,
                            rht: &rht_off,
                            rht_seed: 0,
                            rht_layer: 0,
                        },
                    )
                    .unwrap()
                    .value,
            ));

            let mut graph = device.native_graph();
            let first_p = graph.port(seismic::Element::i32(), &[1]).unwrap();
            let rows_p = graph.port(seismic::Element::i32(), &[1]).unwrap();
            let routes_p = graph.port(seismic::Element::i32(), &[rows as u64, k as u64]).unwrap();
            let norm_p = graph.port(seismic::Element::bf16(), &[rows as u64, h as u64]).unwrap();
            let mut counts_p = graph.port(seismic::Element::i32(), &[x_total as u64]).unwrap();
            let mut inverse_p = graph.port(seismic::Element::i32(), &[rows as u64, k as u64]).unwrap();
            let eu_p = graph.port(full_up.element(), &[e_window as u64, f as u64, h as u64]).unwrap();
            let ed_p = graph.port(full_down.element(), &[e_window as u64, h as u64, f as u64]).unwrap();
            let ru_p = graph.port(full_up.element(), &[r_bank as u64, f as u64, h as u64]).unwrap();
            let rd_p = graph.port(full_down.element(), &[r_bank as u64, h as u64, f as u64]).unwrap();
            let map_p = graph.port(seismic::Element::i32(), &[x_total as u64, constants::MAP_WORDS]).unwrap();
            let step_p = graph.port(seismic::Element::i32(), &[constants::STEP_WORDS]).unwrap();
            let scale_p = graph.port(seismic::Element::f32(), &[0]).unwrap();
            let cd_p = graph.port(seismic::Element::i32(), &[0, 1]).unwrap();
            let rht_p = graph.port(seismic::Element::i32(), &[0, 0]).unwrap();
            let out_p = graph.port(seismic::Element::bf16(), &[blocks, tile as u64, h as u64]).unwrap();

            let gdims = [
                ("M", rows as u64),
                ("E", x_total as u64),
                ("K", k as u64),
                ("B", blocks),
                ("T", tile as u64),
            ];
            let mut order_l = graph.local_for(&rg_kernel, "order", &gdims).unwrap();
            let mut blocks_l = graph.local_for(&rg_kernel, "blocks", &gdims).unwrap();
            let mut used_l = graph.local_for(&rg_kernel, "used", &gdims).unwrap();
            graph
                .enqueue(
                    &rg_kernel,
                    routed_group::WorkflowArgs {
                        first: first_p.tensor().into(),
                        rows: rows_p.tensor().into(),
                        routes: routes_p.tensor().into(),
                        counts: counts_p.tensor_mut().into(),
                        order: order_l.tensor_mut().into(),
                        inverse: inverse_p.tensor_mut().into(),
                        blocks: blocks_l.tensor_mut().into(),
                        used: used_l.tensor_mut().into(),
                    },
                )
                .unwrap();
            let exp_val = graph
                .enqueue(
                    &kernel,
                    routed_experts_up::WorkflowArgs {
                        first: first_p.tensor().into(),
                        rows: rows_p.tensor().into(),
                        normalized: norm_p.tensor().into(),
                        order: order_l.tensor().into(),
                        blocks: blocks_l.tensor().into(),
                        used: used_l.tensor().into(),
                        expert_up: eu_p.tensor().into(),
                        expert_down: ed_p.tensor().into(),
                        map: map_p.tensor().into(),
                        step: step_p.tensor().into(),
                        records_up: ru_p.tensor().into(),
                        records_down: rd_p.tensor().into(),
                        up_scale: scale_p.tensor().into(),
                        activation: 0i32.into(),
                        chunk_div: cd_p.tensor().into(),
                        rht: rht_p.tensor().into(),
                        rht_seed: 0u64.into(),
                        rht_layer: 0u32.into(),
                    },
                )
                .unwrap()
                .value;
            graph.store(&exp_val, &out_p).unwrap();
            let plan = graph.seal().unwrap();
            let mut slot = plan.new_slot(&charges).unwrap();
            let out_tensor = seismic::Tensor::zeros(
                &charges,
                seismic::Element::bf16(),
                &[blocks, tile as u64, h as u64],
            )
            .unwrap();
            let rec_u = full_up.slice_leading(0, r_bank as u64).unwrap();
            let rec_d = full_down.slice_leading(0, r_bank as u64).unwrap();

            for w in 0..cold_windows {
                let win_start = r_bank + w * e_window;
                let win_end = (win_start + e_window).min(x_total);
                let slice_start = win_start.min(x_total - e_window);
                let tier_u = full_up.slice_leading(slice_start as u64, (slice_start + e_window) as u64).unwrap();
                let tier_d = full_down.slice_leading(slice_start as u64, (slice_start + e_window) as u64).unwrap();
                let map_t = window_map(w, slice_start, win_start, win_end);

                let mut bindings = plan.bindings();
                bindings.set(&charges, &first_p, &first).unwrap();
                bindings.set(&charges, &rows_p, &grouped_rows).unwrap();
                bindings.set(&charges, &routes_p, &routes).unwrap();
                bindings.set(&charges, &norm_p, &normalized).unwrap();
                bindings.set(&charges, &counts_p, &counts).unwrap();
                bindings.set(&charges, &inverse_p, &inverse).unwrap();
                bindings.set(&charges, &eu_p, &tier_u).unwrap();
                bindings.set(&charges, &ed_p, &tier_d).unwrap();
                bindings.set(&charges, &ru_p, &rec_u).unwrap();
                bindings.set(&charges, &rd_p, &rec_d).unwrap();
                bindings.set(&charges, &map_p, &map_t).unwrap();
                bindings.set(&charges, &step_p, &step_t).unwrap();
                bindings.set(&charges, &scale_p, &no_scale).unwrap();
                bindings.set(&charges, &cd_p, &cd).unwrap();
                bindings.set(&charges, &rht_p, &rht_off).unwrap();
                bindings.set(&charges, &out_p, &out_tensor).unwrap();

                let (_, completion) = slot
                    .attach(bindings, plan.new_outputs(&charges).unwrap())
                    .unwrap()
                    .submit()
                    .unwrap();
                completion.wait().unwrap();
            }
            let windowed_bits = extract(&read_bf16(&out_tensor));
            assert_eq!(
                windowed_bits, resident_bits,
                "windowed routed_experts_up {:?} with E={e_window} < X={x_total} must match unwindowed bit for bit",
                form.params
            );
        }
    }
}

#[test]
fn native_routed_experts_match_reference_with_nvfp4_experts() {
    for device in seismic_native_tests::every_device() {
        for experts in [Experts::Fp4, Experts::Fp4A4] {
            native_decode_expand_and_output_match_reference_rows(
                &device,
                PackedBlock::new(&device, experts).scaled(),
                false,
                &[1, 3, 8],
                decode_mappings(&device),
            );
            for block in [
                PackedBlock::new(&device, experts),
                PackedBlock::new(&device, experts).scaled(),
            ] {
                native_grouped_prefill_matches_reference_on(&device, block, 0);
            }
        }
    }
}

#[test]
fn native_routed_experts_nvfp4_grouped_tile_128x64_matches_reference() {
    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Metal {
            continue;
        }
        let block = PackedBlock::new(&device, Experts::Fp4A4).scaled();
        let (h, f) = (PackedBlock::HIDDEN as u64, block.routed.features as u64);
        let pass = grouped_projection(
            routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: block.expert_gate.element(),
                EUW: block.expert_up.element(),
                EDW: block.expert_down.element(),
            }),
            [[("H", h), ("F", f), ("T", 32)].as_slice(), &block.routed.expansion_statics(), &[("LB", 0)]].concat(),
            0,
        );
        let mapping = [("TILE_M", 128), ("TILE_N", 64)];
        let form = GroupedForm {
            params: vec![
                ("TALL", 0),
                ("DOWN_TALL", 0),
                ("PACK", 0),
                ("DOWN_PACK", 0),
                ("INT8", 0),
                ("DOWN_INT8", 0),
            ],
            quantized: false,
        };
        let case_128 = Grouped { mapping: &mapping, form: &form };
        assert!(pass.admits(&device, case_128), "Metal routed_experts admits TILE_M=128, TILE_N=64");
        let kernel_128 = pass.kernel(&device, case_128);
        let mapping_32 = [("TILE_M", 32), ("TILE_N", 64)];
        let kernel_32 = pass.kernel(&device, Grouped { mapping: &mapping_32, form: &form });
        let charges = seismic::Charges::tally(&device);
        let routing = PackedBlock::routing(160, 128);
        let (scales, map) = (block.routed.expansion_scales(&device), [absent_map(&device), absent_step(&device)]);
        let run = |kernel: &seismic::NativeKernel<routed_experts::Entry>| {
            let gp = GroupedPass::new(&device, &routing, 0..160, 0, 160);
            gp.rows(&kernel.call(&charges, gp.args(&block, &map, &scales)).unwrap().value)
        };
        assert_eq!(run(&kernel_128), run(&kernel_32), "TILE_M=128, TILE_N=64 matches TILE_M=32, TILE_N=64");
    }
}

/// The grouped tables and expert pass of rows `rows` of `routing` (its
/// normalized rows and routes) placed from row `at` in a graph sealed at
/// `capacity` rows, the other rows zero and routed to the first experts.
struct GroupedPass {
    first: seismic::Tensor,
    grouped: seismic::Tensor,
    normalized: seismic::Tensor,
    order: seismic::Tensor,
    inverse: seismic::Tensor,
    table: seismic::Tensor,
    used: seismic::Tensor,
    glu_limit: seismic::Tensor,
    chunk_div: seismic::Tensor,
}

impl GroupedPass {
    fn new(device: &seismic::Device, routing: &Routing, rows: std::ops::Range<usize>, at: usize, capacity: usize) -> Self {
        let charges = seismic::Charges::tally(device);
        let (h, e, k) = (PackedBlock::HIDDEN, PackedBlock::EXPERTS, PackedBlock::CHOICES);
        let blocks = group_blocks((capacity * k) as u64, e.min(capacity * k) as u64, 32);
        let mut normalized = vec![0.0; capacity * h];
        normalized[at * h..(at + rows.len()) * h].copy_from_slice(&routing.normalized[rows.start * h..rows.end * h]);
        let mut routes = (0..capacity * k).map(|flat| (flat % k) as i32).collect::<Vec<_>>();
        routes[at * k..(at + rows.len()) * k].copy_from_slice(&routing.routes[rows.start * k..rows.end * k]);
        let fill = |shape: &[u64]| i32_tensor(device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);
        let (capacity, k64) = (capacity as u64, k as u64);
        let mut pass = Self {
            first: i32_tensor(device, &[1], &[at as i32]),
            grouped: i32_tensor(device, &[1], &[rows.len() as i32]),
            normalized: bf16_tensor(device, &[capacity, h as u64], &normalized),
            order: fill(&[blocks, 32]),
            inverse: fill(&[capacity, k64]),
            table: fill(&[blocks]),
            used: fill(&[1]),
            glu_limit: no_limit(device),
            chunk_div: no_chunk_div(device),
        };
        declared::prepared(device, &routed_group::native_entry(), &default_group_specialization(device, e as u64, k64))
            .unwrap()
            .call(&charges, routed_group::Args {
                first: &pass.first,
                rows: &pass.grouped,
                routes: &i32_tensor(device, &[capacity, k64], &routes),
                counts: &mut fill(&[e as u64]),
                order: &mut pass.order,
                inverse: &mut pass.inverse,
                blocks: &mut pass.table,
                used: &mut pass.used,
            })
            .unwrap();
        pass
    }

    fn args<'a>(&'a self, block: &'a PackedBlock, map: &'a [seismic::Tensor; 2], scales: &'a [seismic::Tensor; 2]) -> routed_experts::Args<'a> {
        routed_experts::Args {
            first: &self.first,
            rows: &self.grouped,
            normalized: &self.normalized,
            order: &self.order,
            blocks: &self.table,
            used: &self.used,
            expert_gate: &block.expert_gate,
            expert_up: &block.expert_up,
            expert_down: &block.expert_down,
            map: &map[0],
            step: &map[1],
            records_gate: &block.expert_gate,
            records_up: &block.expert_up,
            records_down: &block.expert_down,
            activation: 0,
            glu_limit: &self.glu_limit,
            chunk_div: &self.chunk_div,
            gate_scale: &scales[0],
            up_scale: &scales[1],
        }
    }

    /// The bits of each grouped (row, choice)'s expert output row.
    fn rows(&self, output: &seismic::Tensor) -> Vec<u32> {
        let (h, k) = (PackedBlock::HIDDEN, PackedBlock::CHOICES);
        let (at, rows) = (read_i32(&self.first)[0] as usize, read_i32(&self.grouped)[0] as usize);
        let values = read_bf16(output);
        read_i32(&self.inverse)[at * k..(at + rows) * k]
            .iter()
            .flat_map(|position| values[*position as usize * h..(*position as usize + 1) * h].iter().map(|value| value.to_bits()))
            .collect()
    }
}

/// A form of a grouped projection (`routed_experts`, `routed_combine`): the
/// parameters that select it over its declaration's defaults (none: the
/// default form), and whether it quantizes a GEMM's operand rows, which
/// holds its results to the tuner's output-norm guard ([`assert_arithmetic`]).
#[derive(Clone, Debug, Default)]
struct GroupedForm {
    params: Vec<(&'static str, u64)>,
    quantized: bool,
}

/// The grouped projections' forms on `device` beside their defaults, as
/// (`routed_experts`', `routed_combine`'s), each of one GEMM with the other
/// at its default. Metal: the expansion's (`TALL`, `INT8`, `PACK`), then the
/// down GEMM's (`DOWN_TALL`, `DOWN_INT8`, `DOWN_PACK`), dense's forms: the
/// staged tiles against the tall default, INT8 and PACK each on the tall
/// tiles. CUDA and the CPU: INT8, which takes both GEMMs.
fn grouped_forms(device: &seismic::Device) -> Vec<[GroupedForm; 2]> {
    fn form(params: &[(&'static str, u64)], quantized: bool) -> GroupedForm {
        GroupedForm {
            params: params.to_vec(),
            quantized,
        }
    }
    match device.backend() {
        seismic::BackendName::Metal => [("TALL", "INT8", "PACK"), ("DOWN_TALL", "DOWN_INT8", "DOWN_PACK")]
            .into_iter()
            .flat_map(|(tall, int8, pack)| {
                let mut forms = vec![[form(&[(tall, 0)], false), form(&[(tall, 0)], false)]];
                if device.forms_tensor_operations() {
                    forms.push([form(&[(tall, 1), (int8, 1)], true), form(&[(int8, 1)], true)]);
                }
                forms.push([form(&[(tall, 1), (pack, 1)], true), form(&[(pack, 1)], true)]);
                forms
            })
            .collect(),
        seismic::BackendName::Cuda | seismic::BackendName::Cpu => {
            vec![[form(&[("INT8", 1)], true), form(&[("INT8", 1)], true)]]
        }
        seismic::BackendName::Vulkan => Vec::new(),
    }
}

/// A grouped projection's configuration: a mapping and a form.
#[derive(Clone, Copy)]
struct Grouped<'a> {
    mapping: &'a [(&'static str, u64)],
    form: &'a GroupedForm,
}

/// Grouped projection `entry` under the specialization each configuration
/// gives it on a device ([`Mapped`]): the statics of `statics` its native
/// declares (the block rows `T` Metal's alone), the configuration's mapping
/// and form, CUDA's operand path `operand`, the rest at their declared
/// defaults.
fn grouped_projection<E: seismic::Entry>(
    entry: seismic::BoundEntry<E>,
    statics: Vec<(&'static str, u64)>,
    operand: u64,
) -> Mapped<E, impl for<'a, 'b> Fn(&'a seismic::Device, Grouped<'b>) -> seismic::NativeSpecialization> {
    Mapped::new(entry, move |device: &seismic::Device, configuration: Grouped<'_>| {
        let implementation = seismic::generated::native_implementation::<E>(device)
            .unwrap()
            .unwrap();
        let statics = statics
            .iter()
            .copied()
            .filter(|(name, _)| implementation.statics.iter().any(|declared| declared == name))
            .collect::<Vec<_>>();
        let operand = (device.backend() == seismic::BackendName::Cuda).then_some(("OPERAND", operand));
        let params = configuration
            .mapping
            .iter()
            .copied()
            .chain(operand)
            .chain(configuration.form.params.iter().copied())
            .collect::<Vec<_>>();
        specialization_on(device, &statics, &params)
    })
}

/// The grouped expert pass of the packed block's experts in its default form
/// (CUDA's operand path 0), at each of `device`'s grouped mappings its
/// declaration admits.
fn grouped_experts(
    device: &seismic::Device,
    block: &PackedBlock,
) -> Vec<(Vec<(&'static str, u64)>, seismic::NativeKernel<routed_experts::Entry>)> {
    let (h, f) = (PackedBlock::HIDDEN as u64, block.routed.features as u64);
    let pass = grouped_projection(
        routed_experts::native_entry_with(routed_experts::Elements {
            A: seismic::Element::bf16(),
            EGW: block.expert_gate.element(),
            EUW: block.expert_up.element(),
            EDW: block.expert_down.element(),
        }),
        [[("H", h), ("F", f), ("T", 32)].as_slice(), &block.routed.expansion_statics(), &[("LB", 0), ("CD", 1)]].concat(),
        0,
    );
    let form = GroupedForm::default();
    mapped::admitted("routed_experts", grouped_mappings(device), |mapping| pass.admits(device, Grouped { mapping, form: &form }))
        .into_iter()
        .map(|mapping| {
            let kernel = pass.kernel(device, Grouped { mapping: &mapping, form: &form });
            (mapping, kernel)
        })
        .collect()
}

/// A graph sealed at 16,384 rows passes only the blocks its rows fill, and a
/// row's output is the same bits whatever the capacity and whichever rows
/// share its pass: four 512-row chunks passed together at that capacity
/// give each row the bits of its own chunk's 512-row pass.
#[test]
fn native_merged_expert_pass_keeps_each_chunks_bits_at_any_capacity() {
    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let block = PackedBlock::new(&device, Experts::Packed);
        let routing = PackedBlock::routing(2048, 77);
        let (scales, map) = (block.routed.expansion_scales(&device), [absent_map(&device), absent_step(&device)]);
        for (mapping, experts) in grouped_experts(&device, &block) {
            let run = |pass: &GroupedPass| pass.rows(&experts.call(&charges, pass.args(&block, &map, &scales)).unwrap().value);
            let chunks = (0..4)
                .map(|chunk| run(&GroupedPass::new(&device, &routing, chunk * 512..(chunk + 1) * 512, 0, 512)))
                .collect::<Vec<_>>();
            let label = format!("{:?} {mapping:?}", device.backend());
            assert_eq!(
                run(&GroupedPass::new(&device, &routing, 0..512, 0, 16_384)),
                chunks[0],
                "{label}: 512 rows at capacity 16,384"
            );
            assert_eq!(
                run(&GroupedPass::new(&device, &routing, 0..2048, 0, 16_384)),
                chunks.concat(),
                "{label}: four chunks merged at capacity 16,384"
            );
            // A pass over a row range from a first row (a merge set's) gives
            // its rows the bits they have passed alone.
            assert_eq!(
                run(&GroupedPass::new(&device, &routing, 1024..2048, 1536, 16_384)),
                chunks[2..].concat(),
                "{label}: two chunks from row 1,536 at capacity 16,384"
            );
        }
    }
}

/// A row's expert outputs are the same bits alone in its tiles, sharing them
/// with one other row, and as the last row of full tiles: 32 rows routed to
/// the same experts, the last one passed alone, with its neighbour and with
/// all 32.
#[test]
fn native_expert_row_keeps_its_bits_at_any_tile_occupancy() {
    let (h, k) = (PackedBlock::HIDDEN, PackedBlock::CHOICES);
    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let block = PackedBlock::new(&device, Experts::Packed);
        let mut routing = PackedBlock::routing(32, 79);
        routing.routes = routing.routes[..k].repeat(32);
        let (scales, map) = (block.routed.expansion_scales(&device), [absent_map(&device), absent_step(&device)]);
        for (mapping, experts) in grouped_experts(&device, &block) {
            let last = |rows: std::ops::Range<usize>| {
                let pass = GroupedPass::new(&device, &routing, rows, 0, 32);
                let bits = pass.rows(&experts.call(&charges, pass.args(&block, &map, &scales)).unwrap().value);
                bits[bits.len() - k * h..].to_vec()
            };
            let alone = last(31..32);
            let label = format!("{:?} {mapping:?}", device.backend());
            assert_eq!(last(30..32), alone, "{label}: in 2-row tiles");
            assert_eq!(last(0..32), alone, "{label}: in full tiles");
        }
    }
}

/// IQ4_NL single-block experts (iq4g32s) in the decode expand and output
/// and the grouped (prefill) expert GEMMs.
#[test]
fn native_routed_experts_match_reference_with_iq4_block_experts() {
    for device in seismic_native_tests::every_device() {
        native_decode_expand_and_output_match_reference_rows(
            &device,
            PackedBlock::new(&device, Experts::Iq4Blocks),
            false,
            &[1, 3, 8],
            decode_mappings(&device),
        );
        native_grouped_prefill_matches_reference_on(
            &device,
            PackedBlock::new(&device, Experts::Iq4Blocks),
            0,
        );
    }
}

/// Q2_K experts in the grouped (prefill) expert GEMMs: on Metal the packed
/// GEMM of gate and up weights whose runs each fold a min term.
#[test]
fn native_grouped_prefill_matches_reference_with_q2k_experts() {
    for device in seismic_native_tests::every_device() {
        native_grouped_prefill_matches_reference_on(&device, PackedBlock::new(&device, Experts::Q2), 0);
    }
}

/// Q2_K experts in the ungated grouped expert pass (`routed_experts_up`,
/// relu^2): on Metal its packed GEMMs, over up weights whose two runs a
/// block each fold a min term and q3k down weights, are the packed
/// reference's (`packed`) of each block's expert: the up sums', relu^2 of
/// them rounded to bf16 (each product within what the up sums' budgets
/// leave it), then the down sums' over those products, rounded to bf16.
#[test]
fn metal_packed_experts_up_agrees_with_the_default_form_with_q2k_experts() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let block = PackedBlock::new(&device, Experts::Q2);
    let (h, e, k, f) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::EXPERTS as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
    );
    let tile = 32u64;
    let experts = grouped_projection(
        routed_experts_up::native_entry_with(routed_experts_up::Elements {
            A: seismic::Element::bf16(),
            EUW: block.expert_up.element(),
            EDW: block.expert_down.element(),
        }),
        [[("H", h), ("F", f), ("T", tile), ("CD", 1), ("RHT", 0)].as_slice(), &block.routed.expansion_statics()].concat(),
        0,
    );
    let mappings = grouped_mappings(&device);
    let default = GroupedForm::default();
    let packed = GroupedForm {
        params: vec![("TALL", 1), ("PACK", 1), ("DOWN_TALL", 1), ("DOWN_PACK", 1)],
        quantized: true,
    };
    let at = |form| Grouped {
        mapping: mappings[0].as_slice(),
        form,
    };
    assert!(experts.admits(&device, at(&packed)), "routed_experts_up takes PACK over q2k up and q3k down weights");
    let [_, up_scale] = block.routed.expansion_scales(&device);
    // Past 64 rows, where the forms apply; 200 leaves a partial tile.
    for rows in [80usize, 200] {
        let routing = PackedBlock::routing(rows, 190 + rows as u32);
        let m = rows as u64;
        let blocks = group_blocks(m * k, e, tile);
        let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);
        let (mut counts, mut order, mut inverse, mut table, mut used) =
            (fill(&[e]), fill(&[blocks, tile]), fill(&[m, k]), fill(&[blocks]), fill(&[1]));
        let grouped = i32_tensor(&device, &[1], &[m as i32]);
        routed_group::native_for_device(&device, &default_group_specialization(&device, e, k))
            .unwrap()
            .call(&charges, routed_group::Args {
                first: &first_row(&device),
                rows: &grouped,
                routes: &i32_tensor(&device, &[m, k], &routing.routes),
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut table,
                used: &mut used,
            })
            .unwrap();
        let normalized = bf16_tensor(&device, &[m, h], &routing.normalized);
        // Each choice's output row, at its grouped position.
        let positions = read_i32(&inverse);
        let rht_off = i32_tensor(&device, &[0, 0], &[]);
        let output = |form| {
            read_bf16(
                &experts
                    .kernel(&device, at(form))
                    .call(&charges, routed_experts_up::Args {
                        first: &first_row(&device),
                        rows: &grouped,
                        normalized: &normalized,
                        order: &order,
                        blocks: &table,
                        used: &used,
                        expert_up: &block.expert_up,
                        expert_down: &block.expert_down,
                        map: &absent_map(&device),
                        step: &absent_step(&device),
                        records_up: &block.expert_up,
                        records_down: &block.expert_down,
                        up_scale: &up_scale,
                        activation: 2,
                        chunk_div: &no_chunk_div(&device),
                        rht: &rht_off,
                        rht_seed: 0,
                        rht_layer: 0,
                    })
                    .unwrap()
                    .value,
            )
        };
        // Each block's tokens at their positions (padding zero), through the
        // packed reference of its expert's up and down weights.
        let (order, table, used) = (read_i32(&order), read_i32(&table), read_i32(&used)[0] as usize);
        let (h, f, tile) = (h as usize, f as usize, tile as usize);
        let up_operand = packed::Packed::of(block.expert_up.element().metal_packing().unwrap(), 1);
        let down_operand = packed::Packed::of(block.expert_down.element().metal_packing().unwrap(), 1);
        let actual = output(&packed);
        let reference = output(&default);
        let mut worst = 0f64;
        for b in 0..used {
            let expert = table[b] as usize;
            let sources = &order[b * tile..(b + 1) * tile];
            let rows_host = &routing.normalized;
            let x = sources
                .iter()
                .flat_map(|&row| (0..h).map(move |c| if row < 0 { 0.0 } else { bf16_round(rows_host[row as usize * h + c]) }))
                .collect::<Vec<_>>();
            let up = packed::reference(
                up_operand,
                h,
                &x,
                &[],
                &block.routed.expert_up[expert * f * h..(expert + 1) * f * h],
                None,
            );
            // Each product as the down GEMM reads it: bf16(relu(bf16(u))^2),
            // monotone in u, over the up sum's interval (padding zero).
            let product = |u: f64| {
                let r = bf16_round(u as f32).max(0.0);
                f64::from(bf16_round(r * r))
            };
            let (products, slack): (Vec<f32>, Vec<f64>) = (0..tile * f)
                .map(|i| {
                    if sources[i / f] < 0 {
                        return (0.0, 0.0);
                    }
                    let (lo, hi) = (product(up.expected[i] - up.budget[i]), product(up.expected[i] + up.budget[i]));
                    if lo == hi { (lo as f32, 0.0) } else { ((0.5 * (lo + hi)) as f32, 0.5 * (hi - lo)) }
                })
                .unzip();
            let down = packed::reference(
                down_operand,
                f,
                &products,
                &slack,
                &block.routed.expert_down[expert * h * f..(expert + 1) * h * f],
                None,
            );
            for (t, &row) in sources.iter().enumerate() {
                if row < 0 {
                    continue;
                }
                let position = b * tile + t;
                let values = actual_positions(&actual, position, h);
                let window = packed::Reference {
                    expected: down.expected[t * h..(t + 1) * h].to_vec(),
                    budget: down.budget[t * h..(t + 1) * h].to_vec(),
                };
                let label = format!("packed routed_experts_up q2k rows {rows} position {position} (block {b}, expert {expert})");
                worst = worst.max(packed::assert_within(&label, &window, &values, |_, expected, budget| {
                    Float::Bf16.rounded_from_exact(budget, expected)
                }));
            }
        }
        eprintln!("packed routed_experts_up q2k rows {rows}: largest difference {worst:.2} of its budget");
        let rms = |values: &mut dyn Iterator<Item = f64>| {
            let (sum, count) = values.fold((0.0, 0usize), |(sum, count), value| (sum + value * value, count + 1));
            (sum / count as f64).sqrt()
        };
        let (reference, actual) = (positioned(&reference, &positions, h), positioned(&actual, &positions, h));
        let scale = rms(&mut reference.iter().copied());
        assert!(scale > 0.0, "rows {rows}: the default form's outputs are not all zero");
        let relative = rms(&mut reference.iter().zip(&actual).map(|(a, b)| a - b)) / scale;
        eprintln!("packed routed_experts_up q2k rows {rows}: relative RMS difference from the default form {relative:.2e}");
    }
}

/// IQ4_NL single-block experts (iq4g32s) at F = 640 (a 128-multiple, not a
/// 256-multiple): Metal admits `DOWN_PACK = 1` on `routed_experts` and the
/// packed down GEMM agrees with its packed reference within budget (covering
/// the partial 128-column tail in `packing_tile_coefficients`).
#[test]
fn metal_down_pack_admitted_and_agrees_with_reference_at_width_640() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == BackendName::Metal)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let block = PackedBlock::new(&device, Experts::Iq4Blocks);
    let (h, e, k, f) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::EXPERTS as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
    );
    assert_eq!(f, 640);
    let tile = 32u64;
    let experts = grouped_projection(
        routed_experts::native_entry_with(routed_experts::Elements {
            A: seismic::Element::bf16(),
            EGW: block.expert_gate.element(),
            EUW: block.expert_up.element(),
            EDW: block.expert_down.element(),
        }),
        [[("H", h), ("F", f), ("T", tile)].as_slice(), &block.routed.expansion_statics(), &[("LB", 0), ("CD", 1)]].concat(),
        0,
    );
    let mappings = grouped_mappings(&device);
    let down_packed = GroupedForm {
        params: vec![("DOWN_TALL", 1), ("DOWN_PACK", 1)],
        quantized: true,
    };
    let at = |form| Grouped {
        mapping: mappings[0].as_slice(),
        form,
    };
    assert!(
        experts.admits(&device, at(&down_packed)),
        "routed_experts admits DOWN_PACK=1 at F={f} over iq4g32s"
    );
    let [gate_scale, up_scale] = block.routed.expansion_scales(&device);
    let rows = 80usize;
    let routing = PackedBlock::routing(rows, 270);
    let m = rows as u64;
    let blocks = group_blocks(m * k, e, tile);
    let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);
    let (mut counts, mut order, mut inverse, mut table, mut used) =
        (fill(&[e]), fill(&[blocks, tile]), fill(&[m, k]), fill(&[blocks]), fill(&[1]));
    let grouped = i32_tensor(&device, &[1], &[m as i32]);
    routed_group::native_for_device(&device, &default_group_specialization(&device, e, k))
        .unwrap()
        .call(&charges, routed_group::Args {
            first: &first_row(&device),
            rows: &grouped,
            routes: &i32_tensor(&device, &[m, k], &routing.routes),
            counts: &mut counts,
            order: &mut order,
            inverse: &mut inverse,
            blocks: &mut table,
            used: &mut used,
        })
        .unwrap();
    let normalized = bf16_tensor(&device, &[m, h], &routing.normalized);
    let actual = read_bf16(
        &experts
            .kernel(&device, at(&down_packed))
            .call(&charges, routed_experts::Args {
                first: &first_row(&device),
                rows: &grouped,
                normalized: &normalized,
                order: &order,
                blocks: &table,
                used: &used,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_gate: &block.expert_gate,
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                activation: 0,
                glu_limit: &no_limit(&device),
                chunk_div: &no_chunk_div(&device),
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            })
            .unwrap()
            .value,
    );
    let (expert, _) = block.routed.expand(&routing, bf16_round);
    let forms = RoutedForms::grouped(&device, block.weights(), 0);
    let (expert_slack, _) = block.routed.expand_bounds(&routing, &forms, Float::Bf16, device.backend());
    let (order, positions, table, used) = (
        read_i32(&order),
        read_i32(&inverse),
        read_i32(&table),
        read_i32(&used)[0] as usize,
    );
    let (h, f, tile) = (h as usize, f as usize, tile as usize);
    let mut flat_at = vec![None; blocks as usize * tile];
    for (flat, &position) in positions.iter().enumerate() {
        flat_at[position as usize] = Some(flat);
    }
    let down_operand = packed::Packed::of(block.expert_down.element().metal_packing().unwrap(), 1);
    let mut worst = 0f64;
    for b in 0..used {
        let expert_id = table[b] as usize;
        let sources = &order[b * tile..(b + 1) * tile];
        let mut products = vec![0.0f32; tile * f];
        let mut slack = vec![0.0f64; tile * f];
        for (t, &row) in sources.iter().enumerate() {
            if row < 0 {
                continue;
            }
            let flat = flat_at[b * tile + t].unwrap();
            products[t * f..(t + 1) * f].copy_from_slice(&expert[flat * f..(flat + 1) * f]);
            slack[t * f..(t + 1) * f].copy_from_slice(&expert_slack[flat * f..(flat + 1) * f]);
        }
        let down = packed::reference(
            down_operand,
            f,
            &products,
            &slack,
            &block.routed.expert_down[expert_id * h * f..(expert_id + 1) * h * f],
            None,
        );
        for (t, &row) in sources.iter().enumerate() {
            if row < 0 {
                continue;
            }
            let position = b * tile + t;
            let values = actual_positions(&actual, position, h);
            let window = packed::Reference {
                expected: down.expected[t * h..(t + 1) * h].to_vec(),
                budget: down.budget[t * h..(t + 1) * h].to_vec(),
            };
            let label = format!("DOWN_PACK F=640 iq4g32s position {position} (block {b}, expert {expert_id})");
            worst = worst.max(packed::assert_within(&label, &window, &values, |_, expected, budget| {
                Float::Bf16.rounded_from_exact(budget, expected)
            }));
        }
    }
    eprintln!("DOWN_PACK F=640 iq4g32s rows {rows}: largest difference {worst:.2} of its budget");
}

/// Output position `position`'s `h` values of a grouped pass's rows.
fn actual_positions(values: &[f32], position: usize, h: usize) -> Vec<f64> {
    values[position * h..(position + 1) * h].iter().map(|&value| f64::from(value)).collect()
}

/// Each choice's output row (`positions`: its flat tile position) of a
/// grouped pass's rows, in choice order.
fn positioned(values: &[f32], positions: &[i32], h: usize) -> Vec<f64> {
    positions.iter().flat_map(|&position| actual_positions(values, position as usize, h)).collect()
}

/// Grid-coded experts in Vulkan's grouped (prefill) expert GEMMs, which stage
/// their weights' tables in shared memory: every expert and shared weight
/// IQ2_XXS (Nemotron 3.5 Bolt), and IQ2_XS beside IQ3_XXS (two tables staged
/// side by side).
#[test]
fn vulkan_grouped_prefill_matches_reference_with_grid_experts() {
    for device in seismic_native_tests::every_device()
        .into_iter()
        .filter(|device| device.backend() == seismic::BackendName::Vulkan)
    {
        for experts in [Experts::Iq2Xxs, Experts::Grid] {
            native_grouped_prefill_matches_reference_on(&device, PackedBlock::new(&device, experts), 0);
        }
    }
}

/// Dense bf16 experts in the grouped (prefill) expert GEMMs.
#[test]
fn native_grouped_prefill_matches_reference_with_bf16_experts() {
    for device in seismic_native_tests::every_device() {
        native_grouped_prefill_matches_reference_on(
            &device,
            PackedBlock::new(&device, Experts::Bf16),
            0,
        );
    }
}

#[test]
fn cuda_grouped_physical_f16_operands_match_reference() {
    let device = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Cuda);
    if let Some(device) = device {
        for operand in if std::env::var_os("MAGNITUDE_ROUTED_COMPONENT_ONLY").is_some() {
            vec![1]
        } else {
            vec![0, 1]
        } {
            native_grouped_prefill_matches_reference_on(
                &device,
                PackedBlock::new(&device, Experts::Bf16),
                operand,
            );
        }
    }
}

fn native_grouped_prefill_matches_reference_on(
    device: &seismic::Device,
    block: PackedBlock,
    operand: u64,
) {
    let charges = seismic::Charges::tally(device);
    let (h, e, k, f, s) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::EXPERTS as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
        PackedBlock::SHARED as u64,
    );
    let tile = 32u64;
    let experts = grouped_projection(
        routed_experts::native_entry_with(routed_experts::Elements {
            A: seismic::Element::bf16(),
            EGW: block.expert_gate.element(),
            EUW: block.expert_up.element(),
            EDW: block.expert_down.element(),
        }),
        [[("H", h), ("F", f), ("T", tile)].as_slice(), &block.routed.expansion_statics(), &[("LB", 0), ("CD", 1)]].concat(),
        operand,
    );
    let combine = grouped_projection(
        routed_combine::native_entry_with(routed_combine::Elements {
            A: seismic::Element::bf16(),
            SGW: block.shared_gate.element(),
            SUW: block.shared_up.element(),
            SDW: block.shared_down.element(),
        }),
        joined_statics(&[("H", h), ("K", k), ("S", s)]),
        operand,
    );
    // Every mapping in the entries' default forms, then each form at the
    // first mapping on each entry whose declaration admits it, the other
    // entry at its default: a form's launches are its own, and its other
    // GEMM's the default's, which every mapping runs.
    let (mappings, forms, default) = (grouped_mappings(device), grouped_forms(device), GroupedForm::default());
    let at = |form| Grouped {
        mapping: mappings[0].as_slice(),
        form,
    };
    let cases = mappings
        .iter()
        .map(|mapping| {
            [Grouped {
                mapping: mapping.as_slice(),
                form: &default,
            }; 2]
        })
        .chain(forms.iter().filter_map(|[expert_form, combine_form]| {
            let expert_case = at(if experts.admits(device, at(expert_form)) { expert_form } else { &default });
            let combine_case = at(if combine.admits(device, at(combine_form)) { combine_form } else { &default });
            (!expert_case.form.params.is_empty() || !combine_case.form.params.is_empty())
                .then_some([expert_case, combine_case])
        }));
    let cases = mapped::admitted("routed_experts and routed_combine", cases, |[expert_case, combine_case]| {
        experts.admits(device, *expert_case) && combine.admits(device, *combine_case)
    });
    // 80 rows: past 64, where Metal's shared expert takes its forms (to 64
    // rows it runs dense's staged GEMM in every form).
    for rows in if std::env::var_os("MAGNITUDE_ROUTED_COMPONENT_ONLY").is_some() {
        if std::env::var("MAGNITUDE_ROUTED_COMPONENT_ROWS").as_deref() == Ok("40,64") {
            vec![40usize, 64]
        } else {
            vec![16usize]
        }
    } else {
        vec![16usize, 40, 64, 80]
    } {
        let routing = PackedBlock::routing(rows, 90 + rows as u32);
        let m = rows as u64;
        let (expert, shared) = block.routed.expand(&routing, bf16_round);
        let reference = block.routed.output(&routing, &expert, &shared, bf16_round);
        // The combination reads the natives' own products: their bounds
        // carry into it.
        let forms = RoutedForms::grouped(device, block.weights(), operand);
        let products = block.routed.expand_bounds(&routing, &forms, Float::Bf16, device.backend());
        let output_bound = block.routed.output_bounds(
            &routing,
            (&expert, &shared),
            (&products.0, &products.1),
            &forms,
            Float::Bf16,
        );
        let blocks = group_blocks(m * k, e, tile);
        let routes = i32_tensor(&device, &[m, k], &routing.routes);
        let fill = |shape: &[u64]| {
            i32_tensor(
                &device,
                shape,
                &vec![-9; shape.iter().product::<u64>() as usize],
            )
        };
        let mut counts = fill(&[e]);
        let mut order = fill(&[blocks, tile]);
        let mut inverse = fill(&[m, k]);
        let mut table = fill(&[blocks]);
        let mut used = fill(&[1]);
        let grouped = i32_tensor(&device, &[1], &[m as i32]);
        declared::prepared(device, &routed_group::native_entry(), &default_group_specialization(device, e, k))
            .unwrap()
            .call(&charges, routed_group::Args {
                first: &first_row(&device),
                rows: &grouped,
                routes: &routes,
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut table,
                used: &mut used,
            })
            .unwrap();
        let normalized = bf16_tensor(&device, &[m, h], &routing.normalized);
        let [gate_scale, up_scale] = block.routed.expansion_scales(device);
        for &[expert_case, combine_case] in &cases {
            let quantized = expert_case.form.quantized || combine_case.form.quantized;
            let label = format!(
                "rows {rows} mapping {:?} forms {:?} {:?} OPERAND {operand}",
                expert_case.mapping, expert_case.form.params, combine_case.form.params
            );
            let expert_output = experts
                .kernel(device, expert_case)
                .call(&charges, routed_experts::Args {
                    first: &first_row(&device),
                    rows: &grouped,
                    normalized: &normalized,
                    order: &order,
                    blocks: &table,
                    used: &used,
                    expert_gate: &block.expert_gate,
                    expert_up: &block.expert_up,
                    expert_down: &block.expert_down,
                    map: &absent_map(&device),
                    step: &absent_step(&device),
                    records_gate: &block.expert_gate,
                    records_up: &block.expert_up,
                    records_down: &block.expert_down,
                    activation: 0,
                    glu_limit: &no_limit(&device),
                    chunk_div: &no_chunk_div(&device),
                    gate_scale: &gate_scale,
                    up_scale: &up_scale,
                })
                .unwrap()
                .value;
            let combined = combine
                .kernel(device, combine_case)
                .call(&charges, routed_combine::Args {
                    residual: &f32_tensor(&device, &[m, h], &routing.residual),
                    inject: &no_inject(&device, m as u64),
                    expert_output: &expert_output,
                    inverse: &inverse,
                    scores: &f32_tensor(&device, &[m, k], &routing.scores),
                    normalized: &normalized,
                    coefficient: &f32_tensor(&device, &[m], &routing.coefficient),
                    shared_gate: &block.shared_gate,
                    shared_up: &block.shared_up,
                    shared_down: &block.shared_down,
                })
                .unwrap()
                .value;
            let combined_values = read_f32(&combined);
            let worst = combined_values
                .iter()
                .zip(&reference)
                .enumerate()
                .max_by(|(_, (a, b)), (_, (c, d))| (**a - **b).abs().total_cmp(&(**c - **d).abs()))
                .map(|(index, _)| index)
                .unwrap();
            let row = worst / h as usize;
            let column = worst % h as usize;
            let positions = read_i32(&inverse);
            let actual_experts = read_bf16(&expert_output);
            let mut actual_selected = 0.0f32;
            let mut expected_selected = 0.0f32;
            for choice in 0..k as usize {
                let flat = row * k as usize + choice;
                let expert_id = routing.routes[flat] as usize;
                let position = positions[flat] as usize;
                let actual_value = actual_experts[position * h as usize + column];
                let product = &expert[flat * f as usize..(flat + 1) * f as usize];
                let weight_row = (expert_id * h as usize + column) * f as usize;
                let expected_value = bf16_round(dot(
                    product,
                    &block.routed.expert_down[weight_row..weight_row + f as usize],
                ));
                actual_selected = routing.scores[flat].mul_add(actual_value, actual_selected);
                expected_selected = routing.scores[flat].mul_add(expected_value, expected_selected);
            }
            let expected_shared = bf16_round(dot(
                &shared[row * s as usize..(row + 1) * s as usize],
                &block.routed.shared_down[column * s as usize..(column + 1) * s as usize],
            ));
            let actual_shared =
                (combined_values[worst] - routing.residual[worst] - actual_selected)
                    / routing.coefficient[row];
            eprintln!(
                "{label} largest-delta[{worst}] selected native={actual_selected} reference={expected_selected}; shared native={actual_shared} reference={expected_shared}"
            );
            assert_arithmetic(
                &format!("{label} output"),
                &combined_values,
                &reference,
                quantized,
                &output_bound,
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The Qwen3.5-35B-A3B routed block end to end at the model's statics. The
// 35B once produced garbage on Metal while the reduced-width tests passed
// and the tuner saw no defects, so this chain runs every native entry at the
// real geometry: route -> group -> experts -> combine (prefill) and
// route -> expand -> output (decode), each stage consuming the previous
// stage's native outputs, against the host reference.

/// A bf16-rounded constant router row for the experts that carry no
/// weights: with positive normalized rows its logit sits ~40 below the
/// weighted experts', so they are never selected.
const UNUSED_ROUTER: f32 = -0.02;

/// The 35B routed block. Only `used` experts hold packed weights (the other
/// experts' bytes are zero and never read), so the host reference decodes
/// just those; the native entries still see all 256 experts.
struct Qwen35b {
    /// Slot in `used` of each expert.
    slot: Vec<Option<usize>>,
    norm: Vec<f32>,
    router: Vec<f32>,
    shared_router: Vec<f32>,
    /// The reference over the used experts, indexed by slot.
    routed: Routed,
    expert_gate: seismic::Tensor,
    expert_up: seismic::Tensor,
    expert_down: seismic::Tensor,
    shared_gate: seismic::Tensor,
    shared_up: seismic::Tensor,
    shared_down: seismic::Tensor,
}

impl Qwen35b {
    const HIDDEN: usize = 2048;

    /// The resident weights, as [`RoutedForms::of`] takes them.
    fn weights(&self) -> [&seismic::Tensor; 6] {
        [&self.expert_gate, &self.expert_up, &self.expert_down, &self.shared_gate, &self.shared_up, &self.shared_down]
    }
    const EXPERTS: usize = 256;
    const CHOICES: usize = 8;
    const FEATURES: usize = 512;
    const SHARED: usize = 512;
    /// The graph's grouped tile rows (`TILE_ROWS`).
    const TILE: usize = 32;
    const USED: usize = 12;
    /// Distinct 32-row tiles per weight pool.
    const POOL: usize = 4;

    fn new(device: &seismic::Device) -> Self {
        let (h, e, f, s) = (Self::HIDDEN, Self::EXPERTS, Self::FEATURES, Self::SHARED);
        let used = (0..Self::USED)
            .map(|i| (37 * i + 5) % e)
            .collect::<Vec<_>>();
        let mut slot = vec![None; e];
        for (index, expert) in used.iter().enumerate() {
            slot[*expert] = Some(index);
        }
        let mut router = vec![bf16_round(UNUSED_ROUTER); e * h];
        for (index, expert) in used.iter().enumerate() {
            let row = pattern(h, 60 + index as u32, 0.06)
                .into_iter()
                .map(bf16_round);
            router[expert * h..(expert + 1) * h]
                .iter_mut()
                .zip(row)
                .for_each(|(to, value)| *to = value);
        }
        let q4k = TilePool::new(device, "q4k", Self::POOL, h, 41);
        let q5k = TilePool::new(device, "q5k", Self::POOL, f, 42);
        let q8_wide = TilePool::new(device, "q8g32s", Self::POOL, h, 43);
        let q8_narrow = TilePool::new(device, "q8g32s", Self::POOL, s, 44);
        let expert_shape = |rows: usize, columns: usize| [e as u64, rows as u64, columns as u64];
        let (expert_gate, gate) = q4k.weight(device, &expert_shape(f, h), &used, 51);
        let (expert_up, up) = q4k.weight(device, &expert_shape(f, h), &used, 52);
        let (expert_down, down) = q5k.weight(device, &expert_shape(h, f), &used, 53);
        let (shared_gate, sgate) = q8_wide.weight(device, &[s as u64, h as u64], &[0], 54);
        let (shared_up, sup) = q8_wide.weight(device, &[s as u64, h as u64], &[0], 55);
        let (shared_down, sdown) = q8_narrow.weight(device, &[h as u64, s as u64], &[0], 56);
        Self {
            routed: Routed {
                hidden: h,
                choices: Self::CHOICES,
                features: f,
                shared: s,
                expert_gate: gate,
                expert_up: up,
                expert_down: down,
                shared_gate: sgate,
                shared_up: sup,
                shared_down: sdown,
                gate_scale: Vec::new(),
                up_scale: Vec::new(),
                nvfp4: Nvfp4Weights::of(["q4k", "q4k", "q5k", "q8g32s", "q8g32s", "q8g32s"]),
            },
            slot,
            norm: pattern(h, 11, 0.5)
                .into_iter()
                .map(|v| bf16_round(v + 1.0))
                .collect(),
            router,
            shared_router: pattern(h, 13, 0.02),
            expert_gate,
            expert_up,
            expert_down,
            shared_gate,
            shared_up,
            shared_down,
        }
    }

    /// Positive residual rows, so every normalized value is positive.
    fn residual(rows: usize) -> Vec<f32> {
        pattern(rows * Self::HIDDEN, 70 + rows as u32, 1.0)
            .into_iter()
            .map(|v| v + 1.5)
            .collect()
    }

    /// A residual row normalized as the router's norm does, in f64: the one
    /// host reference of `routed_route`'s normalization.
    fn host_normalized(&self, values: &[f32]) -> Vec<f64> {
        let squares = values.iter().map(|v| f64::from(*v) * f64::from(*v)).sum::<f64>();
        let inverse = 1.0 / (squares / Self::HIDDEN as f64 + 1e-6).sqrt();
        values.iter().zip(&self.norm).map(|(value, norm)| f64::from(*value) * inverse * f64::from(*norm)).collect()
    }

    /// The host reference's routing of a normalized row, the one place the
    /// 35B's routing lives on the host: each expert's probability (the
    /// softmax of its logit, an expert without router weights at
    /// `UNUSED_ROUTER` of the row's total) and the experts ranked by it,
    /// ties to the higher expert.
    fn host_ranking(&self, normalized: &[f64]) -> (Vec<f64>, Vec<usize>) {
        let (h, e) = (Self::HIDDEN, Self::EXPERTS);
        let total = normalized.iter().sum::<f64>();
        let logits = (0..e)
            .map(|expert| match self.slot[expert] {
                Some(_) => normalized
                    .iter()
                    .zip(&self.router[expert * h..(expert + 1) * h])
                    .map(|(x, w)| x * f64::from(*w))
                    .sum::<f64>(),
                None => f64::from(bf16_round(UNUSED_ROUTER)) * total,
            })
            .collect::<Vec<_>>();
        let probability = softmax(&logits);
        let ranked = ranked_choices(&probability, e);
        (probability, ranked)
    }

    /// The `CHOICES` experts a row of `values` routes to, ascending, by the
    /// host reference, and the margin of the last choice's probability over
    /// the next expert's, relative to it.
    fn selection(&self, values: &[f32]) -> (Vec<usize>, f64) {
        let k = Self::CHOICES;
        let (probability, ranked) = self.host_ranking(&self.host_normalized(values));
        let margin = (probability[ranked[k - 1]] - probability[ranked[k]]) / probability[ranked[k - 1]];
        let mut chosen = ranked[..k].to_vec();
        chosen.sort_unstable();
        (chosen, margin)
    }

    /// Two residual rows that route to different experts, so a front row has
    /// skips beside its exact row: `residual(2)`'s first row, and the first
    /// of its candidate rows (positive, as `residual`'s) whose host-reference
    /// routing has an absent expert (not the held expert 1) the first lacks,
    /// by a clear margin at the boundary, which no backend's rounding can flip.
    fn diverging_residual_rows(&self) -> Vec<f32> {
        let h = Self::HIDDEN;
        let first = Self::residual(2)[..h].to_vec();
        let (routes, margin) = self.selection(&first);
        assert!(margin > 1e-3, "the first row routes at a near tie");
        let second = (0..256u32)
            .map(|seed| pattern(h, 1000 + seed, 1.0).into_iter().map(|v| v + 1.5).collect::<Vec<f32>>())
            .find(|candidate| {
                let (other, margin) = self.selection(candidate);
                // An absent expert (every one but the held expert 1) only the second row routes to.
                margin > 1e-3 && other.iter().any(|expert| *expert != 1 && !routes.contains(expert))
            })
            .expect("a candidate row routes differently from the first");
        first.into_iter().chain(second).collect()
    }

    /// Native routing of `residual`, checked against the host reference;
    /// every SIMDGROUPS mapping must give the same bits (at the backend's
    /// first split).
    fn route(&self, device: &seismic::Device, residual: &[f32]) -> NativeRouting {
        self.route_mappings(device, residual, &[8, 4, 2])
    }

    fn route_mappings(&self, device: &seismic::Device, residual: &[f32], simdgroups: &[u64]) -> NativeRouting {
        let charges = seismic::Charges::tally(device);
        let (h, e, k) = (
            Self::HIDDEN as u64,
            Self::EXPERTS as u64,
            Self::CHOICES as u64,
        );
        let rows = residual.len() / Self::HIDDEN;
        let m = rows as u64;
        let bf16 = seismic::Element::bf16();
        let residual_tensor = f32_tensor(device, &[m, h], residual);
        let norm = bf16_tensor(device, &[h], &self.norm);
        let router = bf16_tensor(device, &[e, h], &self.router);
        let shared_router = f32_tensor(device, &[h], &self.shared_router);
        let mut outcomes: Vec<NativeRouting> = Vec::new();
        for &simdgroups in route_simdgroups(device, simdgroups) {
            let mut routes = i32_tensor(device, &[m, k], &vec![-7; rows * Self::CHOICES]);
            let mut scores = f32_tensor(device, &[m, k], &vec![-7.0; rows * Self::CHOICES]);
            let outcome = declared::prepared(
                device,
                &routed_route::native_entry_with(routed_route::Elements {
                    NW: bf16,
                    RW: bf16,
                    SRW: seismic::Element::f32(),
                    A: bf16,
                }),
                &specialization_on(
                    device,
                    &route_statics(&[("H", h), ("E", e), ("K", k)], h, 0),
                    &route_mapping(device, simdgroups, route_splits(device)[0]),
                ),
            )
            .unwrap()
            .call(&charges, routed_route::Args {
                residual: &residual_tensor,
                norm: &norm,
                router: &router,
                shared_router: &shared_router,
                routes: &mut routes,
                scores: &mut scores,
                eps: 1e-6,
                normalize: 1,
                expert_scale: &absent(device),
            })
            .unwrap();
            let routing = NativeRouting {
                routes_values: read_i32(&routes),
                scores_values: read_f32(&scores),
                normalized_values: read_bf16(&outcome.r0),
                coefficient_values: read_f32(&outcome.r1),
                routes,
                scores,
                normalized: outcome.r0,
                coefficient: outcome.r1,
            };
            if let Some(first) = outcomes.first() {
                assert!(
                    routing.same_bits(first),
                    "rows {rows}: SIMDGROUPS {simdgroups} changed the routing bits"
                );
            }
            outcomes.push(routing);
        }
        let routing = outcomes.swap_remove(0);
        self.check_route(residual, &routing);
        routing
    }

    fn check_route(&self, residual: &[f32], native: &NativeRouting) {
        let (h, e, k) = (Self::HIDDEN, Self::EXPERTS, Self::CHOICES);
        let rows = residual.len() / h;
        for row in 0..rows {
            let label = format!("rows {rows} row {row}");
            let values = &residual[row * h..(row + 1) * h];
            let normalized = &native.normalized_values[row * h..(row + 1) * h];
            for (index, (expected, actual)) in self.host_normalized(values).into_iter().zip(normalized).enumerate() {
                assert!(
                    (f64::from(*actual) - expected).abs() <= 8e-3 * expected.abs(),
                    "{label} normalized[{index}]: native {actual}, reference {expected}"
                );
            }
            // Probabilities from the native normalized row, in f64.
            let native_row = normalized.iter().map(|v| f64::from(*v)).collect::<Vec<_>>();
            let (probability, ranked) = self.host_ranking(&native_row);
            let routes = &native.routes_values[row * k..(row + 1) * k];
            let scores = &native.scores_values[row * k..(row + 1) * k];
            let mut chosen = routes
                .iter()
                .map(|expert| *expert as usize)
                .collect::<Vec<_>>();
            assert!(
                chosen.iter().all(|expert| self.slot[*expert].is_some()),
                "{label}: routes {routes:?}"
            );
            chosen.sort_unstable();
            let mut expected = ranked[..k].to_vec();
            expected.sort_unstable();
            // A different set only where the k-th and the next probability
            // are within rounding of each other (`decision::settled`): each
            // logit is the native's F32 sum of the products in its own order,
            // carried through the softmax's slope, its own and its
            // denominator's.
            let logit_scales = (0..e)
                .map(|expert| match self.slot[expert] {
                    Some(_) => decision::summed(
                        h,
                        normalized
                            .iter()
                            .zip(&self.router[expert * h..(expert + 1) * h])
                            .map(|(x, w)| (f64::from(*x) * f64::from(*w)).abs())
                            .sum::<f64>(),
                    ),
                    None => decision::summed(
                        h,
                        normalized.iter().map(|v| f64::from(*v).abs()).sum::<f64>() * f64::from(bf16_round(UNUSED_ROUTER)).abs(),
                    ),
                })
                .collect::<Vec<_>>();
            let widest = logit_scales.iter().copied().fold(0.0, f64::max);
            let probabilities = probability
                .iter()
                .zip(&logit_scales)
                .map(|(p, scale)| decision::Quantity::carried(*p, p * (scale + widest) + 2.0 * decision::operation(*p)))
                .collect::<Vec<_>>();
            assert!(
                chosen == expected || !decision::settled(&probabilities, k),
                "{label}: routes {routes:?}, reference {:?}",
                &ranked[..k]
            );
            // Ascending-probability slots, scores renormalized over the choice.
            let denominator = routes
                .iter()
                .map(|expert| probability[*expert as usize])
                .sum::<f64>();
            for slot in 0..k {
                let expected = probability[routes[slot] as usize] / denominator;
                assert!(
                    (f64::from(scores[slot]) - expected).abs() <= 1e-3 * expected + 1e-6,
                    "{label} score[{slot}]: native {}, reference {expected}",
                    scores[slot]
                );
                if slot > 0 {
                    assert!(
                        scores[slot - 1] <= scores[slot],
                        "{label}: slot order {scores:?}"
                    );
                }
            }
            let gate = normalized
                .iter()
                .zip(&self.shared_router)
                .map(|(x, w)| f64::from(*x) * f64::from(*w))
                .sum::<f64>();
            let coefficient = 1.0 / (1.0 + (-gate).exp());
            let actual = native.coefficient_values[row];
            assert!(
                (f64::from(actual) - coefficient).abs() <= 1e-4,
                "{label} coefficient: native {actual}, reference {coefficient}"
            );
        }
    }

    /// The host reference inputs of `rows` of a native routing, experts
    /// renamed to their slots.
    fn reference_routing(
        &self,
        residual: &[f32],
        native: &NativeRouting,
        rows: &[usize],
    ) -> Routing {
        let (h, k) = (Self::HIDDEN, Self::CHOICES);
        let gather = |values: &[f32], width: usize| {
            rows.iter()
                .flat_map(|row| values[row * width..(row + 1) * width].iter().copied())
                .collect::<Vec<_>>()
        };
        Routing {
            rows: rows.len(),
            residual: gather(residual, h),
            normalized: gather(&native.normalized_values, h),
            routes: rows
                .iter()
                .flat_map(|row| native.routes_values[row * k..(row + 1) * k].iter())
                .map(|expert| self.slot[*expert as usize].unwrap() as i32)
                .collect(),
            scores: gather(&native.scores_values, k),
            coefficient: gather(&native.coefficient_values, 1),
        }
    }
}

/// One native routing, as device tensors and host values.
struct NativeRouting {
    routes: seismic::Tensor,
    scores: seismic::Tensor,
    normalized: seismic::Tensor,
    coefficient: seismic::Tensor,
    routes_values: Vec<i32>,
    scores_values: Vec<f32>,
    normalized_values: Vec<f32>,
    coefficient_values: Vec<f32>,
}

impl NativeRouting {
    fn same_bits(&self, other: &Self) -> bool {
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        self.routes_values == other.routes_values
            && bits(&self.scores_values) == bits(&other.scores_values)
            && bits(&self.normalized_values) == bits(&other.normalized_values)
            && bits(&self.coefficient_values) == bits(&other.coefficient_values)
    }
}

/// Every resident row layout stores 32 consecutive rows in 32 row strides
/// of bytes of their own (`mma16` permutes codes only within a 16-row tile,
/// `rows32` interleaves planes only within a 32-row tile).
const LAYOUT_TILE_ROWS: usize = 32;

/// A few distinct 32-row tiles of `representation` over `columns`, placed
/// and decoded once. Decoding through the reference recipe is slow, so the
/// 35B weights are assembled from pooled tiles instead of decoded whole.
struct TilePool {
    element: seismic::Element,
    tiles: usize,
    columns: usize,
    bytes: Vec<u8>,
    values: Vec<f32>,
}

impl TilePool {
    fn new(
        device: &seismic::Device,
        representation: &str,
        tiles: usize,
        columns: usize,
        seed: u32,
    ) -> Self {
        let shape = [(tiles * LAYOUT_TILE_ROWS) as u64, columns as u64];
        let (element, bytes, values) = packed_planes(device, representation, &shape, seed);
        Self {
            element,
            tiles,
            columns,
            bytes,
            values,
        }
    }

    /// A weight of `shape` ([matrices, rows, columns] or [rows, columns],
    /// one matrix) whose `filled` matrices are sequences of pool tiles picked
    /// pseudo-randomly per (matrix, tile), and whose other matrices are zero
    /// bytes: the tensor and the filled matrices' decoded values in `filled`
    /// order.
    fn weight(
        &self,
        device: &seismic::Device,
        shape: &[u64],
        filled: &[usize],
        seed: u32,
    ) -> (seismic::Tensor, Vec<f32>) {
        let (matrices, rows) = match *shape {
            [matrices, rows, columns] if columns as usize == self.columns => {
                (matrices as usize, rows as usize)
            }
            [rows, columns] if columns as usize == self.columns => (1, rows as usize),
            _ => panic!("pool of {} columns cannot fill {shape:?}", self.columns),
        };
        let tile_bytes = self.bytes.len() / self.tiles;
        let tile_values = LAYOUT_TILE_ROWS * self.columns;
        let tiles = rows / LAYOUT_TILE_ROWS;
        let picks = pattern(filled.len() * tiles, seed, 1.0);
        let mut bytes = vec![0u8; matrices * tiles * tile_bytes];
        let mut values = Vec::with_capacity(filled.len() * rows * self.columns);
        for (index, matrix) in filled.iter().enumerate() {
            for tile in 0..tiles {
                let pick = (((picks[index * tiles + tile] + 1.0) * 0.5 * self.tiles as f32)
                    as usize)
                    .min(self.tiles - 1);
                let at = (matrix * tiles + tile) * tile_bytes;
                bytes[at..at + tile_bytes]
                    .copy_from_slice(&self.bytes[pick * tile_bytes..(pick + 1) * tile_bytes]);
                values
                    .extend_from_slice(&self.values[pick * tile_values..(pick + 1) * tile_values]);
            }
        }
        (
            seismic::Tensor::from_host(&seismic::Charges::tally(device), self.element, shape, &bytes).unwrap(),
            values,
        )
    }
}

#[test]
fn native_35b_geometry_chain_matches_reference() {
    for device in seismic_native_tests::every_device() {
        native_35b_geometry_chain_matches_reference_on(&device);
    }
}

fn native_35b_geometry_chain_matches_reference_on(device: &seismic::Device) {
    let charges = seismic::Charges::tally(device);
    let block = Qwen35b::new(&device);
    let (h, e, k, f, s, t) = (
        Qwen35b::HIDDEN as u64,
        Qwen35b::EXPERTS as u64,
        Qwen35b::CHOICES as u64,
        Qwen35b::FEATURES as u64,
        Qwen35b::SHARED as u64,
        Qwen35b::TILE as u64,
    );
    let bf16 = seismic::Element::bf16();

    // Decode classes: route -> expand -> output.
    for rows in [1usize, 8] {
        let residual = Qwen35b::residual(rows);
        let routing = block.route(&device, &residual);
        let reference_routing =
            block.reference_routing(&residual, &routing, &(0..rows).collect::<Vec<_>>());
        let (expert, shared) = block.routed.expand(&reference_routing, bf16_round);
        let reference = block
            .routed
            .output(&reference_routing, &expert, &shared, bf16_round);
        // The output reads the native's own products: their bounds carry
        // into it.
        let forms = RoutedForms::decode(device, block.weights(), rows);
        let (expert_bound, shared_bound) = block.routed.expand_bounds(&reference_routing, &forms, Float::Bf16, device.backend());
        let output_bound = block.routed.output_bounds(
            &reference_routing,
            (&expert, &shared),
            (&expert_bound, &shared_bound),
            &forms,
            Float::Bf16,
        );
        let residual_tensor = f32_tensor(&device, &[rows as u64, h], &residual);
        let [gate_scale, up_scale] = block.routed.expansion_scales(device);
        for (index, mapping) in decode_mappings(&device).into_iter().enumerate() {
            let output_mapping =
                gathered::<routed_output::Entry>(device, index, &output_mapping(device, index, &mapping));
            let mapping = gathered::<routed_expand::Entry>(device, index, &mapping);
            let label =
                format!("35B decode rows {rows} mapping {mapping:?} output {output_mapping:?}");
            let statics = [("H", h), ("K", k), ("F", f), ("S", s)];
            let mut specialization = decode_specialization::<routed_expand::Entry>(
                device,
                &[statics.as_slice(), &block.routed.expansion_statics()].concat(),
                &mapping,
            );
            let mut output_specialization =
                decode_specialization::<routed_output::Entry>(device, &statics, &output_mapping);
            if is_cpu(device) {
                specialization = specialization.with_param("INT8", 0);
                output_specialization = output_specialization.with_param("INT8", 0);
            }
            let expanded = declared::prepared(
                &device,
                &routed_expand::native_entry_with(routed_expand::Elements {
                    A: bf16,
                    EGW: element(&device, "q4k"),
                    EUW: element(&device, "q4k"),
                    SGW: element(&device, "q8g32s"),
                    SUW: element(&device, "q8g32s"),
                }),
                &specialization,
            )
            .unwrap()
            .call(&charges, routed_expand::Args {
                normalized: &routing.normalized,
                routes: &routing.routes,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                shared_gate: &block.shared_gate,
                shared_up: &block.shared_up,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            })
            .unwrap();
            bound::assert_within(
                &format!("{label} expert product"),
                &read_bf16(&expanded.r0),
                &expert,
                &expert_bound,
            );
            bound::assert_within(
                &format!("{label} shared product"),
                &read_bf16(&expanded.r1),
                &shared,
                &shared_bound,
            );
            let output = declared::prepared(
                &device,
                &routed_output::native_entry_with(routed_output::Elements {
                    A: bf16,
                    EDW: element(&device, "q5k"),
                    SDW: element(&device, "q8g32s"),
                    NW: seismic::Element::f32(),
                }),
                &output_specialization,
            )
            .unwrap()
            .call(&charges, routed_output::Args {
                residual: &residual_tensor,
                inject: &no_inject(&device, residual_tensor.extents()[0]),
                expert_product: &expanded.r0,
                shared_product: &expanded.r1,
                routes: &routing.routes,
                sources: &no_sources(&device, routing.routes.extents()[0], routing.routes.extents()[1]),
                scores: &routing.scores,
                coefficient: &routing.coefficient,
                expert_down: &block.expert_down,
                tier_down: &no_tier(&block.expert_down),
                shared_down: &block.shared_down,
                operand_norm: &absent(&device),
                operand_epsilon: 0.0,
            })
            .unwrap()
            .value;
            bound::assert_within(&format!("{label} output"), &read_f32(&output), &reference, &output_bound);
        }
    }

    // Grouped classes: route -> group -> experts -> combine. 16 rows leave
    // most expert tiles partly padding; at 512 rows every used expert fills
    // many tiles. The reference covers a sample of the 512 rows.
    for (rows, sample) in [(16usize, 1usize), (512, 43)] {
        let residual = Qwen35b::residual(rows);
        let m = rows as u64;
        let routing = block.route(&device, &residual);
        let checked = (0..rows).step_by(sample).collect::<Vec<_>>();
        let reference_routing = block.reference_routing(&residual, &routing, &checked);
        let (expert, shared) = block.routed.expand(&reference_routing, bf16_round);
        let reference = block
            .routed
            .output(&reference_routing, &expert, &shared, bf16_round);
        // The combination reads the natives' own products (CUDA's at
        // `OPERAND` 0): their bounds carry into it.
        let forms = RoutedForms::grouped(device, block.weights(), 0);
        let products = block.routed.expand_bounds(&reference_routing, &forms, Float::Bf16, device.backend());
        let output_bound = block.routed.output_bounds(
            &reference_routing,
            (&expert, &shared),
            (&products.0, &products.1),
            &forms,
            Float::Bf16,
        );
        let blocks = group_blocks(m * k, e, t);
        let fill = |shape: &[u64]| {
            i32_tensor(
                &device,
                shape,
                &vec![-9; shape.iter().product::<u64>() as usize],
            )
        };
        let mut counts = fill(&[e]);
        let mut order = fill(&[blocks, t]);
        let mut inverse = fill(&[m, k]);
        let mut table = fill(&[blocks]);
        let mut used = fill(&[1]);
        let grouped = i32_tensor(&device, &[1], &[m as i32]);
        declared::prepared(device, &routed_group::native_entry(), &default_group_specialization(device, e, k))
            .unwrap()
            .call(&charges, routed_group::Args {
                first: &first_row(&device),
                rows: &grouped,
                routes: &routing.routes,
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut table,
                used: &mut used,
            })
            .unwrap();
        let counts = read_i32(&counts);
        for (expert, count) in counts.iter().enumerate() {
            let expected = routing
                .routes_values
                .iter()
                .filter(|route| **route as usize == expert)
                .count();
            assert_eq!(
                *count as usize, expected,
                "35B rows {rows}: count of expert {expert}"
            );
        }
        let residual_tensor = f32_tensor(&device, &[m, h], &residual);
        let [gate_scale, up_scale] = block.routed.expansion_scales(device);
        let pass = grouped_projection(
            routed_experts::native_entry_with(routed_experts::Elements {
                A: bf16,
                EGW: element(&device, "q4k"),
                EUW: element(&device, "q4k"),
                EDW: element(&device, "q5k"),
            }),
            [[("H", h), ("F", f), ("T", t)].as_slice(), &block.routed.expansion_statics(), &[("LB", 0), ("CD", 1)]].concat(),
            0,
        );
        let form = GroupedForm::default();
        for mapping in mapped::admitted("routed_experts", grouped_mappings(&device), |mapping| pass.admits(device, Grouped { mapping, form: &form })) {
            let label = format!("35B grouped rows {rows} mapping {mapping:?}");
            // The default forms, CUDA's operand path at its first value: the
            // staged one is the grouped test's (`OPERAND` 1).
            let configuration = Grouped { mapping: &mapping, form: &form };
            let experts = pass
                .kernel(device, configuration)
            .call(&charges, routed_experts::Args {
                first: &first_row(&device),
                rows: &grouped,
                normalized: &routing.normalized,
                order: &order,
                blocks: &table,
                used: &used,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_gate: &block.expert_gate,
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                activation: 0,
                glu_limit: &no_limit(&device),
                chunk_div: &no_chunk_div(&device),
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            })
            .unwrap()
            .value;
            let combined = grouped_projection(
                routed_combine::native_entry_with(routed_combine::Elements {
                    A: bf16,
                    SGW: element(&device, "q8g32s"),
                    SUW: element(&device, "q8g32s"),
                    SDW: element(&device, "q8g32s"),
                }),
                joined_statics(&[("H", h), ("K", k), ("S", s)]),
                0,
            )
            .kernel(device, configuration)
            .call(&charges, routed_combine::Args {
                residual: &residual_tensor,
                inject: &no_inject(&device, residual_tensor.extents()[0]),
                expert_output: &experts,
                inverse: &inverse,
                scores: &routing.scores,
                normalized: &routing.normalized,
                coefficient: &routing.coefficient,
                shared_gate: &block.shared_gate,
                shared_up: &block.shared_up,
                shared_down: &block.shared_down,
            })
            .unwrap()
            .value;
            let combined = read_f32(&combined);
            let sampled = checked
                .iter()
                .flat_map(|row| {
                    combined[row * Qwen35b::HIDDEN..(row + 1) * Qwen35b::HIDDEN]
                        .iter()
                        .copied()
                })
                .collect::<Vec<_>>();
            bound::assert_within(&format!("{label} output"), &sampled, &reference, &output_bound);
        }
    }
}

/// The decode form's mappings on `device`'s backend, one set for each value
/// of the shared expert's arithmetic parameter (Metal LANES, CUDA KSPLIT):
/// `routed_expand`'s mapping at that value (the reference), every
/// `routed_route_shared` mapping at it, and `routed_gate_up` mappings at it.
struct SharedRouteMappings {
    expand: Vec<(&'static str, u64)>,
    routes: Vec<Vec<(&'static str, u64)>>,
    choices: Vec<Vec<(&'static str, u64)>>,
}

fn shared_route_mappings(device: &seismic::Device) -> Vec<SharedRouteMappings> {
    match device.backend() {
        seismic::BackendName::Metal => [32u64, 16]
            .map(|lanes| SharedRouteMappings {
                expand: vec![("SIMDGROUPS", 4), ("ROWS", 2), ("LANES", lanes)],
                routes: [8u64, 16, 4, 2]
                    .into_iter()
                    .flat_map(|simdgroups| {
                        [1u64, 2, 4].map(|rows| {
                            vec![("SIMDGROUPS", simdgroups), ("ROWS", rows), ("LANES", lanes)]
                        })
                    })
                    .collect(),
                choices: vec![
                    vec![("SIMDGROUPS", 4), ("ROWS", 2), ("LANES", lanes)],
                    vec![("SIMDGROUPS", 16), ("ROWS", 1), ("LANES", lanes)],
                ],
            })
            .into(),
        // A shared block of SIMDGROUPS warps forms one tile group of KSPLIT.
        seismic::BackendName::Cuda => [1u64, 2, 4]
            .map(|split| SharedRouteMappings {
                expand: vec![("TPW", 1), ("KSPLIT", split)],
                routes: [1u64, 2]
                    .map(|tpw| vec![("TPW", tpw), ("KSPLIT", split)])
                    .into(),
                choices: vec![
                    vec![("TPW", 1), ("KSPLIT", split)],
                    vec![("TPW", 2), ("KSPLIT", split)],
                ],
            })
            .into(),
        // Vulkan's router and shared projection use their resident recipes;
        // these default mappings differ only in work distribution.
        seismic::BackendName::Vulkan => vec![SharedRouteMappings {
            expand: vec![("SIMDGROUPS", 2), ("ROWS", 1)],
            routes: vec![vec![("SIMDGROUPS", 8), ("ROWS", 1), ("LANES", 32)]],
            choices: vec![vec![("SIMDGROUPS", 8), ("ROWS", 1)]],
        }],
        backend => panic!("{backend:?} declares no `routed_route_shared`"),
    }
}

/// The native device when its backend declares `routed_route_shared`.
fn shared_route_device() -> Option<seismic::Device> {
    native_device().filter(|device| routed_route_shared::native_implementation(device).unwrap().is_some())
}

/// The shared-route decode form over the 35B geometry, on every backend that
/// declares it: `routed_route_shared` and `routed_gate_up` (SiLU) keep every
/// bit of `routed_route` and `routed_expand` for every decode row count and
/// mapping: the routes, scores, normalized rows and coefficient; the shared
/// product at equal arithmetic parameters; the choices' product.
#[test]
fn native_35b_shared_route_keeps_every_bit() {
    let Some(device) = shared_route_device() else {
        return;
    };
    native_35b_shared_route_cases(&device, &(1..=8).collect::<Vec<_>>(), &shared_route_mappings(&device), &[8, 4, 2]);
}

/// At `M = 10` (`ordered_gemv16`, exercising `gemv_batch` for the unordered
/// shared-expert segment, 8-row gathered `routed_gate_up`, and 10-row
/// single-pass `routed_output`), routes/scores/normalized/coefficient match
/// bit-for-bit and shared_product + output match within BF16 tolerance.
#[test]
fn native_35b_shared_route_verify10_matches_reference() {
    let Some(device) = shared_route_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let block = Qwen35b::new(&device);
    let (h, e, k, f, s) = (
        Qwen35b::HIDDEN as u64,
        Qwen35b::EXPERTS as u64,
        Qwen35b::CHOICES as u64,
        Qwen35b::FEATURES as u64,
        Qwen35b::SHARED as u64,
    );
    let rows = 10usize;
    let m = rows as u64;
    let bf16 = seismic::Element::bf16();
    let (q4k, q8) = (element(&device, "q4k"), element(&device, "q8g32s"));
    let norm = bf16_tensor(&device, &[h], &block.norm);
    let router = bf16_tensor(&device, &[e, h], &block.router);
    let shared_router = f32_tensor(&device, &[h], &block.shared_router);
    let unscaled = absent(&device);
    let residual = Qwen35b::residual(rows);
    let routing = block.route_mappings(&device, &residual, &[8]);
    let residual_tensor = f32_tensor(&device, &[m, h], &residual);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let (expand_mapping, route_shared_mapping, choices_mapping): (
        &[(&str, u64)],
        &[(&str, u64)],
        &[(&str, u64)],
    ) = match device.backend() {
        seismic::BackendName::Cuda => (
            &[("TPW", 1), ("KSPLIT", 4), ("GATHERED", 1)],
            &[("TPW", 1), ("KSPLIT", 4)],
            &[("TPW", 1), ("KSPLIT", 4), ("GATHERED", 1)],
        ),
        seismic::BackendName::Vulkan => (
            &[("SIMDGROUPS", 2), ("ROWS", 1), ("GATHERED", 1)],
            &[("SIMDGROUPS", 8), ("ROWS", 1), ("LANES", 32)],
            &[("SIMDGROUPS", 8), ("ROWS", 1), ("GATHERED", 1)],
        ),
        _ => (
            &[("SIMDGROUPS", 8), ("ROWS", 1), ("LANES", 16), ("GATHERED", 1)],
            &[("SIMDGROUPS", 8), ("ROWS", 1), ("LANES", 16)],
            &[("SIMDGROUPS", 8), ("ROWS", 2), ("LANES", 16), ("GATHERED", 1)],
        ),
    };
    let expanded = declared::prepared(
        &device,
        &routed_expand::native_entry_with(routed_expand::Elements {
            A: bf16,
            EGW: q4k,
            EUW: q4k,
            SGW: q8,
            SUW: q8,
        }),
        &decode_specialization::<routed_expand::Entry>(
            &device,
            &[("H", h), ("K", k), ("F", f), ("S", s)],
            expand_mapping,
        ),
    )
    .unwrap()
    .call(&charges, routed_expand::Args {
        normalized: &routing.normalized,
        routes: &routing.routes,
        expert_gate: &block.expert_gate,
        expert_up: &block.expert_up,
        shared_gate: &block.shared_gate,
        shared_up: &block.shared_up,
        gate_scale: &unscaled,
        up_scale: &unscaled,
    })
    .unwrap();
    let (expert_product, shared_product) = (read_bf16(&expanded.r0), read_bf16(&expanded.r1));
    let mut routes = i32_tensor(&device, &[m, k], &vec![-7; rows * Qwen35b::CHOICES]);
    let mut scores = f32_tensor(&device, &[m, k], &vec![-7.0; rows * Qwen35b::CHOICES]);
    let shared = declared::prepared(
        &device,
        &routed_route_shared::native_entry_with(routed_route_shared::Elements {
            NW: bf16,
            RW: bf16,
            SRW: seismic::Element::f32(),
            A: bf16,
            SGW: q8,
            SUW: q8,
        }),
        &specialize(
            &route_statics(&[("H", h), ("E", e), ("K", k), ("S", s)], h, 0),
            route_shared_mapping,
        ),
    )
    .unwrap()
    .call(&charges, routed_route_shared::Args {
        residual: &residual_tensor,
        norm: &norm,
        router: &router,
        shared_router: &shared_router,
        shared_gate: &block.shared_gate,
        shared_up: &block.shared_up,
        routes: &mut routes,
        scores: &mut scores,
        eps: 1e-6,
        normalize: 1,
        expert_scale: &unscaled,
    })
    .unwrap();
    assert_eq!(read_i32(&routes), routing.routes_values, "M=10 routes");
    assert_eq!(bits(&read_f32(&scores)), bits(&routing.scores_values), "M=10 scores");
    assert_eq!(bits(&read_bf16(&shared.r0)), bits(&routing.normalized_values), "M=10 normalized");
    assert_eq!(bits(&read_f32(&shared.r1)), bits(&routing.coefficient_values), "M=10 coefficient");
    assert_near("M=10 shared_product", &read_bf16(&shared.r2), &shared_product, 2e-2, 2e-2);
    let choices = declared::prepared(
        &device,
        &routed_gate_up::native_entry_with(routed_gate_up::Elements {
            A: bf16,
            EGW: q4k,
            EUW: q4k,
        }),
        &decode_specialization::<routed_gate_up::Entry>(
            &device,
            &[("H", h), ("K", k), ("F", f), ("XS", 0)],
            choices_mapping,
        ),
    )
    .unwrap()
    .call(&charges, routed_gate_up::Args {
        normalized: &routing.normalized,
        routes: &routing.routes,
        sources: &no_sources(&device, m, k),
        expert_gate: &block.expert_gate,
        expert_up: &block.expert_up,
        tier_gate: &no_tier(&block.expert_gate),
        tier_up: &no_tier(&block.expert_up),
        activation: 0,
        glu_limit: &no_limit(&device),
        gate_scale: &unscaled,
        up_scale: &unscaled,
    })
    .unwrap()
    .value;
    assert_eq!(bits(&read_bf16(&choices)), bits(&expert_product), "M=10 gate_up choices");
    let run_output = |gathered_flag: u64| {
        let output_mapping: &[(&str, u64)] = match device.backend() {
            seismic::BackendName::Cuda => {
                if gathered_flag == 0 {
                    &[("TPW", 1), ("KSPLIT", 4)]
                } else {
                    &[("TPW", 2), ("KSPLIT", 4)]
                }
            }
            _ => &[("ROWS", 2), ("LANES", 8), ("GATHERED", gathered_flag)],
        };
        let value = declared::prepared(
            &device,
            &routed_output::native_entry_with(routed_output::Elements {
                A: bf16,
                EDW: block.expert_down.element(),
                SDW: block.shared_down.element(),
                NW: seismic::Element::f32(),
            }),
            &decode_specialization::<routed_output::Entry>(
                &device,
                &[("H", h), ("K", k), ("F", f), ("S", s), ("XS", 0)],
                output_mapping,
            ),
        )
        .unwrap()
        .call(&charges, routed_output::Args {
            residual: &residual_tensor,
            inject: &no_inject(&device, m),
            expert_product: &expanded.r0,
            shared_product: &expanded.r1,
            routes: &routing.routes,
            sources: &no_sources(&device, m, k),
            scores: &routing.scores,
            coefficient: &routing.coefficient,
            expert_down: &block.expert_down,
            tier_down: &no_tier(&block.expert_down),
            shared_down: &block.shared_down,
            operand_norm: &unscaled,
            operand_epsilon: 0.0,
        })
        .unwrap()
        .value;
        read_f32(&value)
    };
    let out_ungathered = run_output(0);
    let out_gathered = run_output(1);
    assert_eq!(
        bits(&out_gathered),
        bits(&out_ungathered),
        "M=10 routed_output gathered vs ungathered"
    );
}

/// Boundary check for the `ordered_gemv16` arithmetic contract: with an
/// identical anchor row and near-tied router expert logits sensitive to
/// FMA/reduction order, `M = 9` and `M = 16` must match `M = 1` bit-for-bit on
/// every ordered output (`routes`, `scores`, `normalized`, `coefficient`).
#[test]
fn native_35b_shared_route_ordered_gemv16_matches_m1_bit_for_bit() {
    let Some(device) = shared_route_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let block = Qwen35b::new(&device);
    let (h, e, k, s) = (
        Qwen35b::HIDDEN as u64,
        Qwen35b::EXPERTS as u64,
        Qwen35b::CHOICES as u64,
        Qwen35b::SHARED as u64,
    );
    let bf16 = seismic::Element::bf16();
    let q8 = element(&device, "q8g32s");
    let norm = bf16_tensor(&device, &[h], &block.norm);
    // Construct near-tied router rows so experts 0..16 have nearly cancelling
    // dot products that depend on exact 8-lane reference FMA/reduction order.
    let mut near_tied = block.router.clone();
    let h_usize = Qwen35b::HIDDEN;
    for expert in 1..16usize.min(Qwen35b::EXPERTS) {
        let base = near_tied[..h_usize].to_vec();
        let row = &mut near_tied[expert * h_usize..(expert + 1) * h_usize];
        row.copy_from_slice(&base);
        // Flip tiny alternating perturbations at distinct column lanes.
        let col = (expert * 7) % h_usize;
        row[col] += 1e-4 * (expert as f32);
        row[(col + 1) % h_usize] -= 1e-4 * (expert as f32);
    }
    let router = bf16_tensor(&device, &[e, h], &near_tied);
    let shared_router = f32_tensor(&device, &[h], &block.shared_router);
    let unscaled = absent(&device);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let params: &[(&'static str, u64)] = if device.backend() == seismic::BackendName::Cuda {
        &[("TPW", 1), ("KSPLIT", 4)]
    } else {
        &[("SIMDGROUPS", 8), ("ROWS", 1), ("LANES", 16)]
    };
    let prepared = declared::prepared(
        &device,
        &routed_route_shared::native_entry_with(routed_route_shared::Elements {
            NW: bf16,
            RW: bf16,
            SRW: seismic::Element::f32(),
            A: bf16,
            SGW: q8,
            SUW: q8,
        }),
        &specialize(
            &route_statics(&[("H", h), ("E", e), ("K", k), ("S", s)], h, 0),
            params,
        ),
    )
    .unwrap();
    let run = |residual_vals: &[f32], rows: usize| {
        let m = rows as u64;
        let residual_tensor = f32_tensor(&device, &[m, h], residual_vals);
        let mut routes = i32_tensor(&device, &[m, k], &vec![-7; rows * Qwen35b::CHOICES]);
        let mut scores = f32_tensor(&device, &[m, k], &vec![-7.0; rows * Qwen35b::CHOICES]);
        let out = prepared
            .call(&charges, routed_route_shared::Args {
                residual: &residual_tensor,
                norm: &norm,
                router: &router,
                shared_router: &shared_router,
                shared_gate: &block.shared_gate,
                shared_up: &block.shared_up,
                routes: &mut routes,
                scores: &mut scores,
                eps: 1e-6,
                normalize: 1,
                expert_scale: &unscaled,
            })
            .unwrap();
        (read_i32(&routes), read_f32(&scores), read_bf16(&out.r0), read_f32(&out.r1))
    };

    let all_rows = Qwen35b::residual(16);
    let anchor = &all_rows[..h_usize];
    let (ref_routes, ref_scores, ref_norm, ref_coeff) = run(anchor, 1);

    for rows in [9usize, 16usize] {
        let mut batch = all_rows[..rows * h_usize].to_vec();
        // Place the identical anchor at row 0 and at the last row (`rows - 1`).
        batch[..h_usize].copy_from_slice(anchor);
        batch[(rows - 1) * h_usize..rows * h_usize].copy_from_slice(anchor);
        let (routes, scores, normalized, coeff) = run(&batch, rows);
        let k_usize = Qwen35b::CHOICES;
        for row_idx in [0usize, rows - 1] {
            assert_eq!(
                &routes[row_idx * k_usize..(row_idx + 1) * k_usize],
                ref_routes.as_slice(),
                "M={rows} row {row_idx} routes must match M=1 bit-for-bit"
            );
            assert_eq!(
                bits(&scores[row_idx * k_usize..(row_idx + 1) * k_usize]),
                bits(&ref_scores),
                "M={rows} row {row_idx} scores must match M=1 bit-for-bit"
            );
            assert_eq!(
                bits(&normalized[row_idx * h_usize..(row_idx + 1) * h_usize]),
                bits(&ref_norm),
                "M={rows} row {row_idx} normalized must match M=1 bit-for-bit"
            );
            assert_eq!(
                coeff[row_idx].to_bits(),
                ref_coeff[0].to_bits(),
                "M={rows} row {row_idx} coefficient must match M=1 bit-for-bit"
            );
        }
    }
}

/// CUDA SM120/SM86 Qwen4-style (`H=2048, E=256, K=8, S=512`) `routed_route_shared`
/// parity with `nvfp4g16` shared gate/up across `KSPLIT in [4, 8]` and `M in [1, 4, 8, 10]`
/// (`SharedRow`, in-block `PackedPlain`, and external `ordered_stage`).
#[test]
fn cuda_35b_shared_route_nvfp4_parity() {
    let Some(device) = shared_route_device() else {
        return;
    };
    if device.backend() != seismic::BackendName::Cuda {
        return;
    }
    let charges = seismic::Charges::tally(&device);
    let block = Qwen35b::new(&device);
    let (h, e, k, s) = (
        Qwen35b::HIDDEN as u64,
        Qwen35b::EXPERTS as u64,
        Qwen35b::CHOICES as u64,
        Qwen35b::SHARED as u64,
    );
    let bf16 = seismic::Element::bf16();
    let (nvfp4, gate_bytes, _) = packed_planes(&device, "nvfp4g16", &[s, h], 701);
    let (_, up_bytes, _) = packed_planes(&device, "nvfp4g16", &[s, h], 709);
    let shared_gate = seismic::Tensor::from_host(&charges, nvfp4, &[s, h], &gate_bytes).unwrap();
    let shared_up = seismic::Tensor::from_host(&charges, nvfp4, &[s, h], &up_bytes).unwrap();
    let norm = bf16_tensor(&device, &[h], &block.norm);
    let router = bf16_tensor(&device, &[e, h], &block.router);
    let shared_router = f32_tensor(&device, &[h], &block.shared_router);
    let unscaled = absent(&device);
    let entry = routed_route_shared::native_entry_with(routed_route_shared::Elements {
        NW: bf16,
        RW: bf16,
        SRW: seismic::Element::f32(),
        A: bf16,
        SGW: nvfp4,
        SUW: nvfp4,
    });
    let statics = route_statics(&[("H", h), ("E", e), ("K", k), ("S", s)], h, 0);
    let run_case = |ksplit: u64, rows: usize| {
        let m = rows as u64;
        let residual = f32_tensor(&device, &[m, h], &Qwen35b::residual(rows));
        let mut routes = i32_tensor(&device, &[m, k], &vec![-7; rows * Qwen35b::CHOICES]);
        let mut scores = f32_tensor(&device, &[m, k], &vec![-7.0; rows * Qwen35b::CHOICES]);
        let out = declared::prepared(&device, &entry, &specialize(&statics, &[("TPW", 1), ("KSPLIT", ksplit)]))
            .unwrap()
            .call(&charges, routed_route_shared::Args {
                residual: &residual,
                norm: &norm,
                router: &router,
                shared_router: &shared_router,
                shared_gate: &shared_gate,
                shared_up: &shared_up,
                routes: &mut routes,
                scores: &mut scores,
                eps: 1e-6,
                normalize: 1,
                expert_scale: &unscaled,
            })
            .unwrap();
        (
            read_i32(&routes),
            read_f32(&scores),
            read_bf16(&out.r0),
            read_f32(&out.r1),
            read_bf16(&out.r2),
        )
    };
    for rows in [1usize, 4, 8, 10] {
        let k4 = run_case(4, rows);
        let k8 = run_case(8, rows);
        assert_eq!(k8.0, k4.0, "NVFP4 M={rows} KSPLIT=8 vs 4 routes");
        assert_near(&format!("NVFP4 M={rows} scores"), &k8.1, &k4.1, 2e-2, 2e-2);
        assert_near(&format!("NVFP4 M={rows} norm"), &k8.2, &k4.2, 2e-2, 2e-2);
        assert_near(&format!("NVFP4 M={rows} coeff"), &k8.3, &k4.3, 2e-2, 2e-2);
        assert_near(&format!("NVFP4 M={rows} shared_product"), &k8.4, &k4.4, 2e-2, 2e-2);
    }
}

/// Metal `M=10` verify crush parity: verifies `routed_route_shared` (`ordered_gemv16`
/// `simdgroup_matrix` path), `routed_gate_up` (`GATHERED=1, MATRIX=1`), and
/// `routed_output` (`GATHERED=1, MATRIX=1`, including `shared_down`) against
/// their scalar (`MATRIX=0`) references on Metal.
#[test]
fn native_metal_verify_crush_matrix_and_ordered16_parity() {
    let Some(device) = native_device() else {
        return;
    };
    if device.backend() != seismic::BackendName::Metal {
        return;
    }
    let charges = seismic::Charges::tally(&device);
    let block = Qwen35b::new(&device);
    let (h, e, k, f, s) = (
        Qwen35b::HIDDEN as u64,
        Qwen35b::EXPERTS as u64,
        Qwen35b::CHOICES as u64,
        Qwen35b::FEATURES as u64,
        Qwen35b::SHARED as u64,
    );
    let bf16 = seismic::Element::bf16();
    let (q4k, q8) = (element(&device, "q4k"), element(&device, "q8g32s"));
    let norm = bf16_tensor(&device, &[h], &block.norm);
    let router = bf16_tensor(&device, &[e, h], &block.router);
    let shared_router = f32_tensor(&device, &[h], &block.shared_router);
    let unscaled = absent(&device);

    let rows = 10usize;
    let m = rows as u64;
    let residual = Qwen35b::residual(rows);
    let routing = block.route_mappings(&device, &residual, &[8]);
    let residual_tensor = f32_tensor(&device, &[m, h], &residual);

    // 1. routed_route_shared at M=10 (ordered_gemv16 -> simdgroup_matrix) vs routed_expand scalar reference.
    let expanded = declared::prepared(
        &device,
        &routed_expand::native_entry_with(routed_expand::Elements {
            A: bf16,
            EGW: q4k,
            EUW: q4k,
            SGW: q8,
            SUW: q8,
        }),
        &decode_specialization::<routed_expand::Entry>(
            &device,
            &[("H", h), ("K", k), ("F", f), ("S", s)],
            &[("SIMDGROUPS", 4), ("ROWS", 2), ("LANES", 16), ("GATHERED", 0), ("MATRIX", 0)],
        ),
    )
    .unwrap()
    .call(&charges, routed_expand::Args {
        normalized: &routing.normalized,
        routes: &routing.routes,
        expert_gate: &block.expert_gate,
        expert_up: &block.expert_up,
        shared_gate: &block.shared_gate,
        shared_up: &block.shared_up,
        gate_scale: &unscaled,
        up_scale: &unscaled,
    })
    .unwrap();
    let (ref_expert_product, ref_shared_product) = (read_bf16(&expanded.r0), read_bf16(&expanded.r1));

    let mut routes_out = i32_tensor(&device, &[m, k], &vec![-7; rows * Qwen35b::CHOICES]);
    let mut scores_out = f32_tensor(&device, &[m, k], &vec![-7.0; rows * Qwen35b::CHOICES]);
    let shared = declared::prepared(
        &device,
        &routed_route_shared::native_entry_with(routed_route_shared::Elements {
            NW: bf16,
            RW: bf16,
            SRW: seismic::Element::f32(),
            A: bf16,
            SGW: q8,
            SUW: q8,
        }),
        &specialize(
            &route_statics(&[("H", h), ("E", e), ("K", k), ("S", s)], h, 0),
            &[("SIMDGROUPS", 8), ("ROWS", 4), ("LANES", 16)],
        ),
    )
    .unwrap()
    .call(&charges, routed_route_shared::Args {
        residual: &residual_tensor,
        norm: &norm,
        router: &router,
        shared_router: &shared_router,
        shared_gate: &block.shared_gate,
        shared_up: &block.shared_up,
        routes: &mut routes_out,
        scores: &mut scores_out,
        eps: 1e-6,
        normalize: 1,
        expert_scale: &unscaled,
    })
    .unwrap();
    assert_eq!(read_i32(&routes_out), routing.routes_values, "M=10 routes");
    let got_shared = read_bf16(&shared.r2);
    let (max_shared_rel, max_shared_abs) = got_shared
        .iter()
        .zip(&ref_shared_product)
        .fold((0.0f32, 0.0f32), |(mr, ma), (a, b)| {
            let d = (a - b).abs();
            (mr.max(d / b.abs().max(1.0)), ma.max(d))
        });
    assert!(
        max_shared_rel <= 1e-2,
        "M=10 ordered_gemv16 shared_product max rel {max_shared_rel} (abs {max_shared_abs})"
    );

    // 2. routed_gate_up at M=10 with GATHERED=1, MATRIX=1 vs scalar reference.
    let gate_up_matrix = declared::prepared(
        &device,
        &routed_gate_up::native_entry_with(routed_gate_up::Elements {
            A: bf16,
            EGW: q4k,
            EUW: q4k,
        }),
        &decode_specialization::<routed_gate_up::Entry>(
            &device,
            &[("H", h), ("K", k), ("F", f)],
            &[("SIMDGROUPS", 8), ("ROWS", 2), ("LANES", 16), ("GATHERED", 1), ("MATRIX", 1)],
        ),
    )
    .unwrap()
    .call(&charges, routed_gate_up::Args {
        normalized: &routing.normalized,
        routes: &routing.routes,
        sources: &no_sources(&device, m, k),
        expert_gate: &block.expert_gate,
        expert_up: &block.expert_up,
        tier_gate: &no_tier(&block.expert_gate),
        tier_up: &no_tier(&block.expert_up),
        activation: 0,
        glu_limit: &no_limit(&device),
        gate_scale: &unscaled,
        up_scale: &unscaled,
    })
    .unwrap()
    .value;
    let got_gate_up = read_bf16(&gate_up_matrix);
    let (max_gate_up_rel, max_gate_up_abs) = got_gate_up
        .iter()
        .zip(&ref_expert_product)
        .fold((0.0f32, 0.0f32), |(mr, ma), (a, b)| {
            let d = (a - b).abs();
            (mr.max(d / b.abs().max(1.0)), ma.max(d))
        });
    assert!(
        max_gate_up_rel <= 2e-2,
        "M=10 routed_gate_up MATRIX=1 max rel {max_gate_up_rel} (abs {max_gate_up_abs})"
    );

    // 3. routed_output at M=10 with GATHERED=1, MATRIX=1 vs GATHERED=1, MATRIX=0.
    let no_inject = f32_tensor(&device, &[m, 0], &[]);
    let no_norm = bf16_tensor(&device, &[0], &[]);
    let out_ref = declared::prepared(
        &device,
        &routed_output::native_entry_with(routed_output::Elements {
            A: bf16,
            EDW: block.expert_down.element(),
            SDW: block.shared_down.element(),
            NW: bf16,
        }),
        &decode_specialization::<routed_output::Entry>(
            &device,
            &[("H", h), ("K", k), ("F", f), ("S", s), ("SN", 1), ("IN", 0)],
            &[("ROWS", 2), ("LANES", 8), ("GATHERED", 1), ("MATRIX", 0)],
        ),
    )
    .unwrap()
    .call(&charges, routed_output::Args {
        residual: &residual_tensor,
        inject: &no_inject,
        expert_product: &expanded.r0,
        shared_product: &expanded.r1,
        routes: &routing.routes,
        sources: &no_sources(&device, m, k),
        scores: &routing.scores,
        coefficient: &routing.coefficient,
        expert_down: &block.expert_down,
        tier_down: &no_tier(&block.expert_down),
        shared_down: &block.shared_down,
        operand_norm: &no_norm,
        operand_epsilon: 0.0,
    })
    .unwrap()
    .value;
    let out_mat = declared::prepared(
        &device,
        &routed_output::native_entry_with(routed_output::Elements {
            A: bf16,
            EDW: block.expert_down.element(),
            SDW: block.shared_down.element(),
            NW: bf16,
        }),
        &decode_specialization::<routed_output::Entry>(
            &device,
            &[("H", h), ("K", k), ("F", f), ("S", s), ("SN", 1), ("IN", 0)],
            &[("ROWS", 2), ("LANES", 8), ("GATHERED", 1), ("MATRIX", 1)],
        ),
    )
    .unwrap()
    .call(&charges, routed_output::Args {
        residual: &residual_tensor,
        inject: &no_inject,
        expert_product: &expanded.r0,
        shared_product: &expanded.r1,
        routes: &routing.routes,
        sources: &no_sources(&device, m, k),
        scores: &routing.scores,
        coefficient: &routing.coefficient,
        expert_down: &block.expert_down,
        tier_down: &no_tier(&block.expert_down),
        shared_down: &block.shared_down,
        operand_norm: &no_norm,
        operand_epsilon: 0.0,
    })
    .unwrap()
    .value;
    let (max_out_rel, max_out_abs) = read_f32(&out_mat)
        .iter()
        .zip(read_f32(&out_ref))
        .fold((0.0f32, 0.0f32), |(mr, ma), (a, b)| {
            let d = (a - b).abs();
            (mr.max(d / b.abs().max(1.0)), ma.max(d))
        });
    assert!(
        max_out_rel <= 1e-2,
        "M=10 routed_output MATRIX=1 max rel {max_out_rel} (abs {max_out_abs})"
    );
    eprintln!(
        "PASS M=10 Metal verify crush parity: ordered_gemv16 rel={max_shared_rel:.3e}, gate_up rel={max_gate_up_rel:.3e}, output rel={max_out_rel:.3e}"
    );
}

/// Metal `M in {2, 4, 8}` NVFP4 (`nvfp4g16` and `nvfp4g16a4`) verify parity:
/// verifies `routed_gate_up` (`GATHERED=1, MATRIX=1` vs `MATRIX=0`, with
/// second-level per-expert scales) and `routed_output` (`GATHERED=1, MATRIX=0`
/// and `MATRIX=1` vs `GATHERED=0`) at multi-tile width (`H = 2048, F = 512,
/// K = 8`), guarding against non-finite outputs on Metal 4 / Apple M5.
#[test]
fn native_metal_nvfp4_verify_gathered_matrix_parity() {
    let Some(device) = native_device() else {
        return;
    };
    if device.backend() != seismic::BackendName::Metal {
        return;
    }
    let charges = seismic::Charges::tally(&device);
    let bf16 = seismic::Element::bf16();
    let (h, e, k, f, s) = (2048u64, 8u64, 8u64, 512u64, 512u64);

    for fmt in ["nvfp4g16", "nvfp4g16a4"] {
        let elem = element(&device, fmt);
        let (expert_gate, _) = packed_weight(&device, fmt, &[e, f, h], 141);
        let (expert_up, _) = packed_weight(&device, fmt, &[e, f, h], 142);
        let (expert_down, _) = packed_weight(&device, fmt, &[e, h, f], 143);
        let (shared_down, _) = packed_weight(&device, fmt, &[h, s], 144);
        let gate_scale = f32_tensor(&device, &[e], &(0..e).map(|i| 0.5 + 0.05 * i as f32).collect::<Vec<_>>());
        let up_scale = f32_tensor(&device, &[e], &(0..e).map(|i| 0.75 + 0.03 * i as f32).collect::<Vec<_>>());

        for rows in [2usize, 4usize, 8usize] {
            let m = rows as u64;
            let residual_vals: Vec<f32> = (0..rows * h as usize)
                .map(|i| ((i % 29) as f32 - 14.0) * 0.05)
                .collect();
            let norm_vals: Vec<f32> = (0..rows * h as usize)
                .map(|i| ((i % 31) as f32 - 15.0) * 0.07)
                .collect();
            let residual_tensor = f32_tensor(&device, &[m, h], &residual_vals);
            let normalized = bf16_tensor(&device, &[m, h], &norm_vals);

            // Force multi-row collisions across all rows so GATHERED executes multi-row paths.
            let mut routes_vals = Vec::with_capacity(rows * k as usize);
            let mut scores_vals = Vec::with_capacity(rows * k as usize);
            for r in 0..rows {
                for c in 0..k as usize {
                    routes_vals.push(((c + (r % 2)) % e as usize) as i32);
                    scores_vals.push(0.25f32);
                }
            }
            let routes = i32_tensor(&device, &[m, k], &routes_vals);
            let scores = f32_tensor(&device, &[m, k], &scores_vals);
            let coeff = f32_tensor(&device, &[m], &vec![0.5f32; rows]);
            let shared_prod_vals: Vec<f32> = (0..rows * s as usize)
                .map(|i| ((i % 23) as f32 - 11.0) * 0.06)
                .collect();
            let shared_product = bf16_tensor(&device, &[m, s], &shared_prod_vals);

            // 1. routed_gate_up: GATHERED=1 MATRIX=0 vs GATHERED=1 MATRIX=1
            let gate_up_ref = declared::prepared(
                &device,
                &routed_gate_up::native_entry_with(routed_gate_up::Elements {
                    A: bf16,
                    EGW: elem,
                    EUW: elem,
                }),
                &decode_specialization::<routed_gate_up::Entry>(
                    &device,
                    &[("H", h), ("K", k), ("F", f), ("GS", e), ("US", e)],
                    &[("SIMDGROUPS", 8), ("ROWS", 2), ("LANES", 16), ("GATHERED", 1), ("MATRIX", 0)],
                ),
            )
            .unwrap()
            .call(&charges, routed_gate_up::Args {
                normalized: &normalized,
                routes: &routes,
                sources: &no_sources(&device, m, k),
                expert_gate: &expert_gate,
                expert_up: &expert_up,
                tier_gate: &no_tier(&expert_gate),
                tier_up: &no_tier(&expert_up),
                activation: 0,
                glu_limit: &no_limit(&device),
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            })
            .unwrap()
            .value;

            let gate_up_mat = declared::prepared(
                &device,
                &routed_gate_up::native_entry_with(routed_gate_up::Elements {
                    A: bf16,
                    EGW: elem,
                    EUW: elem,
                }),
                &decode_specialization::<routed_gate_up::Entry>(
                    &device,
                    &[("H", h), ("K", k), ("F", f), ("GS", e), ("US", e)],
                    &[("SIMDGROUPS", 8), ("ROWS", 2), ("LANES", 16), ("GATHERED", 1), ("MATRIX", 1)],
                ),
            )
            .unwrap()
            .call(&charges, routed_gate_up::Args {
                normalized: &normalized,
                routes: &routes,
                sources: &no_sources(&device, m, k),
                expert_gate: &expert_gate,
                expert_up: &expert_up,
                tier_gate: &no_tier(&expert_gate),
                tier_up: &no_tier(&expert_up),
                activation: 0,
                glu_limit: &no_limit(&device),
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            })
            .unwrap()
            .value;

            let ref_gu = read_bf16(&gate_up_ref);
            let mat_gu = read_bf16(&gate_up_mat);
            assert!(
                ref_gu.iter().all(|v| v.is_finite()),
                "{fmt} M={rows} routed_gate_up MATRIX=0 produced non-finite values"
            );
            assert!(
                mat_gu.iter().all(|v| v.is_finite()),
                "{fmt} M={rows} routed_gate_up MATRIX=1 produced non-finite values"
            );
            let (max_gu_rel, max_gu_abs) = mat_gu
                .iter()
                .zip(&ref_gu)
                .fold((0.0f32, 0.0f32), |(mr, ma), (a, b)| {
                    let d = (a - b).abs();
                    (mr.max(d / b.abs().max(1.0)), ma.max(d))
                });
            assert!(
                max_gu_rel <= 2e-2,
                "{fmt} M={rows} routed_gate_up MATRIX=1 max rel {max_gu_rel} (abs {max_gu_abs})"
            );

            // 2. routed_output: GATHERED=0 vs GATHERED=1 MATRIX=0 vs GATHERED=1 MATRIX=1
            let no_inject = f32_tensor(&device, &[m, 0], &[]);
            let no_norm = bf16_tensor(&device, &[0], &[]);
            let run_output = |gathered: u64, matrix: u64| {
                let out = declared::prepared(
                    &device,
                    &routed_output::native_entry_with(routed_output::Elements {
                        A: bf16,
                        EDW: elem,
                        SDW: elem,
                        NW: bf16,
                    }),
                    &decode_specialization::<routed_output::Entry>(
                        &device,
                        &[("H", h), ("K", k), ("F", f), ("S", s), ("SN", 1), ("IN", 0)],
                        &[("ROWS", 2), ("LANES", 8), ("GATHERED", gathered), ("MATRIX", matrix)],
                    ),
                )
                .unwrap()
                .call(&charges, routed_output::Args {
                    residual: &residual_tensor,
                    inject: &no_inject,
                    expert_product: &gate_up_ref,
                    shared_product: &shared_product,
                    routes: &routes,
                    sources: &no_sources(&device, m, k),
                    scores: &scores,
                    coefficient: &coeff,
                    expert_down: &expert_down,
                    tier_down: &no_tier(&expert_down),
                    shared_down: &shared_down,
                    operand_norm: &no_norm,
                    operand_epsilon: 0.0,
                })
                .unwrap()
                .value;
                read_f32(&out)
            };

            let side_out = run_output(0, 0);
            let ref_out = run_output(1, 0);
            let mat_out = run_output(1, 1);
            assert!(
                side_out.iter().all(|v| v.is_finite()),
                "{fmt} M={rows} routed_output GATHERED=0 produced non-finite values"
            );
            assert!(
                ref_out.iter().all(|v| v.is_finite()),
                "{fmt} M={rows} routed_output GATHERED=1 MATRIX=0 produced non-finite values"
            );
            assert!(
                mat_out.iter().all(|v| v.is_finite()),
                "{fmt} M={rows} routed_output GATHERED=1 MATRIX=1 produced non-finite values"
            );
            let (max_ref_rel, max_ref_abs) = ref_out
                .iter()
                .zip(&side_out)
                .fold((0.0f32, 0.0f32), |(mr, ma), (a, b)| {
                    let d = (a - b).abs();
                    (mr.max(d / b.abs().max(1.0)), ma.max(d))
                });
            assert!(
                max_ref_rel == 0.0,
                "{fmt} M={rows} routed_output GATHERED=1 MATRIX=0 vs GATHERED=0 must be bit-for-bit identical (rel {max_ref_rel}, abs {max_ref_abs})"
            );
            let (max_mat_rel, max_mat_abs) = mat_out
                .iter()
                .zip(&side_out)
                .fold((0.0f32, 0.0f32), |(mr, ma), (a, b)| {
                    let d = (a - b).abs();
                    (mr.max(d / b.abs().max(1.0)), ma.max(d))
                });
            assert!(
                max_mat_rel <= 3e-2,
                "{fmt} M={rows} routed_output GATHERED=1 MATRIX=1 vs GATHERED=0 max rel {max_mat_rel} (abs {max_mat_abs})"
            );
            eprintln!(
                "PASS {fmt} M={rows}: gate_up rel={max_gu_rel:.3e}, output_m0 rel={max_ref_rel:.3e}, output_m1 rel={max_mat_rel:.3e}"
            );
        }
    }
}

fn native_35b_shared_route_cases(
    device: &seismic::Device,
    row_counts: &[usize],
    mappings: &[SharedRouteMappings],
    reference_simdgroups: &[u64],
) {
    let charges = seismic::Charges::tally(device);
    let block = Qwen35b::new(&device);
    let (h, e, k, f, s) = (
        Qwen35b::HIDDEN as u64,
        Qwen35b::EXPERTS as u64,
        Qwen35b::CHOICES as u64,
        Qwen35b::FEATURES as u64,
        Qwen35b::SHARED as u64,
    );
    let bf16 = seismic::Element::bf16();
    let (q4k, q8) = (element(&device, "q4k"), element(&device, "q8g32s"));
    let norm = bf16_tensor(&device, &[h], &block.norm);
    let router = bf16_tensor(&device, &[e, h], &block.router);
    let shared_router = f32_tensor(&device, &[h], &block.shared_router);
    let unscaled = absent(&device);
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for &rows in row_counts {
        let m = rows as u64;
        let residual = Qwen35b::residual(rows);
        let routing = block.route_mappings(&device, &residual, reference_simdgroups);
        let residual_tensor = f32_tensor(&device, &[m, h], &residual);
        for mappings in mappings {
            let expanded = declared::prepared(
                &device,
                &routed_expand::native_entry_with(routed_expand::Elements {
                    A: bf16,
                    EGW: q4k,
                    EUW: q4k,
                    SGW: q8,
                    SUW: q8,
                }),
                &decode_specialization::<routed_expand::Entry>(
                    &device,
                    &[("H", h), ("K", k), ("F", f), ("S", s)],
                    &mappings.expand,
                ),
            )
            .unwrap()
            .call(&charges, routed_expand::Args {
                normalized: &routing.normalized,
                routes: &routing.routes,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                shared_gate: &block.shared_gate,
                shared_up: &block.shared_up,
                gate_scale: &unscaled,
                up_scale: &unscaled,
            })
            .unwrap();
            let (expert_product, shared_product) =
                (read_bf16(&expanded.r0), read_bf16(&expanded.r1));
            for mapping in &mappings.routes {
                let label = format!("rows {rows} {mapping:?}");
                let mut routes = i32_tensor(&device, &[m, k], &vec![-7; rows * Qwen35b::CHOICES]);
                let mut scores =
                    f32_tensor(&device, &[m, k], &vec![-7.0; rows * Qwen35b::CHOICES]);
                let shared = declared::prepared(
                    &device,
                    &routed_route_shared::native_entry_with(routed_route_shared::Elements {
                        NW: bf16,
                        RW: bf16,
                        SRW: seismic::Element::f32(),
                        A: bf16,
                        SGW: q8,
                        SUW: q8,
                    }),
                    &specialize(
                        &route_statics(&[("H", h), ("E", e), ("K", k), ("S", s)], h, 0),
                        mapping,
                    ),
                )
                .unwrap()
                .call(&charges, routed_route_shared::Args {
                    residual: &residual_tensor,
                    norm: &norm,
                    router: &router,
                    shared_router: &shared_router,
                    shared_gate: &block.shared_gate,
                    shared_up: &block.shared_up,
                    routes: &mut routes,
                    scores: &mut scores,
                    eps: 1e-6,
                    normalize: 1,
                    expert_scale: &unscaled,
                })
                .unwrap();
                assert_eq!(read_i32(&routes), routing.routes_values, "{label} routes");
                assert_eq!(
                    bits(&read_f32(&scores)),
                    bits(&routing.scores_values),
                    "{label} scores"
                );
                assert_eq!(
                    bits(&read_bf16(&shared.r0)),
                    bits(&routing.normalized_values),
                    "{label} normalized"
                );
                assert_eq!(
                    bits(&read_f32(&shared.r1)),
                    bits(&routing.coefficient_values),
                    "{label} coefficient"
                );
                assert_eq!(
                    bits(&read_bf16(&shared.r2)),
                    bits(&shared_product),
                    "{label} shared product"
                );
            }
            for mapping in &mappings.choices {
                let choices = declared::prepared(
                    &device,
                    &routed_gate_up::native_entry_with(routed_gate_up::Elements {
                        A: bf16,
                        EGW: q4k,
                        EUW: q4k,
                    }),
                    &decode_specialization::<routed_gate_up::Entry>(
                        &device,
                        &[("H", h), ("K", k), ("F", f)],
                        mapping,
                    ),
                )
                .unwrap()
                .call(&charges, routed_gate_up::Args {
                    normalized: &routing.normalized,
                    routes: &routing.routes,
                    sources: &no_sources(&device, routing.routes.extents()[0], routing.routes.extents()[1]),
                    expert_gate: &block.expert_gate,
                    expert_up: &block.expert_up,
                    tier_gate: &no_tier(&block.expert_gate),
                    tier_up: &no_tier(&block.expert_up),
                    activation: 0,
                    glu_limit: &no_limit(&device),
                    gate_scale: &unscaled,
                    up_scale: &unscaled,
                })
                .unwrap()
                .value;
                assert_eq!(
                    bits(&read_bf16(&choices)),
                    bits(&expert_product),
                    "rows {rows} gate_up {mapping:?} choices' product"
                );
            }
        }
    }
}

/// The grouped capacity the executor sizes (`grouped_blocks`): tiles for
/// `m·k` choices plus one partial tile per receiving expert, of which there
/// are at most `min(e, m·k)`. Every row class from 9 rows (the first grouped
/// class) to 32 rows: below 32 rows the bound is smaller than the one padded
/// for all 256 experts, and the combined rows must keep every bit.
#[test]
fn native_35b_grouped_capacity_keeps_every_bit() {
    for device in seismic_native_tests::every_device() {
        native_35b_grouped_capacity_keeps_every_bit_on(&device);
    }
}

fn native_35b_grouped_capacity_keeps_every_bit_on(device: &seismic::Device) {
    let charges = seismic::Charges::tally(device);
    let block = Qwen35b::new(device);
    let (h, e, k, f, s, t) = (
        Qwen35b::HIDDEN as u64,
        Qwen35b::EXPERTS as u64,
        Qwen35b::CHOICES as u64,
        Qwen35b::FEATURES as u64,
        Qwen35b::SHARED as u64,
        Qwen35b::TILE as u64,
    );
    let bf16 = seismic::Element::bf16();
    for rows in 9usize..=32 {
        let residual = Qwen35b::residual(rows);
        let m = rows as u64;
        let routing = block.route(device, &residual);
        let residual_tensor = f32_tensor(device, &[m, h], &residual);
        let padded = group_blocks(m * k, e, t);
        let bounded = group_blocks(m * k, e.min(m * k), t);
        let pass = grouped_projection(
            routed_experts::native_entry_with(routed_experts::Elements {
                A: bf16,
                EGW: element(device, "q4k"),
                EUW: element(device, "q4k"),
                EDW: element(device, "q5k"),
            }),
            vec![("H", h), ("F", f), ("T", t), ("GS", 0), ("US", 0), ("LB", 0), ("CD", 1)],
            0,
        );
        let form = GroupedForm::default();
        for mapping in mapped::admitted("routed_experts", grouped_mappings(device), |mapping| pass.admits(device, Grouped { mapping, form: &form })) {
            // The default forms, CUDA's operand path at its first value, as
            // the 35B chain's.
            let configuration = Grouped { mapping: &mapping, form: &form };
            let combined = |blocks: u64| {
                let fill = |shape: &[u64]| {
                    i32_tensor(
                        device,
                        shape,
                        &vec![-9; shape.iter().product::<u64>() as usize],
                    )
                };
                let mut counts = fill(&[e]);
                let mut order = fill(&[blocks, t]);
                let mut inverse = fill(&[m, k]);
                let mut table = fill(&[blocks]);
                let mut used = fill(&[1]);
                let grouped = i32_tensor(device, &[1], &[m as i32]);
                declared::prepared(
                    device,
                    &routed_group::native_entry(),
                    &default_group_specialization(device, e, k),
                )
                .unwrap()
                .call(&charges, routed_group::Args {
                    first: &first_row(&device),
                    rows: &grouped,
                    routes: &routing.routes,
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut table,
                    used: &mut used,
                })
                .unwrap();
                let experts = pass
                    .kernel(device, configuration)
                .call(&charges, routed_experts::Args {
                    first: &first_row(&device),
                    rows: &grouped,
                    normalized: &routing.normalized,
                    order: &order,
                    blocks: &table,
                    used: &used,
                    expert_gate: &block.expert_gate,
                    expert_up: &block.expert_up,
                    expert_down: &block.expert_down,
                    map: &absent_map(device),
                    step: &absent_step(device),
                    records_gate: &block.expert_gate,
                    records_up: &block.expert_up,
                    records_down: &block.expert_down,
                    activation: 0,
                    glu_limit: &no_limit(device),
                    chunk_div: &no_chunk_div(device),
                    gate_scale: &absent(device),
                    up_scale: &absent(device),
                })
                .unwrap()
                .value;
                let combined = grouped_projection(
                    routed_combine::native_entry_with(routed_combine::Elements {
                        A: bf16,
                        SGW: element(device, "q8g32s"),
                        SUW: element(device, "q8g32s"),
                        SDW: element(device, "q8g32s"),
                    }),
                    joined_statics(&[("H", h), ("K", k), ("S", s)]),
                    0,
                )
                .kernel(device, configuration)
                .call(&charges, routed_combine::Args {
                    residual: &residual_tensor,
                    inject: &no_inject(&device, residual_tensor.extents()[0]),
                    expert_output: &experts,
                    inverse: &inverse,
                    scores: &routing.scores,
                    normalized: &routing.normalized,
                    coefficient: &routing.coefficient,
                    shared_gate: &block.shared_gate,
                    shared_up: &block.shared_up,
                    shared_down: &block.shared_down,
                })
                .unwrap()
                .value;
                read_f32(&combined)
                    .into_iter()
                    .map(f32::to_bits)
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                combined(bounded),
                combined(padded),
                "35B grouped rows {rows} mapping {mapping:?}: capacity {bounded} vs {padded}"
            );
        }
    }
}

/// The inject port of a single residual stream: no columns.
fn no_inject(device: &seismic::Device, rows: u64) -> seismic::Tensor {
    seismic::Tensor::zeros(&seismic::Charges::tally(device), seismic::Element::f32(), &[rows, 0]).unwrap()
}


// ---------------------------------------------------------------------------
// Expert streaming (routed.seismic's streaming section), on each backend
// implementing it.

// ---------------------------------------------------------------------------
// Expert streaming (routed.seismic's streaming section), on each backend
// implementing it.

/// The sequence the tests' steps publish under.
const STREAMING_SEQUENCE: i32 = 7;

/// The routing records the tests' layers keep, one a step in flight
/// (`FLIGHT`): neither the sequence nor a power of two, so the record a
/// step writes is its sequence's residue.
const FLIGHT: u64 = 3;

/// Store `value` as the u64 at `words[at]`, its low word first
/// (streaming_words.seismic's steps).
fn set_pair(words: &mut [i32], at: u64, value: u64) {
    words[at as usize] = value as u32 as i32;
    words[at as usize + 1] = (value >> 32) as u32 as i32;
}

/// The file table of `choices` choices of [`FLIGHT`] slots holding step
/// `q`'s request as a resolve publishes it (the count, then `requested`
/// each choice's word: an absent choice's expert, a held one's -1 -
/// expert), and where `answer` is some, its answer: each of `records`'
/// (choice, record word), then the slot's answer word.
fn file_words(choices: u64, q: u64, requested: &[i32], records: &[(u64, i32)], answer: Option<u64>) -> (SlotTable, Vec<i32>) {
    let table = SlotTable::file(FLIGHT, choices);
    let mut words = vec![0; table.words() as usize];
    let slot = table.lane(q, 0);
    words[(slot + constants::FILE_COUNT) as usize] = requested.len() as i32;
    for (choice, &word) in requested.iter().enumerate() {
        words[(slot + constants::FILE_ENTRY(choice as u64) + constants::FILE_CHOICE) as usize] = word;
    }
    set_pair(&mut words, slot + constants::SLOT_REQUEST, q);
    for &(choice, record) in records {
        words[(slot + constants::FILE_ENTRY(choice) + constants::FILE_RECORD) as usize] = record;
    }
    if let Some(answer) = answer {
        set_pair(&mut words, slot + constants::SLOT_ANSWER, answer);
    }
    (table, words)
}

/// The native device when its backend implements the streaming entries
/// (Metal and CUDA implement every one: one coverage, so `routed_step`
/// stands for them).
fn streaming_device() -> Option<seismic::Device> {
    let device = native_device()?;
    let implemented = routed_step::native_implementation(&device).unwrap().is_some();
    if seismic::testing::requested_backend().is_some() {
        assert!(implemented, "the requested backend must implement expert streaming");
    }
    implemented.then_some(device)
}

/// A host-shared i32 tensor holding `values` (`Tensor::shared`).
fn shared_i32(device: &seismic::Device, shape: &[u64], values: &[i32]) -> seismic::Tensor {
    let bytes = values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect::<Vec<_>>();
    shared_bytes(device, seismic::Element::i32(), shape, &bytes)
}

/// A host-shared tensor of `element` holding `bytes` (`Tensor::shared`).
fn shared_bytes(device: &seismic::Device, element: seismic::Element, shape: &[u64], bytes: &[u8]) -> seismic::Tensor {
    let tensor = seismic::Tensor::shared(&seismic::Charges::tally(device), element, shape).unwrap();
    // SAFETY: no device work uses the tensor yet.
    unsafe { tensor.write_shared(0, bytes).unwrap() };
    tensor
}

fn host_words(device: &seismic::Device, shape: &[u64]) -> seismic::Tensor {
    i32_tensor(device, shape, &vec![0; shape.iter().product::<u64>() as usize])
}

/// Waits (at most ten seconds) until word `index` of a shared tensor holds
/// `value`.
fn await_shared_word(tensor: &seismic::Tensor, index: u64, value: i32) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while tensor.load_acquire(4 * index).unwrap() as i32 != value {
        assert!(
            std::time::Instant::now() < deadline,
            "word {index} never held {value}"
        );
        std::hint::spin_loop();
    }
}

/// A slot table's pulse as a live host's exchange beats it (every lane's
/// SLOT_PULSE every PULSE_MS), until it drops: every table a test's device
/// waits on beats, as a load's do, so no wait here outlives its pulse.
struct Pulse {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

fn pulse(tensor: &seismic::Tensor, table: SlotTable) -> Pulse {
    let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let (beaten, stopped) = (tensor.clone(), stop.clone());
    let lanes = (0..table.slots())
        .flat_map(|slot| (0..table.lanes()).map(move |lane| table.lane(slot, lane) + constants::SLOT_PULSE))
        .collect::<Vec<_>>();
    let beat = move |beat: u32| {
        for &word in &lanes {
            beaten.store_release(4 * word, beat).unwrap();
        }
    };
    beat(1);
    let thread = std::thread::spawn(move || {
        for count in 2u32.. {
            if stopped.load(std::sync::atomic::Ordering::Acquire) {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(constants::PULSE_MS));
            beat(count);
        }
    });
    Pulse { stop, thread: Some(thread) }
}

/// A table's words with every lane's pulse zero, as a table is made: what
/// a test compares, its beats aside.
fn unpulsed(mut words: Vec<i32>, table: SlotTable) -> Vec<i32> {
    for slot in 0..table.slots() {
        for lane in 0..table.lanes() {
            words[(table.lane(slot, lane) + constants::SLOT_PULSE) as usize] = 0;
        }
    }
    words
}

impl Drop for Pulse {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Release);
        if let Some(thread) = self.thread.take() {
            thread.join().unwrap();
        }
    }
}

/// One routed tensor of a model's experts as its GGUF stores it: the
/// stored (GGUF) and resident elements and the [rows, columns] of a matrix.
#[derive(Clone, Copy)]
struct StreamedKind {
    source: seismic::Element,
    resident: seismic::Element,
    matrix: [u64; 2],
}

impl StreamedKind {
    /// Gate, up and down.
    fn qwen35b(device: &seismic::Device) -> [Self; 3] {
        Self::qwen35b_in(resident_layout(device))
    }

    /// Gate, up and down, resident in `layout`.
    fn qwen35b_in(layout: registry::Layout) -> [Self; 3] {
        let (h, f) = (Qwen35b::HIDDEN as u64, Qwen35b::FEATURES as u64);
        [
            ("gguf_q4_k", "q4k", [f, h]),
            ("gguf_q4_k", "q4k", [f, h]),
            ("gguf_q5_k", "q5k", [h, f]),
        ]
        .map(|(source, resident, matrix)| Self {
            source: seismic::Element::named(source).unwrap(),
            resident: element_in(resident, layout),
            matrix,
        })
    }

    /// DeepSeek V4.1's MXFP4 gate (and up, the same form) and down, at its
    /// shape: gate [F 2304, H 5120], rows of 160 packets of 17 bytes (2720),
    /// and down [H 5120, F 2304], rows of 72 (1224). A landing converts an
    /// entry's three tensors together, so their F and H are one record's.
    fn v41_mxfp4(device: &seismic::Device) -> [Self; 2] {
        let layout = resident_layout(device);
        let (h, f) = (160 * 32, 72 * 32);
        [[f, h], [h, f]].map(|matrix| Self {
            source: seismic::Element::named("gguf_mxfp4").unwrap(),
            resident: element_in("mxfp4g32", layout),
            matrix,
        })
    }

    /// GLM-5.3-Flash's FP8 gate (and up, the same form) and down under a
    /// grid of block scales, a planar source (`source`'s codes, then its
    /// grid; the tile is its name's) resident as `resident`, at a shape of
    /// whole tiles: gate [F 256, H 512] and down [H 512, F 256].
    fn glm_fp8(device: &seismic::Device, source: &str, resident: &str) -> [Self; 2] {
        let layout = resident_layout(device);
        let (h, f) = (512, 256);
        [[f, h], [h, f]].map(|matrix| Self {
            source: seismic::Element::named(source).unwrap(),
            resident: element_in(resident, layout),
            matrix,
        })
    }

    fn shape(&self, count: u64) -> [u64; 3] {
        [count, self.matrix[0], self.matrix[1]]
    }

    /// Expert `expert`'s stored matrix: pseudo-random whole packets brought
    /// into the conversion's domain, every byte below 0x78 so that no
    /// 16-bit float scale is infinite or NaN (a NaN row would make a ReLU²
    /// product zero whatever its source); a dense BF16 matrix's values
    /// finite, of both signs.
    fn stored(&self, expert: usize, kind: usize) -> Vec<u8> {
        if self.source == seismic::Element::bf16() {
            return (0..(self.matrix[0] * self.matrix[1]) as u32)
                .flat_map(|index| {
                    let x = index.wrapping_add(expert as u32 * 7919 + kind as u32 * 104_729).wrapping_mul(2_654_435_761);
                    ((0x3c00 + (x >> 20) % 0x0700) as u16 | (((x >> 9) & 1) as u16) << 15).to_le_bytes()
                })
                .collect();
        }
        let bytes = self.source.canonical_byte_len(&self.shape(1)).unwrap() as usize;
        let raw = (0..bytes as u32)
            .map(|index| {
                let x = index
                    .wrapping_add(expert as u32 * 7919 + kind as u32 * 104_729)
                    .wrapping_mul(2_654_435_761);
                ((x >> 13) % 0x78) as u8
            })
            .collect();
        self.resident.repack_source(self.source, &self.shape(1), raw).unwrap()
    }

    /// The resident import of a stored matrix: a dense BF16 matrix's
    /// bytes themselves, or each element widened to F32 (`import_dense`).
    fn import(&self, stored: &[u8]) -> Vec<u8> {
        if self.source == seismic::Element::bf16() {
            return match self.resident == self.source {
                true => stored.to_vec(),
                false => stored.chunks_exact(2).flat_map(|bits| (u32::from(u16::from_le_bytes([bits[0], bits[1]])) << 16).to_le_bytes()).collect(),
            };
        }
        self.resident
            .repack_host(self.source, &self.shape(1), stored)
            .unwrap()
    }

    fn slot_bytes(&self) -> usize {
        self.resident.canonical_byte_len(&self.shape(1)).unwrap() as usize
    }

    /// A [count, rows, columns] tensor of `element` whose matrix i is
    /// `matrix(i)`, zero bytes where it is `None`.
    fn tensor<'a>(
        &self,
        device: &seismic::Device,
        element: seismic::Element,
        count: u64,
        matrix: impl Fn(usize) -> Option<&'a [u8]>,
    ) -> seismic::Tensor {
        let per = element.canonical_byte_len(&self.shape(1)).unwrap() as usize;
        let mut bytes = vec![0u8; per * count as usize];
        for index in 0..count as usize {
            if let Some(matrix) = matrix(index) {
                bytes[index * per..(index + 1) * per].copy_from_slice(matrix);
            }
        }
        seismic::Tensor::from_host(&seismic::Charges::tally(device), element, &self.shape(count), &bytes).unwrap()
    }
}

/// The granule pool of `contract`'s store for record stores of `layouts`'
/// records, its granules each the largest record and its blocks of
/// `per_block` granules.
fn record_pool(device: &seismic::Device, contract: seismic::Contract, per_block: u64, layouts: &[seismic::SlabLayout]) -> seismic::Pool {
    let granule = layouts.iter().map(|layout| layout.slab_bytes.next_multiple_of(layout.slab_alignment)).max().unwrap().next_multiple_of(256);
    seismic::Pool::open(&seismic::PoolCharges::one(&seismic::Charges::tally(device)), contract, granule, per_block * granule).unwrap()
}

/// The regions of a record store of `element` over `shape` (`[records,
/// ...record]`): one, a record a row.
fn record_regions(element: seismic::Element, shape: &[u64]) -> [seismic::SlabRegion; 1] {
    [seismic::SlabRegion { element, row_shape: shape[1..].to_vec() }]
}

/// The layout of one record of `element` over `shape`.
fn record_layout(element: seismic::Element, shape: &[u64]) -> seismic::SlabLayout {
    seismic::SlabLayout::for_regions(1, shape[0], &record_regions(element, shape)).unwrap()
}

/// A record store in `pool` of `element` over `shape`, a slab a record,
/// every record holding `bytes`: the records as a kernel's record port
/// binds them, and the store, which must outlive them.
fn record_store(charges: &seismic::Charges, pool: &seismic::Pool, element: seismic::Element, shape: &[u64], bytes: &[u8]) -> (seismic::Tensor, seismic::SlabTensor) {
    let records = shape[0];
    let store = seismic::SlabTensor::in_pool(charges, pool, 1, records, &record_regions(element, shape)).unwrap();
    let per = bytes.len().checked_div(records as usize).unwrap_or(0);
    assert_eq!(per * records as usize, bytes.len(), "record bytes must divide evenly across {records} records");
    for record in 0..records {
        store.add_slab(seismic::SlabFill::Zeroed).unwrap();
        let start = record as usize * per;
        store.region_rows(0, record, 1).unwrap().write_from_host(&bytes[start..start + per]).unwrap();
    }
    (store.logical_region(0).unwrap(), store)
}

/// A record form a host tier serves on the 3090: its tensors' kinds, gate
/// (gated records only), up and down.
struct ServedForm {
    gate: Option<StreamedKind>,
    up: StreamedKind,
    down: StreamedKind,
}

impl ServedForm {
    /// Nemotron 3.5 Lightning's up-only records (F 1856, H 2688).
    fn lightning(device: &seismic::Device) -> Self {
        let layout = resident_layout(device);
        let (h, f) = (2688u64, 1856u64);
        let [up, down] = [("gguf_q5_0", "q5g32s", [f, h]), ("gguf_q8_0", "q8g32s", [h, f])].map(
            |(source, resident, matrix)| StreamedKind {
                source: seismic::Element::named(source).unwrap(),
                resident: element_in(resident, layout),
                matrix,
            },
        );
        Self { gate: None, up, down }
    }

    /// The record's tensors' kinds: gate (where gated), up and down.
    fn kinds(&self) -> Vec<StreamedKind> {
        self.gate.iter().copied().chain([self.up, self.down]).collect()
    }
}

/// A decode step's sources, each choice's in the bank, in the host tier or
/// some of each (an even expert's in the bank).
#[derive(Clone, Copy, Debug)]
enum Served {
    Bank,
    Tier,
    Mixed,
}

/// Where each expert's records lie in `TierServing`'s stores: expert x in
/// bank record E - 1 - x and in tier record (5 x + 3) mod E.
struct TierServing {
    experts: u64,
    /// Each tensor's bank, tier (with its store) and decoy bank (every
    /// record expert 0's).
    stores: Vec<(seismic::Tensor, (seismic::Tensor, seismic::SlabTensor), seismic::Tensor)>,
}

impl TierServing {
    /// Expert `x`'s bank record.
    fn bank_record(&self, expert: u64) -> u64 {
        self.experts - 1 - expert
    }

    /// Expert `x`'s tier record.
    fn tier_record(&self, expert: u64) -> u64 {
        (5 * expert + 3) % self.experts
    }

    /// The stores of `kinds`' records over `experts` experts (a power of
    /// two, so 5 x + 3 permutes them), each expert's the resident import of
    /// its stored bytes.
    fn new(device: &seismic::Device, kinds: &[StreamedKind], experts: u64) -> Self {
        let charges = seismic::Charges::tally(device);
        let mut serving = Self { experts, stores: Vec::new() };
        let layouts = kinds.iter().map(|kind| record_layout(kind.resident, &kind.shape(experts))).collect::<Vec<_>>();
        let pool = record_pool(device, seismic::Contract::Shared, experts, &layouts);
        for (index, kind) in kinds.iter().enumerate() {
            let imports = (0..experts as usize).map(|expert| kind.import(&kind.stored(expert, index))).collect::<Vec<_>>();
            let bank = kind.tensor(device, kind.resident, experts, |record| Some(&imports[(experts - 1) as usize - record]));
            let mut tier = vec![Vec::new(); experts as usize];
            for expert in 0..experts {
                tier[serving.tier_record(expert) as usize] = imports[expert as usize].clone();
            }
            let tier = record_store(&charges, &pool, kind.resident, &kind.shape(experts), &tier.concat());
            let decoy = kind.tensor(device, kind.resident, experts, |_| Some(&imports[0]));
            serving.stores.push((bank, tier, decoy));
        }
        serving
    }

    /// The sources of `routes` served as `served`.
    fn sources(&self, device: &seismic::Device, rows: u64, choices: u64, routes: &[i32], served: Served) -> seismic::Tensor {
        let records = routes
            .iter()
            .map(|&expert| {
                let expert = expert as u64;
                match (served, expert % 2) {
                    (Served::Bank, _) | (Served::Mixed, 0) => self.bank_record(expert) as i32,
                    _ => -2 - self.tier_record(expert) as i32,
                }
            })
            .collect::<Vec<_>>();
        decode_sources(device, rows, choices, &records)
    }

    /// Tensor `index`'s (bank, tier) as `served` reads them: in the tier,
    /// over the decoy bank no source names.
    fn stores(&self, index: usize, served: Served) -> (&seismic::Tensor, &seismic::Tensor) {
        let (bank, (tier, _), decoy) = &self.stores[index];
        match served {
            Served::Tier => (decoy, tier),
            _ => (bank, tier),
        }
    }
}

/// A streamed layer's gate/up in two passes (`routed_gate_up_part`: the early
/// pass before the tier wait, the late pass after it) forms, bit for bit, the
/// product `routed_gate_up` forms in one pass over the same rows with the
/// sources the wait left, for M = 1 to VERIFY_ROWS rows (Metal's two-row and
/// several-row launches), whichever choices the route left absent (none,
/// alternate experts, all). The rows share experts, and the odd rows are
/// front rows ([`front_sharing_routes`]): a front row's absent choice of an
/// expert an exact row also chose is sourced by the wait, its record shared,
/// as resolve loads it; any other absent choice of it no wait sources (-1
/// after it too), so it holds a zero product. Where the backend declares a
/// gathered form (`GATHERED`), both entries run each form.
#[test]
fn gate_up_in_two_passes_forms_the_one_pass_product() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    // The gathered form, where the passes declare it as the gate/up does.
    let declared = [
        routed_gate_up::native_implementation(&device).unwrap().expect("every backend implements the gate/up"),
        routed_gate_up_part::native_implementation(&device).unwrap().expect("a streaming backend implements the gate/up passes"),
    ]
    .map(|implementation| implementation.params.iter().any(|parameter| parameter.name == "GATHERED"));
    assert_eq!(declared[0], declared[1], "the gate/up passes declare the gathered form as the gate/up does");
    let decode = decode_mappings(&device);
    // Each case's mapping, shared by the one-pass gate/up and the passes, in
    // each declared form.
    let forms: &[u64] = if declared[0] { &[0, 1] } else { &[0] };
    let mappings = [&decode[0], &decode[decode.len() - 1]]
        .into_iter()
        .flat_map(|mapping| {
            forms.iter().map(move |&form| {
                let mut mapping = mapping.clone();
                if declared[0] {
                    mapping.push(("GATHERED", form));
                }
                mapping
            })
        })
        .collect::<Vec<_>>();
    let bf16 = seismic::Element::bf16();
    let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let kinds = StreamedKind::qwen35b(&device);
    let (h, f, k, e) = (Qwen35b::HIDDEN as u64, Qwen35b::FEATURES as u64, Qwen35b::CHOICES as u64, 16u64);
    let (ku, fu) = (k as usize, f as usize);
    let serving = TierServing::new(&device, &kinds, e);
    let (gate, tier_gate) = serving.stores(0, Served::Bank);
    let (up, tier_up) = serving.stores(1, Served::Bank);
    let (limit, gate_scale, up_scale) = (no_limit(&device), absent(&device), absent(&device));
    let mut cases = 0usize;
    // A front row's absent choices: skipped, and sourced by the wait as an
    // exact row chose the same expert.
    let mut fronts = [0usize; 2];
    for mapping in &mappings {
        let one = routed_gate_up::native_for_device_with(
            &device,
            routed_gate_up::Elements { A: bf16, EGW: kinds[0].resident, EUW: kinds[1].resident },
            &decode_specialization::<routed_gate_up::Entry>(&device, &[("H", h), ("K", k), ("F", f)], mapping),
        )
        .unwrap();
        let part = routed_gate_up_part::native_for_device_with(
            &device,
            routed_gate_up_part::Elements { A: bf16, EGW: kinds[0].resident, EUW: kinds[1].resident },
            &decode_specialization::<routed_gate_up_part::Entry>(&device, &[("H", h), ("K", k), ("F", f)], mapping),
        )
        .unwrap();
        for m in 1..=constants::VERIFY_ROWS {
            let routes_values = front_sharing_routes(m, k, e);
            let routes = i32_tensor(&device, &[m, k], &routes_values);
            let normalized_values = pattern((m * h) as usize, 73, 1.0);
            let normalized = bf16_tensor(&device, &[m, h], &normalized_values);
            let choices = (m * k) as usize;
            let records = routes_values.iter().map(|&expert| serving.bank_record(expert as u64) as i32).collect::<Vec<_>>();
            // The experts the route left absent (every choice of one is, as the route copies an
            // expert's first source): none, every other one, all.
            for (label, absent_expert) in [
                ("none absent", (|_: i32| false) as fn(i32) -> bool),
                ("alternate experts absent", |expert| expert % 2 == 1),
                ("all absent", |_| true),
            ] {
                let label = format!("rows {m} {mapping:?} {label}");
                let front = |choice: usize| (choice / ku) % 2 == 1;
                // An exact row's choice of an expert, which its wait sources.
                let exact_chose = |expert: i32| (0..choices).any(|other| !front(other) && routes_values[other] == expert);
                let early_records = (0..choices)
                    .map(|choice| if absent_expert(routes_values[choice]) { -1 } else { records[choice] })
                    .collect::<Vec<_>>();
                // The wait sources every absent choice of an expert an exact
                // row chose, a front row's among them (its record shared),
                // and no other: a front row skips those.
                let waited = (0..choices)
                    .map(|choice| match front(choice) && !exact_chose(routes_values[choice]) {
                        true => early_records[choice],
                        false => records[choice],
                    })
                    .collect::<Vec<_>>();
                for choice in (0..choices).filter(|&choice| front(choice) && early_records[choice] == -1) {
                    fronts[usize::from(waited[choice] != -1)] += 1;
                }
                let (early, full) = (decode_sources(&device, m, k, &early_records), decode_sources(&device, m, k, &waited));
                let flight = 2u64;
                let sequence = 3u64;
                let width = constants::ROUTING_WORDS(choices as u64) as usize;
                let mut ring = vec![0; flight as usize * width];
                let slot = (sequence % flight) as usize;
                for choice in 0..choices {
                    ring[slot * width + constants::ROUTING_SOURCE(choices as u64, choice as u64) as usize] = early_records[choice];
                }
                let routing = shared_i32(&device, &[flight, width as u64], &ring);
                let step = shared_i32(&device, &[constants::STEP_WORDS], &step_words(sequence));
                // The product starts as another step's leftovers: the early pass writes every row of it.
                let mut product = bf16_tensor(&device, &[m, k, f], &vec![0.375; (m * k * f) as usize]);
                for (late, sources) in [(0, &early), (1, &full)] {
                    part.call(&charges, routed_gate_up_part::Args {
                        normalized: &normalized,
                        routes: &routes,
                        sources,
                        expert_gate: gate,
                        expert_up: up,
                        tier_gate,
                        tier_up,
                        activation: 0,
                        glu_limit: &limit,
                        gate_scale: &gate_scale,
                        up_scale: &up_scale,
                        routing: &routing,
                        step: &step,
                        late,
                        product: &mut product,
                    })
                    .unwrap();
                }
                let product = bits(&read_bf16(&product));
                let one_pass = one
                    .call(&charges, routed_gate_up::Args {
                        normalized: &normalized,
                        routes: &routes,
                        sources: &full,
                        expert_gate: gate,
                        expert_up: up,
                        tier_gate,
                        tier_up,
                        activation: 0,
                        glu_limit: &limit,
                        gate_scale: &gate_scale,
                        up_scale: &up_scale,
                    })
                    .unwrap()
                    .value;
                let one_pass = bits(&read_bf16(&one_pass));
                for row in (0..m as usize).filter(|&row| waited[row * ku..(row + 1) * ku].iter().any(|&source| source != -1)) {
                    assert!(one_pass[row * ku * fu..(row + 1) * ku * fu].iter().any(|&value| value != 0), "{label}: row {row} has a product");
                }
                assert_eq!(product, one_pass, "{label}: the two passes against one");
                cases += 1;
            }
        }
    }
    assert!(fronts.iter().all(|&count| count > 0), "a front row's absent choices were skipped and waited for {fronts:?} times");
    println!("gate/up passes on {:?}: {cases} cases against one pass", device.backend());
}

/// Native GPU verification of `routed_down_project` two-pass (`mode=0` early +
/// `mode=3` late) and `routed_down_sited` with empty site ports (`FLIGHT=0, SW=0`)
/// against single-pass `routed_down_project(mode=0)` and `routed_down`, across
/// both summed (`GATHERED=0`) and gathered (`GATHERED=1`) forms and M in {1, 4}.
#[test]
fn down_project_in_two_passes_and_unsited_join_match_one_pass() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let impl_info = routed_down_project::native_implementation(&device)
        .unwrap()
        .expect("a streaming backend implements routed_down_project");
    let has_param = |name: &str| {
        impl_info.params.iter().any(|p| p.name == name)
            || impl_info.launches.iter().any(|l| l.params.iter().any(|p| p.name == name))
    };
    let declared = has_param("GATHERED");
    let forms: &[u64] = if declared { &[0, 1] } else { &[0] };
    let decode = decode_mappings(&device);
    let mappings: Vec<Vec<(&'static str, u64)>> = [&decode[0], &decode[decode.len() - 1]]
        .into_iter()
        .flat_map(|mapping| {
            let filtered: Vec<(&'static str, u64)> =
                mapping.iter().copied().filter(|(name, _)| has_param(name)).collect();
            forms.iter().map(move |&form| {
                let mut m = filtered.clone();
                if declared {
                    m.push(("GATHERED", form));
                }
                if has_param("GATHER_TPW") && !m.iter().any(|(name, _)| *name == "GATHER_TPW") {
                    m.push(("GATHER_TPW", 2));
                }
                m
            })
        })
        .collect();
    let (bf16, f32_el) = (seismic::Element::bf16(), seismic::Element::f32());
    let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let kinds = StreamedKind::qwen35b(&device);
    let (h, f, k, e) = (Qwen35b::HIDDEN as u64, Qwen35b::FEATURES as u64, Qwen35b::CHOICES as u64, 16u64);
    let serving = TierServing::new(&device, &kinds, e);
    let (down_stack, tier_down) = serving.stores(2, Served::Bank);
    let sited_join = routed_down_sited::native_for_device_with(
        &device,
        routed_down_sited::Elements { A: bf16, R: f32_el },
        &decode_specialization::<routed_down_sited::Entry>(&device, &[("H", h), ("K", k)], &[]),
    )
    .unwrap();
    let empty_site = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap();
    let empty_site_output =
        seismic::Tensor::zeros(&charges, f32_el, &[0, constants::VERIFY_ROWS, h]).unwrap();
    let policy = shared_i32(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);
    let mut cases = 0usize;
    let mut forms_tested = [false; 2];
    for mapping in &mappings {
        let Ok(one_down) = routed_down::native_for_device_with(
            &device,
            routed_down::Elements { A: bf16, EDW: kinds[2].resident, R: f32_el },
            &decode_specialization::<routed_down::Entry>(&device, &[("H", h), ("K", k), ("F", f)], mapping),
        ) else {
            continue;
        };
        let project = routed_down_project::native_for_device_with(
            &device,
            routed_down_project::Elements { A: bf16, EDW: kinds[2].resident },
            &decode_specialization::<routed_down_project::Entry>(&device, &[("H", h), ("K", k), ("F", f)], mapping),
        )
        .unwrap();
        let form = mapping.iter().find(|(name, _)| *name == "GATHERED").map_or(0, |(_, v)| *v as usize);
        forms_tested[form] = true;
        for m in [1u64, 4u64] {
            let routes_values = front_sharing_routes(m, k, e);
            let routes = i32_tensor(&device, &[m, k], &routes_values);
            let product = bf16_tensor(&device, &[m, k, f], &pattern((m * k * f) as usize, 41, 1.0));
            let base = f32_tensor(&device, &[m, h], &pattern((m * h) as usize, 19, 1.0));
            let weights = f32_tensor(&device, &[m, k], &pattern((m * k) as usize, 11, 0.25));
            let choices = (m * k) as usize;
            let records = routes_values.iter().map(|&expert| serving.bank_record(expert as u64) as i32).collect::<Vec<_>>();
            for (label, absent_expert) in [
                ("none absent", (|_: i32| false) as fn(i32) -> bool),
                ("alternate experts absent", |expert| expert % 2 == 1),
                ("all absent", |_| true),
            ] {
                let label = format!("rows {m} {mapping:?} {label}");
                let early_records = (0..choices)
                    .map(|choice| if absent_expert(routes_values[choice]) { -1 } else { records[choice] })
                    .collect::<Vec<_>>();
                let (early, full) = (decode_sources(&device, m, k, &early_records), decode_sources(&device, m, k, &records));
                let flight = 2u64;
                let sequence = 3u64;
                let width = constants::ROUTING_WORDS(choices as u64) as usize;
                let mut ring = vec![0; flight as usize * width];
                let slot = (sequence % flight) as usize;
                for choice in 0..choices {
                    ring[slot * width + constants::ROUTING_SOURCE(choices as u64, choice as u64) as usize] = early_records[choice];
                }
                let routing = shared_i32(&device, &[flight, width as u64], &ring);
                let step = shared_i32(&device, &[constants::STEP_WORDS], &step_words(sequence));
                let mut split_pub = bf16_tensor(&device, &[m, k, h], &vec![0.375; (m * k * h) as usize]);
                for (mode, sources) in [(0, &early), (3, &full)] {
                    project
                        .call(&charges, routed_down_project::Args {
                            product: &product,
                            routes: &routes,
                            sources,
                            expert_down: down_stack,
                            tier_down,
                            routing: &routing,
                            step: &step,
                            mode,
                            published: &mut split_pub,
                        })
                        .unwrap();
                }
                let mut single_pub = bf16_tensor(&device, &[m, k, h], &vec![0.375; (m * k * h) as usize]);
                project
                    .call(&charges, routed_down_project::Args {
                        product: &product,
                        routes: &routes,
                        sources: &full,
                        expert_down: down_stack,
                        tier_down,
                        routing: &routing,
                        step: &step,
                        mode: 0,
                        published: &mut single_pub,
                    })
                    .unwrap();
                assert_eq!(
                    bits(&read_bf16(&split_pub)),
                    bits(&read_bf16(&single_pub)),
                    "{label}: two-pass mode=0+mode=3 published vs single-pass mode=0"
                );
                let mut empty_site_mut = empty_site.clone();
                let joined = sited_join
                    .call_answered(&charges, routed_down_sited::Args {
                        base: &base,
                        published: &split_pub,
                        sources: &full,
                        weights: &weights,
                        step: &step,
                        site: &mut empty_site_mut,
                        site_output: &empty_site_output,
                    })
                    .unwrap()
                    .value;
                let direct = one_down
                    .call(&charges, routed_down::Args {
                        base: &base,
                        product: &product,
                        routes: &routes,
                        sources: &full,
                        weights: &weights,
                        expert_down: down_stack,
                        tier_down,
                        policy: &policy,
                    })
                    .unwrap()
                    .value;
                assert_eq!(
                    bits(&read_f32(&joined)),
                    bits(&read_f32(&direct)),
                    "{label}: unsited FLIGHT=0 routed_down_sited vs routed_down"
                );
                cases += 1;
            }
        }
    }
    assert!(cases > 0, "at least one down_project case must run");
    assert!(forms_tested[0], "summed (GATHERED=0) form must run");
    if declared {
        assert!(forms_tested[1], "gathered (GATHERED=1) form must run");
    }
    println!("down_project mode=3 + unsited join on {:?}: {cases} cases bit-exact", device.backend());
}

/// Decode rows `rows` of `choices` choices over `experts` experts (at least
/// 4 `choices`), each exact (even) row choosing even experts, row m's choice
/// k (4 m + 2 k) mod E, rows sharing them; each front (odd) row choosing
/// its even choices as the exact row before it does and its odd ones odd
/// experts no exact row chooses ((2 (k + m) + 1) mod E).
fn front_sharing_routes(rows: u64, choices: u64, experts: u64) -> Vec<i32> {
    (0..rows)
        .flat_map(|row| {
            (0..choices).map(move |choice| {
                let expert = match (row % 2, choice % 2) {
                    (0, _) => 4 * row + 2 * choice,
                    (_, 0) => 4 * (row - 1) + 2 * choice,
                    _ => 2 * (choice + row) + 1,
                };
                (expert % experts) as i32
            })
        })
        .collect()
}

/// Decode rows `rows` of `choices` choices over `experts` experts, choice k
/// of row m expert (`stride` m + 2 k) mod E: distinct within a row, rows
/// sharing experts (the gathered forms' case).
fn shared_routes(rows: u64, choices: u64, experts: u64, stride: u64) -> Vec<i32> {
    (0..rows)
        .flat_map(|row| (0..choices).map(move |choice| ((stride * row + 2 * choice) % experts) as i32))
        .collect()
}

/// The decode entries read a choice's records in place from the host tier
/// (sources -2 - t) bit for bit as from the same bytes in bank records, and
/// a launch serving some choices from each as serving all from the bank:
/// the gated `routed_gate_up` and `routed_output` over the 35B's Q4_K and
/// Q5_K records, and the up-only `routed_up` and `routed_down` over Nemotron
/// 3.5 Lightning's Q5_0 and Q8_0 ones, at one row (the per-choice launches)
/// and several (the gathered ones), rows sharing experts, at two decode
/// mappings; the tier read over a decoy bank no source names. On every
/// streaming backend.
#[test]
fn streaming_tier_records_serve_as_bank_records() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let mappings = decode_mappings(&device);
    let mappings = [&mappings[0], &mappings[mappings.len() - 1]];
    let bf16 = seismic::Element::bf16();
    let bits = |values: &[f32]| values.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let served = [Served::Bank, Served::Tier, Served::Mixed];

    // Gated: the 35B.
    let kinds = StreamedKind::qwen35b(&device);
    let (h, f, k, s, e) = (Qwen35b::HIDDEN as u64, Qwen35b::FEATURES as u64, Qwen35b::CHOICES as u64, Qwen35b::SHARED as u64, 16u64);
    let serving = TierServing::new(&device, &kinds, e);
    let shared_down = bf16_tensor(&device, &[h, s], &pattern((h * s) as usize, 71, 0.05));
    for (index, mapping) in mappings.iter().enumerate() {
        let gate_up = declared::prepared(
            &device,
            &routed_gate_up::native_entry_with(routed_gate_up::Elements { A: bf16, EGW: kinds[0].resident, EUW: kinds[1].resident }),
            &decode_specialization::<routed_gate_up::Entry>(&device, &[("H", h), ("K", k), ("F", f)], mapping),
        )
        .unwrap();
        let output = declared::prepared(
            &device,
            &routed_output::native_entry_with(routed_output::Elements { A: bf16, EDW: kinds[2].resident, SDW: bf16, NW: seismic::Element::f32() }),
            &decode_specialization::<routed_output::Entry>(
                &device,
                &[("H", h), ("K", k), ("F", f), ("S", s)],
                &output_mapping(&device, index, mapping),
            ),
        )
        .unwrap();
        for m in [1u64, 4, 8] {
            let routes_values = shared_routes(m, k, e, 5);
            let routes = i32_tensor(&device, &[m, k], &routes_values);
            let normalized = bf16_tensor(&device, &[m, h], &pattern((m * h) as usize, 73, 1.0));
            let residual = f32_tensor(&device, &[m, h], &pattern((m * h) as usize, 79, 1.0));
            let scores = f32_tensor(&device, &[m, k], &pattern((m * k) as usize, 83, 0.5));
            let coefficient = f32_tensor(&device, &[m], &pattern(m as usize, 89, 0.5));
            let shared_product = bf16_tensor(&device, &[m, s], &pattern((m * s) as usize, 97, 0.5));
            let values = served.map(|served| {
                let sources = serving.sources(&device, m, k, &routes_values, served);
                let (gate, tier_gate) = serving.stores(0, served);
                let (up, tier_up) = serving.stores(1, served);
                let (down, tier_down) = serving.stores(2, served);
                let product = gate_up
                    .call(&charges, routed_gate_up::Args {
                        normalized: &normalized,
                        routes: &routes,
                        sources: &sources,
                        expert_gate: gate,
                        expert_up: up,
                        tier_gate,
                        tier_up,
                        activation: 0,
                        glu_limit: &no_limit(&device),
                        gate_scale: &absent(&device),
                        up_scale: &absent(&device),
                    })
                    .unwrap()
                    .value;
                let value = output
                    .call(&charges, routed_output::Args {
                        residual: &residual,
                        inject: &no_inject(&device, m),
                        expert_product: &product,
                        shared_product: &shared_product,
                        routes: &routes,
                        sources: &sources,
                        scores: &scores,
                        coefficient: &coefficient,
                        expert_down: down,
                        tier_down,
                        shared_down: &shared_down,
                        operand_norm: &absent(&device),
                        operand_epsilon: 0.0,
                    })
                    .unwrap()
                    .value;
                (served, bits(&read_bf16(&product)), bits(&read_f32(&value)))
            });
            let (_, product, value) = &values[0];
            assert!(product.iter().any(|&bits| bits != 0), "35B rows {m} {mapping:?}: a product");
            for (served, served_product, served_value) in &values[1..] {
                let label = format!("35B rows {m} {mapping:?} {served:?}");
                assert_eq!(served_product, product, "{label}: gate/up product");
                assert_eq!(served_value, value, "{label}: output");
            }
        }
    }

    // Up-only: Nemotron 3.5 Lightning.
    let form = ServedForm::lightning(&device);
    let kinds = form.kinds();
    let (h, f, k, e) = (form.down.matrix[0], form.up.matrix[0], 6u64, 8u64);
    let serving = TierServing::new(&device, &kinds, e);
    for (index, mapping) in mappings.iter().enumerate() {
        let up = declared::prepared(
            &device,
            &routed_up::native_entry_with(routed_up::Elements { A: bf16, EUW: kinds[0].resident }),
            &decode_specialization::<routed_up::Entry>(&device, &[("H", h), ("K", k), ("F", f)], mapping),
        )
        .unwrap();
        let down = declared::prepared(
            &device,
            &routed_down::native_entry_with(routed_down::Elements { A: bf16, EDW: kinds[1].resident, R: seismic::Element::f32() }),
            &decode_specialization::<routed_down::Entry>(&device, &[("H", h), ("K", k), ("F", f)], &output_mapping(&device, index, mapping)),
        )
        .unwrap();
        for m in [1u64, 4, 8] {
            let routes_values = shared_routes(m, k, e, 3).iter().map(|&expert| (expert / 2 + 4 * (expert % 2)) % e as i32).collect::<Vec<_>>();
            let routes = i32_tensor(&device, &[m, k], &routes_values);
            let normalized = bf16_tensor(&device, &[m, h], &pattern((m * h) as usize, 101, 1.0));
            let base = f32_tensor(&device, &[m, h], &pattern((m * h) as usize, 103, 1.0));
            let weights = f32_tensor(&device, &[m, k], &pattern((m * k) as usize, 107, 0.5));
            let values = served.map(|served| {
                let sources = serving.sources(&device, m, k, &routes_values, served);
                let (expert_up, tier_up) = serving.stores(0, served);
                let (expert_down, tier_down) = serving.stores(1, served);
                let product = up
                    .call(&charges, routed_up::Args {
                        normalized: &normalized,
                        routes: &routes,
                        sources: &sources,
                        expert_up,
                        tier_up,
                        up_scale: &absent(&device),
                        activation: 2,
                    })
                    .unwrap()
                    .value;
                let value = down
                    .call(&charges, routed_down::Args {
                        base: &base,
                        product: &product,
                        routes: &routes,
                        sources: &sources,
                        weights: &weights,
                        expert_down,
                        tier_down,
                        policy: &i32_tensor(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]),
                    })
                    .unwrap()
                    .value;
                (served, bits(&read_bf16(&product)), bits(&read_f32(&value)))
            });
            let (_, product, value) = &values[0];
            assert!(product.iter().any(|&bits| bits != 0), "up-only rows {m} {mapping:?}: a product");
            for (served, served_product, served_value) in &values[1..] {
                let label = format!("up-only rows {m} {mapping:?} {served:?}");
                assert_eq!(served_product, product, "{label}: up product");
                assert_eq!(served_value, value, "{label}: down output");
            }
        }
    }
}

/// `routed_scratch_request` counts every choice of every row at the shapes
/// serving requests, each choice of a row routed apart: an expert only one
/// choice names is flagged, or its pass reads a scratch slot no round filled.
#[test]
fn a_scratch_request_counts_every_choice_of_every_row() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let sequence = STREAMING_SEQUENCE;
    let step = i32_tensor(&device, &[constants::STEP_WORDS], &step_words(sequence as u64));
    let experts = 128u64;
    let table = SlotTable::scratch(FLIGHT, 3);
    for (rows, k) in [(1u64, 2u64), (2, 4), (128, 2), (512, 2), (512, 4)] {
        let routes = (0..rows * k)
            .map(|choice| i32::try_from((choice * 7 + choice / k * 3) % experts).unwrap())
            .collect::<Vec<_>>();
        let mut flags = shared_i32(&device, &[experts], &vec![-3; experts as usize]);
        let mut scratch_table = shared_i32(&device, &table.extents(), &vec![0; table.words() as usize]);
        declared::prepared(&device, &routed_scratch_request::native_entry(), &specialize(&[("K", k), ("E", experts)], &[]))
            .unwrap()
            .call(&charges, routed_scratch_request::Args {
                routes: &i32_tensor(&device, &[rows, k], &routes),
                step: &step,
                flags: &mut flags,
                scratch: &mut scratch_table,
                resident: &shared_i32(&device, &[1], &[0]),
            })
            .unwrap();
        let mut expected = vec![0; experts as usize];
        for &expert in &routes {
            expected[expert as usize] += 1;
        }
        assert_eq!(read_i32(&flags), expected, "{rows} rows of {k} choices");
    }

    // Masked routes (`-1` for unowned EP choices) are skipped without OOB atomic writes.
    let masked = vec![-1i32, 3, -1, 17, -1, -1, -1, 3];
    let mut flags = shared_i32(&device, &[experts], &vec![-3; experts as usize]);
    let mut scratch_table = shared_i32(&device, &table.extents(), &vec![0; table.words() as usize]);
    declared::prepared(&device, &routed_scratch_request::native_entry(), &specialize(&[("K", 4), ("E", experts)], &[]))
        .unwrap()
        .call(&charges, routed_scratch_request::Args {
            routes: &i32_tensor(&device, &[2, 4], &masked),
            step: &step,
            flags: &mut flags,
            scratch: &mut scratch_table,
            resident: &shared_i32(&device, &[1], &[0]),
        })
        .unwrap();
    let mut expected_masked = vec![0; experts as usize];
    expected_masked[3] = 2;
    expected_masked[17] = 1;
    assert_eq!(read_i32(&flags), expected_masked, "masked -1 routes");
}

/// A scratch-served layer's step and non-zero window (`w = 1` of two windows)
/// as serving encodes it: `routed_step` sets the step's sequence;
/// `routed_scratch_request` publishes each expert's choice count and the
/// sequence; the window's round 0 landing launch arrives at lane
/// `ROUND_LANE(w * rounds)`, and its host, having written the count of
/// records the window's rounds convert (`SCRATCH_STAGED` in that round-0
/// lane), appends round 0's records to its landing list and answers it;
/// `routed_scratch_grids` then writes every round's park grid of the window,
/// on which each later round launches while it or the round before has
/// records, converting its records as the host appends them (`routed_round`,
/// every routed tensor of the 35B's gated records). Four records in rounds of
/// two: round 1 launches and converts two, round 2 launches (its arrival,
/// answered before the last round's, proves round 1's records read) and
/// converts none. Of round 1's, expert 3 converts from scratch slot 12, a slot
/// no pass reads, which the host read its stored bytes into at the slot's base
/// (its `from` -1 - 12). Every listed slot then holds its expert's import,
/// byte for byte, slot 12 the stored bytes read there, and every other none;
/// window 0's lanes stay untouched; a failed window's grids launch nothing.
#[test]
fn streaming_scratch_rounds_fill_the_scratch_bank() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let sequence = STREAMING_SEQUENCE;
    let (experts, windows, w, rounds, round_records) = (16u64, 2u64, 1u64, 3u64, 2usize);
    let window = i32_tensor(&device, &[1], &[w as i32]);
    let form = ServedForm::qwen35b(&device);
    // Conveyor records 0, 1 and 2 hold experts 9, 7 and 5, scratch slot 12
    // expert 3's stored bytes; the rounds' (record, scratch slot) entries.
    let conveyed = [9usize, 7, 5];
    let (lent_slot, lent_expert) = (12usize, 3usize);
    let lists = [vec![(1, 7), (2, 5)], vec![(0, 9), (-1 - lent_slot as i32, lent_expert as i32)]];
    let records = lists.iter().map(Vec::len).sum::<usize>();
    let conveyor = form.records(&device, false, conveyed.len() as u64, |tensor, record| Some(form.stored(conveyed[record], tensor)));
    let lent = |tensor: usize| {
        let mut bytes = vec![0u8; form.kind(tensor).slot_bytes()];
        let stored = form.stored(lent_expert, tensor);
        bytes[..stored.len()].copy_from_slice(&stored);
        bytes
    };
    let mut scratch = form.records(&device, true, experts, |tensor, slot| (slot == lent_slot).then(|| lent(tensor)));

    // The step's sequence.
    let mut step = i32_tensor(&device, &[constants::STEP_WORDS], &[0; constants::STEP_WORDS as usize]);
    declared::prepared(&device, &routed_step::native_entry(), &seismic::NativeSpecialization::new())
        .unwrap()
        .call(&charges, routed_step::Args {
            step: &mut step,
            sequence: &i32_tensor(&device, &[constants::STEP_WORDS], &step_words(sequence as u64)),
            guesses: &no_tokens(&device),
        })
        .unwrap();
    assert_eq!(read_i32(&step), step_words(sequence as u64), "step");

    // The request: rows of 4 choices over experts 2, 5, 7 and 9.
    let routes = [2, 5, 7, 9, 2, 7, 5, 2];
    let mut flags = shared_i32(&device, &[experts], &vec![-3; experts as usize]);
    let table = SlotTable::scratch(FLIGHT, windows * rounds);
    let q = sequence as u64;
    let lane = |lane: u64| table.lane(q, lane);
    let ask = lane(constants::SCRATCH_ASK);
    let first = lane(constants::ROUND_LANE(w * rounds));
    let mut scratch_table = shared_i32(&device, &table.extents(), &vec![0; table.words() as usize]);
    let _pulse = pulse(&scratch_table, table);
    let k = 4u64;
    declared::prepared(
        &device,
        &routed_scratch_request::native_entry(),
        &specialize(&[("K", k), ("E", experts)], &[]),
    )
    .unwrap()
    .call(&charges, routed_scratch_request::Args {
        routes: &i32_tensor(&device, &[routes.len() as u64 / k, k], &routes),
        step: &step,
        flags: &mut flags,
        scratch: &mut scratch_table,
        resident: &shared_i32(&device, &[1], &[0]),
    })
    .unwrap();
    let mut expected_flags = vec![0; experts as usize];
    for &expert in &routes {
        expected_flags[expert as usize] += 1;
    }
    assert_eq!(read_i32(&flags), expected_flags, "flags");
    let mut expected = vec![0; table.words() as usize];
    set_pair(&mut expected, ask + constants::SLOT_REQUEST, q);
    assert_eq!(unpulsed(read_i32(&scratch_table), table), expected, "the request in its lane");

    let kernel = form.round_kernel(&device);
    let extent = constants::LANDING_ENTRY(round_records as u64);
    let landings = (0..rounds).map(|_| shared_i32(&device, &[extent], &vec![0; extent as usize])).collect::<Vec<_>>();
    // Round `round`'s launch of window `w` on `grid`. Where kernels park
    // themselves, the launch arrives and spins, and the host serves once the
    // device arrives (its lane's request): before round 0's answer the count
    // of records the window's rounds convert (in the window's round-0 lane),
    // then each of the round's records appended, then the lane's answer. Where
    // a park is a submission boundary (Vulkan), the host serves before the
    // call, as the boundary opens only once its rule holds, and the call is
    // made answered; the launch then records its arrival itself. The round
    // after the last with records is answered with no entry, before the device
    // arrives, as its host answers it. The step's high word is zero, so each
    // u64 is whole at its low word.
    let in_kernels = device.backend().parks_in_kernels();
    let park = |table: &mut seismic::Tensor, scratch: &mut [seismic::Tensor; 3], round: u64, grid: &seismic::Tensor| {
        let at = lane(constants::ROUND_LANE(w * rounds + round));
        let mut landing = landings[round as usize].clone();
        let serve = |served: &seismic::Tensor, landing: &seismic::Tensor| {
            if let Some(pairs) = lists.get(round as usize) {
                if in_kernels {
                    await_shared_word(served, at + constants::SLOT_REQUEST, sequence);
                }
                if round == 0 {
                    served.store_release(4 * (ask + constants::SLOT_ANSWER), sequence as u32).unwrap();
                    served.store_release(4 * (first + constants::SCRATCH_STAGED), records as u32).unwrap();
                }
                for (index, &(from, to)) in pairs.iter().enumerate() {
                    append_landing(landing, sequence, index, from, to);
                }
                served.store_release(4 * (at + constants::SLOT_ANSWER), sequence as u32).unwrap();
            } else if round as usize == lists.len() {
                served.store_release(4 * (at + constants::SLOT_ANSWER), sequence as u32).unwrap();
            }
        };
        let (served, appended) = (table.clone(), landing.clone());
        let tiered = host_words(&device, &[constants::LIST_ENTRY(experts)]);
        let seeds = host_words(&device, &[constants::LIST_ENTRY(experts)]);
        let map = host_words(&device, &[experts, constants::MAP_WORDS]);
        let [gate, up, down] = scratch.each_mut();
        let args = routed_round::Args {
            step: &step,
            scratch: table,
            window: &window,
            rounds: rounds as i32,
            round: round as i32,
            landing: &mut landing,
            tiered: &tiered,
            conveyor_gate: &conveyor[0],
            conveyor_up: &conveyor[1],
            conveyor_down: &conveyor[2],
            gate,
            up,
            down,
            seeds: &seeds,
            map: &map,
            grid,
        };
        if in_kernels {
            std::thread::scope(|scope| {
                scope.spawn(|| serve(&served, &appended));
                kernel.call(&charges, args).unwrap();
            });
        } else {
            serve(&served, &appended);
            kernel.call_answered(&charges, args).unwrap();
        }
    };
    let scratch_grids = declared::prepared(&device, &routed_scratch_grids::native_entry(), &seismic::NativeSpecialization::new()).unwrap();
    let grids_of = |scratch: &seismic::Tensor| {
        let mut grids = i32_tensor(&device, &[rounds, 3], &vec![-7; (rounds * 3) as usize]);
        scratch_grids
            .call(&charges, routed_scratch_grids::Args { step: &step, scratch, window: &window, grids: &mut grids, round_records: round_records as i32 })
            .unwrap();
        grids
    };
    // Every round's park grid for `count` records: LAND_GROUPS threadgroups
    // while n_r = clamp(count - r L, 0, L) > 0 or n_{r-1} > 0 (unfollowed).
    let land_groups = constants::LAND_GROUPS as i32;
    let expected_grids = |count: usize| {
        (0..rounds as usize)
            .flat_map(|round| [land_groups * i32::from(count > round.saturating_sub(1) * round_records), 1, 1])
            .collect::<Vec<_>>()
    };
    let grid = |grids: &seismic::Tensor, round: u64| grids.slice_leading(round, round + 1).unwrap().reshape(&[3]).unwrap();
    let always = i32_tensor(&device, &[3], &[land_groups, 1, 1]);
    let mut grids = None;
    for round in 0..rounds {
        // Round 0 always launches, every later round on its park grid.
        match &grids {
            None => park(&mut scratch_table, &mut scratch, round, &always),
            Some(grids) => park(&mut scratch_table, &mut scratch, round, &grid(grids, round)),
        }
        let written = grids.get_or_insert_with(|| grids_of(&scratch_table));
        assert_eq!(read_i32(written), expected_grids(records), "the rounds' grids");
    }
    // Active rounds and the round after them arrived and were answered; a
    // round after that and window 0's lanes ran nothing.
    set_pair(&mut expected, ask + constants::SLOT_ANSWER, q);
    expected[(first + constants::SCRATCH_STAGED) as usize] = records as i32;
    for round in 0..=lists.len() as u64 {
        let at = lane(constants::ROUND_LANE(w * rounds + round));
        set_pair(&mut expected, at + constants::SLOT_REQUEST, q);
        set_pair(&mut expected, at + constants::SLOT_ANSWER, q);
    }
    assert_eq!(unpulsed(read_i32(&scratch_table), table), expected, "the rounds' arrivals and answers");
    for (tensor, slots) in scratch.iter().enumerate() {
        let bytes = slots.read_to_host().unwrap();
        let width = form.kind(tensor).slot_bytes();
        for expert in 0..experts as usize {
            let slot = &bytes[expert * width..(expert + 1) * width];
            if conveyed.contains(&expert) || expert == lent_expert {
                assert!(slot == form.import(expert, tensor), "tensor {tensor} scratch slot {expert}");
            } else if expert == lent_slot {
                assert!(slot == lent(tensor).as_slice(), "tensor {tensor} lent scratch slot {expert}");
            } else {
                assert!(slot.iter().all(|&byte| byte == 0), "tensor {tensor} unlisted scratch slot {expert}");
            }
        }
    }
    // Every round's entries' DONE words hold the step's low word.
    for (round, pairs) in lists.iter().enumerate() {
        let words = read_i32(&landings[round]);
        for entry in 0..pairs.len() {
            assert_eq!(words[landing_done(entry)], sequence, "round {round} entry {entry}'s DONE");
        }
    }
    // A failed window's rounds launch nothing.
    let mut failed = read_i32(&scratch_table);
    set_pair(&mut failed, first + constants::SLOT_ANSWER, q | (u64::from(constants::SLOT_FAILED as u32) << 32));
    assert_eq!(
        read_i32(&grids_of(&shared_i32(&device, &table.extents(), &failed))),
        expected_grids(0),
        "a failed window's grids"
    );
    // A followed window fill (a sibling fill's round 0 is the next launch on
    // its queue): the round after its last with records launches no more, the
    // sibling's arrival proving its records read.
    let mut followed = read_i32(&scratch_table);
    followed[(first + constants::SCRATCH_FOLLOWED) as usize] = 1;
    let unparked = (0..rounds as usize)
        .flat_map(|round| [land_groups * i32::from(records > round * round_records), 1, 1])
        .collect::<Vec<_>>();
    assert_eq!(
        read_i32(&grids_of(&shared_i32(&device, &table.extents(), &followed))),
        unparked,
        "a followed window's grids"
    );
    // A round-0 lane unanswered past round 0's wait (it ended on its still
    // pulse): every round launches, so the device arrives at each round the
    // host serves, and none converts.
    let mut unanswered = read_i32(&scratch_table);
    set_pair(&mut unanswered, first + constants::SLOT_ANSWER, q - 1);
    let parked = (0..rounds).flat_map(|_| [land_groups, 1, 1]).collect::<Vec<_>>();
    assert_eq!(
        read_i32(&grids_of(&shared_i32(&device, &table.extents(), &unanswered))),
        parked,
        "an expired round 0's grids"
    );
}

/// On every backend that streams, `routed_seed_commit` commits a window's
/// listed bank records with the step's low word iff that window's last round
/// lane (`ROUND_LANE(window[0] * rounds + rounds - 1)`) holds the step's
/// answer and the list names the step: answering another window's last round,
/// only the window's earlier round, failing the lane, or naming another step
/// commits nothing.
#[test]
fn streaming_seed_commit_commits_a_completed_windows_records() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let step = streaming_step(&device);
    let q = STREAMING_SEQUENCE as u64;
    let (windows, w, rounds, capacity, bank) = (2u64, 1u64, 2u64, 4usize, 8u64);
    let window = i32_tensor(&device, &[1], &[w as i32]);
    let table = SlotTable::scratch(FLIGHT, windows * rounds);
    let lane = |index: u64| table.lane(q, constants::ROUND_LANE(index));
    let pairs = [(0, 6), (2, 1), (3, 4)];
    let count = 2usize;
    let kernel = declared::prepared(&device, &routed_seed_commit::native_entry(), &specialize(&[("X", capacity as u64)], &[])).unwrap();
    let failed = q | (u64::from(constants::SLOT_FAILED as u32) << 32);
    for (label, list_seq, answered_lane, answer, commits_listed) in [
        ("completed window", STREAMING_SEQUENCE, w * rounds + rounds - 1, q, true),
        ("other window answered", STREAMING_SEQUENCE, rounds - 1, q, false),
        ("earlier round only", STREAMING_SEQUENCE, w * rounds, q, false),
        ("failed window", STREAMING_SEQUENCE, w * rounds + rounds - 1, failed, false),
        ("stale list", STREAMING_SEQUENCE - 1, w * rounds + rounds - 1, q, false),
    ] {
        let mut scratch = vec![0; table.words() as usize];
        set_pair(&mut scratch, lane(answered_lane) + constants::SLOT_ANSWER, answer);
        let list = shared_i32(&device, &[constants::LIST_ENTRY(capacity as u64)], &list_words(list_seq, count, &pairs, capacity));
        let mut commits = shared_i32(&device, &[bank], &vec![-5; bank as usize]);
        kernel
            .call(&charges, routed_seed_commit::Args {
                list: &list,
                step: &step,
                scratch: &shared_i32(&device, &table.extents(), &scratch),
                window: &window,
                rounds: rounds as i32,
                commits: &mut commits,
            })
            .unwrap();
        let mut expected = vec![-5; bank as usize];
        if commits_listed {
            for &(_, record) in &pairs[..count] {
                expected[record as usize] = STREAMING_SEQUENCE;
            }
        }
        assert_eq!(read_i32(&commits), expected, "{label}");
    }
}

// ---------------------------------------------------------------------------
// Prompt groups: a round's landing launch and `routed_copy`.

/// The resident layouts a bank record takes: Metal's, CUDA's, the others'.
const RESIDENT_LAYOUTS: [registry::Layout; 3] = [
    registry::Layout::Rows32,
    registry::Layout::Mma16,
    registry::Layout::Rows16,
];

/// A list's words (`list[constants::LIST_ENTRY(capacity)]`): the step it was written
/// for, the count, then the pairs, zero past them.
fn list_words(sequence: i32, count: usize, pairs: &[(i32, i32)], capacity: usize) -> Vec<i32> {
    let mut words = vec![0; constants::LIST_ENTRY(capacity as u64) as usize];
    words[constants::LIST_SEQUENCE as usize] = sequence;
    words[constants::LIST_COUNT as usize] = count as i32;
    for (index, &(from, to)) in pairs.iter().enumerate() {
        let entry = constants::LIST_ENTRY(index as u64) as usize;
        words[entry + constants::LIST_FROM as usize] = from;
        words[entry + constants::LIST_TO as usize] = to;
    }
    words
}

/// The 35B's two record forms: gate (and up, the same form) and down.
const RECORD_FORMS: [usize; 2] = [0, 2];

/// A landing list's words (`landing[constants::LANDING_ENTRY(capacity)]`): its head,
/// the step's low word `low` and the count `count` landed, then each (from,
/// to) pair, its DONE word zero, zero past them.
fn landing_words(low: i32, count: usize, pairs: &[(i32, i32)], capacity: usize) -> Vec<i32> {
    let mut words = vec![0; constants::LANDING_ENTRY(capacity as u64) as usize];
    words[constants::LANDING_HEAD as usize] = low;
    words[constants::LANDING_HEAD as usize + 1] = count as i32;
    for (index, &(from, to)) in pairs.iter().enumerate() {
        let entry = constants::LANDING_ENTRY(index as u64) as usize;
        words[entry + constants::LANDING_FROM as usize] = from;
        words[entry + constants::LANDING_TO as usize] = to;
    }
    words
}

/// The word of entry `entry`'s DONE in a landing list.
fn landing_done(entry: usize) -> usize {
    constants::LANDING_ENTRY(entry as u64) as usize + constants::LANDING_DONE as usize
}

/// A host appending entry `index` (from, to) to a running launch's landing
/// list of step low word `low`, as its read lands: the entry's words, then
/// the head (the step's low word, the count) by one 64-bit release store.
fn append_landing(landing: &seismic::Tensor, low: i32, index: usize, from: i32, to: i32) {
    let entry = constants::LANDING_ENTRY(index as u64);
    landing.store_release(4 * (entry + constants::LANDING_FROM), from as u32).unwrap();
    landing.store_release(4 * (entry + constants::LANDING_TO), to as u32).unwrap();
    landing
        .store_release_u64(4 * constants::LANDING_HEAD, u64::from(low as u32) | (index as u64 + 1) << 32)
        .unwrap();
}

impl ServedForm {
    /// Qwen3.6 35B's gated records: Q4_K gate and up, Q5_K down.
    fn qwen35b(device: &seismic::Device) -> Self {
        let [gate, up, down] = StreamedKind::qwen35b(device);
        Self { gate: Some(gate), up, down }
    }

    /// Up-only or gated dense BF16 records, resident in `resident` (BF16
    /// or F32), at F `f` and H `h`.
    fn dense(gated: bool, resident: seismic::Element, f: u64, h: u64) -> Self {
        let kind = |matrix| StreamedKind { source: seismic::Element::bf16(), resident, matrix };
        Self { gate: gated.then(|| kind([f, h])), up: kind([f, h]), down: kind([h, f]) }
    }

    /// DeepSeek V4.1's gated MXFP4 records (`StreamedKind::v41_mxfp4`).
    fn v41_mxfp4(device: &seismic::Device) -> Self {
        let [gate, down] = StreamedKind::v41_mxfp4(device);
        Self { gate: Some(gate), up: gate, down }
    }

    /// DeepSeek V4.1's MXFP4 tensors at row counts no multiple of 16, which a
    /// landing's tied F and H cannot give two MXFP4 tensors (a row count is
    /// the other's columns, a multiple of 32): each is MXFP4 in one form
    /// with its F or H the odd one, and the others dense BF16. Gate and up
    /// of [133, 5120], rows of 2720 bytes, 9 row tiles of a partial last
    /// (down [5120, 133]); down of [139, 2304], rows of 1224 bytes whose
    /// row tile a window holds whole, the last 11 rows, each record of
    /// 170,136 bytes, so every other starts 8 bytes off 16-byte alignment
    /// (gate and up [2304, 139]).
    fn v41_mxfp4_partial(device: &seismic::Device) -> [Self; 2] {
        let layout = resident_layout(device);
        let mxfp4 = |matrix| StreamedKind {
            source: seismic::Element::named("gguf_mxfp4").unwrap(),
            resident: element_in("mxfp4g32", layout),
            matrix,
        };
        let dense = |matrix| StreamedKind { source: seismic::Element::bf16(), resident: seismic::Element::bf16(), matrix };
        let (h, f) = (160 * 32, 72 * 32);
        [
            Self { gate: Some(mxfp4([133, h])), up: mxfp4([133, h]), down: dense([h, 133]) },
            Self { gate: Some(dense([f, 139])), up: dense([f, 139]), down: mxfp4([139, f]) },
        ]
    }

    /// GLM-5.3-Flash's gated FP8 records under a block-scale grid
    /// (`StreamedKind::glm_fp8`).
    fn glm_fp8(device: &seismic::Device, source: &str, resident: &str) -> Self {
        let [gate, down] = StreamedKind::glm_fp8(device, source, resident);
        Self { gate: Some(gate), up: gate, down }
    }

    /// Routed tensor `tensor`'s kind (0 gate, 1 up, 2 down): an up-only
    /// record's gate is the up's, its views empty.
    fn kind(&self, tensor: usize) -> StreamedKind {
        match tensor {
            0 => self.gate.unwrap_or(self.up),
            1 => self.up,
            _ => self.down,
        }
    }

    /// Expert `expert`'s stored matrix of routed tensor `tensor`, and its
    /// resident import.
    fn stored(&self, expert: usize, tensor: usize) -> Vec<u8> {
        self.kind(tensor).stored(expert, tensor)
    }

    fn import(&self, expert: usize, tensor: usize) -> Vec<u8> {
        self.kind(tensor).import(&self.stored(expert, tensor))
    }

    /// Each routed tensor's `count` records, stored or resident: record r of
    /// tensor t holding `matrix(t, r)`, zero where none; an up-only
    /// record's gate empty.
    fn records(
        &self,
        device: &seismic::Device,
        resident: bool,
        count: u64,
        matrix: impl Fn(usize, usize) -> Option<Vec<u8>>,
    ) -> [seismic::Tensor; 3] {
        std::array::from_fn(|tensor| {
            let kind = self.kind(tensor);
            let element = if resident { kind.resident } else { kind.source };
            let count = if tensor == 0 && self.gate.is_none() { 0 } else { count };
            let per = element.canonical_byte_len(&kind.shape(1)).unwrap() as usize;
            let mut bytes = vec![0u8; per * count as usize];
            for record in 0..count as usize {
                if let Some(held) = matrix(tensor, record) {
                    bytes[record * per..record * per + held.len()].copy_from_slice(&held);
                }
            }
            match count {
                0 => seismic::Tensor::zeros(&seismic::Charges::tally(device), element, &kind.shape(0)).unwrap(),
                _ => seismic::Tensor::from_host(&seismic::Charges::tally(device), element, &kind.shape(count), &bytes).unwrap(),
            }
        })
    }

    /// `routed_land` over these records at K choices.
    fn land_kernel(&self, device: &seismic::Device, k: u64) -> seismic::NativeKernel<routed_land::Entry> {
        let [gate, up, down] = [0, 1, 2].map(|tensor| self.kind(tensor));
        declared::prepared(
            device,
            &routed_land::native_entry_with(routed_land::Elements {
                SG: gate.source,
                SU: up.source,
                SD: down.source,
                UG: gate.resident,
                UU: up.resident,
                UD: down.resident,
                A: seismic::Element::bf16(),
            }),
            &specialize(&[("K", k)], &[]),
        )
        .unwrap()
    }

    /// `routed_round` over these records.
    fn round_kernel(&self, device: &seismic::Device) -> seismic::NativeKernel<routed_round::Entry> {
        let [gate, up, down] = [0, 1, 2].map(|tensor| self.kind(tensor));
        declared::prepared(
            device,
            &routed_round::native_entry_with(routed_round::Elements {
                SG: gate.source,
                SU: up.source,
                SD: down.source,
                UG: gate.resident,
                UU: up.resident,
                UD: down.resident,
            }),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap()
    }
}

/// Round 0 of step STREAMING_SEQUENCE (`step`) whose host served it before
/// the call: every entry of `landing` appended and its lane answered, so
/// every backend runs it at once (`call_answered`), from `conveyor` into
/// `scratch`.
fn served_round(
    device: &seismic::Device,
    kernel: &seismic::NativeKernel<routed_round::Entry>,
    step: &seismic::Tensor,
    landing: &mut seismic::Tensor,
    conveyor: &[seismic::Tensor; 3],
    scratch: &mut [seismic::Tensor; 3],
) {
    let charges = seismic::Charges::tally(device);
    let q = STREAMING_SEQUENCE as u64;
    let table = SlotTable::scratch(FLIGHT, 1);
    let mut words = vec![0; table.words() as usize];
    set_pair(&mut words, table.lane(q, constants::ROUND_LANE(0)) + constants::SLOT_ANSWER, q);
    let [gate, up, down] = scratch.each_mut();
    kernel
        .call_answered(&charges, routed_round::Args {
            step,
            scratch: &mut shared_i32(device, &table.extents(), &words),
            window: &i32_tensor(device, &[1], &[0]),
            rounds: 1,
            round: 0,
            landing,
            tiered: &host_words(device, &[constants::LIST_ENTRY(1)]),
            conveyor_gate: &conveyor[0],
            conveyor_up: &conveyor[1],
            conveyor_down: &conveyor[2],
            gate,
            up,
            down,
            seeds: &host_words(device, &[constants::LIST_ENTRY(1)]),
            map: &host_words(device, &[1, constants::MAP_WORDS]),
            grid: &i32_tensor(device, &[3], &[constants::LAND_GROUPS as i32, 1, 1]),
        })
        .unwrap();
}

/// The landing launches build at the 35B's record forms: Q4_K and Q5_K
/// stored, their resident forms in every resident layout.
#[test]
fn streaming_landing_entries_build_at_35b_record_forms() {
    let module = crate::common::kernels();
    for name in ["routed_land", "routed_round"] {
        let entry = module.entry_named(name).unwrap();
        for layout in RESIDENT_LAYOUTS {
            let [gate, up, down] = StreamedKind::qwen35b_in(layout);
            let bind = |name: &str, element: seismic::Element| (name.to_string(), registry::representation(element.name()).unwrap());
            let mut bindings = [
                bind("SG", gate.source),
                bind("SU", up.source),
                bind("SD", down.source),
                bind("UG", gate.resident),
                bind("UU", up.resident),
                bind("UD", down.resident),
            ]
            .into_iter()
            .fold(ElementBindings::new(), |bindings, (name, representation)| bindings.bind(&name, representation));
            if name == "routed_land" {
                bindings = bindings.bind("A", registry::representation(seismic::Element::bf16().name()).unwrap());
            }
            module.entry(entry, &bindings).unwrap_or_else(|error| panic!("{name} at {layout:?}: {error}"));
        }
    }
}

/// The launch grid `routed_list_grid` writes of `list` for the step, of a
/// list's whole grid's blocks (`LIST_BLOCKS`, which the host writes), and
/// the list it stages in device memory, which a copy on the grid reads.
fn list_grid(device: &seismic::Device, list: &seismic::Tensor, step: &seismic::Tensor) -> (seismic::Tensor, seismic::Tensor) {
    let charges = seismic::Charges::tally(device);
    let mut grid = i32_tensor(device, &[3], &[magnitude_kernels::LIST_BLOCKS as i32, 0, 0]);
    let mut staged = i32_tensor(device, &list.extents(), &vec![0; list.extents()[0] as usize]);
    declared::prepared(device, &routed_list_grid::native_entry(), &seismic::NativeSpecialization::new())
        .unwrap()
        .call(&charges, routed_list_grid::Args { list, step, grid: &mut grid, staged: &mut staged })
        .unwrap();
    (grid, staged)
}

/// On every backend that streams, `routed_list_grid` writes a list's launch
/// grid: one row of the blocks its host wrote (`grid[0]`, kept) while the
/// step's list has entries, and no row for a list of another step or of no
/// entries; and stages the list in device memory: its sequence, its count
/// of the step's entries and those entries.
#[test]
fn streaming_list_grid_has_a_row_an_entry_of_the_steps_list() {
    let Some(device) = streaming_device() else {
        return;
    };
    let step = streaming_step(&device);
    let blocks = magnitude_kernels::LIST_BLOCKS as i32;
    let pairs = (0..12).map(|entry| (entry, entry)).collect::<Vec<_>>();
    for (sequence, count, expected, staged_count) in [
        (STREAMING_SEQUENCE, 1, 1, 1),
        (STREAMING_SEQUENCE, 12, 1, 12),
        (STREAMING_SEQUENCE, 0, 0, 0),
        (STREAMING_SEQUENCE - 1, 3, 0, 0),
    ] {
        let words = list_words(sequence, count, &pairs, pairs.len());
        let list = shared_i32(&device, &[words.len() as u64], &words);
        let (grid, staged) = list_grid(&device, &list, &step);
        assert_eq!(read_i32(&grid), [blocks, expected, 1], "{count} entries of step {sequence}");
        let staged = read_i32(&staged);
        let entries = constants::LIST_ENTRY(staged_count as u64) as usize;
        let mut expected = words[..entries].to_vec();
        expected[constants::LIST_COUNT as usize] = staged_count;
        assert_eq!(&staged[..entries], expected.as_slice(), "the staged list of {count} entries of step {sequence}");
    }
}

/// On every backend that streams, `routed_pass_map` resolves a layer's map
/// and window row at the step into device words: each expert's source for the
/// window (`held` where `window[e] == -2`, `-2 - s` where `window[e] == s >=
/// 0`, else `-1` even when `map` holds a record), mapped from the step on,
/// past the 256 a block's threads cover at once; and the step.
#[test]
fn streaming_pass_map_resolves_each_experts_record_for_the_step() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let step = streaming_step(&device);
    let (experts, words) = (300u64, constants::MAP_WORDS as usize);
    let q = STREAMING_SEQUENCE as u64;
    let (from, until, record) = (constants::MAP_FROM as usize, constants::MAP_UNTIL as usize, constants::MAP_RECORD as usize);
    // By expert mod 6: bank hit (`window == -2`) live, future or expired;
    // cold scratch slot (`window == s >= 0`) unmapped or overriding a live
    // map row; and outside the window (`window == -1`) overriding a live row.
    let place = |expert: u64| match expert % 6 {
        0..=2 => -2,
        3 | 4 => (expert % 17) as i32,
        _ => -1,
    };
    let row = |expert: u64| {
        let (start, end, held) = match expert % 6 {
            0 => (1, u64::MAX, 2 * expert as i32),
            1 => (q + 1, u64::MAX, 5),
            2 => (1, q, 6),
            3 => (0, u64::MAX, -1),
            4 => (1, u64::MAX, 99),
            _ => (1, u64::MAX, 77),
        };
        let mut words = vec![0; words];
        words[from..from + 2].copy_from_slice(&[start as u32 as i32, (start >> 32) as u32 as i32]);
        words[until..until + 2].copy_from_slice(&[end as u32 as i32, (end >> 32) as u32 as i32]);
        words[record] = held;
        words
    };
    let map = shared_i32(&device, &[experts, words as u64], &(0..experts).flat_map(row).collect::<Vec<_>>());
    let window = shared_i32(&device, &[experts], &(0..experts).map(place).collect::<Vec<_>>());
    let mut resolved = i32_tensor(&device, &[experts, words as u64], &vec![0; experts as usize * words]);
    let mut pass_step = i32_tensor(&device, &[constants::STEP_WORDS], &[0; constants::STEP_WORDS as usize]);
    declared::prepared(&device, &routed_pass_map::native_entry(), &seismic::NativeSpecialization::new())
        .unwrap()
        .call(&charges, routed_pass_map::Args { map: &map, window: &window, step: &step, resolved: &mut resolved, pass_step: &mut pass_step })
        .unwrap();
    assert_eq!(read_i32(&pass_step), step_words(q), "the pass's step");
    let resolved = read_i32(&resolved);
    for expert in 0..experts {
        let at = expert as usize * words;
        let expected = match expert % 6 {
            0 => 2 * expert as i32,
            3 | 4 => -2 - (expert % 17) as i32,
            _ => -1,
        };
        assert_eq!(&resolved[at + from..at + from + 2], &step_words(q)[..2], "expert {expert} from the step");
        assert_eq!(&resolved[at + until..at + until + 2], &[-1, -1], "expert {expert} while mapped");
        assert_eq!(resolved[at + record], expected, "expert {expert}'s record for the step");
    }
}

/// On every backend that streams, `routed_copy` copies every entry of a list
/// longer than the chunk a group reads at once (`STREAMING_LIST_CHUNK`, 32):
/// 72 records, record r into record 71 - r of another tensor, each byte for
/// byte, on its list's grid.
#[test]
fn streaming_copy_walks_a_list_past_its_first_chunk() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (records, per) = (72usize, 1024u64);
    let byte = seismic::Element::bool();
    let step = streaming_step(&device);
    let pattern = |record: usize| (0..per as usize).map(|index| (index * 7 + record * 13) as u8).collect::<Vec<_>>();
    let source = seismic::Tensor::from_host(&charges, byte, &[records as u64, 1, per], &(0..records).flat_map(pattern).collect::<Vec<_>>())
        .unwrap();
    let mut destination = seismic::Tensor::zeros(&charges, byte, &[records as u64, 1, per]).unwrap();
    let pairs = (0..records as i32).map(|record| (record, records as i32 - 1 - record)).collect::<Vec<_>>();
    let words = list_words(STREAMING_SEQUENCE, records, &pairs, records);
    let list = shared_i32(&device, &[words.len() as u64], &words);
    let (grid, staged) = list_grid(&device, &list, &step);
    declared::prepared(&device, &routed_copy::native_entry_with(routed_copy::Elements { U: byte }), &seismic::NativeSpecialization::new())
        .unwrap()
        .call(&charges, routed_copy::Args { source: &source, list: &staged, step: &step, destination: &mut destination, grid: &grid })
        .unwrap();
    let bytes = destination.read_to_host().unwrap();
    for record in 0..records {
        let copied = &bytes[record * per as usize..(record + 1) * per as usize];
        assert!(copied == pattern(records - 1 - record).as_slice(), "record {record}");
    }
}

/// A prompt fill's tier copy (`routed_copy` on its list's grid) as a graph
/// run of its own: `records` records of `per` bytes in a host tier (every
/// byte `record % 251`), `copied` of them listed (record r into slot r) for
/// the step, into device slots, the copy reading the tier in place over the
/// link as a bank's fill does. The copy waits at a host gate each run binds.
struct TierFill {
    plan: seismic::NativeGraphPlan,
    gate: seismic::NativeTimelinePort<seismic::timeline::Gate>,
    ports: [seismic::NativePort; 5],
    tensors: [seismic::Tensor; 5],
    _tier: seismic::SlabTensor,
}

impl TierFill {
    /// On its list's grid where `blocks` is none, else on `blocks` blocks
    /// (the copy strides over its list's parts on any grid).
    fn new(device: &seismic::Device, records: u64, per: u64, copied: usize, blocks: Option<i32>) -> Self {
        let charges = seismic::Charges::tally(device);
        let byte = seismic::Element::bool();
        let shape = [records, 1, per];
        let bytes = (0..records).flat_map(|record| std::iter::repeat_n((record % 251) as u8, per as usize)).collect::<Vec<_>>();
        let pool = record_pool(device, seismic::Contract::Shared, records, &[record_layout(byte, &shape)]);
        let (tier, store) = record_store(&charges, &pool, byte, &shape, &bytes);
        let destination = seismic::Tensor::zeros(&charges, byte, &shape).unwrap();
        let step = streaming_step(device);
        let pairs = (0..copied as i32).map(|record| (record, record)).collect::<Vec<_>>();
        let list = shared_i32(device, &[constants::LIST_ENTRY(records)], &list_words(STREAMING_SEQUENCE, copied, &pairs, records as usize));
        let (grid, staged) = list_grid(device, &list, &step);
        let grid = match blocks {
            None => grid,
            Some(blocks) => i32_tensor(device, &[3], &[blocks, 1, 1]),
        };
        let copy = declared::prepared(device, &routed_copy::native_entry_with(routed_copy::Elements { U: byte }), &seismic::NativeSpecialization::new()).unwrap();
        let mut graph = device.native_graph();
        let mut port = |tensor: &seismic::Tensor| graph.port(tensor.element(), &tensor.extents()).unwrap();
        let ports = [&tier, &staged, &step, &destination, &grid].map(&mut port);
        let [source, list_port, step_port, mut destination_port, grid_port] = ports.clone();
        let gate = graph.timeline(seismic::timeline::Wait);
        graph
            .enqueue(
                &copy,
                routed_copy::WorkflowArgs {
                    source: source.tensor().into(),
                    list: list_port.tensor().into(),
                    step: step_port.tensor().into(),
                    destination: destination_port.tensor_mut().into(),
                    grid: grid_port.tensor().into(),
                },
            )
            .unwrap();
        Self { plan: graph.seal().unwrap(), gate, ports, tensors: [tier, staged, step, destination, grid], _tier: store }
    }

    /// The slots it copies into.
    fn destination(&self) -> &seismic::Tensor {
        &self.tensors[3]
    }

    /// Submit one copy on `queue` from `slot`, held until the host raises
    /// `gate` to `value`, without waiting.
    fn submit(
        &self,
        device: &seismic::Device,
        slot: &mut seismic::NativeGraphSlot,
        queue: seismic::NativeQueue,
        gate: &seismic::Timeline<seismic::timeline::Gate>,
        value: u64,
    ) -> seismic::NativeGraphCompletion {
        let charges = seismic::Charges::tally(device);
        let mut bindings = self.plan.bindings();
        for (port, tensor) in self.ports.iter().zip(&self.tensors) {
            bindings.set(&charges, port, tensor).unwrap();
        }
        bindings.set_timeline(self.gate, gate, value).unwrap();
        let mut sequence = device.native_sequence(queue);
        slot.attach(bindings, self.plan.new_outputs(&charges).unwrap()).unwrap().queue(&mut sequence).unwrap();
        sequence.submit().unwrap()
    }
}

/// Native work on the compute queue that reads what a fill on the fill
/// queue writes runs after it (`Allocation::queue_order`): a copy of the
/// fill's slots on the compute queue, submitted at once behind a 64-record
/// fill of 1.9 MB records, finds every slot filled. Where the backend runs
/// fills on the compute queue the queue orders them.
#[test]
fn compute_reading_a_fills_slots_follows_the_fill() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (records, per) = (64u64, 1_900_544u64);
    let fill = TierFill::new(&device, records, per, records as usize, None);
    let byte = seismic::Element::bool();
    let mut read = seismic::Tensor::zeros(&charges, byte, &[records, 1, per]).unwrap();
    let step = &fill.tensors[2];
    let pairs = (0..records as i32).map(|record| (record, record)).collect::<Vec<_>>();
    let list = shared_i32(&device, &[constants::LIST_ENTRY(records)], &list_words(STREAMING_SEQUENCE, records as usize, &pairs, records as usize));
    let (grid, staged) = list_grid(&device, &list, step);
    let copy = declared::prepared(&device, &routed_copy::native_entry_with(routed_copy::Elements { U: byte }), &seismic::NativeSpecialization::new()).unwrap();
    let mut slot = fill.plan.new_slot(&charges).unwrap();
    let open = seismic::Timeline::new(&device).unwrap();
    open.signal(1).unwrap();
    let filled = fill.submit(&device, &mut slot, seismic::NativeQueue::Fill, &open, 1);
    copy.call(&charges, routed_copy::Args { source: fill.destination(), list: &staged, step, destination: &mut read, grid: &grid })
        .unwrap();
    filled.wait().unwrap();
    let bytes = read.read_to_host().unwrap();
    for record in 0..records as usize {
        let slot = &bytes[record * per as usize..(record + 1) * per as usize];
        assert!(slot.iter().all(|&byte| byte == (record % 251) as u8), "{:?}: slot {record} read before its fill", device.backend());
    }
}

/// Layer 0's front of a chain place writes its own step words
/// (`routed_step`), an allocation of its own (the bank's
/// `PlacedAllocations::step`), and so waits for no fill of another place
/// reading its own: where fills run beside compute, the write returns while
/// a fill on the fill queue is held at its gate, so has provably not run.
/// Writing the fill's own step words instead waits for the fill, as a read
/// must be followed: it has not returned while the gate holds the fill, and
/// returns with the fill complete once it opens. The device orders queues by
/// what each submission touches.
#[test]
fn a_fronts_step_words_wait_for_no_other_places_fill() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    // Only CUDA runs compute-shader fills (`TierFill` / `routed_copy`) on a
    // second compute stream beside `NativeQueue::Compute`. Vulkan's side queue
    // is a transfer queue for DMA fills (`submit_fill_copies` / `TransferQueue`).
    if device.backend() != seismic::BackendName::Cuda {
        return;
    }
    let fill = TierFill::new(&device, 4, 1024, 4, None);
    let mut slot = fill.plan.new_slot(&charges).unwrap();
    let step = declared::prepared(&device, &routed_step::native_entry(), &seismic::NativeSpecialization::new()).unwrap();
    let words = step_words(STREAMING_SEQUENCE as u64);
    let sequence = i32_tensor(&device, &[constants::STEP_WORDS], &words);
    let mut other = i32_tensor(&device, &[constants::STEP_WORDS], &[0; constants::STEP_WORDS as usize]);
    let none = no_tokens(&device);
    let gate = seismic::Timeline::new(&device).unwrap();
    let filled = fill.submit(&device, &mut slot, seismic::NativeQueue::Fill, &gate, 1);
    // A call that waited for the fill would return only once the window
    // passed and the gate opened: the window bounds the failure, not the pass.
    let returned = returned_while_held(&gate, 1, std::time::Duration::from_secs(10), || {
        step.call(&charges, routed_step::Args { step: &mut other, sequence: &sequence, guesses: &none }).unwrap();
        assert!(!filled.is_complete(), "the fill ran before its gate opened");
    });
    assert!(returned, "another place's step words waited for the fill");
    assert_eq!(read_i32(&other), words, "another place's step words");
    filled.wait().unwrap();
    let filled = fill.submit(&device, &mut slot, seismic::NativeQueue::Fill, &gate, 2);
    let mut own = fill.tensors[2].clone();
    // An ordered call cannot return while the gate is held, whatever the
    // window; one that did not wait returns within it.
    let returned = returned_while_held(&gate, 2, std::time::Duration::from_millis(200), || {
        step.call(&charges, routed_step::Args { step: &mut own, sequence: &sequence, guesses: &none }).unwrap();
    });
    assert!(!returned, "the fill's own step words were written while its gate held it");
    assert!(filled.is_complete(), "the fill's own step words were written while it read them");
    filled.wait().unwrap();
}

/// Run `call` on this thread while another holds `gate` below `value` until
/// `call` returns or `within` passes, whichever is first, then raises it:
/// whether `call` returned while the gate was held.
fn returned_while_held(gate: &seismic::Timeline<seismic::timeline::Gate>, value: u64, within: std::time::Duration, call: impl FnOnce()) -> bool {
    let (tell, heard) = std::sync::mpsc::channel();
    std::thread::scope(|scope| {
        let opener = scope.spawn(move || {
            let returned = heard.recv_timeout(within).is_ok();
            gate.signal(value).unwrap();
            returned
        });
        call();
        // The opener stops listening once the window passes.
        let _ = tell.send(());
        opener.join().unwrap()
    })
}

/// The guesses of a step whose graph runs no front row (`routed_step`'s
/// `guesses` at T = 0).
fn no_tokens(device: &seismic::Device) -> seismic::Tensor {
    seismic::Tensor::zeros(&seismic::Charges::tally(device), seismic::Element::i32(), &[0, 2]).unwrap()
}

/// The grid a route writes of a step that requested its file slot
/// (`resolve`'s `land_grid`): every landing group where the bank places
/// (`placed`), the one where the host tier places.
fn land_grid(device: &seismic::Device, placed: bool) -> seismic::Tensor {
    i32_tensor(device, &[3], &[magnitude_kernels::land_groups(placed), 1, 1])
}

/// The step word `routed_step` sets from `STREAMING_SEQUENCE`, which it
/// holds once the launch returns.
fn streaming_step(device: &seismic::Device) -> seismic::Tensor {
    let charges = seismic::Charges::tally(device);
    let mut step = i32_tensor(device, &[constants::STEP_WORDS], &[0; constants::STEP_WORDS as usize]);
    declared::prepared(device, &routed_step::native_entry(), &seismic::NativeSpecialization::new())
        .unwrap()
        .call(&charges, routed_step::Args {
            step: &mut step,
            sequence: &i32_tensor(device, &[constants::STEP_WORDS], &step_words(STREAMING_SEQUENCE as u64)),
            guesses: &no_tokens(device),
        })
        .unwrap();
    assert_eq!(read_i32(&step), step_words(STREAMING_SEQUENCE as u64), "step");
    step
}

/// The copy case: S bank records (record s holds pattern s's resident
/// import) and D scratch slots.
const COPY_RECORDS: (u64, u64) = (3, 4);

/// On every backend that streams, `routed_copy` copies each listed (record,
/// slot) pair of its step byte for byte, at the 35B's record forms: record
/// 2 into slot 0 and record 0 into slot 3; an entry past the count is
/// skipped; a list for another step copies nothing.
#[test]
fn streaming_copy_copies_the_listed_records_byte_for_byte() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let pairs = [(2, 0), (0, 3), (1, 2)];
    let count = 2;
    let step = streaming_step(&device);
    for form in RECORD_FORMS {
        let kind = StreamedKind::qwen35b(&device)[form];
        let imports = (0..COPY_RECORDS.0 as usize)
            .map(|pattern| kind.import(&kind.stored(pattern, form)))
            .collect::<Vec<_>>();
        let bank = kind.tensor(&device, kind.resident, COPY_RECORDS.0, |record| Some(imports[record].as_slice()));
        let copy = declared::prepared(
            &device,
            &routed_copy::native_entry_with(routed_copy::Elements { U: kind.resident }),
            &seismic::NativeSpecialization::new(),
        )
        .unwrap();
        for (sequence, copied) in [(STREAMING_SEQUENCE, true), (STREAMING_SEQUENCE - 1, false)] {
            let label = format!("{}, copied {copied}", kind.resident.name());
            let list = list_words(sequence, count, &pairs, pairs.len());
            let mut scratch = kind.tensor(&device, kind.resident, COPY_RECORDS.1, |_| None);
            let list = shared_i32(&device, &[list.len() as u64], &list);
            let (grid, staged) = list_grid(&device, &list, &step);
            copy.call(&charges, routed_copy::Args { source: &bank, list: &staged, step: &step, destination: &mut scratch, grid: &grid })
                .unwrap();
            let bytes = scratch.read_to_host().unwrap();
            let width = kind.slot_bytes();
            for slot in 0..COPY_RECORDS.1 as usize {
                let slot_bytes = &bytes[slot * width..(slot + 1) * width];
                match (copied, slot) {
                    (true, 0) => assert!(slot_bytes == imports[2], "{label}: slot 0"),
                    (true, 3) => assert!(slot_bytes == imports[0], "{label}: slot 3"),
                    _ => assert!(slot_bytes.iter().all(|&byte| byte == 0), "{label}: slot {slot} written"),
                }
            }
        }
    }
}

/// On every backend that streams, a conveyor in device record stores (as
/// bank records are, the host writing them as a transfer does)
/// lands bit for bit as one in host-shared records: the 35B's gated
/// records of four experts landed from each give one scratch tier, every
/// slot its expert's resident import.
#[test]
fn streaming_a_record_store_conveyor_lands_as_a_host_shared_one() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let experts = 4u64;
    let step = streaming_step(&device);
    let form = ServedForm::qwen35b(&device);
    let kernel = form.round_kernel(&device);
    let shared: [seismic::Tensor; 3] = std::array::from_fn(|tensor| {
        let kind = form.kind(tensor);
        let stored = (0..experts as usize).map(|expert| form.stored(expert, tensor)).collect::<Vec<_>>();
        shared_bytes(&device, kind.source, &kind.shape(experts), &stored.concat())
    });
    let layouts = [0, 1, 2].map(|tensor| record_layout(form.kind(tensor).source, &form.kind(tensor).shape(experts)));
    let pool = record_pool(&device, seismic::Contract::DeviceOnly, experts, &layouts);
    let recorded = [0, 1, 2].map(|tensor| {
        let kind = form.kind(tensor);
        let stored = (0..experts as usize).map(|expert| form.stored(expert, tensor)).collect::<Vec<_>>();
        record_store(&charges, &pool, kind.source, &kind.shape(experts), &stored.concat())
    });
    let landed = |conveyor: &[seismic::Tensor; 3]| {
        let pairs = [(0, 0), (1, 1), (2, 2), (3, 3)];
        let mut landing = shared_i32(&device, &[constants::LANDING_ENTRY(4)], &landing_words(STREAMING_SEQUENCE, 4, &pairs, 4));
        let mut scratch = form.records(&device, true, experts, |_, _| None);
        served_round(&device, &kernel, &step, &mut landing, conveyor, &mut scratch);
        scratch.map(|slots| slots.read_to_host().unwrap())
    };
    let from_shared = landed(&shared);
    let [gate, up, down] = &recorded;
    assert!(
        landed(&[gate.0.clone(), up.0.clone(), down.0.clone()]) == from_shared,
        "the record-store conveyor lands as the shared one"
    );
    for (tensor, slots) in from_shared.iter().enumerate() {
        let width = form.kind(tensor).slot_bytes();
        assert!(
            slots.chunks(width).enumerate().all(|(expert, slot)| slot == form.import(expert, tensor)),
            "tensor {tensor}: every slot its expert's import"
        );
    }
}

/// On every backend that streams, a prompt group's windowed passes read each
/// hit from its bank record (in window 0) and stream 8 cold experts across two
/// windows of a bounded 5-slot scratch tier (`W = 5 < 8 < E = 16`), reusing
/// slots 0..3 in window 1 while skipping experts outside each window into one
/// persistent output: at the 35B's record forms, gated, the combined output's
/// rows equal the resident pass's over the same 16 experts bit for bit.
#[test]
fn streaming_pass_reads_cold_experts_from_a_scratch_tier() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let kinds = StreamedKind::qwen35b(&device);
    let (h, f, k, t) = (Qwen35b::HIDDEN as u64, Qwen35b::FEATURES as u64, Qwen35b::CHOICES as u64, Qwen35b::TILE as u64);
    let (experts, rows, window_slots) = (16u64, 32u64, 5u64);
    // Even experts are hits, expert x in bank record H - 1 - x / 2; odd ones
    // are cold (8 experts), conveyor record v holding the v-th, served in two
    // windows of at most 5 scratch slots (5 in window 0, 3 reusing slots 0..3
    // in window 1).
    let hits = experts / 2;
    let bank_record = |expert: u64| hits - 1 - expert / 2;
    let cold = (0..experts).filter(|expert| expert % 2 == 1).collect::<Vec<_>>();
    let step = streaming_step(&device);
    let q = STREAMING_SEQUENCE as u64;

    // The bank's and the bounded scratch tier's records of every kind lie in
    // one pool.
    let layouts = kinds.iter().map(|kind| record_layout(kind.resident, &kind.shape(experts))).collect::<Vec<_>>();
    let pool = record_pool(&device, seismic::Contract::DeviceOnly, window_slots + hits, &layouts);

    let mut reference = Vec::new();
    let mut streamed = Vec::new();
    let mut conveyors = Vec::new();
    for (index, kind) in kinds.iter().enumerate() {
        let stored = (0..experts as usize).map(|expert| kind.stored(expert, index)).collect::<Vec<_>>();
        let imports = stored.iter().map(|bytes| kind.import(bytes)).collect::<Vec<_>>();
        reference.push(kind.tensor(&device, kind.resident, experts, |expert| Some(imports[expert].as_slice())));

        let mut bank_bytes = vec![Vec::new(); hits as usize];
        for expert in (0..experts).step_by(2) {
            bank_bytes[bank_record(expert) as usize] = imports[expert as usize].clone();
        }
        let bank = record_store(&charges, &pool, kind.resident, &kind.shape(hits), &bank_bytes.concat());
        let scratch = record_store(&charges, &pool, kind.resident, &kind.shape(window_slots), &vec![0u8; window_slots as usize * kind.slot_bytes()]);

        conveyors.push(kind.tensor(&device, kind.source, cold.len() as u64, |v| Some(stored[cold[v] as usize].as_slice())));
        streamed.push((bank, scratch));
    }

    // The layer's map: each hit held in its bank record since step 1, each
    // cold expert mapped from the step after.
    let (from, until, at) = (constants::MAP_FROM as usize, constants::MAP_UNTIL as usize, constants::MAP_RECORD as usize);
    let words = constants::MAP_WORDS as usize;
    let row = |expert: u64| {
        let (start, held) = match expert % 2 {
            0 => (1, bank_record(expert) as i32),
            _ => (q + 1, -1),
        };
        let mut row = vec![0; words];
        row[from..from + 2].copy_from_slice(&[start as u32 as i32, (start >> 32) as u32 as i32]);
        row[until..until + 2].copy_from_slice(&[-1, -1]);
        row[at] = held;
        row
    };
    let map = shared_i32(&device, &[experts, words as u64], &(0..experts).flat_map(row).collect::<Vec<_>>());
    let mut resolved = i32_tensor(&device, &[experts, words as u64], &vec![0; experts as usize * words]);
    let mut pass_step = i32_tensor(&device, &[constants::STEP_WORDS], &[0; constants::STEP_WORDS as usize]);
    let pass_map = declared::prepared(&device, &routed_pass_map::native_entry(), &seismic::NativeSpecialization::new()).unwrap();
    let round_kernel = ServedForm::qwen35b(&device).round_kernel(&device);

    // Rows of 8 distinct choices, hits and cold experts mixed: choice c of
    // row r is expert (r + 3 c) mod E.
    let routes = (0..rows).flat_map(|row| (0..k).map(move |choice| ((row + 3 * choice) % experts) as i32)).collect::<Vec<_>>();
    let blocks = group_blocks(rows * k, experts.min(rows * k), t);
    let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);
    let (grouped, mut order, mut inverse, mut table, mut used) =
        (i32_tensor(&device, &[1], &[rows as i32]), fill(&[blocks, t]), fill(&[rows, k]), fill(&[blocks]), fill(&[1]));
    declared::prepared(&device, &routed_group::native_entry(), &default_group_specialization(&device, experts, k))
        .unwrap()
        .call(&charges, routed_group::Args {
            first: &first_row(&device),
            rows: &grouped,
            routes: &i32_tensor(&device, &[rows, k], &routes),
            counts: &mut fill(&[experts]),
            order: &mut order,
            inverse: &mut inverse,
            blocks: &mut table,
            used: &mut used,
        })
        .unwrap();
    let normalized = bf16_tensor(&device, &[rows, h], &pattern((rows * h) as usize, 93, 1.0));
    let pass = grouped_projection(
        routed_experts::native_entry_with(routed_experts::Elements {
            A: seismic::Element::bf16(),
            EGW: kinds[0].resident,
            EUW: kinds[1].resident,
            EDW: kinds[2].resident,
        }),
        vec![("H", h), ("F", f), ("T", t), ("GS", 0), ("US", 0), ("LB", 0), ("CD", 1)],
        0,
    )
    .kernel(&device, Grouped { mapping: &grouped_mappings(&device)[0], form: &GroupedForm::default() });
    let scale = absent(&device);
    let gather_bits = |output: &seismic::Tensor| {
        let values = read_bf16(output);
        read_i32(&inverse)
            .iter()
            .flat_map(|&position| values[position as usize * h as usize..(position as usize + 1) * h as usize].iter().map(|value| value.to_bits()))
            .collect::<Vec<_>>()
    };
    let run_into = |expert: [&seismic::Tensor; 3],
                    map: &seismic::Tensor,
                    step: &seismic::Tensor,
                    records: [&seismic::Tensor; 3],
                    output: &mut seismic::Tensor| {
        pass.call_into(
            &charges, routed_experts::Args {
                first: &first_row(&device),
                rows: &grouped,
                normalized: &normalized,
                order: &order,
                blocks: &table,
                used: &used,
                expert_gate: expert[0],
                expert_up: expert[1],
                expert_down: expert[2],
                map,
                step,
                records_gate: records[0],
                records_up: records[1],
                records_down: records[2],
                activation: 0,
                glu_limit: &no_limit(&device),
                chunk_div: &no_chunk_div(&device),
                gate_scale: &scale,
                up_scale: &scale,
            },
            routed_experts::OutputArgs { value: output },
        )
        .unwrap();
    };
    let resident = [&reference[0], &reference[1], &reference[2]];
    let mut resident_output = bf16_tensor(&device, &[blocks, t, h], &vec![0.0; (blocks * t * h) as usize]);
    run_into(resident, &absent_map(&device), &absent_step(&device), resident, &mut resident_output);
    let expected = gather_bits(&resident_output);

    let conveyor: [seismic::Tensor; 3] = std::array::from_fn(|tensor| conveyors[tensor].clone());
    let mut scratch: [seismic::Tensor; 3] = std::array::from_fn(|tensor| streamed[tensor].1.0.clone());
    let mut windowed_output = bf16_tensor(&device, &[blocks, t, h], &vec![-9.0; (blocks * t * h) as usize]);
    for (w, batch) in cold.chunks(window_slots as usize).enumerate() {
        let base = w * window_slots as usize;
        let pairs = (0..batch.len()).map(|slot| ((base + slot) as i32, slot as i32)).collect::<Vec<_>>();
        let mut landing =
            shared_i32(&device, &[constants::LANDING_ENTRY(pairs.len() as u64)], &landing_words(STREAMING_SEQUENCE, pairs.len(), &pairs, pairs.len()));
        served_round(&device, &round_kernel, &step, &mut landing, &conveyor, &mut scratch);

        let mut window_row = vec![-1i32; experts as usize];
        if w == 0 {
            for expert in (0..experts as usize).step_by(2) {
                window_row[expert] = -2;
            }
        }
        for (slot, &expert) in batch.iter().enumerate() {
            window_row[expert as usize] = slot as i32;
        }
        let window_tensor = shared_i32(&device, &[experts], &window_row);
        pass_map
            .call(&charges, routed_pass_map::Args { map: &map, window: &window_tensor, step: &step, resolved: &mut resolved, pass_step: &mut pass_step })
            .unwrap();
        run_into(
            [&scratch[0], &scratch[1], &scratch[2]],
            &resolved,
            &pass_step,
            [&streamed[0].0.0, &streamed[1].0.0, &streamed[2].0.0],
            &mut windowed_output,
        );
    }
    let actual = gather_bits(&windowed_output);
    assert!(actual == expected, "the windowed streamed passes' rows differ from the resident pass's");
}

/// On every backend that streams, a round lands its records byte-equal to a
/// resident import (`assert_round_lands`), at the 35B's gated records (Q4_K
/// and Q5_K), DeepSeek V4.1's MXFP4 records (17-byte packets: gate/up rows
/// of 2720 bytes, wider than a window holds a row tile of, and down rows of
/// 1224 bytes, whose row tile a window holds whole), each also at a row
/// count no multiple of 16 (`ServedForm::v41_mxfp4_partial`: a partial last
/// row tile, whole at a 1224-byte row pitch, no multiple of 16, and records
/// of 8 bytes off 16-byte alignment), and Nemotron 3.5
/// Lightning's up-only records (Q5_0 and Q8_0, whose windows load in
/// narrower units), and the 35B q8's dense BF16 records ([H 2048, F 512]),
/// into BF16 (the bytes themselves) and F32 (each element widened); and
/// dense BF16 records of 139 by 133, whose row counts are no multiple of
/// 16 (a partial last row tile) and whose records are no multiple of 16
/// bytes (each after the first starts off 16-byte alignment), as no
/// quantized record of whole packets on both axes can be.
#[test]
fn streaming_rounds_land_records_like_a_resident_import() {
    let Some(device) = streaming_device() else {
        return;
    };
    let (bf16, f32) = (seismic::Element::bf16(), seismic::Element::f32());
    let [partial_gate, partial_down] = ServedForm::v41_mxfp4_partial(&device);
    let mut forms = vec![
        ("35B", ServedForm::qwen35b(&device)),
        ("V4.1 MXFP4", ServedForm::v41_mxfp4(&device)),
        ("V4.1 MXFP4 gate and up of 133 rows", partial_gate),
        ("V4.1 MXFP4 down of 139 rows", partial_down),
        ("Lightning", ServedForm::lightning(&device)),
        ("dense BF16", ServedForm::dense(false, bf16, 512, 2048)),
        ("dense F32", ServedForm::dense(false, f32, 512, 2048)),
        ("odd dense BF16", ServedForm::dense(false, bf16, 139, 133)),
    ];
    // Planar FP8 records (a source under a block-scale grid): every
    // backend's window reads their two planes.
    forms.extend([
        ("GLM FP8 128x128 F32", ServedForm::glm_fp8(&device, "gguf_f8_e4m3_f32_128x128", "fp8g128")),
        ("GLM FP8 32x32 E8M0", ServedForm::glm_fp8(&device, "gguf_f8_e4m3_e8m0_32x32", "mxfp8g32")),
        ("GLM FP8 1x32 E8M0", ServedForm::glm_fp8(&device, "gguf_f8_e4m3_e8m0_1x32", "mxfp8g32")),
    ]);
    // `LANDING_FORM=<text>` lands only the forms whose name holds it (to run
    // one form under a sanitizer).
    let only = std::env::var("LANDING_FORM").unwrap_or_default();
    for (name, form) in forms.into_iter().filter(|(name, _)| name.contains(&only)) {
        eprintln!("landing form {name}");
        assert_round_lands(&device, &form, name);
    }
}

/// A round's landing of `form`'s records byte-equal to a resident import:
/// the conveyor a view at an offset into a larger stored tensor (as lent
/// bank records are), conveyor record v holding expert v; its entries out
/// of record order, record 2 into slot 2, then (where every stored record
/// fits a slot) scratch slot 3's stored bytes of expert 0 into slot 1, then
/// record 1 into slot 0; an entry past the count lands nothing; each landed
/// entry's DONE holds the step's low word; a list another step's head names
/// lands nothing.
fn assert_round_lands(device: &seismic::Device, form: &ServedForm, name: &str) {
    let (v, s) = (3u64, 4u64);
    let step = streaming_step(device);
    let kernel = form.round_kernel(device);
    let held = form.records(device, false, v + 2, |tensor, record| {
        (1..=v as usize).contains(&record).then(|| form.stored(record - 1, tensor))
    });
    let conveyor: [seismic::Tensor; 3] = std::array::from_fn(|tensor| match form.gate.is_none() && tensor == 0 {
        true => held[tensor].clone(),
        false => held[tensor].slice_leading(1, 1 + v).unwrap(),
    });
    let lends = (0..3).all(|tensor| form.stored(0, tensor).len() <= form.kind(tensor).slot_bytes());
    let lent = |tensor: usize| {
        let mut bytes = vec![0u8; form.kind(tensor).slot_bytes()];
        let stored = form.stored(0, tensor);
        bytes[..stored.len()].copy_from_slice(&stored);
        bytes
    };
    let mut pairs = vec![(2, 2)];
    if lends {
        pairs.push((-1 - 3, 1));
    }
    pairs.extend([(1, 0), (0, 3)]);
    let count = pairs.len() - 1;
    for (low, landed) in [(STREAMING_SEQUENCE, true), (STREAMING_SEQUENCE - 1, false)] {
        let label = format!("{name}, landed {landed}");
        let mut landing =
            shared_i32(device, &[constants::LANDING_ENTRY(pairs.len() as u64)], &landing_words(low, count, &pairs, pairs.len()));
        let mut scratch = form.records(device, true, s, |tensor, slot| (lends && slot == 3).then(|| lent(tensor)));
        served_round(device, &kernel, &step, &mut landing, &conveyor, &mut scratch);
        for (tensor, slots) in scratch.iter().enumerate() {
            if form.gate.is_none() && tensor == 0 {
                continue;
            }
            let bytes = slots.read_to_host().unwrap();
            let width = form.kind(tensor).slot_bytes();
            for slot in 0..s as usize {
                let held = &bytes[slot * width..(slot + 1) * width];
                let expected = match (landed, slot) {
                    (true, 2) => Some(form.import(2, tensor)),
                    (true, 0) => Some(form.import(1, tensor)),
                    (true, 1) if lends => Some(form.import(0, tensor)),
                    (_, 3) if lends => Some(lent(tensor)),
                    _ => None,
                };
                match expected {
                    Some(expected) => assert!(held == expected.as_slice(), "{label}: tensor {tensor} slot {slot}"),
                    None => assert!(held.iter().all(|&byte| byte == 0), "{label}: tensor {tensor} slot {slot} written"),
                }
            }
        }
        let words = read_i32(&landing);
        for entry in 0..pairs.len() {
            let done = if landed && entry < count { low } else { 0 };
            assert_eq!(words[landing_done(entry)], done, "{label}: entry {entry}'s DONE");
        }
    }
}

/// A decode layer's landing as its host serves it: choice 0's expert 3 held
/// in bank record 0, choices 1-3's experts 9, 5 and 12 absent and read into
/// staging records 0, 1 and 2, whose reads land in the order of `LANDED`
/// (staging record, bank record, choice): not the record order.
const LANDED_EXPERTS: [usize; 4] = [3, 9, 5, 12];
const LANDED: [(i32, i32, u64); 3] = [(2, 5, 3), (0, 1, 1), (1, 4, 2)];

/// `form`'s staging records of `LANDED_EXPERTS`' absent experts.
fn landed_staging(device: &seismic::Device, form: &ServedForm) -> [seismic::Tensor; 3] {
    form.records(device, false, 3, |tensor, record| Some(form.stored(LANDED_EXPERTS[record + 1], tensor)))
}

/// On every backend that streams, a decode layer's landing converts each
/// absent expert's records as its read lands: a host thread appends the
/// entries out of record order and late (20 ms apart, while the launch
/// runs, where kernels park; Vulkan's host appends them before the park
/// opens), the landing list's head first naming an earlier step, then
/// answers each expert's choices and the slot. Every landed bank record
/// then holds its expert's resident import, byte for byte, every other
/// none; every entry's DONE holds the step's low word; and each absent
/// choice is sourced from its bank record. At
/// the 35B's, V4.1's MXFP4 and Lightning's up-only records.
#[test]
fn streaming_a_landing_converts_records_appended_late_out_of_order() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (q, low, k) = (STREAMING_SEQUENCE as u64, STREAMING_SEQUENCE, 4u64);
    let step = streaming_step(&device);
    let requested = [-1 - LANDED_EXPERTS[0] as i32, LANDED_EXPERTS[1] as i32, LANDED_EXPERTS[2] as i32, LANDED_EXPERTS[3] as i32];
    let in_kernels = device.backend().parks_in_kernels();
    for (name, form) in [
        ("35B", ServedForm::qwen35b(&device)),
        ("V4.1 MXFP4", ServedForm::v41_mxfp4(&device)),
        ("Lightning", ServedForm::lightning(&device)),
    ] {
        let kernel = form.land_kernel(&device, k);
        let staging = landed_staging(&device, &form);
        let mut bank = form.records(&device, true, 6, |_, _| None);
        let (table, words) = file_words(k, q, &requested, &[], None);
        let mut file = shared_i32(&device, &table.extents(), &words);
        let _pulse = pulse(&file, table);
        let mut landing = shared_i32(&device, &[constants::LANDING_ENTRY(3)], &landing_words(low - FLIGHT as i32, 3, &[], 3));
        let mut sources = decode_sources(&device, 1, k, &[0, -1, -1, -1]);
        let policy = shared_i32(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);
        let slot = table.lane(q, 0);
        let serve = |file: &seismic::Tensor, landing: &seismic::Tensor| {
            for (index, &(staged, record, choice)) in LANDED.iter().enumerate() {
                if in_kernels {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                append_landing(landing, low, index, staged, record);
                file.store_release(4 * (slot + constants::FILE_ENTRY(choice) + constants::FILE_RECORD), record as u32).unwrap();
            }
            file.store_release_u64(4 * (slot + constants::SLOT_ANSWER), q).unwrap();
        };
        let (served, appended) = (file.clone(), landing.clone());
        let [gate, up, down] = bank.each_mut();
        let grid = land_grid(&device, true);
        let empty_routes = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, k]).unwrap();
        let empty_weights = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, k]).unwrap();
        let empty_norm = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[0, form.down.matrix[0]]).unwrap();
        let mut empty_site = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap();
        let mut empty_site_rows = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, constants::VERIFY_ROWS, form.down.matrix[0]]).unwrap();
        let args = routed_land::Args {
            step: &step,
            file: &mut file,
            sources: &mut sources,
            policy: &policy,
            landing: &mut landing,
            staging_gate: &staging[0],
            staging_up: &staging[1],
            staging_down: &staging[2],
            gate,
            up,
            down,
            grid: &grid,
            routes: &empty_routes,
            weights: &empty_weights,
            normalized: &empty_norm,
            site: &mut empty_site,
            site_rows: &mut empty_site_rows,
        };
        if in_kernels {
            std::thread::scope(|scope| {
                scope.spawn(|| serve(&served, &appended));
                kernel.call(&charges, args).unwrap();
            });
        } else {
            serve(&served, &appended);
            kernel.call_answered(&charges, args).unwrap();
        }
        for (tensor, records) in bank.iter().enumerate() {
            if form.gate.is_none() && tensor == 0 {
                continue;
            }
            let bytes = records.read_to_host().unwrap();
            let width = form.kind(tensor).slot_bytes();
            for record in 0..6 {
                let held = &bytes[record * width..(record + 1) * width];
                match LANDED.iter().find(|landed| landed.1 == record as i32) {
                    Some(&(staged, _, _)) => assert!(
                        held == form.import(LANDED_EXPERTS[staged as usize + 1], tensor).as_slice(),
                        "{name}: tensor {tensor} bank record {record}"
                    ),
                    None => assert!(held.iter().all(|&byte| byte == 0), "{name}: tensor {tensor} bank record {record} written"),
                }
            }
        }
        let words = read_i32(&landing);
        for entry in 0..LANDED.len() {
            assert_eq!(words[landing_done(entry)], low, "{name}: entry {entry}'s DONE");
        }
        assert_eq!(read_i32(&sources), magnitude_kernels::source_words(&[0, 1, 4, 5], &[-1; 4]), "{name}: sources");
    }
}

/// On every backend that streams, a landing stops once its slot is answered
/// with fewer entries than its threadgroups claim (one expert landed, two
/// reads failed: their choices sourced none), and once its slot is failed
/// (the entry landed before the failure converted, every absent choice
/// sourced none); each case twice, the second landing as the first, so
/// every launch restores its counters.
#[test]
fn streaming_a_landing_stops_once_its_slot_is_answered_or_failed() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (q, low, k) = (STREAMING_SEQUENCE as u64, STREAMING_SEQUENCE, 4u64);
    let step = streaming_step(&device);
    let form = ServedForm::qwen35b(&device);
    let kernel = form.land_kernel(&device, k);
    let staging = landed_staging(&device, &form);
    let requested = [-1 - LANDED_EXPERTS[0] as i32, LANDED_EXPERTS[1] as i32, LANDED_EXPERTS[2] as i32, LANDED_EXPERTS[3] as i32];
    let failed = q | (u64::from(constants::SLOT_FAILED as u32) << 32);
    // Staging record 0 (choice 1's expert) lands into bank record 1.
    for (case, answer, records) in [("answered", q, [0, 1, -1, -1]), ("failed", failed, [0, -1, -1, -1])] {
        for run in 0..2 {
            let label = format!("{case}, run {run}");
            let (table, words) = file_words(k, q, &requested, &[(1, 1), (2, -1), (3, -1)], Some(answer));
            let mut file = shared_i32(&device, &table.extents(), &words);
            let mut landing = shared_i32(&device, &[constants::LANDING_ENTRY(3)], &landing_words(low, 1, &[(0, 1)], 3));
            let mut sources = decode_sources(&device, 1, k, &[0, -1, -1, -1]);
            let mut bank = form.records(&device, true, 6, |_, _| None);
            let [gate, up, down] = bank.each_mut();
            let empty_routes = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, k]).unwrap();
            let empty_weights = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, k]).unwrap();
            let empty_norm = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[0, form.down.matrix[0]]).unwrap();
            let mut empty_site = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap();
            let mut empty_site_rows = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, constants::VERIFY_ROWS, form.down.matrix[0]]).unwrap();
            kernel
                .call_answered(&charges, routed_land::Args {
                    step: &step,
                    file: &mut file,
                    sources: &mut sources,
                    policy: &shared_i32(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]),
                    landing: &mut landing,
                    staging_gate: &staging[0],
                    staging_up: &staging[1],
                    staging_down: &staging[2],
                    gate,
                    up,
                    down,
                    grid: &land_grid(&device, true),
                    routes: &empty_routes,
                    weights: &empty_weights,
                    normalized: &empty_norm,
                    site: &mut empty_site,
                    site_rows: &mut empty_site_rows,
                })
                .unwrap();
            for (tensor, stack) in bank.iter().enumerate() {
                let bytes = stack.read_to_host().unwrap();
                let width = form.kind(tensor).slot_bytes();
                for record in 0..6 {
                    let held = &bytes[record * width..(record + 1) * width];
                    match record {
                        1 => assert!(held == form.import(LANDED_EXPERTS[1], tensor).as_slice(), "{label}: tensor {tensor} record 1"),
                        _ => assert!(held.iter().all(|&byte| byte == 0), "{label}: tensor {tensor} record {record} written"),
                    }
                }
            }
            assert_eq!(read_i32(&landing)[landing_done(0)], low, "{label}: the landed entry's DONE");
            assert_eq!(read_i32(&sources), magnitude_kernels::source_words(&records, &[-1; 4]), "{label}: sources");
        }
    }
}

/// The landing launches' scratch counters are atomic device memory across every
/// streaming backend, declared `device atomic_int *` in Metal entries and
/// driven by wait-free atomic primitives (`streaming_atomic_max` /
/// `streaming_atomic_exchange`) with device fences and bounded waiter direct
/// peeks rather than weak-CAS or idempotent `add 0` spin loops.
#[test]
fn streaming_landing_counters_use_atomic_device_protocol() {
    for (entry, source) in [
        ("metal/routed_land.metal", include_str!("../kernels/metal/routed_land.metal")),
        ("metal/routed_round.metal", include_str!("../kernels/metal/routed_round.metal")),
    ] {
        assert!(
            source.contains("device atomic_int *counters [[buffer(SEISMIC_BUFFER_SCRATCH_COUNTERS)]]"),
            "{entry} must declare its sync counters as `device atomic_int *`"
        );
        assert!(
            !source.contains("device int *counters"),
            "{entry} must not declare atomic counters as plain `device int *`"
        );
    }
    let metal_control = include_str!("../kernels/metal/lib/streaming/control.h");
    for required in [
        "#define STREAMING_ATOMIC_WORDS device atomic_int *",
        "streaming_device_fence",
        "atomic_load_explicit",
        "atomic_store_explicit",
        "atomic_fetch_max_explicit",
        "atomic_exchange_explicit",
    ] {
        assert!(metal_control.contains(required), "metal/lib/streaming/control.h missing {required}");
    }
    assert!(
        !metal_control.contains("atomic_compare_exchange_weak_explicit"),
        "metal/lib/streaming/control.h must not spin on weak CAS"
    );
    let land = include_str!("../kernels/streaming/land.hpp");
    for required in [
        "STREAMING_ATOMIC_WORDS",
        "streaming_atomic_load",
        "streaming_atomic_store",
        "streaming_atomic_max",
        "streaming_atomic_exchange",
        "STREAMING_LAND_WAITER_PEEK",
    ] {
        assert!(land.contains(required), "streaming/land.hpp missing {required}");
    }
    for forbidden in ["streaming_device_add", "streaming_device_cas"] {
        assert!(!land.contains(forbidden), "streaming/land.hpp must not use {forbidden}");
    }
}

/// Repeated answered `routed_land` and `routed_round` launches at full
/// `LAND_GROUPS` (the `qualify_bank` and conversion-measurement pattern)
/// complete every launch without deadlocking on `LAND_HEARD`/`LAND_LEAD` or
/// leaking stale counter state between launches.
#[test]
fn streaming_repeated_answered_land_and_round_complete_without_deadlock() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (q, low, k) = (STREAMING_SEQUENCE as u64, STREAMING_SEQUENCE, 4u64);
    let step = streaming_step(&device);
    let form = ServedForm::qwen35b(&device);
    let land_kernel = form.land_kernel(&device, k);
    let round_kernel = form.round_kernel(&device);
    let staging = landed_staging(&device, &form);
    let requested = [-1 - LANDED_EXPERTS[0] as i32, LANDED_EXPERTS[1] as i32, LANDED_EXPERTS[2] as i32, LANDED_EXPERTS[3] as i32];
    let policy = shared_i32(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);
    let grid = land_grid(&device, true);
    let conveyor = form.records(&device, false, 3, |tensor, record| Some(form.stored(record, tensor)));
    for run in 0..16 {
        let (table, words) = file_words(k, q, &requested, &[(1, 1), (2, -1), (3, -1)], Some(q));
        let mut file = shared_i32(&device, &table.extents(), &words);
        let mut landing = shared_i32(&device, &[constants::LANDING_ENTRY(3)], &landing_words(low, 1, &[(0, 1)], 3));
        let mut sources = decode_sources(&device, 1, k, &[0, -1, -1, -1]);
        let mut bank = form.records(&device, true, 6, |_, _| None);
        let [gate, up, down] = bank.each_mut();
        let empty_routes = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, k]).unwrap();
        let empty_weights = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, k]).unwrap();
        let empty_norm = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[0, form.down.matrix[0]]).unwrap();
        let mut empty_site = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap();
        let mut empty_site_rows = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, constants::VERIFY_ROWS, form.down.matrix[0]]).unwrap();
        land_kernel
            .call_answered(&charges, routed_land::Args {
                step: &step,
                file: &mut file,
                sources: &mut sources,
                policy: &policy,
                landing: &mut landing,
                staging_gate: &staging[0],
                staging_up: &staging[1],
                staging_down: &staging[2],
                gate,
                up,
                down,
                grid: &grid,
                routes: &empty_routes,
                weights: &empty_weights,
                normalized: &empty_norm,
                site: &mut empty_site,
                site_rows: &mut empty_site_rows,
            })
            .unwrap();
        assert_eq!(read_i32(&landing)[landing_done(0)], low, "routed_land run {run}: DONE");

        let mut round_landing = shared_i32(&device, &[constants::LANDING_ENTRY(2)], &landing_words(low, 1, &[(0, 0), (1, 1)], 2));
        let mut scratch = form.records(&device, true, 2, |_, _| None);
        served_round(&device, &round_kernel, &step, &mut round_landing, &conveyor, &mut scratch);
        assert_eq!(read_i32(&round_landing)[landing_done(0)], low, "routed_round run {run}: DONE");
    }
}

/// Two consecutive steps in flight (`q` and `q + 1`), queued as a load
/// queues a step and its lookahead successor: each on a family slot of its
/// own over one shared execution arena, every flight's decode graph
/// recorded ahead (`record_decode`). Each slot holds its own `sync` region,
/// so their counters are disjoint, and `HEARD` is published system-ordered:
/// even when both steps are submitted before either completes and their
/// entries land in rapid zero-sleep bursts across all `LAND_GROUPS`
/// threadgroups, neither raises `SLOT_VIOLATED` and both place every record.
#[test]
fn streaming_overlapping_land_steps_isolate_counters_and_order_heads() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let k = 4u64;
    let form = ServedForm::qwen35b(&device);
    let kernel = form.land_kernel(&device, k);
    let staging = landed_staging(&device, &form);
    let requested = [-1 - LANDED_EXPERTS[0] as i32, LANDED_EXPERTS[1] as i32, LANDED_EXPERTS[2] as i32, LANDED_EXPERTS[3] as i32];
    let in_kernels = device.backend().parks_in_kernels();

    let step_proto = streaming_step(&device);
    let (table, proto_words) = file_words(k, STREAMING_SEQUENCE as u64, &requested, &[], None);
    let file_proto = shared_i32(&device, &table.extents(), &proto_words);
    let sources_proto = decode_sources(&device, 1, k, &[0, -1, -1, -1]);
    let policy = shared_i32(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);
    let landing_proto = shared_i32(&device, &[constants::LANDING_ENTRY(3)], &landing_words(0, 0, &[], 3));
    let bank_proto = form.records(&device, true, 6, |_, _| None);
    let grid = land_grid(&device, true);
    let empty_routes = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, k]).unwrap();
    let empty_weights = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, k]).unwrap();
    let empty_norm = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[0, form.down.matrix[0]]).unwrap();
    let empty_site = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap();
    let empty_site_rows = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, constants::VERIFY_ROWS, form.down.matrix[0]]).unwrap();

    let mut graph = device.native_graph();
    let park_port = graph.timeline(seismic::timeline::Park);
    let mut port = |tensor: &seismic::Tensor| graph.port(tensor.element(), &tensor.extents()).unwrap();
    let step_port = port(&step_proto);
    let mut file_port = port(&file_proto);
    let mut sources_port = port(&sources_proto);
    let policy_port = port(&policy);
    let mut landing_port = port(&landing_proto);
    let grid_port = port(&grid);
    let routes_port = port(&empty_routes);
    let weights_port = port(&empty_weights);
    let norm_port = port(&empty_norm);
    let mut site_port = port(&empty_site);
    let mut site_rows_port = port(&empty_site_rows);
    let staging_ports = [&staging[0], &staging[1], &staging[2]].map(&mut port);
    let bank_ports = [&bank_proto[0], &bank_proto[1], &bank_proto[2]].map(&mut port);
    let [mut gate_port, mut up_port, mut down_port] = bank_ports.clone();
    graph
        .enqueue(
            &kernel,
            routed_land::WorkflowArgs {
                step: step_port.tensor().into(),
                file: file_port.tensor_mut().into(),
                sources: sources_port.tensor_mut().into(),
                policy: policy_port.tensor().into(),
                landing: landing_port.tensor_mut().into(),
                staging_gate: staging_ports[0].tensor().into(),
                staging_up: staging_ports[1].tensor().into(),
                staging_down: staging_ports[2].tensor().into(),
                gate: gate_port.tensor_mut().into(),
                up: up_port.tensor_mut().into(),
                down: down_port.tensor_mut().into(),
                grid: grid_port.tensor().into(),
                routes: routes_port.tensor().into(),
                weights: weights_port.tensor().into(),
                normalized: norm_port.tensor().into(),
                site: site_port.tensor_mut().into(),
                site_rows: site_rows_port.tensor_mut().into(),
            },
        )
        .unwrap();
    let plan = graph.seal().unwrap();
    let family = seismic::NativeGraphFamily::new(std::slice::from_ref(&plan), 1).unwrap();
    let arena = seismic::NativeExecutionArena::new(&charges, family.workspace_bytes()).unwrap();
    let mut flights = [(); 2].map(|()| family.new_slot_in(&charges, &arena, &[family.upload_bytes()]).unwrap());
    family.record_decode().unwrap();
    let parks = seismic::Timeline::<seismic::timeline::Parks>::new(&device).unwrap();

    for round in 0..4u64 {
        let q0 = STREAMING_SEQUENCE as u64 + 2 * round;
        let q1 = q0 + 1;
        let step0 = i32_tensor(&device, &[constants::STEP_WORDS], &step_words(q0));
        let step1 = i32_tensor(&device, &[constants::STEP_WORDS], &step_words(q1));
        let (_, words0) = file_words(k, q0, &requested, &[], None);
        let (_, words1) = file_words(k, q1, &requested, &[], None);
        let file0 = shared_i32(&device, &table.extents(), &words0);
        let file1 = shared_i32(&device, &table.extents(), &words1);
        let _pulse0 = pulse(&file0, table);
        let _pulse1 = pulse(&file1, table);
        let landing0 = shared_i32(&device, &[constants::LANDING_ENTRY(3)], &landing_words((q0 - FLIGHT) as i32, 3, &[], 3));
        let landing1 = shared_i32(&device, &[constants::LANDING_ENTRY(3)], &landing_words((q1 - FLIGHT) as i32, 3, &[], 3));
        let sources0 = decode_sources(&device, 1, k, &[0, -1, -1, -1]);
        let sources1 = decode_sources(&device, 1, k, &[0, -1, -1, -1]);
        let bank0 = form.records(&device, true, 6, |_, _| None);
        let bank1 = form.records(&device, true, 6, |_, _| None);

        let serve_one = |q: u64, file: &seismic::Tensor, landing: &seismic::Tensor| {
            let low = q as i32;
            let slot = table.lane(q, 0);
            for (index, &(staged, record, choice)) in LANDED.iter().enumerate() {
                append_landing(landing, low, index, staged, record);
                file.store_release(4 * (slot + constants::FILE_ENTRY(choice) + constants::FILE_RECORD), record as u32)
                    .unwrap();
            }
            file.store_release_u64(4 * (slot + constants::SLOT_ANSWER), q).unwrap();
        };

        let bind_and_submit = |slot: &mut seismic::NativeGraphFamilySlot,
                               step: &seismic::Tensor,
                               file: &seismic::Tensor,
                               sources: &seismic::Tensor,
                               landing: &seismic::Tensor,
                               bank: &[seismic::Tensor; 3]| {
            let mut bindings = plan.bindings();
            if in_kernels {
                bindings.set_park(park_port, &parks).unwrap();
            } else {
                bindings.set_answered(park_port).unwrap();
            }
            for (port, tensor) in [
                (&step_port, step),
                (&file_port, file),
                (&sources_port, sources),
                (&policy_port, &policy),
                (&landing_port, landing),
                (&staging_ports[0], &staging[0]),
                (&staging_ports[1], &staging[1]),
                (&staging_ports[2], &staging[2]),
                (&bank_ports[0], &bank[0]),
                (&bank_ports[1], &bank[1]),
                (&bank_ports[2], &bank[2]),
                (&grid_port, &grid),
                (&routes_port, &empty_routes),
                (&weights_port, &empty_weights),
                (&norm_port, &empty_norm),
                (&site_port, &empty_site),
                (&site_rows_port, &empty_site_rows),
            ] {
                bindings.set(&charges, port, tensor).unwrap();
            }
            let mut sequence = device.native_sequence(seismic::NativeQueue::Compute);
            let mut active = slot.activate(&plan).unwrap();
            active
                .attach(bindings, plan.new_outputs(&charges).unwrap())
                .unwrap()
                .queue(&mut sequence)
                .unwrap();
            sequence.submit().unwrap()
        };

        if in_kernels {
            let c0 = bind_and_submit(&mut flights[0], &step0, &file0, &sources0, &landing0, &bank0);
            let c1 = bind_and_submit(&mut flights[1], &step1, &file1, &sources1, &landing1, &bank1);
            let (f0, l0, f1, l1) = (file0.clone(), landing0.clone(), file1.clone(), landing1.clone());
            std::thread::scope(|scope| {
                // Serve q1 while q0 is still parked, then burst-serve q0 so all
                // LAND_GROUPS threadgroups race HEARD -> LANDING_HEAD.
                scope.spawn(|| serve_one(q1, &f1, &l1));
                scope.spawn(|| {
                    std::thread::yield_now();
                    serve_one(q0, &f0, &l0);
                });
            });
            c0.wait().unwrap();
            c1.wait().unwrap();
        } else {
            serve_one(q0, &file0, &landing0);
            serve_one(q1, &file1, &landing1);
            let c0 = bind_and_submit(&mut flights[0], &step0, &file0, &sources0, &landing0, &bank0);
            let c1 = bind_and_submit(&mut flights[1], &step1, &file1, &sources1, &landing1, &bank1);
            c0.wait().unwrap();
            c1.wait().unwrap();
        }

        for (q, file, landing, sources, bank) in [
            (q0, &file0, &landing0, &sources0, &bank0),
            (q1, &file1, &landing1, &sources1, &bank1),
        ] {
            let slot = table.lane(q, 0) as usize;
            assert_eq!(
                read_i32(file)[slot + constants::SLOT_VIOLATED as usize],
                0,
                "round {round} step {q}: SLOT_VIOLATED set"
            );
            let words = read_i32(landing);
            for entry in 0..LANDED.len() {
                assert_eq!(words[landing_done(entry)], q as i32, "round {round} step {q}: entry {entry} DONE");
            }
            assert_eq!(
                read_i32(sources),
                magnitude_kernels::source_words(&[0, 1, 4, 5], &[-1; 4]),
                "round {round} step {q}: sources"
            );
            for (tensor, records) in bank.iter().enumerate() {
                let bytes = records.read_to_host().unwrap();
                let width = form.kind(tensor).slot_bytes();
                for &(staged, record, _) in &LANDED {
                    let record = record as usize;
                    let held = &bytes[record * width..(record + 1) * width];
                    assert!(
                        held == form.import(LANDED_EXPERTS[staged as usize + 1], tensor).as_slice(),
                        "round {round} step {q}: tensor {tensor} record {record}"
                    );
                }
            }
        }
    }
}

/// Delayed-publication + scratch-reuse canary test for the device-local
/// `counters` entry cache (`streaming/land.hpp`):
/// 1. Round 0 delays publication so non-poller waiters spin past
///    `STREAMING_LAND_WAITER_PEEK`, publishes a partial prefix `(0 -> 1)` then
///    `(1 -> 4)`, then closes with `SLOT_ANSWER`, leaving slot 3 unlanded.
/// 2. Round 1 reuses the exact same `NativeGraphFamilySlot` (same device
///    `counters` scratch) and `landing` list with different `(from, to)`
///    mapping `(2 -> 2)` and closes with `SLOT_FAILED`, leaving slot 5
///    unlanded.
/// Verifies `SLOT_VIOLATED == 0`, exact `DONE` stamps, bit-exact converted
/// bytes for every landed entry, and untouched canary bytes in every unlanded
/// destination slot.
#[test]
fn streaming_land_delayed_publication_and_scratch_reuse_canaries() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let k = 4u64;
    let form = ServedForm::qwen35b(&device);
    let kernel = form.land_kernel(&device, k);
    let staging = landed_staging(&device, &form);
    let requested = [
        -1 - LANDED_EXPERTS[0] as i32,
        LANDED_EXPERTS[1] as i32,
        LANDED_EXPERTS[2] as i32,
        LANDED_EXPERTS[3] as i32,
    ];
    let in_kernels = device.backend().parks_in_kernels();

    let step_proto = streaming_step(&device);
    let (table, proto_words) = file_words(k, STREAMING_SEQUENCE as u64, &requested, &[], None);
    let file_proto = shared_i32(&device, &table.extents(), &proto_words);
    let sources_proto = decode_sources(&device, 1, k, &[0, -1, -1, -1]);
    let policy = shared_i32(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);
    let landing_proto = shared_i32(&device, &[constants::LANDING_ENTRY(3)], &landing_words(0, 0, &[], 3));
    let bank_proto = form.records(&device, true, 6, |_, _| None);
    let grid = land_grid(&device, true);
    let empty_routes = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, k]).unwrap();
    let empty_weights = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, k]).unwrap();
    let empty_norm = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[0, form.down.matrix[0]]).unwrap();
    let empty_site = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap();
    let empty_site_rows =
        seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, constants::VERIFY_ROWS, form.down.matrix[0]])
            .unwrap();

    let mut graph = device.native_graph();
    let park_port = graph.timeline(seismic::timeline::Park);
    let mut port = |tensor: &seismic::Tensor| graph.port(tensor.element(), &tensor.extents()).unwrap();
    let step_port = port(&step_proto);
    let mut file_port = port(&file_proto);
    let mut sources_port = port(&sources_proto);
    let policy_port = port(&policy);
    let mut landing_port = port(&landing_proto);
    let grid_port = port(&grid);
    let routes_port = port(&empty_routes);
    let weights_port = port(&empty_weights);
    let norm_port = port(&empty_norm);
    let mut site_port = port(&empty_site);
    let mut site_rows_port = port(&empty_site_rows);
    let staging_ports = [&staging[0], &staging[1], &staging[2]].map(&mut port);
    let bank_ports = [&bank_proto[0], &bank_proto[1], &bank_proto[2]].map(&mut port);
    let [mut gate_port, mut up_port, mut down_port] = bank_ports.clone();
    graph
        .enqueue(
            &kernel,
            routed_land::WorkflowArgs {
                step: step_port.tensor().into(),
                file: file_port.tensor_mut().into(),
                sources: sources_port.tensor_mut().into(),
                policy: policy_port.tensor().into(),
                landing: landing_port.tensor_mut().into(),
                staging_gate: staging_ports[0].tensor().into(),
                staging_up: staging_ports[1].tensor().into(),
                staging_down: staging_ports[2].tensor().into(),
                gate: gate_port.tensor_mut().into(),
                up: up_port.tensor_mut().into(),
                down: down_port.tensor_mut().into(),
                grid: grid_port.tensor().into(),
                routes: routes_port.tensor().into(),
                weights: weights_port.tensor().into(),
                normalized: norm_port.tensor().into(),
                site: site_port.tensor_mut().into(),
                site_rows: site_rows_port.tensor_mut().into(),
            },
        )
        .unwrap();
    let plan = graph.seal().unwrap();
    let family = seismic::NativeGraphFamily::new(std::slice::from_ref(&plan), 1).unwrap();
    let arena = seismic::NativeExecutionArena::new(&charges, family.workspace_bytes()).unwrap();
    // Single slot reused across both rounds so device `counters` scratch is reused verbatim.
    let mut slot = family.new_slot_in(&charges, &arena, &[family.upload_bytes()]).unwrap();
    family.record_decode().unwrap();
    let parks = seismic::Timeline::<seismic::timeline::Parks>::new(&device).unwrap();

    let run_round = |slot: &mut seismic::NativeGraphFamilySlot,
                     q: u64,
                     entries: &[(i32, i32, u64)],
                     fail_slot: bool,
                     canary_slot: usize,
                     canary_byte: u8| {
        let step = i32_tensor(&device, &[constants::STEP_WORDS], &step_words(q));
        let (_, words) = file_words(k, q, &requested, &[], None);
        let file = shared_i32(&device, &table.extents(), &words);
        let _pulse = pulse(&file, table);
        let landing = shared_i32(&device, &[constants::LANDING_ENTRY(3)], &landing_words((q - 1) as i32, 3, &[], 3));
        let sources = decode_sources(&device, 1, k, &[0, -1, -1, -1]);
        let bank = form.records(&device, true, 6, |_, _| None);
        // Write distinct canary bytes into `canary_slot` of all 3 tensors.
        for (tensor, rec) in bank.iter().enumerate() {
            let width = form.kind(tensor).slot_bytes();
            let mut buf = rec.read_to_host().unwrap();
            buf[canary_slot * width..(canary_slot + 1) * width].fill(canary_byte);
            rec.clone().write_from_host(&buf).unwrap();
        }

        let serve = |file: &seismic::Tensor, landing: &seismic::Tensor| {
            let low = q as i32;
            let lane = table.lane(q, 0);
            if in_kernels {
                std::thread::sleep(std::time::Duration::from_millis(3));
            }
            for (index, &(staged, record, choice)) in entries.iter().enumerate() {
                append_landing(landing, low, index, staged, record);
                file.store_release(4 * (lane + constants::FILE_ENTRY(choice) + constants::FILE_RECORD), record as u32)
                    .unwrap();
                if in_kernels {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                }
            }
            let answer_word = if fail_slot {
                q | (u64::from(constants::SLOT_FAILED as u32) << 32)
            } else {
                q
            };
            file.store_release_u64(4 * (lane + constants::SLOT_ANSWER), answer_word)
                .unwrap();
        };

        let mut bindings = plan.bindings();
        if in_kernels {
            bindings.set_park(park_port, &parks).unwrap();
        } else {
            serve(&file, &landing);
            bindings.set_answered(park_port).unwrap();
        }
        for (p, t) in [
            (&step_port, &step),
            (&file_port, &file),
            (&sources_port, &sources),
            (&policy_port, &policy),
            (&landing_port, &landing),
            (&staging_ports[0], &staging[0]),
            (&staging_ports[1], &staging[1]),
            (&staging_ports[2], &staging[2]),
            (&bank_ports[0], &bank[0]),
            (&bank_ports[1], &bank[1]),
            (&bank_ports[2], &bank[2]),
            (&grid_port, &grid),
            (&routes_port, &empty_routes),
            (&weights_port, &empty_weights),
            (&norm_port, &empty_norm),
            (&site_port, &empty_site),
            (&site_rows_port, &empty_site_rows),
        ] {
            bindings.set(&charges, p, t).unwrap();
        }
        let mut sequence = device.native_sequence(seismic::NativeQueue::Compute);
        let mut active = slot.activate(&plan).unwrap();
        active
            .attach(bindings, plan.new_outputs(&charges).unwrap())
            .unwrap()
            .queue(&mut sequence)
            .unwrap();
        let completion = sequence.submit().unwrap();
        if in_kernels {
            serve(&file, &landing);
        }
        completion.wait().unwrap();

        let lane = table.lane(q, 0) as usize;
        assert_eq!(read_i32(&file)[lane + constants::SLOT_VIOLATED as usize], 0, "step {q}: SLOT_VIOLATED set");
        let lwords = read_i32(&landing);
        for index in 0..entries.len() {
            assert_eq!(lwords[landing_done(index)], q as i32, "step {q}: entry {index} DONE");
        }
        for index in entries.len()..3 {
            assert_ne!(lwords[landing_done(index)], q as i32, "step {q}: unlanded entry {index} must not be DONE");
        }
        for (tensor, rec) in bank.iter().enumerate() {
            let bytes = rec.read_to_host().unwrap();
            let width = form.kind(tensor).slot_bytes();
            for &(staged, record, _) in entries {
                let record = record as usize;
                let held = &bytes[record * width..(record + 1) * width];
                assert!(
                    held == form.import(LANDED_EXPERTS[staged as usize + 1], tensor).as_slice(),
                    "step {q}: tensor {tensor} record {record} mismatch"
                );
            }
            let canary = &bytes[canary_slot * width..(canary_slot + 1) * width];
            assert!(
                canary.iter().all(|&b| b == canary_byte),
                "step {q}: unlanded canary slot {canary_slot} tensor {tensor} was clobbered"
            );
        }
    };

    // Round 0: delayed partial prefix (2 of 3 entries) + normal close; slot 3 canary 0xA5.
    run_round(&mut slot, STREAMING_SEQUENCE as u64 + 20, &[(0, 1, 1), (1, 4, 2)], false, 3, 0xA5);
    // Round 1: reuse exact same scratch & slot with different (from, to) + SLOT_FAILED; slot 5 canary 0x5A.
    run_round(&mut slot, STREAMING_SEQUENCE as u64 + 21, &[(2, 2, 3)], true, 5, 0x5A);
}
/// body on the same words: dense BF16 records landed into F32 ones (the
/// interpreter binds dense elements alone), at the smallest shapes reaching
/// every path of the launch: a gated record (gate, up and down), an
/// up-only record (its gate views empty, GV = GS = 0) and, for a decode
/// layer, the host tier's placing (V = S = 0: nothing lands, the launch
/// only sources, a CPU choice's site named by its tier record). Each
/// landing's entries land out of record order, an entry past the count; a
/// decode layer's one read failed.
#[test]
fn native_landings_match_the_portable_body() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let module = crate::common::kernels();
    let (k, q, low) = (4usize, STREAMING_SEQUENCE as u64, STREAMING_SEQUENCE);
    let pairs = [(2, 4), (0, 1), (1, 0)];
    // A tensor's interpreter input: its values, of `dtype`.
    let dense = |tensor: &seismic::Tensor, dtype: DType| {
        let shape = tensor.extents().iter().map(|&extent| extent as usize).collect();
        Input::Tensor(dtype, shape, read_activation(tensor, dtype).into_iter().map(f64::from).collect())
    };
    let form = |gated: bool| ServedForm::dense(gated, seismic::Element::f32(), 4, 40);
    let check = |label: &str, outcome: &OracleOutcome, first: usize, landed: &[seismic::Tensor; 3]| {
        for (tensor, records) in landed.iter().enumerate() {
            let expected = input(outcome, first + tensor).into_iter().map(|value| value as f32).collect::<Vec<_>>();
            assert_eq!(read_f32(records), expected, "{label}: tensor {tensor}");
        }
    };

    // A decode layer: choice 0 held, 1 and 3 landed (staging 2 into bank 4,
    // staging 0 into bank 1), 2's read failed; where the host tier places,
    // 1 and 3 read in place from tier records 6 and 2, 2 the CPU's (its
    // site pending) from tier record 3.
    for (case, form, staged) in [
        ("gated", form(true), 3),
        ("up-only", form(false), 3),
        ("tier-placed", form(false), 0),
    ] {
        let label = format!("decode, {case}");
        let placed = staged > 0;
        let staging = form.records(&device, false, staged, |tensor, record| Some(form.stored(record, tensor)));
        let mut bank = form.records(&device, true, 5 * u64::from(placed), |_, _| None);
        let landed: &[(u64, i32)] = if placed { &[(1, 1), (2, -1), (3, 4)] } else { &[(1, -2 - 6), (2, -2 - 3), (3, -2 - 2)] };
        let (table, file) = file_words(k as u64, q, &[-1 - 3, 9, 5, 12], landed, Some(q));
        let site = if placed { -1 } else { -2 };
        let source_words = magnitude_kernels::source_words(&[0, -1, -1, -1], &[-1, -1, site, -1]);
        let landing = if placed { landing_words(low, 2, &pairs, 3) } else { landing_words(low, 0, &[], 3) };
        let [slots, width] = table.extents().map(|extent| extent as usize);
        let mut inputs = vec![
            ints(&[constants::STEP_WORDS as usize], &step_words(q)),
            ints(&[slots, width], &file),
            ints(&[constants::SOURCE_ROWS as usize, 1, k], &source_words),
            ints(&[constants::POLICY_WORDS as usize], &[0; constants::POLICY_WORDS as usize]),
            ints(&[landing.len()], &landing),
        ];
        inputs.extend(staging.iter().map(|tensor| dense(tensor, DType::BF16)));
        inputs.extend(bank.iter().map(|tensor| dense(tensor, DType::F32)));
        let groups = magnitude_kernels::land_groups(placed);
        inputs.push(ints(&[3], &[groups, 1, 1]));
        inputs.push(ints(&[0, k], &[]));
        inputs.push(floats(&[0, k], &[]));
        inputs.push(Input::Tensor(DType::BF16, vec![0, form.down.matrix[0] as usize], vec![]));
        inputs.push(ints(&[0, 0], &[]));
        inputs.push(floats(&[0, constants::VERIFY_ROWS as usize, form.down.matrix[0] as usize], &[]));
        let land_bindings: [(&str, DType); 7] = [
            DENSE_LANDING[0],
            DENSE_LANDING[1],
            DENSE_LANDING[2],
            DENSE_LANDING[3],
            DENSE_LANDING[4],
            DENSE_LANDING[5],
            ("A", DType::BF16),
        ];
        let outcome = interpret(&module, "routed_land", &land_bindings, inputs);

        let mut sources = i32_tensor(&device, &[constants::SOURCE_ROWS, 1, k as u64], &source_words);
        let mut landing_tensor = shared_i32(&device, &[landing.len() as u64], &landing);
        let [gate, up, down] = bank.each_mut();
        let empty_routes = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, k as u64]).unwrap();
        let empty_weights = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, k as u64]).unwrap();
        let empty_norm = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[0, form.down.matrix[0]]).unwrap();
        let mut empty_site = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap();
        let mut empty_site_rows = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, constants::VERIFY_ROWS, form.down.matrix[0]]).unwrap();
        form.land_kernel(&device, k as u64)
            .call_answered(&charges, routed_land::Args {
                step: &streaming_step(&device),
                file: &mut shared_i32(&device, &table.extents(), &file),
                sources: &mut sources,
                policy: &shared_i32(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]),
                landing: &mut landing_tensor,
                staging_gate: &staging[0],
                staging_up: &staging[1],
                staging_down: &staging[2],
                gate,
                up,
                down,
                grid: &land_grid(&device, placed),
                routes: &empty_routes,
                weights: &empty_weights,
                normalized: &empty_norm,
                site: &mut empty_site,
                site_rows: &mut empty_site_rows,
            })
            .unwrap();
        assert_eq!(read_i32(&sources), as_i32(input(&outcome, 2)), "{label}: sources");
        assert_eq!(read_i32(&landing_tensor), as_i32(input(&outcome, 4)), "{label}: landing list");
        check(&label, &outcome, 8, &bank);
    }

    // A round of window 1, round 1 (of 2 rounds per window): conveyor record
    // 2 into scratch slot 4, 0 into 1, then one past the count.
    for (case, form) in [("gated", form(true)), ("up-only", form(false))] {
        let label = format!("round, {case}");
        let conveyor = form.records(&device, false, 3, |tensor, record| Some(form.stored(record, tensor)));
        let mut scratch = form.records(&device, true, 5, |_, _| None);
        let (w, rounds, round) = (1i32, 2i32, 1i32);
        let table = SlotTable::scratch(FLIGHT, 4);
        let mut words = vec![0; table.words() as usize];
        let lane = constants::ROUND_LANE((w * rounds + round) as u64);
        set_pair(&mut words, table.lane(q, lane) + constants::SLOT_ANSWER, q);
        let landing = landing_words(low, 2, &pairs, 3);
        let list = constants::LIST_ENTRY(1) as usize;
        let [slots, width] = table.extents().map(|extent| extent as usize);
        let mut inputs = vec![
            ints(&[constants::STEP_WORDS as usize], &step_words(q)),
            ints(&[slots, width], &words),
            ints(&[1], &[w]),
            Input::I32(rounds),
            Input::I32(round),
            ints(&[landing.len()], &landing),
            ints(&[list], &vec![0; list]),
        ];
        inputs.extend(conveyor.iter().map(|tensor| dense(tensor, DType::BF16)));
        inputs.extend(scratch.iter().map(|tensor| dense(tensor, DType::F32)));
        inputs.extend([
            ints(&[list], &vec![0; list]),
            ints(&[1, constants::MAP_WORDS as usize], &vec![0; constants::MAP_WORDS as usize]),
            ints(&[3], &[constants::LAND_GROUPS as i32, 1, 1]),
        ]);
        let outcome = interpret(&module, "routed_round", &DENSE_LANDING, inputs);

        let mut scratch_tensor = shared_i32(&device, &table.extents(), &words);
        let mut landing_tensor = shared_i32(&device, &[landing.len() as u64], &landing);
        let [gate, up, down] = scratch.each_mut();
        form.round_kernel(&device)
            .call_answered(&charges, routed_round::Args {
                step: &streaming_step(&device),
                scratch: &mut scratch_tensor,
                window: &i32_tensor(&device, &[1], &[w]),
                rounds,
                round,
                landing: &mut landing_tensor,
                tiered: &host_words(&device, &[constants::LIST_ENTRY(1)]),
                conveyor_gate: &conveyor[0],
                conveyor_up: &conveyor[1],
                conveyor_down: &conveyor[2],
                gate,
                up,
                down,
                seeds: &host_words(&device, &[constants::LIST_ENTRY(1)]),
                map: &host_words(&device, &[1, constants::MAP_WORDS]),
                grid: &i32_tensor(&device, &[3], &[constants::LAND_GROUPS as i32, 1, 1]),
            })
            .unwrap();
        assert_eq!(read_i32(&scratch_tensor), as_i32(input(&outcome, 1)), "{label}: scratch arrival");
        assert_eq!(read_i32(&landing_tensor), as_i32(input(&outcome, 5)), "{label}: landing list");
        check(&label, &outcome, 10, &scratch);
    }
}

// ---------------------------------------------------------------------------
// The decode protocol (streaming_words.seismic's contract), by the
// portable bodies: the step-stamped map, the assignment, the landing's
// sources, the site request and the combine's answer.

/// Every backend encodes a streamed decode layer's landing only while an
/// expert of it can be absent (`unless (policy[POLICY_RESOLVED])`): where
/// its group is whole or its host tier keeps every expert, the landing is
/// left out, and with it any park before it, which takes a value only
/// where its call's launch is encoded (seismic's
/// `the_host_answers_a_parked_call`). A 40-layer decode step's 40 landing
/// parks are then none.
#[test]
fn the_landing_is_encoded_only_while_an_expert_can_be_absent() {
    let module = crate::common::kernels();
    let entry = module.entry_named("routed_land").unwrap();
    let resolved = seismic_lang::checked::LaunchCondition {
        word: "policy".into(),
        index: constants::POLICY_RESOLVED as u64,
        encoded: seismic_lang::checked::Encoded::WhileClear,
    };
    for backend in [registry::BackendName::Metal, registry::BackendName::Cuda, registry::BackendName::Vulkan] {
        let native = module.native_implementation(entry, backend).unwrap();
        let conditions = native.launches.iter().map(|launch| launch.conditions.clone()).collect::<Vec<_>>();
        assert_eq!(conditions, [vec![resolved.clone()]], "{backend:?}");
    }
}

/// The softmax of `logits`.
fn softmax(logits: &[f64]) -> Vec<f64> {
    let maximum = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let exponentials = logits.iter().map(|logit| (logit - maximum).exp()).collect::<Vec<_>>();
    let total = exponentials.iter().sum::<f64>();
    exponentials.iter().map(|value| value / total).collect()
}

/// The `k` best experts of `values`, best first, ties to the higher expert
/// (`rank_experts`).
fn ranked_choices(values: &[f64], k: usize) -> Vec<usize> {
    let mut experts = (0..values.len()).collect::<Vec<_>>();
    experts.sort_by(|&a, &b| values[b].total_cmp(&values[a]).then(b.cmp(&a)));
    experts.truncate(k);
    experts
}

/// A layer's policy words: whole, home, then the assignment's lines priced
/// (CPU, link, one hit, in nanoseconds; no row term and no handshake).
fn policy_words(whole: i32, home: i32, [cpu, link, hit]: [i32; 3]) -> Vec<i32> {
    let mut words = vec![0; constants::POLICY_WORDS as usize];
    words[constants::POLICY_WHOLE as usize] = whole;
    words[constants::POLICY_RESOLVED as usize] = whole;
    words[constants::POLICY_HOME as usize] = home;
    words[constants::POLICY_PRICED as usize] = 1;
    words[constants::POLICY_CPU_NS as usize] = cpu;
    words[constants::POLICY_LINK_NS as usize] = link;
    words[constants::POLICY_HIT_NS as usize] = hit;
    words
}

fn as_i32(values: Vec<f64>) -> Vec<i32> {
    values.into_iter().map(|value| value as i32).collect()
}

/// A map row holds its record for exactly the steps FROM <= q < UNTIL, both
/// words of each pair compared.
#[test]
fn portable_held_holds_a_record_within_its_steps() {
    let module = crate::common::kernels();
    let high = 1u64 << 32;
    let map = map_words(&[(3, 5, u64::MAX), (4, 0, 10), (-1, 0, 0), (2, high + 1, high + 3), (-2 - 5, 1, 10)]);
    let cases = [
        (0, 4, -1),
        (0, 5, 3),
        (0, high + 5, 3),
        (1, 9, 4),
        (1, 10, -1),
        (2, 7, -1),
        (3, 1, -1),
        (3, high, -1),
        (3, high + 1, 2),
        (3, high + 2, 2),
        (3, high + 3, -1),
        (4, 0, -1),
        (4, 1, -7),
        (4, 9, -7),
        (4, 10, -1),
    ];
    for (row, q, expected) in cases {
        let entry = module.entry(module.entry_named("held").unwrap(), &ElementBindings::new()).unwrap();
        let mut interpreter = Interpreter::new(&entry);
        let map = interpreter.add_tensor(TensorData::dense(
            DType::I32,
            vec![5, constants::MAP_WORDS as usize],
            map.iter().map(|&word| f64::from(word)).collect(),
        ));
        let outcome = interpreter
            .run(&[Arg::Tensor(map), Arg::Scalar(ReferenceScalar::I32(row)), Arg::Scalar(ReferenceScalar::U64(q))])
            .unwrap();
        let held = match outcome.results().next().unwrap().value() {
            OutcomeValue::Scalar(ReferenceScalar::I32(held)) => held,
            _ => panic!("held returns an i32"),
        };
        assert_eq!(held, expected, "row {row} at step {q}");
    }
}

/// `assign` splits a layer's misses by its policy lines, the cost
/// function's (whose own test runs this body against it,
/// `assessment::cost`): the CPU takes every miss that ends there no later
/// than in place, the link the rest; every choice of an expert goes to its
/// expert's side; an expert only front rows choose and the step lacks is
/// skipped, served by neither side. Front rows are no part of the assignment:
/// the exact rows' choices come out as the same rows routed alone at one row,
/// whatever the policy lines (a row term that a front row's choices of an
/// expert would double, a hit only a front row has).
#[test]
fn portable_assign_splits_the_misses_by_the_policy_lines() {
    let module = crate::common::kernels();
    // `policy_words` with the CPU's row term.
    let cpu_row = |lines: [i32; 3], cpu_row_ns: i32| {
        let mut words = policy_words(0, 0, lines);
        words[constants::POLICY_CPU_ROW_NS as usize] = cpu_row_ns;
        words
    };
    let with_contended = |lines: [i32; 3], contended_ns: i32, handshake_ns: i32| {
        let mut words = policy_words(0, 0, lines);
        words[constants::POLICY_LINK_CONTENDED_NS as usize] = contended_ns;
        words[constants::POLICY_HANDSHAKE_NS as usize] = handshake_ns;
        words
    };
    // (rows, front rows, routes, records, policy, expected records,
    // expected sites)
    let cases: [(&str, usize, i32, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>, Vec<i32>); 10] = [
        (
            "the CPU takes every miss",
            1,
            0,
            vec![10, 11, 12, 13],
            vec![5, -2, -3, -1],
            policy_words(0, 0, [10, 100, 40]),
            vec![5, -1, -1, -1],
            vec![-1, 0, 1, -2],
        ),
        (
            "first C misses to CPU and remaining N - C to link minimizing makespan",
            1,
            0,
            vec![10, 11, 12, 13],
            vec![5, -2, -3, -1],
            policy_words(0, 0, [20, 30, 0]),
            vec![5, -1, -1, -1],
            vec![-1, 0, 1, -1],
        ),
        (
            "an expert's choices share its side",
            2,
            0,
            vec![11, 12, 11, 10],
            vec![-2, -3, -2, 5],
            policy_words(0, 0, [10, 100, 0]),
            vec![-1, -1, -1, 5],
            vec![0, 1, 0, -1],
        ),
        (
            "a front row's absent expert no exact row chooses is no miss",
            2,
            0b10,
            vec![10, 13, 13, 14],
            vec![5, -1, -1, -1],
            policy_words(0, 0, [10, 100, 40]),
            vec![5, -1, -1, -1],
            vec![-1, -2, -2, -1],
        ),
        (
            "a front row's choice of an exact row's expert adds no row to it",
            2,
            0b10,
            vec![10, 11, 10, 12],
            vec![-2, -3, -2, -4],
            cpu_row([10, 100, 0], 1000),
            vec![-1, -1, -1, -4],
            vec![0, 1, 0, -1],
        ),
        (
            "a hit only a front row has queues nothing on the GPU",
            2,
            0b10,
            vec![10, 11, 14, 15],
            vec![-2, -3, 7, 8],
            policy_words(0, 0, [60, 50, 500]),
            vec![-1, -3, 7, 8],
            vec![0, -1, -1, -1],
        ),
        (
            "a front row before the exact row changes nothing for it",
            2,
            0b01,
            vec![10, 12, 10, 11],
            vec![-2, -4, -2, -3],
            cpu_row([10, 100, 0], 1000),
            vec![-1, -4, -1, -1],
            vec![0, -1, 0, 1],
        ),
        (
            // Expert 10 has 2 rows (cpu_work = 60 + 40 = 100, link_work = 100);
            // expert 11 has 1 row (cpu_work = 60, link_work = 100). Fewest-rows-
            // first assigns cheap 1-row expert 11 to CPU (60 < 200) and leaves
            // multi-row expert 10 on GPU (makespan 100 < 160).
            "fewest-rows-first assigns 1-row misses to CPU before multi-row misses",
            2,
            0,
            vec![10, 11, 10, 12],
            vec![-2, -3, -2, 5],
            cpu_row([60, 100, 0], 40),
            vec![-2, -1, -2, 5],
            vec![-1, 1, -1, -1],
        ),
        (
            // Contended DMA (180 µs vs 100 µs uncontended) makes every CPU split
            // slower than 3 * 100 = 300 µs -> C = 0 (all 3 misses stay on GPU).
            "contended DMA suppresses CPU offload when every split is slower than uncontended GPU-only",
            1,
            0,
            vec![10, 11, 12, 13],
            vec![5, -2, -3, -4],
            with_contended([180, 100, 0], 180, 20),
            vec![5, -2, -3, -4],
            vec![-1, -1, -1, -1],
        ),
        (
            // Contended DMA (120 µs vs 100 µs uncontended), CPU 150 µs, handshake 10 µs:
            // GPU-only = 300 µs; C=1: max(2*120=240, 160)=240 < 300 -> C = 1.
            "contended DMA offloads to CPU when contended joint makespan strictly beats uncontended GPU-only",
            1,
            0,
            vec![10, 11, 12, 13],
            vec![5, -2, -3, -4],
            with_contended([150, 100, 0], 120, 10),
            vec![5, -1, -3, -4],
            vec![-1, 0, -1, -1],
        ),
    ];
    for (case, m, front, routes, records, policy, expected_records, expected_sites) in cases {
        let k = routes.len() / m;
        let inputs = vec![
            ints(&[m, k], &routes),
            ints(&[constants::POLICY_WORDS as usize], &policy),
            Input::I32(front),
            Input::I32(m as i32),
            ints(&[constants::SOURCE_ROWS as usize, m, k], &magnitude_kernels::source_words(&records, &vec![-1; records.len()])),
        ];
        let outcome = interpret(&module, "assign", &[], inputs);
        let sources = as_i32(input(&outcome, 4));
        let count = routes.len();
        assert_eq!(
            sources,
            magnitude_kernels::source_words(&expected_records, &expected_sites),
            "{case}: records then sites ({count} choices)"
        );
        // The first exact row, routed alone at one row, is sourced and sited
        // as it is beside the front rows.
        if let Some(row) = (0..m).find(|row| front != 0 && (front >> row) & 1 == 0) {
            let at = row * k;
            let alone = vec![
                ints(&[1, k], &routes[at..at + k]),
                ints(&[constants::POLICY_WORDS as usize], &policy),
                Input::I32(0),
                Input::I32(1),
                ints(&[constants::SOURCE_ROWS as usize, 1, k], &magnitude_kernels::source_words(&records[at..at + k], &vec![-1; k])),
            ];
            let alone = as_i32(input(&interpret(&module, "assign", &[], alone), 4));
            assert_eq!(alone[..k], sources[at..at + k], "{case}: the exact row's records as at one row");
            assert_eq!(alone[k..2 * k], sources[count + at..count + at + k], "{case}: the exact row's sites as at one row");
        }
    }
}

/// A sited layer's route assigns misses by its policy's lines only once they
/// are priced (`POLICY_PRICED`): until then every miss stays the GPU's in
/// place and the CPU's site is off, however cheap the CPU looks. Every expert
/// is a miss the host tier holds, record t for expert t. Priced, an expert
/// only a front row chooses and the step lacks is skipped: no side serves
/// it.
#[test]
fn a_streamed_route_assigns_its_misses_only_once_priced() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (h, e, k) = (64u64, 32u64, 4u64);
    let table = SlotTable::file(FLIGHT, k);
    let statics = [("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0), ("TM", e)];
    let entry = routed_select_streamed::native_entry_with(routed_select_streamed::Elements {
        NW: seismic::Element::f32(),
        RNW: seismic::Element::f32(),
        RW: seismic::Element::f32(),
        A: seismic::Element::bf16(),
    });
    let implementation = entry.offered(&device).unwrap().unwrap();
    let statics = implementation
        .statics
        .iter()
        .fold(seismic::NativeSpecialization::new(), |specialization, name| {
            let (_, value) = statics.iter().find(|(candidate, _)| *candidate == name.as_str()).unwrap();
            specialization.with_static(name.clone(), *value)
        });
    let kernel = entry.prepare(&device, &implementation.default_specialization(&statics).unwrap()).unwrap();
    let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
    let words = |shape: &[u64]| shared_i32(&device, shape, &vec![0; shape.iter().product::<u64>() as usize]);
    let f32 = seismic::Element::f32();
    let unmapped = map_words(&vec![(-1, 0, 0); e as usize]);
    let unpriced = {
        let mut words = policy_words(0, 0, [1, 100, 0]);
        words[constants::POLICY_PRICED as usize] = 0;
        words
    };
    for (policy, sited) in [(unpriced, false), (policy_words(0, 0, [1, 100, 0]), true)] {
        let tier = (0..e as i32).collect::<Vec<_>>();
        let mut routes = zeros(seismic::Element::i32(), &[1, k]);
        let mut sources = zeros(seismic::Element::i32(), &[constants::SOURCE_ROWS, 1, k]);
        kernel
            .call(&charges, routed_select_streamed::Args {
                residual: &f32_tensor(&device, &[1, h], &vec![1.0; h as usize]),
                norm: &zeros(f32, &[h]),
                router_norm: &zeros(f32, &[h]),
                router: &zeros(f32, &[e, h]),
                bias: &zeros(f32, &[e]),
                media_bias: &zeros(f32, &[0]),
                media_mask: &zeros(seismic::Element::i32(), &[0]),
                expert_scale: &zeros(f32, &[0]),
                routes: &mut routes,
                weights: &mut zeros(f32, &[1, k]),
                epsilon: 1e-6,
                score: 0,
                normalization: 0,
                normalization_epsilon: 1e-6,
                scale: 1.0,
                map: &shared_i32(&device, &[e, constants::MAP_WORDS], &unmapped),
                tier: &shared_i32(&device, &[e], &tier),
                policy: &shared_i32(&device, &[constants::POLICY_WORDS], &policy),
                sited: 1,
                step: &i32_tensor(&device, &[constants::STEP_WORDS], &step_words(STREAMING_SEQUENCE as u64)),
                file: &mut words(&table.extents()),
                sources: &mut sources,
                routing: &mut words(&[FLIGHT, constants::ROUTING_WORDS(k)]),
                keys: &mut key_records(&device, e),
                front: &mut words(&[constants::HINT_ENTRY(k)]),
                land_grid: &mut words(&[3]),
                land_groups: 1,
            })
            .unwrap();
        let routes = read_i32(&routes);
        let (records, sites): (Vec<i32>, Vec<i32>) =
            routes.iter().map(|&expert| if sited { (-1, expert) } else { (-2 - expert, -1) }).unzip();
        assert_eq!(read_i32(&sources), magnitude_kernels::source_words(&records, &sites), "{:?}, sited {sited}", device.backend());
    }
    // Priced, with a front row (STEP_FRONT): row 0 (exact) routes to
    // experts 1, 6, 2, 3 and row 1 (front) to 5, 6, 1, 4, best first (each
    // row's residual names its own router column). Expert 5 is absent and
    // expert 4 is host-tier-only (not in Tier-0 VRAM, not chosen by the exact
    // row): the front row skips both 5 and 4 so front-only host-tier experts
    // never trigger critical-path Phase A H2D transfers. The assignment runs
    // over the exact row alone, as at one row: its experts are the CPU's, the
    // front row's choices of them too.
    let m = 2u64;
    let preferred: [[i32; 4]; 2] = [[1, 6, 2, 3], [5, 6, 1, 4]];
    let mut residual = vec![0.0; (m * h) as usize];
    let mut router = vec![0.0; (e * h) as usize];
    for (row, experts) in preferred.iter().enumerate() {
        residual[row * h as usize + row] = 1.0;
        for (rank, &expert) in experts.iter().enumerate() {
            router[expert as usize * h as usize + row] = (k as usize - rank) as f32;
        }
    }
    let tier = (0..e as i32).map(|expert| if expert == 5 || expert == 7 { -1 } else { expert }).collect::<Vec<_>>();
    let step = magnitude_kernels::step_words(STREAMING_SEQUENCE as u64, 0b10).to_vec();
    let mut routes = zeros(seismic::Element::i32(), &[m, k]);
    let mut sources = zeros(seismic::Element::i32(), &[constants::SOURCE_ROWS, m, k]);
    kernel
        .call(&charges, routed_select_streamed::Args {
            residual: &f32_tensor(&device, &[m, h], &residual),
            norm: &f32_tensor(&device, &[h], &vec![1.0; h as usize]),
            router_norm: &f32_tensor(&device, &[h], &vec![1.0; h as usize]),
            router: &f32_tensor(&device, &[e, h], &router),
            bias: &zeros(f32, &[e]),
            media_bias: &zeros(f32, &[0]),
            media_mask: &zeros(seismic::Element::i32(), &[0]),
            expert_scale: &zeros(f32, &[0]),
            routes: &mut routes,
            weights: &mut zeros(f32, &[m, k]),
            epsilon: 1e-6,
            score: 0,
            normalization: 0,
            normalization_epsilon: 1e-6,
            scale: 1.0,
            map: &shared_i32(&device, &[e, constants::MAP_WORDS], &unmapped),
            tier: &shared_i32(&device, &[e], &tier),
            policy: &shared_i32(&device, &[constants::POLICY_WORDS], &policy_words(0, 0, [1, 100, 0])),
            sited: 1,
            step: &i32_tensor(&device, &[constants::STEP_WORDS], &step),
            file: &mut words(&SlotTable::file(FLIGHT, m * k).extents()),
            sources: &mut sources,
            routing: &mut words(&[FLIGHT, constants::ROUTING_WORDS(m * k)]),
            keys: &mut key_records(&device, e),
            front: &mut words(&[constants::HINT_ENTRY(m * k)]),
            land_grid: &mut words(&[3]),
            land_groups: 1,
        })
        .unwrap();
    let routes = read_i32(&routes);
    let row_experts = |row: usize| {
        let mut experts = routes[row * k as usize..][..k as usize].to_vec();
        experts.sort_unstable();
        experts
    };
    assert_eq!((row_experts(0), row_experts(1)), (vec![1, 2, 3, 6], vec![1, 4, 5, 6]), "{:?}: routes", device.backend());
    let (records, sites): (Vec<i32>, Vec<i32>) =
        routes.iter().map(|&expert| match expert { 4 | 5 => (-1, -1), _ => (-1, expert) }).unzip();
    assert_eq!(read_i32(&sources), magnitude_kernels::source_words(&records, &sites), "{:?}, a front row", device.backend());
}

/// Every choice of an expert has its expert's one source while the host
/// maps and unmaps its tier record during the route, as a landing's end
/// and a park do: every decode row routes to the same experts (a zero
/// router), and a host thread flips each expert's tier word between none
/// and record e with release stores for as long as the launches run. A
/// route that read the tier word once per choice could source two rows of
/// one expert differently, one absent and one tier-held, whose landing
/// and assignment then drop the one or serve it twice.
#[test]
fn a_streamed_route_sources_every_choice_of_an_expert_alike_under_tier_flips() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (h, e, k, m) = (64u64, 32u64, 8u64, constants::VERIFY_ROWS);
    let choices = m * k;
    let table = SlotTable::file(FLIGHT, choices);
    let statics = [("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0), ("TM", e)];
    let entry = routed_select_streamed::native_entry_with(routed_select_streamed::Elements {
        NW: seismic::Element::f32(),
        RNW: seismic::Element::f32(),
        RW: seismic::Element::f32(),
        A: seismic::Element::bf16(),
    });
    let implementation = entry.offered(&device).unwrap().unwrap();
    let statics = implementation
        .statics
        .iter()
        .fold(seismic::NativeSpecialization::new(), |specialization, name| {
            let (_, value) = statics.iter().find(|(candidate, _)| *candidate == name.as_str()).unwrap();
            specialization.with_static(name.clone(), *value)
        });
    let kernel = entry.prepare(&device, &implementation.default_specialization(&statics).unwrap()).unwrap();
    let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
    let words = |shape: &[u64]| shared_i32(&device, shape, &vec![0; shape.iter().product::<u64>() as usize]);
    let f32 = seismic::Element::f32();
    let tier = seismic::Tensor::words(&charges, seismic::Element::i32(), &[e]).unwrap();
    let store = |expert: u64, record: i32| tier.store_release(expert * 4, record as u32).unwrap();
    (0..e).for_each(|expert| store(expert, -1));
    let mut unpriced = policy_words(0, 0, [1, 100, 0]);
    unpriced[constants::POLICY_PRICED as usize] = 0;
    let map = shared_i32(&device, &[e, constants::MAP_WORDS], &map_words(&vec![(-1, 0, 0); e as usize]));
    let policy = shared_i32(&device, &[constants::POLICY_WORDS], &unpriced);
    let step = i32_tensor(&device, &[constants::STEP_WORDS], &step_words(STREAMING_SEQUENCE as u64));
    let residual = f32_tensor(&device, &[m, h], &vec![1.0; (m * h) as usize]);
    let flipping = std::sync::atomic::AtomicBool::new(true);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            let mut held = false;
            while flipping.load(std::sync::atomic::Ordering::Relaxed) {
                held = !held;
                (0..e).for_each(|expert| store(expert, if held { expert as i32 } else { -1 }));
            }
        });
        let finish = || flipping.store(false, std::sync::atomic::Ordering::Relaxed);
        for launch in 0..4000 {
            let mut routes = zeros(seismic::Element::i32(), &[m, k]);
            let mut sources = zeros(seismic::Element::i32(), &[constants::SOURCE_ROWS, m, k]);
            kernel
                .call(&charges, routed_select_streamed::Args {
                    residual: &residual,
                    norm: &zeros(f32, &[h]),
                    router_norm: &zeros(f32, &[h]),
                    router: &zeros(f32, &[e, h]),
                    bias: &zeros(f32, &[e]),
                    media_bias: &zeros(f32, &[0]),
                    media_mask: &zeros(seismic::Element::i32(), &[0]),
                    expert_scale: &zeros(f32, &[0]),
                    routes: &mut routes,
                    weights: &mut zeros(f32, &[m, k]),
                    epsilon: 1e-6,
                    score: 0,
                    normalization: 0,
                    normalization_epsilon: 1e-6,
                    scale: 1.0,
                    map: &map,
                    tier: &tier,
                    policy: &policy,
                    sited: 1,
                    step: &step,
                    file: &mut words(&table.extents()),
                    sources: &mut sources,
                    routing: &mut words(&[FLIGHT, constants::ROUTING_WORDS(choices)]),
                    keys: &mut key_records(&device, e),
                    front: &mut words(&[constants::HINT_ENTRY(choices)]),
                    land_grid: &mut words(&[3]),
                    land_groups: 1,
                })
                .inspect_err(|_| finish())
                .unwrap();
            let routes = read_i32(&routes);
            let records = &read_i32(&sources)[..choices as usize];
            let first = |expert: i32| routes.iter().position(|&routed| routed == expert).unwrap();
            let split = (0..choices as usize).find(|&c| records[c] != records[first(routes[c])]);
            if let Some(c) = split {
                finish();
                panic!(
                    "{:?}, launch {launch}: choice {c} of expert {} sourced {}, its first choice {}",
                    device.backend(),
                    routes[c],
                    records[c],
                    records[first(routes[c])]
                );
            }
        }
        finish();
    });
}

/// The landing groups a route is given, which its grid holds where it
/// requests.
const LANDING: i32 = 5;

/// A step's front row (STEP_FRONT) computes only the experts the step holds
/// or an exact row chooses. Any other choice stays unsourced (its
/// routing record keeps its source as resolved), and an absent expert no
/// exact row chooses is skipped: its request words name
/// it held, so neither the wait nor the host reads it now, and the layer's
/// front ring, which names every choice of every front row (rank first,
/// then row, each with its rank and row, an expert two front rows chose
/// named by both), names it for the next step. An absent expert an exact
/// row chooses is requested for every row, and a held one serves all.
/// Without a front row every absent expert is requested, and the front ring
/// is not written. Both streamed routes resolve so
/// ([`assert_front_resolve`]): `routed_select_streamed` over three rows,
/// the last two front rows, whose row 0 routes to experts 1, 6, 2, 3, row 1
/// to 5, 6, 1, 7 and row 2 to 6, 5, 4, 1, best first (each row's residual
/// names its own router column), and `routed_route_streamed` over the
/// 35B's first two decode rows, the second a front row. Expert 1 is held
/// (record 4) and every other is absent, the tier holding none.
#[test]
fn a_streamed_route_skips_what_only_a_front_row_lacks() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
    let words = |shape: &[u64]| shared_i32(&device, shape, &vec![0; shape.iter().product::<u64>() as usize]);
    let prepare = |entry_statics: &[String], given: &[(&str, u64)]| {
        entry_statics.iter().fold(seismic::NativeSpecialization::new(), |specialization, name| {
            let (_, value) = given.iter().find(|(candidate, _)| *candidate == name.as_str()).unwrap();
            specialization.with_static(name.clone(), *value)
        })
    };
    let step = |front: i32| i32_tensor(&device, &[constants::STEP_WORDS], &guessed_step(front));
    let policy = shared_i32(&device, &[constants::POLICY_WORDS], &policy_words(0, 0, [0; 3]));
    let held = |e: u64| shared_i32(&device, &[e, constants::MAP_WORDS], &map_words(&one_held(e)));
    // The bank's ports of a route of `m` rows of `k` choices over `e`
    // experts: the file table, sources, routing record, front ring, tier
    // map and landing grid.
    let ports = |m: u64, e: u64, k: u64| {
        let choices = m * k;
        (
            SlotTable::file(FLIGHT, choices),
            words(&SlotTable::file(FLIGHT, choices).extents()),
            zeros(seismic::Element::i32(), &[constants::SOURCE_ROWS, m, k]),
            words(&[FLIGHT, constants::ROUTING_WORDS(choices)]),
            words(&[constants::HINT_ENTRY(choices)]),
            shared_i32(&device, &[e], &vec![-1; e as usize]),
            words(&[3]),
        )
    };

    // routed_select_streamed.
    let (m, h, e, k) = THREE_ROWS;
    let (residual, router) = three_rows();
    for front in [0b110, 0b000] {
        let ThreeRowResolve { table, routes, weights, sources, file, routing, front: front_ring, land_grid } =
            resolve_three_rows(&device, &policy_words(0, 0, [0; 3]), front, &one_held(e));
        let case = format!("routed_select_streamed on {:?}, front rows {front:#b}", device.backend());
        let routes = read_i32(&routes);
        let skipped = assert_front_resolve(
            &case,
            front,
            k,
            &routes,
            &read_f32(&weights),
            &table,
            [&sources, &file, &routing, &front_ring, &land_grid],
        );
        assert_eq!(skipped, if front != 0 { vec![4, 5, 7] } else { vec![] }, "{case}: skipped");
        // The reference resolves the same words (`resolve` in
        // routed.seismic), its front ring's weights aside (the reference's
        // own float arithmetic).
        let reference = reference_select_resolve(m, h, e, k, &residual, &router, front, &table);
        let weightless = |ring: Vec<i32>| {
            ring.into_iter()
                .enumerate()
                .map(|(word, value)| {
                    let entry = word.checked_sub(constants::HINT_ENTRY(0) as usize);
                    match entry.map(|at| at % constants::HINT_ENTRY_WORDS as usize) {
                        Some(at) if at == constants::HINT_WEIGHT as usize => 0,
                        _ => value,
                    }
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(reference.routes, routes, "{case}: reference routes");
        assert_eq!(reference.sources, read_i32(&sources), "{case}: reference sources");
        assert_eq!(reference.file, read_i32(&file), "{case}: reference file table");
        assert_eq!(reference.routing, read_i32(&routing), "{case}: reference routing record");
        assert_eq!(weightless(reference.front), weightless(read_i32(&front_ring)), "{case}: reference front ring");
        assert_eq!(reference.land_grid, read_i32(&land_grid), "{case}: reference landing grid");
    }

    // routed_route_streamed, over the 35B's geometry and weights.
    let m = 2u64;
    let block = Qwen35b::new(&device);
    let (h, e, k, s) = (Qwen35b::HIDDEN as u64, Qwen35b::EXPERTS as u64, Qwen35b::CHOICES as u64, Qwen35b::SHARED as u64);
    let (f32, bf16, q8) = (seismic::Element::f32(), seismic::Element::bf16(), element(&device, "q8g32s"));
    let entry = routed_route_streamed::native_entry_with(routed_route_streamed::Elements { NW: bf16, RW: bf16, SRW: f32, SGW: q8, SUW: q8, A: bf16 });
    let implementation = entry.offered(&device).unwrap().unwrap();
    let statics = prepare(
        &implementation.statics,
        &[("H", h), ("PT", 1), ("NM", h), ("E", e), ("K", k), ("S", s), ("ES", 0), ("AHEAD", 0), ("EN", e), ("TM", e)],
    );
    let kernel = entry.prepare(&device, &implementation.default_specialization(&statics).unwrap()).unwrap();
    let norm = bf16_tensor(&device, &[h], &block.norm);
    let router = bf16_tensor(&device, &[e, h], &block.router);
    // Two rows that route differently: the same pattern's rows are positive and normalize alike.
    let rows = block.diverging_residual_rows();
    let mut skips = 0;
    for front in [0b10, 0b00] {
        let (table, mut file, mut sources, mut routing, mut front_ring, tier, mut land_grid) = ports(m, e, k);
        let mut routes = zeros(seismic::Element::i32(), &[m, k]);
        let mut scores = zeros(f32, &[m, k]);
        let mut empty_site = zeros(seismic::Element::i32(), &[0, 0]);
        let mut empty_site_rows = zeros(f32, &[0, constants::VERIFY_ROWS, h]);
        kernel
            .call(&charges, routed_route_streamed::Args {
                residual: &f32_tensor(&device, &[m, h], &rows),
                norm: &norm,
                router: &router,
                shared_router: &f32_tensor(&device, &[h], &block.shared_router),
                shared_gate: &block.shared_gate,
                shared_up: &block.shared_up,
                routes: &mut routes,
                scores: &mut scores,
                eps: 1e-6,
                normalize: 1,
                expert_scale: &absent(&device),
                map: &held(e),
                tier: &tier,
                policy: &policy,
                sited: 0,
                step: &step(front),
                file: &mut file,
                sources: &mut sources,
                routing: &mut routing,
                keys: &mut key_records(&device, e),
                front: &mut front_ring,
                land_grid: &mut land_grid,
                land_groups: LANDING,
                site: &mut empty_site,
                site_rows: &mut empty_site_rows,
            })
            .unwrap();
        let case = format!("routed_route_streamed on {:?}, front rows {front:#b}", device.backend());
        let routes = read_i32(&routes);
        skips += assert_front_resolve(
            &case,
            front,
            k,
            &routes,
            &read_f32(&scores),
            &table,
            [&sources, &file, &routing, &front_ring, &land_grid],
        )
        .len();
    }
    assert!(skips > 0, "the 35B's front row skipped nothing: its rows route alike despite `diverging_residual_rows`");
}

/// Padding rows at or past STEP_ROWS (e.g. actual_rows = 6 in an M = 8 launch
/// class) must never resolve against the bank/tier, never emit FILE_CHOICE /
/// FILE_COUNT or land_grid[0] > 0, never appear in the routing record, and
/// must write -1 to SOURCE_RECORD and SOURCE_SITE so downstream MoE GEMMs
/// cleanly skip them while active rows 0..6 match an unpadded run identically.
#[test]
fn padding_rows_past_step_rows_emit_zero_misses_and_mask_sources() {
    let (m, actual_rows, h, e, k) = (8u64, 6u64, 64u64, 32u64, 4u64);
    let active_choices = (actual_rows * k) as usize;
    let total_choices = (m * k) as usize;

    // Rows 0..6 route to experts 0..14 (all held in the bank).
    // Padding rows 6..8 route to cold experts 24..31 (absent from bank and tier).
    let mut residual = vec![0.0f32; (m * h) as usize];
    let mut router = vec![0.0f32; (e * h) as usize];
    for row in 0..m as usize {
        residual[row * h as usize + row] = 1.0;
        let base_expert = if row < actual_rows as usize { (row * 2) % 12 } else { 24 + (row - actual_rows as usize) * 4 };
        for rank in 0..k as usize {
            let expert = (base_expert + rank) % e as usize;
            router[expert * h as usize + row] = (k as usize - rank) as f32;
        }
    }

    let mut map_all_active_held = vec![(-1i32, 0u64, 0u64); e as usize];
    for expert in 0..14usize {
        map_all_active_held[expert] = (expert as i32 + 10, 0, u64::MAX);
    }
    let mut map_one_active_miss = map_all_active_held.clone();
    map_one_active_miss[0] = (-1, 0, 0);

    let step_padded = magnitude_kernels::step_words_for(STREAMING_SEQUENCE as u64, 0, actual_rows as u32);
    let step_unpadded = magnitude_kernels::step_words(STREAMING_SEQUENCE as u64, 0);
    let policy = policy_words(0, 0, [0; 3]);
    let table = SlotTable::file(FLIGHT, m * k);
    let slot = (STREAMING_SEQUENCE as u64 % FLIGHT) as usize;

    // 1. Reference (`routed.seismic` `routed_step` + `routed_select_streamed`) runs on CPU too.
    let run_reference = |rows: u64, res: &[f32], map: &[(i32, u64, u64)], step_w: &[i32]| {
        let (ru, hu, eu, ku) = (rows as usize, h as usize, e as usize, k as usize);
        let choices = ru * ku;
        let tbl = SlotTable::file(FLIGHT, rows * k);
        let [slots, width] = tbl.extents().map(|extent| extent as usize);
        let routing_words = constants::ROUTING_WORDS(rows * k) as usize;
        let ring = constants::HINT_ENTRY(rows * k) as usize;
        let inputs = vec![
            floats(&[ru, hu], res),
            floats(&[hu], &vec![1.0; hu]),
            floats(&[hu], &vec![1.0; hu]),
            floats(&[eu, hu], &router),
            floats(&[eu], &vec![0.0; eu]),
            floats(&[0], &[]),
            ints(&[0], &[]),
            floats(&[0], &[]),
            ints(&[ru, ku], &vec![0; choices]),
            floats(&[ru, ku], &vec![0.0; choices]),
            Input::F32(1e-6),
            Input::I32(0),
            Input::I32(0),
            Input::F32(1e-6),
            Input::F32(1.0),
            ints(&[eu, constants::MAP_WORDS as usize], &map_words(map)),
            ints(&[eu], &vec![-1; eu]),
            ints(&[constants::POLICY_WORDS as usize], &policy),
            Input::I32(0),
            ints(&[constants::STEP_WORDS as usize], step_w),
            ints(&[slots, width], &vec![0; slots * width]),
            ints(&[constants::SOURCE_ROWS as usize, ru, ku], &vec![0; constants::SOURCE_ROWS as usize * choices]),
            ints(&[FLIGHT as usize, routing_words], &vec![0; FLIGHT as usize * routing_words]),
            ints(&[FLIGHT as usize, constants::VERIFY_ROWS as usize, eu], &vec![0; FLIGHT as usize * constants::VERIFY_ROWS as usize * eu]),
            ints(&[ring], &vec![0; ring]),
            ints(&[3], &[7; 3]),
            Input::I32(LANDING),
        ];
        let bindings = [("NW", DType::F32), ("RNW", DType::F32), ("RW", DType::F32), ("A", DType::BF16)];
        let outcome = interpret(crate::common::kernels(), "routed_select_streamed", &bindings, inputs);
        (
            tbl,
            as_i32(input(&outcome, 8)),
            as_i32(input(&outcome, 20)),
            as_i32(input(&outcome, 21)),
            as_i32(input(&outcome, 22)),
            as_i32(input(&outcome, 25)),
        )
    };

    // Verify `routed_step` preserves STEP_ROWS.
    let step_outcome = interpret(
        crate::common::kernels(),
        "routed_step",
        &[],
        vec![
            ints(&[constants::STEP_WORDS as usize], &[0; constants::STEP_WORDS as usize]),
            ints(&[constants::STEP_WORDS as usize], &step_padded),
            ints(&[0, 2], &[]),
        ],
    );
    assert_eq!(
        as_i32(input(&step_outcome, 0)),
        step_padded.to_vec(),
        "routed_step must preserve STEP_ROWS"
    );

    let (_, _, ref_file, ref_sources, ref_routing, ref_land) =
        run_reference(m, &residual, &map_all_active_held, &step_padded);
    let (_, _, _, unpadded_sources, unpadded_routing, _) =
        run_reference(actual_rows, &residual[..(actual_rows * h) as usize], &map_all_active_held, &step_unpadded);

    // Zero file misses despite cold experts 24..31 on padding rows 6..8.
    assert_eq!(ref_land[0], 0, "padding rows must not trigger landing grid");
    let file_base = slot * table.extents()[1] as usize;
    assert_eq!(ref_file[file_base + constants::SLOT_REQUEST as usize], 0, "padding rows must not publish a file request");
    assert_eq!(ref_file[file_base + constants::FILE_COUNT as usize], 0, "padding rows must leave FILE_COUNT zero");

    // Routing record counts only active choices (6 * 4 = 24) and matches unpadded run.
    let routing_stride = constants::ROUTING_WORDS(m * k) as usize;
    let routing_base = slot * routing_stride;
    assert_eq!(ref_routing[routing_base + constants::RING_COUNT as usize], active_choices as i32);
    let unpadded_base = slot * constants::ROUTING_WORDS(actual_rows * k) as usize;
    for c in 0..active_choices {
        assert_eq!(
            ref_routing[routing_base + constants::ROUTING_EXPERT(c as u64) as usize],
            unpadded_routing[unpadded_base + constants::ROUTING_EXPERT(c as u64) as usize],
        );
        assert_eq!(
            ref_routing[routing_base + constants::ROUTING_SOURCE(m * k, c as u64) as usize],
            unpadded_routing[unpadded_base + constants::ROUTING_SOURCE(actual_rows * k, c as u64) as usize],
        );
    }

    // Active sources match unpadded run identically; padding sources are all -1/-1.
    for c in 0..active_choices {
        assert_eq!(ref_sources[c], unpadded_sources[c], "active SOURCE_RECORD mismatch at choice {c}");
        assert_eq!(ref_sources[total_choices + c], unpadded_sources[active_choices + c], "active SOURCE_SITE mismatch at choice {c}");
    }
    for c in active_choices..total_choices {
        assert_eq!(ref_sources[c], -1, "padding row SOURCE_RECORD must be -1 at choice {c}");
        assert_eq!(ref_sources[total_choices + c], -1, "padding row SOURCE_SITE must be -1 at choice {c}");
    }

    // When an active row misses, FILE_COUNT is active_choices (24) and no padding expert appears.
    let (_, _, miss_file, miss_sources, _, miss_land) =
        run_reference(m, &residual, &map_one_active_miss, &step_padded);
    assert_eq!(miss_land[0], LANDING, "active row miss must still trigger landing grid");
    assert_eq!(miss_file[file_base + constants::FILE_COUNT as usize], active_choices as i32);
    for c in 0..active_choices {
        let word = miss_file[file_base + (constants::FILE_ENTRY(c as u64) + constants::FILE_CHOICE) as usize];
        assert!(word < 24, "padding expert {word} leaked into active FILE_CHOICE {c}");
    }
    for c in active_choices..total_choices {
        assert_eq!(miss_sources[c], -1);
        assert_eq!(miss_sources[total_choices + c], -1);
    }

    // 2. Native device check (CUDA / Metal / Vulkan) matches reference bit-for-bit.
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (f32_el, i32_el) = (seismic::Element::f32(), seismic::Element::i32());
    let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
    let words = |shape: &[u64]| shared_i32(&device, shape, &vec![0; shape.iter().product::<u64>() as usize]);
    let entry = routed_select_streamed::native_entry_with(routed_select_streamed::Elements {
        NW: f32_el,
        RNW: f32_el,
        RW: f32_el,
        A: seismic::Element::bf16(),
    });
    let implementation = entry.offered(&device).unwrap().unwrap();
    let given = [("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0), ("AHEAD", 0), ("EN", e), ("TM", e)];
    let statics = implementation.statics.iter().fold(seismic::NativeSpecialization::new(), |spec, name| {
        let (_, value) = given.iter().find(|(candidate, _)| *candidate == name.as_str()).unwrap();
        spec.with_static(name.clone(), *value)
    });
    let kernel = entry.prepare(&device, &implementation.default_specialization(&statics).unwrap()).unwrap();

    for (label, map, expected_land, expected_file, expected_sources) in [
        ("all_active_held", &map_all_active_held, &ref_land, &ref_file, &ref_sources),
        ("one_active_miss", &map_one_active_miss, &miss_land, &miss_file, &miss_sources),
    ] {
        let mut routes = zeros(i32_el, &[m, k]);
        let mut weights = zeros(f32_el, &[m, k]);
        let mut file = words(&table.extents());
        let mut sources = zeros(i32_el, &[constants::SOURCE_ROWS, m, k]);
        let mut routing = words(&[FLIGHT, constants::ROUTING_WORDS(m * k)]);
        let mut front_ring = words(&[constants::HINT_ENTRY(m * k)]);
        let mut land_grid = shared_i32(&device, &[3], &[7; 3]);
        kernel
            .call(&charges, routed_select_streamed::Args {
                residual: &f32_tensor(&device, &[m, h], &residual),
                norm: &f32_tensor(&device, &[h], &vec![1.0; h as usize]),
                router_norm: &f32_tensor(&device, &[h], &vec![1.0; h as usize]),
                router: &f32_tensor(&device, &[e, h], &router),
                bias: &zeros(f32_el, &[e]),
                media_bias: &zeros(f32_el, &[0]),
                media_mask: &zeros(i32_el, &[0]),
                expert_scale: &zeros(f32_el, &[0]),
                routes: &mut routes,
                weights: &mut weights,
                epsilon: 1e-6,
                score: 0,
                normalization: 0,
                normalization_epsilon: 1e-6,
                scale: 1.0,
                map: &shared_i32(&device, &[e, constants::MAP_WORDS], &map_words(map)),
                tier: &shared_i32(&device, &[e], &vec![-1; e as usize]),
                policy: &shared_i32(&device, &[constants::POLICY_WORDS], &policy),
                sited: 0,
                step: &i32_tensor(&device, &[constants::STEP_WORDS], &step_padded),
                file: &mut file,
                sources: &mut sources,
                routing: &mut routing,
                keys: &mut key_records(&device, e),
                front: &mut front_ring,
                land_grid: &mut land_grid,
                land_groups: LANDING,
            })
            .unwrap();
        assert_eq!(read_i32(&land_grid), *expected_land, "{label} on {:?}: land_grid", device.backend());
        assert_eq!(read_i32(&file), *expected_file, "{label} on {:?}: file", device.backend());
        assert_eq!(read_i32(&sources), *expected_sources, "{label} on {:?}: sources", device.backend());
    }
}

/// The three rows [`a_streamed_route_skips_what_only_a_front_row_lacks`]'s
/// general route resolves (rows, hidden, experts, choices): row 0 routes to
/// experts 1, 6, 2, 3, row 1 to 5, 6, 1, 7 and row 2 to 6, 5, 4, 1, best
/// first.
const THREE_ROWS: (u64, u64, u64, u64) = (3, 64, 32, 4);
const THREE_ROW_ROUTES: [[i32; 4]; 3] = [[1, 6, 2, 3], [5, 6, 1, 7], [6, 5, 4, 1]];

/// [`THREE_ROWS`]' residual and router: each row's residual names its own
/// router column, which ranks the row's experts.
fn three_rows() -> (Vec<f32>, Vec<f32>) {
    let (m, h, e, k) = THREE_ROWS;
    let mut residual = vec![0.0; (m * h) as usize];
    let mut router = vec![0.0; (e * h) as usize];
    for (row, experts) in THREE_ROW_ROUTES.iter().enumerate() {
        residual[row * h as usize + row] = 1.0;
        for (rank, &expert) in experts.iter().enumerate() {
            router[expert as usize * h as usize + row] = (k as usize - rank) as f32;
        }
    }
    (residual, router)
}

/// Step `STREAMING_SEQUENCE`'s words with front rows `front`, each front
/// row's guess's kind too ([`front_kinds`]): they change nothing the route
/// computes, and every ring it writes carries them.
fn guessed_step(front: i32) -> [i32; constants::STEP_WORDS as usize] {
    let mut words = magnitude_kernels::step_words(STREAMING_SEQUENCE as u64, front as u32);
    words[constants::STEP_GUESSES as usize] = front_kinds(front);
    words
}

/// The STEP_GUESSES word of front rows `front`, each front row's guess the
/// head's.
fn front_kinds(front: i32) -> i32 {
    magnitude_kernels::step_guesses(
        (0..constants::VERIFY_ROWS as usize).filter(|&row| (front >> row) & 1 != 0).map(|row| (row, constants::GUESS_HEAD as i32)),
    )
}

/// The map rows of `e` experts of which the step holds expert 1 alone, in
/// record 4.
fn one_held(e: u64) -> Vec<(i32, u64, u64)> {
    let mut map = vec![(-1, 0, 0); e as usize];
    map[1] = (4, 0, u64::MAX);
    map
}

/// What `routed_select_streamed` resolved of [`three_rows`] at step
/// [`guessed_step`]`(front)` under the layer's `policy`, its map rows `map`
/// and a tier holding none, from zeroed words and a landing grid each of
/// whose words is 7: the file table's slots, and the words it wrote.
struct ThreeRowResolve {
    table: SlotTable,
    routes: seismic::Tensor,
    weights: seismic::Tensor,
    sources: seismic::Tensor,
    file: seismic::Tensor,
    routing: seismic::Tensor,
    front: seismic::Tensor,
    land_grid: seismic::Tensor,
}

fn resolve_three_rows(device: &seismic::Device, policy: &[i32], front: i32, map: &[(i32, u64, u64)]) -> ThreeRowResolve {
    let charges = seismic::Charges::tally(device);
    let (m, h, e, k) = THREE_ROWS;
    let (residual, router) = three_rows();
    let (f32, i32) = (seismic::Element::f32(), seismic::Element::i32());
    let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
    let words = |shape: &[u64]| shared_i32(device, shape, &vec![0; shape.iter().product::<u64>() as usize]);
    let entry = routed_select_streamed::native_entry_with(routed_select_streamed::Elements {
        NW: f32,
        RNW: f32,
        RW: f32,
        A: seismic::Element::bf16(),
    });
    let implementation = entry.offered(device).unwrap().unwrap();
    let given = [("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0), ("AHEAD", 0), ("EN", e), ("TM", e)];
    let statics = implementation.statics.iter().fold(seismic::NativeSpecialization::new(), |specialization, name| {
        let (_, value) = given.iter().find(|(candidate, _)| *candidate == name.as_str()).unwrap();
        specialization.with_static(name.clone(), *value)
    });
    let kernel = entry.prepare(device, &implementation.default_specialization(&statics).unwrap()).unwrap();
    let choices = m * k;
    let table = SlotTable::file(FLIGHT, choices);
    let mut resolved = ThreeRowResolve {
        file: words(&table.extents()),
        table,
        routes: zeros(i32, &[m, k]),
        weights: zeros(f32, &[m, k]),
        sources: zeros(i32, &[constants::SOURCE_ROWS, m, k]),
        routing: words(&[FLIGHT, constants::ROUTING_WORDS(choices)]),
        front: words(&[constants::HINT_ENTRY(choices)]),
        land_grid: shared_i32(device, &[3], &[7; 3]),
    };
    kernel
        .call(&charges, routed_select_streamed::Args {
            residual: &f32_tensor(device, &[m, h], &residual),
            norm: &f32_tensor(device, &[h], &vec![1.0; h as usize]),
            router_norm: &f32_tensor(device, &[h], &vec![1.0; h as usize]),
            router: &f32_tensor(device, &[e, h], &router),
            bias: &zeros(f32, &[e]),
            media_bias: &zeros(f32, &[0]),
            media_mask: &zeros(seismic::Element::i32(), &[0]),
            expert_scale: &zeros(f32, &[0]),
            routes: &mut resolved.routes,
            weights: &mut resolved.weights,
            epsilon: 1e-6,
            score: 0,
            normalization: 0,
            normalization_epsilon: 1e-6,
            scale: 1.0,
            map: &shared_i32(device, &[e, constants::MAP_WORDS], &map_words(map)),
            tier: &shared_i32(device, &[e], &vec![-1; e as usize]),
            policy: &shared_i32(device, &[constants::POLICY_WORDS], policy),
            sited: 0,
            step: &i32_tensor(device, &[constants::STEP_WORDS], &guessed_step(front)),
            file: &mut resolved.file,
            sources: &mut resolved.sources,
            routing: &mut resolved.routing,
            keys: &mut key_records(device, e),
            front: &mut resolved.front,
            land_grid: &mut resolved.land_grid,
            land_groups: LANDING,
        })
        .unwrap();
    let routes = read_i32(&resolved.routes);
    let row_experts = |row: usize| {
        let mut experts = routes[row * k as usize..][..k as usize].to_vec();
        experts.sort_unstable();
        experts
    };
    let expected = |row: usize| {
        let mut experts = THREE_ROW_ROUTES[row].to_vec();
        experts.sort_unstable();
        experts
    };
    assert_eq!((0..m as usize).map(row_experts).collect::<Vec<_>>(), (0..m as usize).map(expected).collect::<Vec<_>>(), "routes");
    resolved
}

/// A whole layer (POLICY_WHOLE) holds every expert at home (POLICY_HOME +
/// expert), and its route sources every choice from there, a front row's
/// too (each expert held), none with a CPU site. Nothing misses: it requests nothing
/// and its landing grid is empty, `[0, 1, 1]` (its routing record, which names
/// its home records, is `a_streamed_route_keys_every_expert_as_it_ranks_them`'s).
/// `routed_select_streamed` over [`three_rows`], the last two front rows.
#[test]
fn a_whole_layers_front_rows_compute_every_choice() {
    let Some(device) = streaming_device() else {
        return;
    };
    const HOME: i32 = 100;
    let (_, _, e, _) = THREE_ROWS;
    let resolved = resolve_three_rows(&device, &policy_words(1, HOME, [0; 3]), 0b110, &vec![(-1, 0, 0); e as usize]);
    let case = format!("routed_select_streamed on {:?}", device.backend());
    let routes = read_i32(&resolved.routes);
    let records = routes.iter().map(|&expert| HOME + expert).collect::<Vec<_>>();
    let sites = vec![-1; routes.len()];
    assert_eq!(read_i32(&resolved.sources), magnitude_kernels::source_words(&records, &sites), "{case}: sources");
    assert!(read_i32(&resolved.file).iter().all(|&word| word == 0), "{case}: file table");
    assert_eq!(read_i32(&resolved.land_grid), [0, 1, 1], "{case}: landing grid");
}

/// Static EP ownership `[POLICY_OWN_START, POLICY_OWN_END)` with
/// `POLICY_OWN_MASKED != 0` isolates unowned experts across both `POLICY_WHOLE = 0`
/// and `POLICY_WHOLE = 1` in `streaming_resolve` and `routed.seismic::resolve`:
/// - unowned choices skip `map`/`tier`, never set `missing`, zero-mask
///   `SOURCE_RECORD` / `SOURCE_SITE` / `ROUTING_SOURCE` to `-1` while keeping
///   `ROUTING_EXPERT >= 0`, emit `-1 - expert` in `file` when owned misses
///   occur, are ignored by CPU-site `assign`, and are omitted from `front`;
/// - matches `routed.seismic` bit-for-bit across native GPU (`routed_select_streamed`
///   and `routed_route_streamed`) and CPU interpreter.
#[test]
fn streaming_resolve_masks_unowned_experts_by_ep_range() {
    let (m, h, e, k) = THREE_ROWS;
    let (mu, hu, eu, ku) = (m as usize, h as usize, e as usize, k as usize);
    let choices = mu * ku;
    let s = 64u64;
    let su = s as usize;
    let (residual, router) = three_rows();
    let shared_router: Vec<f32> = (0..hu).map(|i| (i % 7) as f32 / 64.0).collect();
    let shared_w: Vec<f32> = (0..su * hu).map(|i| ((i * 5) % 11) as f32 / 128.0).collect();
    let ones = vec![1.0f32; hu];
    let slot = (STREAMING_SEQUENCE as u64 % FLIGHT) as usize;
    let routing_words = constants::ROUTING_WORDS(choices as u64) as usize;
    let table = SlotTable::file(FLIGHT, choices as u64);
    let [slots, width] = table.extents().map(|extent| extent as usize);

    let ep_policy = |whole: i32, home: i32, lines: [i32; 3], own: (i32, i32)| {
        let mut p = policy_words(whole, home, lines);
        p[constants::POLICY_OWN_MASKED as usize] = 1;
        p[constants::POLICY_OWN_START as usize] = own.0;
        p[constants::POLICY_OWN_END as usize] = own.1;
        p
    };
    let weightless = |ring: Vec<i32>| -> Vec<i32> {
        ring.into_iter()
            .enumerate()
            .map(|(word, value)| {
                let entry = word.checked_sub(constants::HINT_ENTRY(0) as usize);
                match entry.map(|at| at % constants::HINT_ENTRY_WORDS as usize) {
                    Some(at) if at == constants::HINT_WEIGHT as usize => 0,
                    _ => value,
                }
            })
            .collect()
    };

    // Case 1 (`POLICY_WHOLE = 0`, `own = [0, 4)`):
    // Even with unowned expert 6 held in `map` at record 99, unowned experts [4, 5, 6, 7] must
    // resolve to `-1` everywhere (`sources`, `ROUTING_SOURCE`, skipped from `front`, `-1 - expert` in `file`).
    let mut map_rank0 = one_held(e);
    map_rank0[6] = (99, 0, u64::MAX);
    // Case 2 (`POLICY_WHOLE = 0`, `own = [4, 8)`):
    // Owned exact expert 6 held, owned 5/7 held (front only), owned 4 missing (front-only!).
    // Exact row's misses [1, 2, 3] are UNOWNED -> must emit `missing == 0` (no `file` request, `land_grid == [0, 1, 1]`).
    let mut map_rank1_no_req = vec![(-1i32, 0u64, 0u64); eu];
    map_rank1_no_req[5] = (15, 0, u64::MAX);
    map_rank1_no_req[6] = (16, 0, u64::MAX);
    map_rank1_no_req[7] = (17, 0, u64::MAX);
    // Case 3 (`POLICY_WHOLE = 0`, `own = [4, 8)`, `sited = 1`, `front = 0`):
    // Owned experts 4, 5, 7 are held in `map`, owned expert 6 is held in host tier `3`
    // (`tier[6] = 3`) with CPU cheaper than link (`10 < 100`), and unowned [1, 2, 3] are absent.
    // Unowned misses [1, 2, 3] must be ignored (`missing == 0`, `SOURCE_SITE == -1`); owned `6`
    // must offload to CPU site `3`.
    let mut map_sited = vec![(-1i32, 0u64, 0u64); eu];
    map_sited[4] = (14, 0, u64::MAX);
    map_sited[5] = (15, 0, u64::MAX);
    map_sited[7] = (17, 0, u64::MAX);
    let mut tier_sited = vec![-1i32; eu];
    tier_sited[6] = 3;
    // Case 4 (`POLICY_WHOLE = 1`, `home = 100`, `own = [4, 8)`, `front = 0b110`):
    // `is_whole` branch must compute owned `[4, 8)` (respecting `computes` on front rows: `4` and `5` and `7` vs `6`)
    // and zero-mask unowned `[1, 2, 3]` to `-1` in `sources` and `ROUTING_SOURCE` while keeping `ROUTING_EXPERT >= 0`.
    let tier_empty = vec![-1i32; eu];

    struct EpCase<'a> {
        name: &'static str,
        policy: Vec<i32>,
        own: (i32, i32),
        front: i32,
        sited: i32,
        map: Vec<(i32, u64, u64)>,
        tier: &'a [i32],
        expect_missing: bool,
    }
    let cases = [
        EpCase {
            name: "partial-own-0-4-with-owned-misses",
            policy: ep_policy(0, 0, [0; 3], (0, 4)),
            own: (0, 4),
            front: 0b110,
            sited: 0,
            map: map_rank0,
            tier: &tier_empty,
            expect_missing: true,
        },
        EpCase {
            name: "partial-own-4-8-unowned-exact-misses-emit-no-request",
            policy: ep_policy(0, 0, [0; 3], (4, 8)),
            own: (4, 8),
            front: 0b110,
            sited: 0,
            map: map_rank1_no_req.clone(),
            tier: &tier_empty,
            expect_missing: false,
        },
        EpCase {
            name: "partial-own-4-8-sited-cpu-ignores-unowned-misses",
            policy: ep_policy(0, 0, [10, 100, 1], (4, 8)),
            own: (4, 8),
            front: 0b000,
            sited: 1,
            map: map_sited,
            tier: &tier_sited,
            expect_missing: false,
        },
        EpCase {
            name: "whole-own-4-8-masks-unowned",
            policy: ep_policy(1, 100, [0; 3], (4, 8)),
            own: (4, 8),
            front: 0b110,
            sited: 0,
            map: vec![(-1i32, 0u64, 0u64); eu],
            tier: &tier_empty,
            expect_missing: false,
        },
    ];

    let gpu = streaming_device();
    for tc in &cases {
        let step = guessed_step(tc.front);
        let held = map_words(&tc.map);
        let run_select_ref = || {
            let inputs = vec![
                floats(&[mu, hu], &residual),
                floats(&[hu], &ones),
                floats(&[hu], &ones),
                floats(&[eu, hu], &router),
                floats(&[eu], &vec![0.0; eu]),
                floats(&[0], &[]),
                ints(&[0], &[]),
                floats(&[0], &[]),
                ints(&[mu, ku], &vec![0; choices]),
                floats(&[mu, ku], &vec![0.0; choices]),
                Input::F32(1e-6),
                Input::I32(0),
                Input::I32(0),
                Input::F32(1e-6),
                Input::F32(1.0),
                ints(&[eu, constants::MAP_WORDS as usize], &held),
                ints(&[eu], tc.tier),
                ints(&[constants::POLICY_WORDS as usize], &tc.policy),
                Input::I32(tc.sited),
                ints(&[constants::STEP_WORDS as usize], &step),
                ints(&[slots, width], &vec![0; slots * width]),
                ints(&[constants::SOURCE_ROWS as usize, mu, ku], &vec![0; constants::SOURCE_ROWS as usize * choices]),
                ints(&[FLIGHT as usize, routing_words], &vec![0; FLIGHT as usize * routing_words]),
                ints(&[FLIGHT as usize, constants::VERIFY_ROWS as usize, eu], &vec![0; FLIGHT as usize * constants::VERIFY_ROWS as usize * eu]),
                ints(&[constants::HINT_ENTRY(choices as u64) as usize], &vec![0; constants::HINT_ENTRY(choices as u64) as usize]),
                ints(&[3], &[7; 3]),
                Input::I32(LANDING),
            ];
            let bindings = [("NW", DType::F32), ("RNW", DType::F32), ("RW", DType::F32), ("A", DType::BF16)];
            let outcome = interpret(crate::common::kernels(), "routed_select_streamed", &bindings, inputs);
            (
                as_i32(input(&outcome, 8)),
                as_i32(input(&outcome, 20)),
                as_i32(input(&outcome, 21)),
                as_i32(input(&outcome, 22)),
                as_i32(input(&outcome, 24)),
                as_i32(input(&outcome, 25)),
            )
        };
        let (ref_routes, ref_file, ref_sources, ref_routing, ref_front, ref_grid) = run_select_ref();

        // Check core EP ownership invariants directly on interpreter outputs.
        let rec_base = slot * routing_words;
        assert_eq!(ref_routing[rec_base + constants::RING_COUNT as usize], choices as i32, "{}: ring count", tc.name);
        assert_eq!(
            ref_grid,
            if tc.expect_missing { [LANDING, 1, 1] } else { [0, 1, 1] },
            "{}: land_grid",
            tc.name
        );
        if !tc.expect_missing {
            assert!(ref_file.iter().all(|&w| w == 0), "{}: unrequested case must leave file zeroed", tc.name);
        } else {
            let f_slot = table.lane(STREAMING_SEQUENCE as u64, 0) as usize;
            assert_eq!(ref_file[f_slot + constants::FILE_COUNT as usize], choices as i32);
            for (c, &expert) in ref_routes.iter().enumerate() {
                let word = ref_file[f_slot + (constants::FILE_ENTRY(c as u64) + constants::FILE_CHOICE) as usize];
                let owned = expert >= tc.own.0 && expert < tc.own.1;
                if !owned {
                    assert_eq!(word, -1 - expert, "{}: unowned FILE_CHOICE[{c}]", tc.name);
                }
            }
        }
        for (c, &expert) in ref_routes.iter().enumerate() {
            assert_eq!(
                ref_routing[rec_base + constants::ROUTING_EXPERT(c as u64) as usize],
                expert,
                "{}: ROUTING_EXPERT[{c}] must stay >= 0",
                tc.name
            );
            let r_src = ref_routing[rec_base + constants::ROUTING_SOURCE(choices as u64, c as u64) as usize];
            let s_rec = ref_sources[c];
            let s_site = ref_sources[choices + c];
            let owned = expert >= tc.own.0 && expert < tc.own.1;
            if !owned {
                assert_eq!(r_src, -1, "{}: unowned ROUTING_SOURCE[{c}]", tc.name);
                assert_eq!(s_rec, -1, "{}: unowned SOURCE_RECORD[{c}]", tc.name);
                assert_eq!(s_site, -1, "{}: unowned SOURCE_SITE[{c}]", tc.name);
            } else if tc.sited != 0 && expert == 6 {
                assert_eq!(s_rec, -1, "{}: sited expert 6 must not run on GPU", tc.name);
                assert_eq!(s_site, 3, "{}: sited expert 6 must take tier site 3", tc.name);
            } else if tc.policy[constants::POLICY_WHOLE as usize] != 0 {
                assert_eq!(r_src, 100 + expert, "{}: whole owned ROUTING_SOURCE[{c}]", tc.name);
            }
        }
        // Front ring must omit every unowned expert when `front != 0` and `!whole`.
        if tc.front != 0 && tc.policy[constants::POLICY_WHOLE as usize] == 0 {
            let ring_count = ref_front[constants::RING_COUNT as usize] as usize;
            let expected_front: Vec<i32> = (0..ku)
                .flat_map(|rank| (0..mu).map(move |row| (rank, row)))
                .filter(|&(_, row)| (tc.front >> row) & 1 != 0)
                .map(|(rank, row)| ref_routes[row * ku + ku - 1 - rank])
                .filter(|&expert| expert >= tc.own.0 && expert < tc.own.1)
                .collect();
            assert_eq!(ring_count, expected_front.len(), "{}: front ring filtered count", tc.name);
            for (idx, &exp) in expected_front.iter().enumerate() {
                assert_eq!(
                    ref_front[(constants::HINT_ENTRY(idx as u64) + constants::HINT_EXPERT) as usize],
                    exp,
                    "{}: front ring entry {idx}",
                    tc.name
                );
            }
        }

        // Verify routed_route_streamed interpreter agrees on `sources`, `file`, `routing`, `front`, `land_grid`.
        let bf16s = |shape: &[usize], values: &[f32]| {
            Input::Tensor(DType::BF16, shape.to_vec(), values.iter().map(|&v| f64::from(v)).collect())
        };
        let route_inputs = vec![
            floats(&[mu, hu], &residual),
            bf16s(&[hu], &ones),
            bf16s(&[eu, hu], &router),
            floats(&[hu], &shared_router),
            bf16s(&[su, hu], &shared_w),
            bf16s(&[su, hu], &shared_w),
            ints(&[mu, ku], &vec![0; choices]),
            floats(&[mu, ku], &vec![0.0; choices]),
            Input::F32(1e-6),
            Input::I32(1),
            floats(&[0], &[]),
            ints(&[eu, constants::MAP_WORDS as usize], &held),
            ints(&[eu], tc.tier),
            ints(&[constants::POLICY_WORDS as usize], &tc.policy),
            Input::I32(tc.sited),
            ints(&[constants::STEP_WORDS as usize], &step),
            ints(&[slots, width], &vec![0; slots * width]),
            ints(&[constants::SOURCE_ROWS as usize, mu, ku], &vec![0; constants::SOURCE_ROWS as usize * choices]),
            ints(&[FLIGHT as usize, routing_words], &vec![0; FLIGHT as usize * routing_words]),
            ints(&[FLIGHT as usize, constants::VERIFY_ROWS as usize, eu], &vec![0; FLIGHT as usize * constants::VERIFY_ROWS as usize * eu]),
            ints(&[constants::HINT_ENTRY(choices as u64) as usize], &vec![0; constants::HINT_ENTRY(choices as u64) as usize]),
            ints(&[3], &[7; 3]),
            Input::I32(LANDING),
            ints(&[0, 0], &[]),
            floats(&[0, constants::VERIFY_ROWS as usize, hu], &[]),
        ];
        let route_bindings = [
            ("NW", DType::BF16),
            ("RW", DType::BF16),
            ("SRW", DType::F32),
            ("SGW", DType::BF16),
            ("SUW", DType::BF16),
            ("A", DType::BF16),
        ];
        let route_out = interpret(crate::common::kernels(), "routed_route_streamed", &route_bindings, route_inputs);
        assert_eq!(as_i32(input(&route_out, 6)), ref_routes, "{}: routed_route_streamed routes", tc.name);
        assert_eq!(as_i32(input(&route_out, 16)), ref_file, "{}: routed_route_streamed file", tc.name);
        assert_eq!(as_i32(input(&route_out, 17)), ref_sources, "{}: routed_route_streamed sources", tc.name);
        assert_eq!(as_i32(input(&route_out, 18)), ref_routing, "{}: routed_route_streamed routing", tc.name);
        assert_eq!(weightless(as_i32(input(&route_out, 20))), weightless(ref_front.clone()), "{}: routed_route_streamed front", tc.name);
        assert_eq!(as_i32(input(&route_out, 21)), ref_grid, "{}: routed_route_streamed grid", tc.name);

        // Verify native GPU (`routed_select_streamed` and `routed_route_streamed`) bit-for-bit against reference.
        if let Some(device) = gpu.as_ref() {
            let charges = seismic::Charges::tally(device);
            let (f32_el, bf16_el, i32_el) = (seismic::Element::f32(), seismic::Element::bf16(), seismic::Element::i32());
            let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
            let words = |shape: &[u64]| shared_i32(device, shape, &vec![0; shape.iter().product::<u64>() as usize]);

            // 1. Native `routed_select_streamed`
            let entry = routed_select_streamed::native_entry_with(routed_select_streamed::Elements {
                NW: f32_el,
                RNW: f32_el,
                RW: f32_el,
                A: bf16_el,
            });
            let imp = entry.offered(device).unwrap().unwrap();
            let statics = imp.statics.iter().fold(seismic::NativeSpecialization::new(), |spec, name| {
                let val = [("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0), ("TM", e)]
                    .into_iter()
                    .find(|(cand, _)| *cand == name.as_str())
                    .unwrap()
                    .1;
                spec.with_static(name.clone(), val)
            });
            let sel_kernel = entry.prepare(device, &imp.default_specialization(&statics).unwrap()).unwrap();
            let (mut file, mut sources, mut routing, mut front_ring, mut land_grid) = (
                words(&table.extents()),
                zeros(i32_el, &[constants::SOURCE_ROWS, m, k]),
                words(&[FLIGHT, routing_words as u64]),
                words(&[constants::HINT_ENTRY(choices as u64)]),
                shared_i32(device, &[3], &[7; 3]),
            );
            let (mut routes, mut weights) = (zeros(i32_el, &[m, k]), zeros(f32_el, &[m, k]));
            sel_kernel
                .call(&charges, routed_select_streamed::Args {
                    residual: &f32_tensor(device, &[m, h], &residual),
                    norm: &f32_tensor(device, &[h], &ones),
                    router_norm: &f32_tensor(device, &[h], &ones),
                    router: &f32_tensor(device, &[e, h], &router),
                    bias: &zeros(f32_el, &[e]),
                    media_bias: &zeros(f32_el, &[0]),
                    media_mask: &zeros(i32_el, &[0]),
                    expert_scale: &zeros(f32_el, &[0]),
                    routes: &mut routes,
                    weights: &mut weights,
                    epsilon: 1e-6,
                    score: 0,
                    normalization: 0,
                    normalization_epsilon: 1e-6,
                    scale: 1.0,
                    map: &shared_i32(device, &[e, constants::MAP_WORDS], &held),
                    tier: &shared_i32(device, &[e], tc.tier),
                    policy: &shared_i32(device, &[constants::POLICY_WORDS], &tc.policy),
                    sited: tc.sited,
                    step: &i32_tensor(device, &[constants::STEP_WORDS], &step),
                    file: &mut file,
                    sources: &mut sources,
                    routing: &mut routing,
                    keys: &mut key_records(device, e),
                    front: &mut front_ring,
                    land_grid: &mut land_grid,
                    land_groups: LANDING,
                })
                .unwrap();
            assert_eq!(read_i32(&routes), ref_routes, "{}: gpu select routes", tc.name);
            assert_eq!(read_i32(&file), ref_file, "{}: gpu select file", tc.name);
            assert_eq!(read_i32(&sources), ref_sources, "{}: gpu select sources", tc.name);
            assert_eq!(read_i32(&routing), ref_routing, "{}: gpu select routing", tc.name);
            assert_eq!(weightless(read_i32(&front_ring)), weightless(ref_front.clone()), "{}: gpu select front", tc.name);
            assert_eq!(read_i32(&land_grid), ref_grid, "{}: gpu select grid", tc.name);

            // 2. Native `routed_route_streamed`
            let entry = routed_route_streamed::native_entry_with(routed_route_streamed::Elements {
                NW: bf16_el,
                RW: bf16_el,
                SRW: f32_el,
                SGW: bf16_el,
                SUW: bf16_el,
                A: bf16_el,
            });
            let imp = entry.offered(device).unwrap().unwrap();
            let statics = imp.statics.iter().fold(seismic::NativeSpecialization::new(), |spec, name| {
                let val = [("H", h), ("PT", 1), ("NM", h), ("E", e), ("K", k), ("S", s), ("ES", 0), ("TM", e)]
                    .into_iter()
                    .find(|(cand, _)| *cand == name.as_str())
                    .unwrap()
                    .1;
                spec.with_static(name.clone(), val)
            });
            let route_kernel = entry.prepare(device, &imp.default_specialization(&statics).unwrap()).unwrap();
            let (mut file, mut sources, mut routing, mut front_ring, mut land_grid) = (
                words(&table.extents()),
                zeros(i32_el, &[constants::SOURCE_ROWS, m, k]),
                words(&[FLIGHT, routing_words as u64]),
                words(&[constants::HINT_ENTRY(choices as u64)]),
                shared_i32(device, &[3], &[7; 3]),
            );
            let (mut routes, mut scores) = (zeros(i32_el, &[m, k]), zeros(f32_el, &[m, k]));
            let (mut empty_site, mut empty_site_rows) = (
                zeros(i32_el, &[0, 0]),
                zeros(f32_el, &[0, constants::VERIFY_ROWS, h]),
            );
            route_kernel
                .call(&charges, routed_route_streamed::Args {
                    residual: &f32_tensor(device, &[m, h], &residual),
                    norm: &bf16_tensor(device, &[h], &ones),
                    router: &bf16_tensor(device, &[e, h], &router),
                    shared_router: &f32_tensor(device, &[h], &shared_router),
                    shared_gate: &bf16_tensor(device, &[s, h], &shared_w),
                    shared_up: &bf16_tensor(device, &[s, h], &shared_w),
                    routes: &mut routes,
                    scores: &mut scores,
                    eps: 1e-6,
                    normalize: 1,
                    expert_scale: &absent(device),
                    map: &shared_i32(device, &[e, constants::MAP_WORDS], &held),
                    tier: &shared_i32(device, &[e], tc.tier),
                    policy: &shared_i32(device, &[constants::POLICY_WORDS], &tc.policy),
                    sited: tc.sited,
                    step: &i32_tensor(device, &[constants::STEP_WORDS], &step),
                    file: &mut file,
                    sources: &mut sources,
                    routing: &mut routing,
                    keys: &mut key_records(device, e),
                    front: &mut front_ring,
                    land_grid: &mut land_grid,
                    land_groups: LANDING,
                    site: &mut empty_site,
                    site_rows: &mut empty_site_rows,
                })
                .unwrap();
            assert_eq!(read_i32(&routes), ref_routes, "{}: gpu route routes", tc.name);
            assert_eq!(read_i32(&file), ref_file, "{}: gpu route file", tc.name);
            assert_eq!(read_i32(&sources), ref_sources, "{}: gpu route sources", tc.name);
            assert_eq!(read_i32(&routing), ref_routing, "{}: gpu route routing", tc.name);
            assert_eq!(weightless(read_i32(&front_ring)), weightless(ref_front), "{}: gpu route front", tc.name);
            assert_eq!(read_i32(&land_grid), ref_grid, "{}: gpu route grid", tc.name);
        }
    }
}

/// A streamed route writes each row's selection
/// key of every expert into the step's key record as the reference resolve
/// keys them (the ranked softmax probability of the fused form, score plus
/// bias of the general form), and its routing record names, row by row and
/// rank by rank, the top K of the keys it recorded (descending, ties to the
/// higher expert). At a decode pass of an exact row and a front row over
/// Qwen3.8 Flash Next's experts and choices (E 512, K 10), at a streamed
/// layer and at a whole one, which writes its routing record too, each
/// choice's source its home record.
#[test]
fn a_streamed_route_keys_every_expert_as_it_ranks_them() {
    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    const HOME: i32 = 100;
    let (m, h, e, k, s) = (2u64, 64u64, 512u64, 10u64, 64u64);
    let (mu, hu, eu, ku, su) = (m as usize, h as usize, e as usize, k as usize, s as usize);
    let (choices, rows) = (m * k, constants::VERIFY_ROWS);
    let front = 0b10;
    let (f32, bf16, i32) = (seismic::Element::f32(), seismic::Element::bf16(), seismic::Element::i32());
    let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
    let words = |shape: &[u64]| shared_i32(&device, shape, &vec![0; shape.iter().product::<u64>() as usize]);
    // Rows of signs (rms 1, so their bf16 normal form is themselves) and
    // weights of multiples of 1/512: every logit is exact on every side, so
    // a tie is one everywhere and every other key differs past rounding.
    let residual = (0..mu * hu)
        .map(|i| if i < hu || (i * 7 + i / hu) % 3 != 0 { 1.0 } else { -1.0 })
        .collect::<Vec<f32>>();
    let router = (0..eu * hu).map(|i| ((i * 37 + (i / hu) * (i % hu) * 11) % 33) as f32 / 512.0 - 16.0 / 512.0).collect::<Vec<f32>>();
    let bias = (0..eu).map(|x| (x % 5) as f32 / 1024.0).collect::<Vec<f32>>();
    let shared_router = (0..hu).map(|i| (i % 9) as f32 / 64.0 - 4.0 / 64.0).collect::<Vec<f32>>();
    let shared = (0..su * hu).map(|i| (i % 17) as f32 / 64.0 - 8.0 / 64.0).collect::<Vec<f32>>();
    let ones = vec![1.0f32; hu];
    let step = guessed_step(front);
    let keys_words = (FLIGHT * rows * e) as usize;
    let slot = STREAMING_SEQUENCE as u64 % FLIGHT;
    let routing_words = constants::ROUTING_WORDS(choices);
    let held = map_words(&one_held(e));
    let bf16s = |shape: &[usize], values: &[f32]| Input::Tensor(DType::BF16, shape.to_vec(), values.iter().map(|&v| f64::from(v)).collect());

    for (whole, home) in [(0, 0), (1, HOME)] {
        let policy = policy_words(whole, home, [0; 3]);
        for general in [false, true] {
            let case = format!(
                "{} on {:?}, {}",
                if general { "routed_select_streamed" } else { "routed_route_streamed" },
                device.backend(),
                if whole != 0 { "whole" } else { "streamed" }
            );
            let table = SlotTable::file(FLIGHT, choices);
            let (mut file, mut sources, mut routing, mut keys, mut front_ring, mut land_grid) = (
                words(&table.extents()),
                zeros(i32, &[constants::SOURCE_ROWS, m, k]),
                words(&[FLIGHT, routing_words]),
                words(&[FLIGHT, rows, e]),
                words(&[constants::HINT_ENTRY(choices)]),
                words(&[3]),
            );
            let mut routes = zeros(i32, &[m, k]);
            let mut weights = zeros(f32, &[m, k]);
            let (map, tier, policy_tensor) = (
                shared_i32(&device, &[e, constants::MAP_WORDS], &held),
                shared_i32(&device, &[e], &vec![-1; eu]),
                shared_i32(&device, &[constants::POLICY_WORDS], &policy),
            );
            let step_tensor = i32_tensor(&device, &[constants::STEP_WORDS], &step);
            // The reference's key record: the entry's keys port, its final
            // contents (`input`, by the port's ordinal).
            let (reference_routes, reference_keys) = if general {
                let entry = routed_select_streamed::native_entry_with(routed_select_streamed::Elements { NW: f32, RNW: f32, RW: f32, A: bf16 });
                let implementation = entry.offered(&device).unwrap().unwrap();
                let given = [("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0), ("TM", e)];
                let statics = implementation.statics.iter().fold(seismic::NativeSpecialization::new(), |specialization, name| {
                    let (_, value) = given.iter().find(|(candidate, _)| *candidate == name.as_str()).unwrap();
                    specialization.with_static(name.clone(), *value)
                });
                let kernel = entry.prepare(&device, &implementation.default_specialization(&statics).unwrap()).unwrap();
                kernel
                    .call(&charges, routed_select_streamed::Args {
                        residual: &f32_tensor(&device, &[m, h], &residual),
                        norm: &f32_tensor(&device, &[h], &ones),
                        router_norm: &f32_tensor(&device, &[h], &ones),
                        router: &f32_tensor(&device, &[e, h], &router),
                        bias: &f32_tensor(&device, &[e], &bias),
                        media_bias: &zeros(f32, &[0]),
                        media_mask: &zeros(i32, &[0]),
                        expert_scale: &zeros(f32, &[0]),
                        routes: &mut routes,
                        weights: &mut weights,
                        epsilon: 1e-6,
                        score: 0,
                        normalization: 1,
                        normalization_epsilon: 1e-6,
                        scale: 1.0,
                        map: &map,
                        tier: &tier,
                        policy: &policy_tensor,
                        sited: 0,
                        step: &step_tensor,
                        file: &mut file,
                        sources: &mut sources,
                        routing: &mut routing,
                        keys: &mut keys,
                        front: &mut front_ring,
                        land_grid: &mut land_grid,
                        land_groups: LANDING,
                    })
                    .unwrap();
                let [slots, width] = table.extents().map(|extent| extent as usize);
                let inputs = vec![
                    floats(&[mu, hu], &residual),
                    floats(&[hu], &ones),
                    floats(&[hu], &ones),
                    floats(&[eu, hu], &router),
                    floats(&[eu], &bias),
                    floats(&[0], &[]),
                    ints(&[0], &[]),
                    floats(&[0], &[]),
                    ints(&[mu, ku], &vec![0; mu * ku]),
                    floats(&[mu, ku], &vec![0.0; mu * ku]),
                    Input::F32(1e-6),
                    Input::I32(0),
                    Input::I32(1),
                    Input::F32(1e-6),
                    Input::F32(1.0),
                    ints(&[eu, constants::MAP_WORDS as usize], &held),
                    ints(&[eu], &vec![-1; eu]),
                    ints(&[constants::POLICY_WORDS as usize], &policy),
                    Input::I32(0),
                    ints(&[constants::STEP_WORDS as usize], &step),
                    ints(&[slots, width], &vec![0; slots * width]),
                    ints(&[constants::SOURCE_ROWS as usize, mu, ku], &vec![0; constants::SOURCE_ROWS as usize * mu * ku]),
                    ints(&[FLIGHT as usize, routing_words as usize], &vec![0; FLIGHT as usize * routing_words as usize]),
                    ints(&[FLIGHT as usize, rows as usize, eu], &vec![0; keys_words]),
                    ints(&[constants::HINT_ENTRY(choices) as usize], &vec![0; constants::HINT_ENTRY(choices) as usize]),
                    ints(&[3], &[0; 3]),
                    Input::I32(LANDING),
                ];
                let bindings = [("NW", DType::F32), ("RNW", DType::F32), ("RW", DType::F32), ("A", DType::BF16)];
                let outcome = interpret(crate::common::kernels(), "routed_select_streamed", &bindings, inputs);
                (as_i32(input(&outcome, 8)), as_i32(input(&outcome, 23)))
            } else {
                let entry = routed_route_streamed::native_entry_with(routed_route_streamed::Elements { NW: bf16, RW: bf16, SRW: f32, SGW: bf16, SUW: bf16, A: bf16 });
                let implementation = entry.offered(&device).unwrap().unwrap();
                let given = [("H", h), ("PT", 1), ("NM", h), ("E", e), ("K", k), ("S", s), ("ES", 0), ("TM", e)];
                let statics = implementation.statics.iter().fold(seismic::NativeSpecialization::new(), |specialization, name| {
                    let (_, value) = given.iter().find(|(candidate, _)| *candidate == name.as_str()).unwrap();
                    specialization.with_static(name.clone(), *value)
                });
                let kernel = entry.prepare(&device, &implementation.default_specialization(&statics).unwrap()).unwrap();
                let mut empty_site = seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap();
                let mut empty_site_rows = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, constants::VERIFY_ROWS, h]).unwrap();
                kernel
                    .call(&charges, routed_route_streamed::Args {
                        residual: &f32_tensor(&device, &[m, h], &residual),
                        norm: &bf16_tensor(&device, &[h], &ones),
                        router: &bf16_tensor(&device, &[e, h], &router),
                        shared_router: &f32_tensor(&device, &[h], &shared_router),
                        shared_gate: &bf16_tensor(&device, &[s, h], &shared),
                        shared_up: &bf16_tensor(&device, &[s, h], &shared),
                        routes: &mut routes,
                        scores: &mut weights,
                        eps: 1e-6,
                        normalize: 1,
                        expert_scale: &absent(&device),
                        map: &map,
                        tier: &tier,
                        policy: &policy_tensor,
                        sited: 0,
                        step: &step_tensor,
                        file: &mut file,
                        sources: &mut sources,
                        routing: &mut routing,
                        keys: &mut keys,
                        front: &mut front_ring,
                        land_grid: &mut land_grid,
                        land_groups: LANDING,
                        site: &mut empty_site,
                        site_rows: &mut empty_site_rows,
                    })
                    .unwrap();
                let [slots, width] = table.extents().map(|extent| extent as usize);
                let inputs = vec![
                    floats(&[mu, hu], &residual),
                    bf16s(&[hu], &ones),
                    bf16s(&[eu, hu], &router),
                    floats(&[hu], &shared_router),
                    bf16s(&[su, hu], &shared),
                    bf16s(&[su, hu], &shared),
                    ints(&[mu, ku], &vec![0; mu * ku]),
                    floats(&[mu, ku], &vec![0.0; mu * ku]),
                    Input::F32(1e-6),
                    Input::I32(1),
                    floats(&[0], &[]),
                    ints(&[eu, constants::MAP_WORDS as usize], &held),
                    ints(&[eu], &vec![-1; eu]),
                    ints(&[constants::POLICY_WORDS as usize], &policy),
                    Input::I32(0),
                    ints(&[constants::STEP_WORDS as usize], &step),
                    ints(&[slots, width], &vec![0; slots * width]),
                    ints(&[constants::SOURCE_ROWS as usize, mu, ku], &vec![0; constants::SOURCE_ROWS as usize * mu * ku]),
                    ints(&[FLIGHT as usize, routing_words as usize], &vec![0; FLIGHT as usize * routing_words as usize]),
                    ints(&[FLIGHT as usize, rows as usize, eu], &vec![0; keys_words]),
                    ints(&[constants::HINT_ENTRY(choices) as usize], &vec![0; constants::HINT_ENTRY(choices) as usize]),
                    ints(&[3], &[0; 3]),
                    Input::I32(LANDING),
                    ints(&[0, 0], &[]),
                    floats(&[0, constants::VERIFY_ROWS as usize, hu], &[]),
                ];
                let bindings = [
                    ("NW", DType::BF16),
                    ("RW", DType::BF16),
                    ("SRW", DType::F32),
                    ("SGW", DType::BF16),
                    ("SUW", DType::BF16),
                    ("A", DType::BF16),
                ];
                let outcome = interpret(crate::common::kernels(), "routed_route_streamed", &bindings, inputs);
                (as_i32(input(&outcome, 6)), as_i32(input(&outcome, 19)))
            };
            let routes = read_i32(&routes);
            assert_eq!(routes, reference_routes, "{case}: routes against the reference");
            let key = |words: &[i32], row: usize, expert: usize| {
                f32::from_bits(words[(slot as usize * rows as usize + row) * eu + expert] as u32)
            };
            let keyed = read_i32(&keys);
            let record = read_i32(&routing);
            let record = &record[slot as usize * routing_words as usize..][..routing_words as usize];
            assert_eq!(record[constants::RING_SEQUENCE as usize], STREAMING_SEQUENCE, "{case}: the record's step");
            assert_eq!(record[constants::RING_COUNT as usize], choices as i32, "{case}: the record's count");
            for row in 0..mu {
                for expert in 0..eu {
                    let (device_key, reference_key) = (key(&keyed, row, expert), key(&reference_keys, row, expert));
                    assert!(
                        (device_key - reference_key).abs() <= 1e-4 * reference_key.abs(),
                        "{case}: row {row}'s key of expert {expert}: {device_key} against the reference's {reference_key}"
                    );
                }
                // The record's choices of the row, best first (rank r at
                // slot K - 1 - r), and the top K of the row's recorded keys.
                let chosen = (0..ku)
                    .map(|rank| record[constants::ROUTING_EXPERT((row * ku + ku - 1 - rank) as u64) as usize])
                    .collect::<Vec<_>>();
                let mut ranked = (0..eu).collect::<Vec<_>>();
                ranked.sort_by(|&a, &b| key(&keyed, row, b).total_cmp(&key(&keyed, row, a)).then(b.cmp(&a)));
                let top = ranked[..ku].iter().map(|&expert| expert as i32).collect::<Vec<_>>();
                assert_eq!(chosen, top, "{case}: row {row}'s recorded choices against its keys' top {k}");
                assert_eq!(chosen, (0..ku).map(|rank| routes[row * ku + ku - 1 - rank]).collect::<Vec<_>>(), "{case}: row {row}'s routes");
                if whole != 0 {
                    for choice in 0..ku {
                        let c = (row * ku + choice) as u64;
                        assert_eq!(
                            record[constants::ROUTING_SOURCE(choices, c) as usize],
                            HOME + record[constants::ROUTING_EXPERT(c) as usize],
                            "{case}: a whole layer's source of choice {c}"
                        );
                    }
                }
            }
        }
    }
}

/// A streamed step whose every choice is held requests nothing, with or
/// without front rows: its file slot is not requested, and its route writes
/// its landing grid empty, `[0, 1, 1]`, over whatever the grid held, so
/// its landing launch dispatches nothing. `routed_select_streamed` over
/// [`three_rows`].
#[test]
fn a_streamed_step_that_requests_nothing_lands_nothing() {
    let Some(device) = streaming_device() else {
        return;
    };
    let (_, _, e, _) = THREE_ROWS;
    let held = (0..e).map(|expert| (expert as i32, 0, u64::MAX)).collect::<Vec<_>>();
    for front in [0b000, 0b110] {
        let resolved = resolve_three_rows(&device, &policy_words(0, 0, [0; 3]), front, &held);
        let case = format!("routed_select_streamed on {:?}, front rows {front:#b}", device.backend());
        assert!(read_i32(&resolved.file).iter().all(|&word| word == 0), "{case}: file table");
        assert_eq!(read_i32(&resolved.land_grid), [0, 1, 1], "{case}: landing grid");
    }
}

/// What the reference `routed_select_streamed` wrote of the words
/// [`a_streamed_route_skips_what_only_a_front_row_lacks`]'s general route
/// resolves (its `m` rows of `residual` over `e` experts of `router`, front
/// rows `front`, its guesses' kinds too), from the same zeroed words.
struct ReferenceResolve {
    routes: Vec<i32>,
    sources: Vec<i32>,
    file: Vec<i32>,
    routing: Vec<i32>,
    front: Vec<i32>,
    land_grid: Vec<i32>,
}

#[allow(clippy::too_many_arguments)]
fn reference_select_resolve(
    m: u64,
    h: u64,
    e: u64,
    k: u64,
    residual: &[f32],
    router: &[f32],
    front: i32,
    table: &SlotTable,
) -> ReferenceResolve {
    let (mu, hu, eu, ku) = (m as usize, h as usize, e as usize, k as usize);
    let choices = mu * ku;
    let map = one_held(e);
    let step = guessed_step(front);
    let policy = policy_words(0, 0, [0; 3]);
    let [slots, width] = table.extents().map(|extent| extent as usize);
    let routing_words = constants::ROUTING_WORDS(choices as u64) as usize;
    let ring = constants::HINT_ENTRY(choices as u64) as usize;
    let inputs = vec![
        floats(&[mu, hu], residual),
        floats(&[hu], &vec![1.0; hu]),
        floats(&[hu], &vec![1.0; hu]),
        floats(&[eu, hu], router),
        floats(&[eu], &vec![0.0; eu]),
        floats(&[0], &[]),
        ints(&[0], &[]),
        floats(&[0], &[]),
        ints(&[mu, ku], &vec![0; choices]),
        floats(&[mu, ku], &vec![0.0; choices]),
        Input::F32(1e-6),
        Input::I32(0),
        Input::I32(0),
        Input::F32(1e-6),
        Input::F32(1.0),
        ints(&[eu, constants::MAP_WORDS as usize], &map_words(&map)),
        ints(&[eu], &vec![-1; eu]),
        ints(&[constants::POLICY_WORDS as usize], &policy),
        Input::I32(0),
        ints(&[constants::STEP_WORDS as usize], &step),
        ints(&[slots, width], &vec![0; slots * width]),
        ints(&[constants::SOURCE_ROWS as usize, mu, ku], &vec![0; constants::SOURCE_ROWS as usize * choices]),
        ints(&[FLIGHT as usize, routing_words], &vec![0; FLIGHT as usize * routing_words]),
        ints(&[FLIGHT as usize, constants::VERIFY_ROWS as usize, eu], &vec![0; FLIGHT as usize * constants::VERIFY_ROWS as usize * eu]),
        ints(&[ring], &vec![0; ring]),
        ints(&[3], &[0; 3]),
        Input::I32(LANDING),
    ];
    let bindings = [("NW", DType::F32), ("RNW", DType::F32), ("RW", DType::F32), ("A", DType::BF16)];
    let outcome = interpret(crate::common::kernels(), "routed_select_streamed", &bindings, inputs);
    ReferenceResolve {
        routes: as_i32(input(&outcome, 8)),
        file: as_i32(input(&outcome, 20)),
        sources: as_i32(input(&outcome, 21)),
        routing: as_i32(input(&outcome, 22)),
        front: as_i32(input(&outcome, 24)),
        land_grid: as_i32(input(&outcome, 25)),
    }
}

/// What a streamed route of `routes` (rows of `k` choices) and their routing
/// `weights` (the weights it wrote, which its front ring names by their
/// magnitudes' bits) resolved with front rows `front` (STEP_FRONT's bits,
/// its guesses' kinds too), expert 1 held in record 4 and every other absent: the `[sources, file, routing record,
/// front ring, landing grid]` it wrote at step `STREAMING_SEQUENCE` of
/// `table`, as [`a_streamed_route_skips_what_only_a_front_row_lacks`]
/// states. The experts the front rows skipped, ascending.
fn assert_front_resolve(
    case: &str,
    front: i32,
    k: u64,
    routes: &[i32],
    weights: &[f32],
    table: &SlotTable,
    [sources, file, routing, front_ring, land_grid]: [&seismic::Tensor; 5],
) -> Vec<i32> {
    let (ku, choices) = (k as usize, routes.len());
    let rows = choices / ku;
    let sequence = STREAMING_SEQUENCE as u64;
    let held = |expert: i32| -1 - expert;
    let is_front = |row: usize| front >> row & 1 == 1;
    let exact_chooses = |expert: i32| (0..rows).any(|row| !is_front(row) && routes[row * ku..][..ku].contains(&expert));
    // Expert 1's source as resolved, record 4; any other's none.
    let resolved = |expert: i32| if expert == 1 { 4 } else { -1 };
    // Whether a choice is computed (`resolve`'s `computes`).
    let computes = |row: usize, expert: i32| !is_front(row) || expert == 1 || exact_chooses(expert);
    let expected_sources = (0..choices)
        .map(|choice| if computes(choice / ku, routes[choice]) { resolved(routes[choice]) } else { -1 })
        .collect::<Vec<_>>();
    assert_eq!(&read_i32(sources)[..choices], &expected_sources, "{case}: sources");
    let requested = (0..choices)
        .map(|choice| {
            let expert = routes[choice];
            if expert != 1 && computes(choice / ku, expert) { expert } else { held(expert) }
        })
        .collect::<Vec<_>>();
    let file = read_i32(file);
    let slot = table.lane(sequence, 0) as usize;
    let words = (0..choices as u64)
        .map(|choice| file[slot + (constants::FILE_ENTRY(choice) + constants::FILE_CHOICE) as usize])
        .collect::<Vec<_>>();
    assert_eq!(words, requested, "{case}: request words");
    let routing_words = constants::ROUTING_WORDS(choices as u64) as usize;
    let record = (sequence % FLIGHT) as usize * routing_words;
    let routing = read_i32(routing);
    assert_eq!(&routing[record + constants::ROUTING_EXPERT(0) as usize..][..choices], routes, "{case}: routing record");
    // Every choice's source as resolved, whatever the front rows compute.
    assert_eq!(
        &routing[record + constants::ROUTING_SOURCE(choices as u64, 0) as usize..][..choices],
        &routes.iter().map(|&expert| resolved(expert)).collect::<Vec<_>>(),
        "{case}: routing record sources"
    );
    assert_eq!(routing[record + constants::RING_GUESSES as usize], front_kinds(front), "{case}: routing record's guesses' kinds");
    // Row 0, exact, always routes to an absent expert: the step requests,
    // so its landing launch lands.
    assert_eq!(read_i32(land_grid), [LANDING, 1, 1], "{case}: landing grid");
    // Rank-major, then row: every front row's choice, with its rank, row
    // and weight's word.
    let entries = (0..ku)
        .flat_map(|rank| (0..rows).map(move |row| (rank, row)))
        .filter(|&(_, row)| is_front(row))
        .map(|(rank, row)| {
            let choice = row * ku + ku - 1 - rank;
            (routes[choice], rank, row, (weights[choice].to_bits() & 0x7fff_ffff) as i32)
        })
        .collect::<Vec<_>>();
    let ring = constants::HINT_ENTRY(choices as u64) as usize;
    let mut expected = vec![0; ring];
    if front != 0 {
        expected[constants::RING_SEQUENCE as usize] = sequence as u32 as i32;
        expected[constants::RING_COUNT as usize] = entries.len() as i32;
        expected[constants::RING_GUESSES as usize] = front_kinds(front);
        for (index, &(expert, rank, row, weight)) in entries.iter().enumerate() {
            let entry = constants::HINT_ENTRY(index as u64) as usize;
            expected[entry + constants::HINT_EXPERT as usize] = expert;
            expected[entry + constants::HINT_RANK as usize] = rank as i32;
            expected[entry + constants::HINT_ROW as usize] = row as i32;
            expected[entry + constants::HINT_WEIGHT as usize] = weight;
        }
    }
    assert_eq!(read_i32(front_ring), expected, "{case}: front ring");
    let mut skipped = entries.into_iter().map(|(expert, ..)| expert).filter(|&expert| expert != 1 && !exact_chooses(expert)).collect::<Vec<_>>();
    skipped.sort_unstable();
    skipped.dedup();
    skipped
}

/// A landing sources each landed choice where the route assigned its
/// expert: the CPU's pending site names its tier record, the link's record
/// reads it in place; a failed read, or a failed step, sources none. A
/// layer the host tier places (V = S = 0), its step's high word set.
#[test]
fn portable_landing_routes_a_landed_record_to_its_side() {
    let module = crate::common::kernels();
    let (k, step) = (4usize, (1u64 << 32) + 7);
    // Choice 0 held, 1-3 absent: 1 the CPU's (site -2), 2 the link's, 3 the
    // CPU's with a failed read.
    let choices = [-1 - 10, 11, 12, 13];
    let records = [5, -1, -1, -1];
    let sites = [-1, -2, -1, -2];
    let landed = [(1, -2 - 4), (2, -2 - 6), (3, -1)];
    let failed = step | (u64::from(constants::SLOT_FAILED as u32) << 32);
    for (case, answer, expected_records, expected_sites) in [
        ("answered", step, [5, -1, -8, -1], [-1, 4, -1, -1]),
        ("a failed step", failed, [5, -1, -1, -1], [-1, -1, -1, -1]),
    ] {
        let (table, file) = file_words(k as u64, step, &choices, &landed, Some(answer));
        let [slots, width] = table.extents().map(|extent| extent as usize);
        let landing = landing_words(step as i32, 0, &[], 1);
        let mut inputs = vec![
            ints(&[constants::STEP_WORDS as usize], &step_words(step)),
            ints(&[slots, width], &file),
            ints(&[constants::SOURCE_ROWS as usize, 1, k], &magnitude_kernels::source_words(&records, &sites)),
            ints(&[constants::POLICY_WORDS as usize], &policy_words(0, 0, [0; 3])),
            ints(&[landing.len()], &landing),
        ];
        inputs.extend(DENSE_LANDING.map(|(_, dtype)| Input::Tensor(dtype, vec![0, 1, 1], vec![])));
        inputs.push(ints(&[3], &[1, 1, 1]));
        inputs.push(ints(&[0, k], &[]));
        inputs.push(floats(&[0, k], &[]));
        inputs.push(Input::Tensor(DType::BF16, vec![0, 1], vec![]));
        inputs.push(ints(&[0, 0], &[]));
        inputs.push(floats(&[0, constants::VERIFY_ROWS as usize, 1], &[]));
        let land_bindings: [(&str, DType); 7] = [
            DENSE_LANDING[0],
            DENSE_LANDING[1],
            DENSE_LANDING[2],
            DENSE_LANDING[3],
            DENSE_LANDING[4],
            DENSE_LANDING[5],
            ("A", DType::BF16),
        ];
        let outcome = interpret(&module, "routed_land", &land_bindings, inputs);
        assert_eq!(
            as_i32(input(&outcome, 2)),
            magnitude_kernels::source_words(&expected_records, &expected_sites),
            "{case}"
        );
    }
}

/// The site request writes, into its step's slot, the rows and each CPU
/// choice's (row, tier record, expert, weight bits), the count and the step
/// pair; a step with no CPU choice writes nothing.
#[test]
fn portable_site_request_writes_its_slot() {
    let module = crate::common::kernels();
    let (m, k, h) = (2usize, 2usize, 3usize);
    let q = (1u64 << 32) + 7;
    let slot = (q % FLIGHT) as usize;
    let table = SlotTable::site(FLIGHT, (m * k) as u64);
    let words = table.width() as usize;
    let rows = constants::VERIFY_ROWS as usize;
    let routes = [10, 11, 12, 13];
    let weights = [0.5f32, 0.25, 0.125, 0.75];
    let normalized = pattern(m * h, 31, 1.0);
    for (case, sites) in [("two CPU choices", [4, -1, -1, 9]), ("no CPU choice", [-1; 4])] {
        let inputs = vec![
            ints(&[constants::STEP_WORDS as usize], &step_words(q)),
            ints(&[m, k], &routes),
            ints(&[constants::SOURCE_ROWS as usize, m, k], &magnitude_kernels::source_words(&[-1; 4], &sites)),
            floats(&[m, k], &weights),
            floats(&[m, h], &normalized),
            ints(&[FLIGHT as usize, words], &vec![-9; FLIGHT as usize * words]),
            floats(&[FLIGHT as usize, rows, h], &vec![-9.0; FLIGHT as usize * rows * h]),
        ];
        let outcome = interpret(&module, "routed_site_request", &[("A", DType::F32)], inputs);
        let mut request = vec![-9; FLIGHT as usize * words];
        let mut request_rows = vec![-9.0f32; FLIGHT as usize * rows * h];
        if sites.iter().any(|&site| site >= 0) {
            let at = table.lane(q, 0);
            set_pair(&mut request, at + constants::SLOT_REQUEST, q);
            let at = at as usize;
            request[at + constants::SLOT_VIOLATED as usize] = 0;
            request[at + constants::SITE_COUNT as usize] = 2;
            for (entry, (row, record, expert, weight)) in [(0, 4, 10, 0.5f32), (1, 9, 13, 0.75)].into_iter().enumerate() {
                let entry = at + constants::SITE_ENTRY(entry as u64) as usize;
                request[entry + constants::SITE_ROW as usize] = row;
                request[entry + constants::SITE_TIER_RECORD as usize] = record;
                request[entry + constants::SITE_EXPERT as usize] = expert;
                request[entry + constants::SITE_WEIGHT_BITS as usize] = weight.to_bits() as i32;
            }
            request_rows[slot * rows * h..][..m * h].copy_from_slice(&normalized);
        }
        assert_eq!(as_i32(input(&outcome, 5)), request, "{case}: request");
        assert_eq!(
            input(&outcome, 6).into_iter().map(|value| value as f32).collect::<Vec<_>>(),
            request_rows,
            "{case}: rows"
        );
    }
}

/// The general combine adds the CPU's answer after the slot-order weighted
/// sum of the GPU's choices, only when a choice is the CPU's and its slot
/// is requested for the step and answered with it (not its failure, nor
/// another step's answer or request).
#[test]
fn portable_sited_combine_adds_an_answered_step_alone() {
    let module = crate::common::kernels();
    let (m, k, h, q) = (2usize, 2usize, 3usize, 7u64);
    let slot = (q % FLIGHT) as usize;
    let rows = constants::VERIFY_ROWS as usize;
    let base = pattern(m * h, 41, 1.0);
    let published = pattern(m * k * h, 43, 1.0);
    let weights = pattern(m * k, 47, 0.5);
    let output = pattern(FLIGHT as usize * rows * h, 53, 1.0);
    let failed = q | (u64::from(constants::SLOT_FAILED as u32) << 32);
    let table = SlotTable::site(FLIGHT, (m * k) as u64);
    for (case, sites, request, answer, added) in [
        ("answered", [-1, 4, -1, -1], q, q, true),
        ("failed", [-1, 4, -1, -1], q, failed, false),
        ("another step's answer", [-1, 4, -1, -1], q, q - 3, false),
        ("another step's request", [-1, 4, -1, -1], q - 3, q, false),
        ("no CPU choice", [-1; 4], q, q, false),
    ] {
        let mut site = vec![0; table.words() as usize];
        set_pair(&mut site, table.lane(q, 0) + constants::SLOT_REQUEST, request);
        set_pair(&mut site, table.lane(q, 0) + constants::SLOT_ANSWER, answer);
        let [slots, width] = table.extents().map(|extent| extent as usize);
        let inputs = vec![
            floats(&[m, h], &base),
            floats(&[m, k, h], &published),
            ints(&[constants::SOURCE_ROWS as usize, m, k], &magnitude_kernels::source_words(&[-1; 4], &sites)),
            floats(&[m, k], &weights),
            ints(&[constants::STEP_WORDS as usize], &step_words(q)),
            ints(&[slots, width], &site),
            floats(&[FLIGHT as usize, rows, h], &output),
        ];
        let outcome = interpret(&module, "routed_down_sited", &[("A", DType::F32), ("R", DType::F32)], inputs);
        let expected = (0..m * h)
            .map(|at| {
                let (row, column) = (at / h, at % h);
                let mut selected = 0.0f32;
                for choice in 0..k {
                    selected = weights[row * k + choice].mul_add(published[(row * k + choice) * h + column], selected);
                }
                if added {
                    selected += output[(slot * rows + row) * h + column];
                }
                (base[at] + selected).to_bits()
            })
            .collect::<Vec<_>>();
        let value = result(&outcome, 0).into_iter().map(|value| (value as f32).to_bits()).collect::<Vec<_>>();
        assert_eq!(value, expected, "{case}");
    }
}

/// Single-launch `routed_output_streamed` on CUDA matches `routed_output`
/// bit-for-bit when no choice is CPU-sited (M=1 summed and M=4 gathered), and
/// adds `site_output[slot, row, :]` identically when one or more choices are
/// CPU-sited and answered.
#[test]
fn streaming_output_streamed_matches_reference() {
    use magnitude_kernels::routed_output_streamed;
    let Some(device) = streaming_device() else {
        return;
    };
    if device.backend() != seismic::BackendName::Cuda {
        return;
    }
    let charges = seismic::Charges::tally(&device);
    let bf16 = seismic::Element::bf16();
    let (h, e, k, f, s) = (256u64, 4u64, 2u64, 128u64, 128u64);
    let q = (1u64 << 32) + 5;
    let slot = (q % FLIGHT) as usize;
    let table = SlotTable::site(FLIGHT, 4 * k);
    let sw = table.width();
    let verify_rows = constants::VERIFY_ROWS;
    let statics = &[("H", h), ("SN", 1), ("IN", 0), ("K", k), ("F", f), ("S", s)];
    let resident_kernel = declared::prepared(
        &device,
        &routed_output::native_entry_with(routed_output::Elements {
            EDW: bf16,
            SDW: bf16,
            A: bf16,
            NW: bf16,
        }),
        &specialize(statics, &[]),
    )
    .unwrap();
    let streamed_kernel = declared::prepared(
        &device,
        &routed_output_streamed::native_entry_with(routed_output_streamed::Elements {
            EDW: bf16,
            SDW: bf16,
            A: bf16,
        }),
        &specialize(statics, &[]),
    )
    .unwrap();
    let expert_down = bf16_tensor(&device, &[e, h, f], &pattern((e * h * f) as usize, 11, 0.25));
    let shared_down = bf16_tensor(&device, &[h, s], &pattern((h * s) as usize, 13, 0.25));
    let tier_down = seismic::Tensor::zeros(&charges, bf16, &[0, h, f]).unwrap();
    let operand_norm = seismic::Tensor::zeros(&charges, bf16, &[0]).unwrap();
    let step = i32_tensor(&device, &[constants::STEP_WORDS], &step_words(q));
    let mut site_output_host = vec![0.0f32; (FLIGHT * verify_rows * h) as usize];
    for row in 0..4usize {
        for col in 0..h as usize {
            site_output_host[(slot * verify_rows as usize + row) * h as usize + col] =
                ((row * 7 + col) as f32) * 0.01 - 0.5;
        }
    }
    let site_output = f32_tensor(&device, &[FLIGHT, verify_rows, h], &site_output_host);

    for m in [1u64, 4u64] {
        let residual = f32_tensor(&device, &[m, h], &pattern((m * h) as usize, 17, 1.0));
        let inject = seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[m, 0]).unwrap();
        let expert_product = bf16_tensor(&device, &[m, k, f], &pattern((m * k * f) as usize, 19, 0.5));
        let shared_product = bf16_tensor(&device, &[m, s], &pattern((m * s) as usize, 23, 0.5));
        let routes_host: Vec<i32> = (0..(m * k) as i32).map(|i| i % e as i32).collect();
        let routes = i32_tensor(&device, &[m, k], &routes_host);
        let scores = f32_tensor(&device, &[m, k], &pattern((m * k) as usize, 29, 0.5));
        let coefficient = f32_tensor(&device, &[m], &pattern(m as usize, 31, 0.5));

        for sited_any in [false, true] {
            let mut records = routes_host.clone();
            let mut sites = vec![-1i32; (m * k) as usize];
            if sited_any {
                // Mark choice 0 of row 0 as CPU-sited (GPU skips it, CPU provides site_output).
                records[0] = -1;
                sites[0] = 0;
            }
            let sources = i32_tensor(
                &device,
                &[constants::SOURCE_ROWS, m, k],
                &magnitude_kernels::source_words(&records, &sites),
            );
            let mut site_words = vec![0i32; (FLIGHT * sw) as usize];
            if sited_any {
                let at = table.lane(q, 0);
                set_pair(&mut site_words, at + constants::SLOT_REQUEST, q);
                set_pair(&mut site_words, at + constants::SLOT_ANSWER, q);
            }
            let mut site = shared_i32(&device, &[FLIGHT, sw], &site_words);

            let baseline = resident_kernel
                .call(
                    &charges,
                    routed_output::Args {
                        residual: &residual,
                        inject: &inject,
                        expert_product: &expert_product,
                        shared_product: &shared_product,
                        routes: &routes,
                        sources: &sources,
                        scores: &scores,
                        coefficient: &coefficient,
                        expert_down: &expert_down,
                        tier_down: &tier_down,
                        shared_down: &shared_down,
                        operand_norm: &operand_norm,
                        operand_epsilon: 0.0,
                    },
                )
                .unwrap();
            let got = streamed_kernel
                .call_answered(
                    &charges,
                    routed_output_streamed::Args {
                        residual: &residual,
                        inject: &inject,
                        expert_product: &expert_product,
                        shared_product: &shared_product,
                        routes: &routes,
                        sources: &sources,
                        scores: &scores,
                        coefficient: &coefficient,
                        expert_down: &expert_down,
                        tier_down: &tier_down,
                        shared_down: &shared_down,
                        step: &step,
                        site: &mut site,
                        site_output: &site_output,
                    },
                )
                .unwrap();
            let base_f32 = read_f32(&baseline.value);
            let got_f32 = read_f32(&got.value);
            for row in 0..m as usize {
                for col in 0..h as usize {
                    let idx = row * h as usize + col;
                    let expected = if sited_any {
                        base_f32[idx] + site_output_host[(slot * verify_rows as usize + row) * h as usize + col]
                    } else {
                        base_f32[idx]
                    };
                    let diff = (got_f32[idx] - expected).abs();
                    assert!(
                        diff <= 1e-5,
                        "M={m} sited={sited_any} row={row} col={col}: got {} expected {} (diff {diff})",
                        got_f32[idx],
                        expected
                    );
                }
            }
        }
    }
}

/// Set in the environment of the host a dead-host test ends.
const DEAD_HOST: &str = "MAGNITUDE_TEST_DEAD_HOST";

/// What the host prints once its waiting launch is set up, and once its
/// wait returned.
const WAITING: &str = "dead host: waiting";
const RETURNED: &str = "dead host: its wait returned";
const EXPIRED: &str = "dead host: its wait stored its expiry";
/// What the host prints once it measured its device's patience
/// ([`patience`]), then the milliseconds.
const PATIENCE: &str = "dead host: patience ms";

/// This device's patience, as its own wait records it: a landing's wait on
/// a requested slot never answered nor pulsed, from its call until it ends on
/// its still pulse, having stored its expiry (PULSE_SPINS spins at the
/// device's own cost of a spin, which is longer across a discrete device's
/// bus than on unified memory). What a test of a wait outlasting its
/// patience times itself by.
fn patience(device: &seismic::Device) -> std::time::Duration {
    let q = STREAMING_SEQUENCE as u64;
    let (table, words) = file_words(1, q, &[0], &[], None);
    let mut wait = TierLanding::new(device);
    let mut file = shared_i32(device, &table.extents(), &words);
    let mut sources = i32_tensor(device, &[constants::SOURCE_ROWS, 1, 1], &[-1; constants::SOURCE_ROWS as usize]);
    let began = std::time::Instant::now();
    wait.call(&mut file, &mut sources).unwrap();
    let patience = began.elapsed();
    assert_eq!(
        file.load_acquire_u64(4 * (table.lane(q, 0) + constants::SLOT_EXPIRED)).unwrap(),
        q,
        "an unpulsed wait returned without storing its expiry"
    );
    patience
}

/// A live host's long wait is answered, not given up: its pulse beats
/// throughout (the acquire load the wait reads it by sees each beat), so a
/// landing's wait the host answers at twice the device's patience, as a still
/// pulse's wait on this device recorded it ([`patience`]), returns the
/// answer, its choice sourced from the record the answer names, and stores
/// no expiry.
#[test]
fn a_live_hosts_long_wait_is_answered() {
    let Some(device) = streaming_device() else {
        return;
    };
    if !device.backend().parks_in_kernels() {
        return;
    }
    let q = STREAMING_SEQUENCE as u64;
    let (table, words) = file_words(1, q, &[0], &[], None);
    let mut wait = TierLanding::new(&device);
    let mut file = shared_i32(&device, &table.extents(), &words);
    let mut sources = i32_tensor(&device, &[constants::SOURCE_ROWS, 1, 1], &[-1; constants::SOURCE_ROWS as usize]);
    let late = 2 * patience(&device);
    let _pulse = pulse(&file, table);
    let slot = table.lane(q, 0);
    let answered = std::time::Instant::now();
    std::thread::scope(|scope| {
        let answerer = file.clone();
        scope.spawn(move || {
            std::thread::sleep(late);
            // Bank record 5 for choice 0, then the answer.
            answerer.store_release(4 * (slot + constants::FILE_ENTRY(0) + constants::FILE_RECORD), 5).unwrap();
            answerer.store_release(4 * (slot + constants::SLOT_ANSWER), q as u32).unwrap();
        });
        wait.call(&mut file, &mut sources).unwrap();
    });
    assert!(answered.elapsed() >= late, "the wait returned before its answer");
    assert_ne!(file.load_acquire_u64(4 * (slot + constants::SLOT_EXPIRED)).unwrap(), q, "a pulsed wait stored an expiry");
    assert_eq!(read_i32(&sources), magnitude_kernels::source_words(&[5], &[-1]), "the wait returned the answer");
}

/// [`dead_hosts_wait_ends`], the host killed (a stopped run's process tree).
#[test]
#[ignore = "kills a process mid spinning wait and watches its GPU go idle; needs the GPU to itself: run it by name"]
fn a_killed_hosts_wait_ends() {
    dead_hosts_wait_ends("kill");
}

/// [`dead_hosts_wait_ends`], the host alive but its pulse stopped: its wait
/// returns as on its failure (the give-up itself, which on CUDA the driver's
/// end of a dead host's kernel would hide).
#[test]
#[ignore = "stops a host's pulse mid spinning wait and watches the wait end; needs the GPU to itself: run it by name"]
fn a_stalled_hosts_wait_ends() {
    dead_hosts_wait_ends("stall");
}

/// [`dead_hosts_wait_ends`], the host aborting itself (the exchange's
/// watchdog, a panic).
#[test]
#[ignore = "aborts a process mid spinning wait and watches its GPU go idle; needs the GPU to itself: run it by name"]
fn an_aborted_hosts_wait_ends() {
    dead_hosts_wait_ends("abort");
}

/// A host that dies while its launch waits on a slot it never answers
/// leaves no kernel spinning: its process ends at once, but Metal does not
/// end a dead process's running kernel (its GPU stayed busy, its memory
/// held, until a reboot; NVIDIA's driver ends it within a second), so the
/// wait ends once its slot's pulse, which a live host advances every
/// PULSE_MS, has stood still for its patience, PULSE_SPINS spins at the
/// device's own cost of a spin, which the host measures first
/// ([`patience`]) and the test times itself by. The test runs itself as
/// that host (one landing's wait on a requested slot, pulsed), ends it by
/// `death` at twice that patience, and requires its GPU idle again within
/// twice its patience and the five seconds its settling is read over; it
/// needs the GPU to itself.
fn dead_hosts_wait_ends(death: &str) {
    use std::io::BufRead;
    // One host at a time: each test reads the whole GPU's business.
    static ALONE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    if std::env::var_os(DEAD_HOST).is_some() {
        dead_host(death);
    }
    let _alone = ALONE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some(device) = streaming_device() else {
        return;
    };
    if !device.backend().parks_in_kernels() {
        return;
    }
    drop(device);
    let test = match death {
        "kill" => "a_killed_hosts_wait_ends",
        "stall" => "a_stalled_hosts_wait_ends",
        _ => "an_aborted_hosts_wait_ends",
    };
    assert!(gpu_settles(std::time::Duration::from_secs(30)).is_some(), "the GPU is idle before the host");
    let mut host = std::process::Command::new(std::env::current_exe().unwrap())
        .args([test, "--exact", "--ignored", "--nocapture", "--test-threads=1"])
        .env(DEAD_HOST, death)
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let stdout = host.stdout.take().unwrap();
    let (lines, ready) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for line in std::io::BufReader::new(stdout).lines().map_while(Result::ok) {
            let _ = lines.send(line);
        }
    });
    // Whether a line of the host's holds `wanted` within `within`.
    let await_line = |wanted: &str, within: std::time::Duration| {
        let deadline = std::time::Instant::now() + within;
        while let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) {
            match ready.recv_timeout(left) {
                Ok(line) if line.contains(wanted) => return true,
                Ok(_) => {}
                Err(_) => return false,
            }
        }
        false
    };
    // The host's patience, then its wait.
    let patience = {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
        let mut measured = None;
        while let (None, Some(left)) = (measured, deadline.checked_duration_since(std::time::Instant::now())) {
            match ready.recv_timeout(left) {
                Ok(line) => {
                    measured = line.find(PATIENCE).and_then(|at| line[at + PATIENCE.len()..].split_whitespace().next()?.parse::<u64>().ok())
                }
                Err(_) => break,
            }
        }
        std::time::Duration::from_millis(measured.unwrap_or_else(|| {
            let _ = host.kill();
            panic!("the host never measured its patience: {:?}", host.wait())
        }))
    };
    if !await_line(WAITING, std::time::Duration::from_secs(60)) {
        let _ = host.kill();
        panic!("the host never began its wait: {:?}", host.wait());
    }
    // While the host pulses, its wait spins on past its patience; an
    // aborting host aborts, a stalling one stops its pulse, at twice its
    // patience after its call.
    std::thread::sleep(patience * 3 / 2);
    assert_eq!(gpu_busy(), Some(true), "the live host's wait spins on");
    match death {
        "kill" => host.kill().unwrap(),
        "stall" => {
            let within = 3 * patience;
            let returned = await_line(RETURNED, within);
            let expired = returned && await_line(EXPIRED, std::time::Duration::from_secs(1));
            host.kill().unwrap();
            assert!(returned, "the host's wait did not return within {within:?} of the point its pulse stops at");
            assert!(expired, "the host's wait returned without storing its expiry");
        }
        _ => {}
    }
    let status = host.wait().unwrap();
    let bound = 2 * patience + std::time::Duration::from_secs(5);
    let busy = gpu_settles(bound).unwrap_or_else(|| panic!("the dead host's GPU is still busy {bound:?} after it ended ({status})"));
    eprintln!("{death}: the dead host ({status}) left its GPU busy {busy:?}");
}

/// How long the GPU stayed busy before it was idle for two seconds on end,
/// within `within`; none where it never was.
fn gpu_settles(within: std::time::Duration) -> Option<std::time::Duration> {
    let began = std::time::Instant::now();
    let mut idle_since = None;
    while began.elapsed() < within {
        match gpu_busy() {
            Some(false) => {
                let since = *idle_since.get_or_insert_with(std::time::Instant::now);
                if since.elapsed() >= std::time::Duration::from_secs(2) {
                    return Some(since - began);
                }
            }
            _ => idle_since = None,
        }
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
    None
}

/// Whether the GPU runs anything, as its driver reports it: Metal's
/// accelerator's device utilization, NVIDIA's utilization; none where
/// neither reports.
fn gpu_busy() -> Option<bool> {
    let read = |program: &str, args: &[&str]| {
        std::process::Command::new(program).args(args).output().ok().map(|output| String::from_utf8_lossy(&output.stdout).into_owned())
    };
    let percent = if cfg!(target_os = "macos") {
        let report = read("ioreg", &["-r", "-d", "1", "-c", "IOAccelerator"])?;
        let at = report.find("\"Device Utilization %\"=")? + "\"Device Utilization %\"=".len();
        report[at..].split(|c: char| !c.is_ascii_digit()).next()?.parse::<u32>().ok()?
    } else {
        read("nvidia-smi", &["--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"])?.lines().next()?.trim().parse::<u32>().ok()?
    };
    Some(percent > 0)
}

/// The element bindings a dense landing's portable body runs under
/// (`ServedForm::dense` into F32): BF16 stored, F32 resident.
const DENSE_LANDING: [(&str, DType); 6] =
    [("SG", DType::BF16), ("SU", DType::BF16), ("SD", DType::BF16), ("UG", DType::F32), ("UU", DType::F32), ("UD", DType::F32)];

/// A decode layer's landing of one choice where the host tier places
/// (V = S = 0): nothing lands, the launch waits on its slot and sources,
/// one threadgroup; what the pulse's tests wait on.
struct TierLanding {
    kernel: seismic::NativeKernel<routed_land::Entry>,
    charges: seismic::Charges,
    step: seismic::Tensor,
    policy: seismic::Tensor,
    landing: seismic::Tensor,
    staging: [seismic::Tensor; 3],
    bank: [seismic::Tensor; 3],
    grid: seismic::Tensor,
    routes: seismic::Tensor,
    weights: seismic::Tensor,
    normalized: seismic::Tensor,
    site: seismic::Tensor,
    site_rows: seismic::Tensor,
}

impl TierLanding {
    fn new(device: &seismic::Device) -> Self {
        let form = ServedForm::dense(false, seismic::Element::f32(), 1, 1);
        let charges = seismic::Charges::tally(device);
        Self {
            kernel: form.land_kernel(device, 1),
            step: streaming_step(device),
            policy: shared_i32(device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]),
            landing: shared_i32(device, &[constants::LANDING_ENTRY(1)], &landing_words(STREAMING_SEQUENCE, 0, &[], 1)),
            staging: form.records(device, false, 0, |_, _| None),
            bank: form.records(device, true, 0, |_, _| None),
            grid: land_grid(device, false),
            routes: seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 1]).unwrap(),
            weights: seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, 1]).unwrap(),
            normalized: seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[0, 1]).unwrap(),
            site: seismic::Tensor::zeros(&charges, seismic::Element::i32(), &[0, 0]).unwrap(),
            site_rows: seismic::Tensor::zeros(&charges, seismic::Element::f32(), &[0, constants::VERIFY_ROWS, 1]).unwrap(),
            charges,
        }
    }

    fn call(&mut self, file: &mut seismic::Tensor, sources: &mut seismic::Tensor) -> Result<(), seismic::CallError> {
        let [gate, up, down] = self.bank.each_mut();
        self.kernel
            .call(&self.charges, routed_land::Args {
                step: &self.step,
                file,
                sources,
                policy: &self.policy,
                landing: &mut self.landing,
                staging_gate: &self.staging[0],
                staging_up: &self.staging[1],
                staging_down: &self.staging[2],
                gate,
                up,
                down,
                grid: &self.grid,
                routes: &self.routes,
                weights: &self.weights,
                normalized: &self.normalized,
                site: &mut self.site,
                site_rows: &mut self.site_rows,
            })
            .map(|_| ())
    }
}

/// The host a dead-host test ends: one landing's wait on step q's
/// requested, unanswered slot of a one-choice file table, its pulse
/// advanced every PULSE_MS as a live host's watchdog does, then nothing but
/// its `death`: the kill, its own abort at twice its device's patience
/// ([`patience`], measured first) after its call, or its pulse stopped then
/// (a stall).
fn dead_host(death: &str) -> ! {
    let device = streaming_device().unwrap();
    let measured = patience(&device);
    println!("{PATIENCE} {}", measured.as_millis());
    let late = 2 * measured;
    let q = STREAMING_SEQUENCE as u64;
    let (table, words) = file_words(1, q, &[0], &[], None);
    let mut wait = TierLanding::new(&device);
    let mut file = shared_i32(&device, &table.extents(), &words);
    let mut sources = i32_tensor(&device, &[constants::SOURCE_ROWS, 1, 1], &[-1; constants::SOURCE_ROWS as usize]);
    // A stalling host stops its pulse at twice its patience after its call;
    // any other beats until it dies.
    let beating = pulse(&file, table);
    let _beating = if death == "stall" {
        std::thread::spawn(move || {
            std::thread::sleep(late);
            drop(beating);
        });
        None
    } else {
        Some(beating)
    };
    if death == "abort" {
        std::thread::spawn(move || {
            std::thread::sleep(late);
            std::process::abort();
        });
    }
    println!("{WAITING}");
    let returned = wait.call(&mut file, &mut sources);
    println!("{RETURNED} {:?}", returned.map(|_| ()));
    // A wait that ended on its still pulse stores its step as its slot's
    // SLOT_EXPIRED, by which the live host interrupts exactly that step.
    if file.load_acquire_u64(4 * (table.lane(q, 0) + constants::SLOT_EXPIRED)).unwrap() == q {
        println!("{EXPIRED}");
    }
    loop {
        std::thread::park();
    }
}


/// The time of `routed_select_streamed` on Metal at DeepSeek V4.1 Flash's
/// decode shape: one row (M = 1) over its 5120-wide residual, a BF16 router
/// of 384 experts and BF16 norms (as its GGUF binds them), top 6 by
/// sqrt-softplus. Three launches as a step encodes them: a whole group's
/// layer whose next layer holds every expert (no leads; the resident load),
/// a whole group's layer with both leads' hints (AHEAD 2), and a streamed
/// layer with both leads, every expert absent (each choice resolved absent
/// and requested). SIMDGROUPS stays at its default 8: each launch is timed
/// as the default of its own survey, every parameter fixed, the formed
/// default its only program. It prints each one's median device seconds a
/// call and, as context, the rate at which it reads its routers.
#[test]
#[ignore = "times routed_select_streamed at V4.1's decode shape on Metal; run it by name under a timed hold"]
fn routed_select_streamed_at_deepseek_v41_decode_shape_times() {
    let Some(device) = streaming_device().filter(|device| device.backend() == seismic::BackendName::Metal) else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (h, e, k, m) = (5120u64, 384u64, 6u64, 1u64);
    let choices = m * k;
    let bf16 = seismic::Element::bf16();
    let f32 = seismic::Element::f32();
    let elements = || routed_select_streamed::Elements { NW: bf16, RNW: bf16, RW: bf16, A: bf16 };
    let entry = routed_select_streamed::native_entry_with(elements());
    let table = SlotTable::file(FLIGHT, choices);
    let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
    let words = |shape: &[u64]| shared_i32(&device, shape, &vec![0; shape.iter().product::<u64>() as usize]);
    let residual = f32_tensor(&device, &[m, h], &(0..h).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect::<Vec<_>>());
    let router = |seed: u64| {
        let values = (0..e * h).map(|i| (((i * 2654435761 + seed) % 1009) as f32 - 504.0) / 5040.0).collect::<Vec<_>>();
        bf16_tensor(&device, &[e, h], &values)
    };
    let ones = bf16_tensor(&device, &[h], &vec![1.0; h as usize]);
    let router0 = router(1);
    let map = shared_i32(&device, &[e, constants::MAP_WORDS], &map_words(&vec![(-1, 0, 0); e as usize]));
    let tier = seismic::Tensor::words(&charges, seismic::Element::i32(), &[e]).unwrap();
    (0..e).for_each(|expert| tier.store_release(expert * 4, u32::MAX).unwrap());
    let step = i32_tensor(&device, &[constants::STEP_WORDS], &step_words(STREAMING_SEQUENCE as u64));
    for (name, whole) in [("whole", 1), ("streamed", 0)] {
        let policy = shared_i32(&device, &[constants::POLICY_WORDS], &policy_words(whole, 0, [0; 3]));
        let statics = [("H", h), ("E", e), ("K", k), ("ES", 0), ("MB", 0), ("TM", e)];
        let implementation = entry.offered(&device).unwrap().unwrap();
        let statics = implementation
            .statics
            .iter()
            .fold(seismic::NativeSpecialization::new(), |specialization, name| {
                let (_, value) = statics.iter().find(|(candidate, _)| *candidate == name.as_str()).unwrap();
                specialization.with_static(name.clone(), *value)
            });
        let configuration = implementation
            .default_specialization(&statics)
            .unwrap()
            .with_param("SIMDGROUPS", 8);
        let mut routes = zeros(seismic::Element::i32(), &[m, k]);
        let mut weights = zeros(f32, &[m, k]);
        let mut file = words(&table.extents());
        let mut sources = zeros(seismic::Element::i32(), &[constants::SOURCE_ROWS, m, k]);
        let mut front = words(&[constants::HINT_ENTRY(choices)]);
        let mut routing = words(&[FLIGHT, constants::ROUTING_WORDS(choices)]);
        let mut keys = key_records(&device, e);
        let mut land_grid = words(&[3]);
        let bias = zeros(f32, &[e]);
        let media_bias = zeros(f32, &[0]);
        let media_mask = zeros(seismic::Element::i32(), &[0]);
        let expert_scale = zeros(f32, &[0]);
        let point = seismic::TuningPoint {
            label: "m1".into(),
            weight: 1.0,
            class: None,
            cost: 1.0,
            workload: seismic::WorkloadRotation::All,
            rotation: vec![routed_select_streamed::Args {
                residual: &residual,
                norm: &ones,
                router_norm: &ones,
                router: &router0,
                bias: &bias,
                media_bias: &media_bias,
                media_mask: &media_mask,
                expert_scale: &expert_scale,
                routes: &mut routes,
                weights: &mut weights,
                epsilon: 1e-6,
                score: 2,
                normalization: 1,
                normalization_epsilon: 1e-6,
                scale: 1.0,
                map: &map,
                tier: &tier,
                policy: &policy,
                sited: 0,
                step: &step,
                file: &mut file,
                front: &mut front,
                sources: &mut sources,
                routing: &mut routing,
                keys: &mut keys,
                land_grid: &mut land_grid,
                land_groups: 1,
            }],
            initialize: None,
            written: Default::default(),
        };
        let result = routed_select_streamed::native_tune_with(
            &charges,
            elements(),
            &configuration,
            vec![point],
            tuning_requirement(),
            seismic::Strategy::Survey(seismic::SurveyPlan {
                samples: 15,
                min_sample_seconds: 0.001,
                domains: Default::default(),
            }),
        )
        .unwrap();
        let [record] = &result.configurations[..] else {
            panic!("{name}: a fixed configuration surveys itself alone");
        };
        let seismic::Outcome::Measured { points, .. } = &record.outcome else {
            panic!("{name}: the default is measured");
        };
        let median = points[0].median_seconds;
        let bytes = e * h * 2;
        println!(
            "routed_select_streamed v41 m1 {name}: {:.1} us a call; {bytes} router bytes at {:.1} GB/s",
            median * 1e6,
            bytes as f64 / median / 1e9
        );
    }
}


/// Every backend's `routed_route` and `routed_select` accumulate both the RMS
/// square sum and every router dot in the CPU 8-lane reference order
/// (`((l0 + l4) + (l2 + l6)) + ((l1 + l5) + (l3 + l7))`), so ulp-sensitive
/// cancellations that flip under 1-, 2-, 4-, 16- or 32-lane reductions or a
/// different butterfly order route to the exact same experts as CPU across
/// decode GEMV (`M <= 8`), prefill GEMM (`M > 8`), partial tiles, multi-chunk
/// widths (`H = 2048, 4096`), `bf16` and `f16` activations, and `q8g32s`
/// packed router weights.
#[test]
fn route_choice_follows_the_reference_order() {
    let catalog = seismic::Devices::discover(&[]).expect("discover devices");
    let cpu = catalog
        .open_backend(seismic::BackendName::Cpu)
        .expect("cpu reference device");
    let gpus = seismic_native_tests::devices(&[
        seismic::BackendName::Cpu,
        seismic::BackendName::Metal,
        seismic::BackendName::Cuda,
        seismic::BackendName::Vulkan,
    ])
    .into_iter()
    .filter(|d| d.backend() != seismic::BackendName::Cpu)
    .collect::<Vec<_>>();
    let choices = 5usize;
    let shapes = [
        (64usize, 23usize, 1usize),
        (64, 128, 5),
        (64, 240, 9),
        (2048, 128, 1),
        (2048, 23, 33),
        (4096, 240, 1),
        (4096, 128, 9),
    ];

    for &(h, e, m) in &shapes {
        let residual_vals = vec![1.0f32; m * h];
        let mut norm_vals = vec![1.0f32; h];
        norm_vals[0] = 4096.0;
        norm_vals[4] = 4096.0;
        norm_vals[8] = 4096.0;
        let shared_vals = {
            let mut s = vec![0.0f32; h];
            s[0] = 4096.0;
            s[8] = -4096.0;
            s[16] = 1.0;
            s
        };

        let tie_lo = 2usize;
        let tie_hi = e - 3;
        let trap_16_32 = 5usize;
        let trap_1_2_4 = e / 2;
        let trap_tree = e - 7;
        let chunk_tail = h - 16;

        let mut router_vals = vec![0.0f32; e * h];
        for ex in 0..e {
            router_vals[ex * h + chunk_tail] = 0.5;
        }
        for &ex in &[tie_lo, tie_hi] {
            router_vals[ex * h + chunk_tail] = 0.0;
            router_vals[ex * h + 24] = 2.0;
        }
        router_vals[trap_16_32 * h + chunk_tail] = 0.0;
        router_vals[trap_16_32 * h] = 4096.0;
        router_vals[trap_16_32 * h + 8] = -4096.0;
        router_vals[trap_16_32 * h + 16] = 1.0;

        router_vals[trap_1_2_4 * h + chunk_tail] = 0.0;
        router_vals[trap_1_2_4 * h] = 4096.0;
        router_vals[trap_1_2_4 * h + 4] = 0.000244140625;
        router_vals[trap_1_2_4 * h + 8] = -4096.0;

        router_vals[trap_tree * h + chunk_tail] = 0.0;
        router_vals[trap_tree * h] = 4096.0;
        router_vals[trap_tree * h + 1] = 1.0;
        router_vals[trap_tree * h + 4] = -4096.0;

        let bias_vals = vec![0.0f32; e];

        for (act_dtype, act_elem) in [
            (DType::BF16, seismic::Element::bf16()),
            (DType::F16, seismic::Element::f16()),
        ] {
            for rw_bf16 in [false, true] {
                let make_router = |dev: &seismic::Device| {
                    if rw_bf16 {
                        bf16_tensor(dev, &[e as u64, h as u64], &router_vals)
                    } else {
                        f32_tensor(dev, &[e as u64, h as u64], &router_vals)
                    }
                };
                let run_route = |dev: &seismic::Device| {
                    let rw_tensor = make_router(dev);
                    let spec = specialization_on(
                        dev,
                        &route_statics(
                            &[("H", h as u64), ("E", e as u64), ("K", choices as u64)],
                            h as u64,
                            0,
                        ),
                        &route_mapping(dev, 8, 1),
                    );
                    let kernel = declared::prepared(
                        dev,
                        &routed_route::native_entry_with(routed_route::Elements {
                            NW: seismic::Element::f32(),
                            RW: rw_tensor.element(),
                            SRW: seismic::Element::f32(),
                            A: act_elem,
                        }),
                        &spec,
                    )
                    .unwrap();
                    let mut routes = i32_tensor(dev, &[m as u64, choices as u64], &vec![-1; m * choices]);
                    let mut scores = f32_tensor(dev, &[m as u64, choices as u64], &vec![-1.0; m * choices]);
                    let out = kernel
                        .call(&seismic::Charges::tally(dev), routed_route::Args {
                            residual: &f32_tensor(dev, &[m as u64, h as u64], &residual_vals),
                            norm: &f32_tensor(dev, &[h as u64], &norm_vals),
                            router: &rw_tensor,
                            shared_router: &f32_tensor(dev, &[h as u64], &shared_vals),
                            routes: &mut routes,
                            scores: &mut scores,
                            eps: 0.0,
                            normalize: 1,
                            expert_scale: &absent(dev),
                        })
                        .unwrap();
                    (
                        read_i32(&routes),
                        read_f32(&scores),
                        read_activation(&out.r0, act_dtype),
                        read_f32(&out.r1),
                    )
                };

                let run_select = |dev: &seismic::Device| {
                    let rw_tensor = make_router(dev);
                    let spec = specialization_on(
                        dev,
                        &[("H", h as u64), ("E", e as u64), ("K", choices as u64), ("ES", 0), ("MB", 0)],
                        &route_mapping(dev, 8, 1),
                    );
                    let kernel = declared::prepared(
                        dev,
                        &routed_select::native_entry_with(routed_select::Elements {
                            NW: seismic::Element::f32(),
                            RNW: seismic::Element::f32(),
                            RW: rw_tensor.element(),
                            A: act_elem,
                        }),
                        &spec,
                    )
                    .unwrap();
                    let mut routes = i32_tensor(dev, &[m as u64, choices as u64], &vec![-1; m * choices]);
                    let mut weights = f32_tensor(dev, &[m as u64, choices as u64], &vec![-1.0; m * choices]);
                    let norm = f32_tensor(dev, &[h as u64], &norm_vals);
                    let out = kernel
                        .call(&seismic::Charges::tally(dev), routed_select::Args {
                            residual: &f32_tensor(dev, &[m as u64, h as u64], &residual_vals),
                            norm: &norm,
                            router_norm: &norm,
                            router: &rw_tensor,
                            bias: &f32_tensor(dev, &[e as u64], &bias_vals),
                            media_bias: &absent(dev),
                            media_mask: &i32_tensor(dev, &[0], &[]),
                            expert_scale: &absent(dev),
                            routes: &mut routes,
                            weights: &mut weights,
                            epsilon: 0.0,
                            score: 0,
                            normalization: 1,
                            normalization_epsilon: 1e-6,
                            scale: 1.0,
                        })
                        .unwrap();
                    (
                        read_i32(&routes),
                        read_f32(&weights),
                        read_activation(&out.value, act_dtype),
                    )
                };

                let cpu_route = run_route(&cpu);
                let mut expected_set = [
                    tie_lo as i32,
                    tie_hi as i32,
                    trap_16_32 as i32,
                    trap_1_2_4 as i32,
                    trap_tree as i32,
                ];
                expected_set.sort_unstable();
                for r in 0..m {
                    let mut got = cpu_route.0[r * choices..(r + 1) * choices].to_vec();
                    got.sort_unstable();
                    assert_eq!(got, expected_set, "cpu reference winners H={h} E={e} M={m} {act_dtype:?} bf16_rw={rw_bf16}");
                    assert!((cpu_route.3[r] - 1.0 / (1.0 + (-1.0f32).exp())).abs() < 1e-6);
                }

                let cpu_select = run_select(&cpu);
                for r in 0..m {
                    let mut got = cpu_select.0[r * choices..(r + 1) * choices].to_vec();
                    got.sort_unstable();
                    assert_eq!(got, expected_set, "cpu select winners H={h} E={e} M={m} {act_dtype:?} bf16_rw={rw_bf16}");
                }

                for gpu in &gpus {
                    let label = format!("{:?} H={h} E={e} M={m} A={act_dtype:?} bf16_rw={rw_bf16}", gpu.backend());
                    let gpu_route = run_route(gpu);
                    assert_eq!(gpu_route.0, cpu_route.0, "{label} routed_route routes");
                    assert_near(&format!("{label} routed_route scores"), &gpu_route.1, &cpu_route.1, 1e-6, 1e-6);
                    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&gpu_route.2), bits(&cpu_route.2), "{label} routed_route normalized bits");
                    assert_near(&format!("{label} routed_route shared gate"), &gpu_route.3, &cpu_route.3, 1e-6, 1e-6);

                    let gpu_select = run_select(gpu);
                    assert_eq!(gpu_select.0, cpu_select.0, "{label} routed_select routes");
                    assert_near(&format!("{label} routed_select weights"), &gpu_select.1, &cpu_select.1, 1e-6, 1e-6);
                    assert_eq!(bits(&gpu_select.2), bits(&cpu_select.2), "{label} routed_select normalized bits");
                }
            }
        }

        let seed = (h * 31 + e * 17 + m) as u32;
        let patterned_res = pattern(m * h, seed ^ 0x5a5a, 0.75);
        let patterned_norm = (0..h).map(|c| 0.75 + 0.5 * ((c % 13) as f32 / 13.0)).collect::<Vec<_>>();
        let patterned_shared = pattern(h, seed ^ 0x1234, 0.25);
        let (cpu_packed, _) = packed_weight(&cpu, "q8g32s", &[e as u64, h as u64], seed);
        let cpu_q8_kernel = declared::prepared(
            &cpu,
            &routed_route::native_entry_with(routed_route::Elements {
                NW: seismic::Element::f32(),
                RW: cpu_packed.element(),
                SRW: seismic::Element::f32(),
                A: seismic::Element::bf16(),
            }),
            &specialization_on(
                &cpu,
                &route_statics(&[("H", h as u64), ("E", e as u64), ("K", choices as u64)], h as u64, 0),
                &[],
            ),
        )
        .unwrap();
        let mut cpu_q8_routes = i32_tensor(&cpu, &[m as u64, choices as u64], &vec![-1; m * choices]);
        let mut cpu_q8_scores = f32_tensor(&cpu, &[m as u64, choices as u64], &vec![-1.0; m * choices]);
        let cpu_q8_out = cpu_q8_kernel
            .call(&seismic::Charges::tally(&cpu), routed_route::Args {
                residual: &f32_tensor(&cpu, &[m as u64, h as u64], &patterned_res),
                norm: &f32_tensor(&cpu, &[h as u64], &patterned_norm),
                router: &cpu_packed,
                shared_router: &f32_tensor(&cpu, &[h as u64], &patterned_shared),
                routes: &mut cpu_q8_routes,
                scores: &mut cpu_q8_scores,
                eps: 1e-6,
                normalize: 1,
                expert_scale: &absent(&cpu),
            })
            .unwrap();
        let expected_q8_routes = read_i32(&cpu_q8_routes);
        let expected_q8_scores = read_f32(&cpu_q8_scores);
        let expected_q8_gate = read_f32(&cpu_q8_out.r1);

        for gpu in &gpus {
            let label = format!("{:?} q8g32s H={h} E={e} M={m}", gpu.backend());
            let (gpu_packed, _) = packed_weight(gpu, "q8g32s", &[e as u64, h as u64], seed);
            let gpu_q8_kernel = declared::prepared(
                gpu,
                &routed_route::native_entry_with(routed_route::Elements {
                    NW: seismic::Element::f32(),
                    RW: gpu_packed.element(),
                    SRW: seismic::Element::f32(),
                    A: seismic::Element::bf16(),
                }),
                &specialization_on(
                    gpu,
                    &route_statics(&[("H", h as u64), ("E", e as u64), ("K", choices as u64)], h as u64, 0),
                    &route_mapping(gpu, 8, 1),
                ),
            )
            .unwrap();
            let mut gpu_q8_routes = i32_tensor(gpu, &[m as u64, choices as u64], &vec![-1; m * choices]);
            let mut gpu_q8_scores = f32_tensor(gpu, &[m as u64, choices as u64], &vec![-1.0; m * choices]);
            let gpu_q8_out = gpu_q8_kernel
                .call(&seismic::Charges::tally(gpu), routed_route::Args {
                    residual: &f32_tensor(gpu, &[m as u64, h as u64], &patterned_res),
                    norm: &f32_tensor(gpu, &[h as u64], &patterned_norm),
                    router: &gpu_packed,
                    shared_router: &f32_tensor(gpu, &[h as u64], &patterned_shared),
                    routes: &mut gpu_q8_routes,
                    scores: &mut gpu_q8_scores,
                    eps: 1e-6,
                    normalize: 1,
                    expert_scale: &absent(gpu),
                })
                .unwrap();
            assert_eq!(read_i32(&gpu_q8_routes), expected_q8_routes, "{label} routes");
            assert_near(&format!("{label} scores"), &read_f32(&gpu_q8_scores), &expected_q8_scores, 1e-5, 1e-5);
            assert_near(&format!("{label} gate"), &read_f32(&gpu_q8_out.r1), &expected_q8_gate, 1e-5, 1e-5);
        }
    }
}

/// Metal's routed `INT8` and `DOWN_INT8` admit partial 256/512-column shapes
/// (`H = 320`, `F = 640`, multiples of 32) for both Q4_K and Q8_0 experts.
#[test]
fn metal_routed_experts_int8_partial_k_block_admitted() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Metal)
    else {
        return;
    };
    if !device.forms_tensor_operations() {
        return;
    }
    let (h, f, e) = (320u64, 640u64, 2u64);
    for repr in ["q4k", "q8g32s", "q2g64", "q4g32s", "iq4g32s", "mxfp4g32"] {
        let (gate, _) = packed_weight(&device, repr, &[e, f, h], 211);
        let (up, _) = packed_weight(&device, repr, &[e, f, h], 212);
        let (down, _) = packed_weight(&device, repr, &[e, h, f], 213);
        let entry = routed_experts::native_entry_with(routed_experts::Elements {
            A: seismic::Element::bf16(),
            EGW: gate.element(),
            EUW: up.element(),
            EDW: down.element(),
        });
        let statics = [("H", h), ("F", f), ("T", 32), ("GS", 0), ("US", 0), ("LB", 0), ("CD", 1)];
        for (label, params) in [
            ("INT8", &[("TALL", 1u64), ("INT8", 1)][..]),
            ("DOWN_INT8", &[("DOWN_TALL", 1u64), ("DOWN_INT8", 1)][..]),
            (
                "INT8+DOWN_INT8",
                &[("TALL", 1u64), ("INT8", 1), ("DOWN_TALL", 1), ("DOWN_INT8", 1)][..],
            ),
        ] {
            let prepared = declared::prepared(
                &device,
                &entry,
                &specialization_on(&device, &statics, params),
            );
            assert!(
                prepared.is_ok(),
                "routed_experts {label} must admit {repr} at H={h}, F={f}: {:?}",
                prepared.err()
            );
        }
    }
}

/// Verifies production qualification and admission (`routed_experts::native_tune_with`)
/// for CUDA `q2g64` `K64` (`[0, 1]`) on an inter-half contrast fixture:
/// - Under `q2g64`'s production `weight_noise` requirement, production admits
///   both `K64=0` and `K64=1`.
/// - Under the stricter BF16-floor `tuning_requirement()` (`weight_noise: None`),
///   production rejects `K64=1` via `Exclusion::Validation`, admits `K64=0`
///   (retaining 32-wide INT8), and never selects `K64=1`.
#[test]
fn cuda_routed_experts_q2g64_k64_fold_outlier_half_matches_reference() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Cuda)
    else {
        return;
    };
    let (h, f, e, k, m) = (256usize, 128usize, 4usize, 2usize, 33usize);
    let blocks = (m * k + e * 31) / 32;
    let charges = seismic::Charges::tally(&device);
    let values: Vec<f32> = (0..m * h)
        .map(|i| {
            let col = i % h;
            let base = (((i.wrapping_mul(2654435761) >> 16) as i16) as f32) / 32768.0;
            if col % 64 < 32 {
                base * 0.5
            } else {
                base * 2.0
            }
        })
        .collect();
    let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &values);
    let routes: Vec<i32> = (0..m * k)
        .map(|i| ((i / k + (i % k) * 3) % e) as i32)
        .collect();
    let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![0i32; shape.iter().product::<u64>() as usize]);
    let first = i32_tensor(&device, &[1], &[0]);
    let grouped = i32_tensor(&device, &[1], &[m as i32]);
    let mut order = fill(&[blocks as u64, 32]);
    let mut inverse = fill(&[m as u64, k as u64]);
    let mut table = fill(&[blocks as u64]);
    let mut used = fill(&[1]);
    declared::prepared(
        &device,
        &routed_group::native_entry(),
        &default_group_specialization(&device, e as u64, k as u64),
    )
    .unwrap()
    .call(
        &charges,
        routed_group::Args {
            first: &first,
            rows: &grouped,
            routes: &i32_tensor(&device, &[m as u64, k as u64], &routes),
            counts: &mut fill(&[e as u64]),
            order: &mut order,
            inverse: &mut inverse,
            blocks: &mut table,
            used: &mut used,
        },
    )
    .unwrap();
    let map = absent_map(&device);
    let step = absent_step(&device);
    let no_scale = seismic::Tensor::from_host(&charges, seismic::Element::f32(), &[0], &[]).unwrap();
    let glu_limit = no_limit(&device);
    let chunk_div = no_chunk_div(&device);

    let (gate, _) = packed_weight(&device, "q2g64", &[e as u64, f as u64, h as u64], 511);
    let (up, _) = packed_weight(&device, "q2g64", &[e as u64, f as u64, h as u64], 512);
    let (down, _) = packed_weight(&device, "q2g64", &[e as u64, h as u64, f as u64], 513);
    // Pin non-(INT8, K64) parameters so production Search qualifies exactly
    // the reference (INT8=0, K64=0), 32-wide INT8 (INT8=1, K64=0), and
    // 64-wide INT8 (INT8=1, K64=1).
    let configuration = specialize(
        &[
            ("H", h as u64),
            ("F", f as u64),
            ("GS", 0),
            ("US", 0),
            ("LB", 0),
            ("CD", 1),
        ],
        &[("OPERAND", 0), ("BM", 64), ("DOWN_BM", 64)],
    );
    let q2g64_requirement = seismic::NumericalRequirement::FidelityMargin {
        margin_bits: seismic::MARGIN_BITS,
        activation: Some(seismic::DType::BF16),
        weight_noise: registry::representation_info(
            registry::representation("q2g64").expect("q2g64 representation"),
        )
        .relative_rounding_noise(),
    };
    let qualify = |label: &str, requirement: seismic::NumericalRequirement| -> seismic::TuningResult {
        routed_experts::native_tune_with(
            &charges,
            routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            },
            &configuration,
            vec![seismic::TuningPoint {
                label: label.into(),
                weight: 1.0,
                class: None,
                cost: 1.0,
                workload: seismic::WorkloadRotation::All,
                rotation: vec![routed_experts::Args {
                    first: &first,
                    rows: &grouped,
                    normalized: &norm_t,
                    order: &order,
                    blocks: &table,
                    used: &used,
                    expert_gate: &gate,
                    expert_up: &up,
                    expert_down: &down,
                    map: &map,
                    step: &step,
                    records_gate: &gate,
                    records_up: &up,
                    records_down: &down,
                    gate_scale: &no_scale,
                    up_scale: &no_scale,
                    activation: 0,
                    glu_limit: &glu_limit,
                    chunk_div: &chunk_div,
                }],
                initialize: None,
                written: Default::default(),
            }],
            requirement,
            seismic::Strategy::Search(seismic::SearchPlan {
                allowance: std::time::Duration::from_secs(30),
                settings: seismic::SearchSettings { error_rate: 0.05 },
                min_sample_seconds: 0.0001,
                start: Vec::new(),
            }),
        )
        .unwrap()
    };
    fn outcome_for(result: &seismic::TuningResult, int8: u64, k64: u64) -> &seismic::Outcome {
        &result
            .configurations
            .iter()
            .find(|r| {
                r.configuration.params.get("INT8") == Some(&int8)
                    && r.configuration.params.get("K64") == Some(&k64)
            })
            .unwrap_or_else(|| panic!("missing configuration (INT8={int8}, K64={k64})"))
            .outcome
    }

    // 1. Production q2g64 requirement: production admits both K64=0 and K64=1.
    let q2g64_res = qualify("q2g64_admitted", q2g64_requirement);
    assert!(
        matches!(outcome_for(&q2g64_res, 1, 0), seismic::Outcome::Measured { .. }),
        "q2g64 requirement must admit K64=0, got {:?}",
        outcome_for(&q2g64_res, 1, 0)
    );
    assert!(
        matches!(outcome_for(&q2g64_res, 1, 1), seismic::Outcome::Measured { .. }),
        "q2g64 requirement must admit K64=1, got {:?}",
        outcome_for(&q2g64_res, 1, 1)
    );

    // 2. Stricter BF16-floor requirement: production rejects K64=1 via
    // Exclusion::Validation, admits K64=0 (32-wide INT8 retention), and never
    // selects K64=1.
    let strict_res = qualify("strict_bf16_floor", tuning_requirement());
    assert!(
        matches!(outcome_for(&strict_res, 1, 0), seismic::Outcome::Measured { .. }),
        "strict BF16-floor requirement must admit 32-wide INT8 (K64=0), got {:?}",
        outcome_for(&strict_res, 1, 0)
    );
    assert!(
        matches!(
            outcome_for(&strict_res, 1, 1),
            seismic::Outcome::Excluded(seismic::Exclusion::Validation { .. })
        ),
        "strict BF16-floor requirement must reject 64-wide INT8 (K64=1) via Validation, got {:?}",
        outcome_for(&strict_res, 1, 1)
    );
    assert_eq!(
        strict_res.overall.params.get("K64").copied(),
        Some(0),
        "production qualification must never select rejected K64=1 (selected {:?})",
        strict_res.overall.params
    );
}

/// Verifies Metal 4 NAX INT8 `routed_experts` parity and speed for direct-scale
/// weight formats (`q2g64`, `q4g32s`, `iq4g32s`, `mxfp4g32`) at Qwen3.8 shape
/// (`H=2560, F=640`) including underfilled expert blocks (`M=97`, `K=4`, `E=8`).
#[test]
fn metal_routed_experts_int8_direct_formats_match_reference() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == seismic::BackendName::Metal)
    else {
        return;
    };
    let (h, f, e, k, m) = (2560usize, 640usize, 8usize, 4usize, 97usize);
    let blocks = (m * k + e * 31) / 32;
    let charges = seismic::Charges::tally(&device);
    let normalized: Vec<f32> = (0..m * h)
        .map(|i| (((i.wrapping_mul(2654435761) >> 16) as i16) as f32) / 32768.0)
        .collect();
    // Non-uniform expert distribution with underfilled blocks.
    let routes: Vec<i32> = (0..m * k)
        .map(|i| ((i / k + (i % k) * 3) % e) as i32)
        .collect();
    let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![0i32; shape.iter().product::<u64>() as usize]);
    let first = i32_tensor(&device, &[1], &[0]);
    let grouped = i32_tensor(&device, &[1], &[m as i32]);
    let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &normalized);
    let mut order = fill(&[blocks as u64, 32]);
    let mut inverse = fill(&[m as u64, k as u64]);
    let mut table = fill(&[blocks as u64]);
    let mut used = fill(&[1]);
    declared::prepared(&device, &routed_group::native_entry(), &default_group_specialization(&device, e as u64, k as u64))
        .unwrap()
        .call(
            &charges,
            routed_group::Args {
                first: &first,
                rows: &grouped,
                routes: &i32_tensor(&device, &[m as u64, k as u64], &routes),
                counts: &mut fill(&[e as u64]),
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut table,
                used: &mut used,
            },
        )
        .unwrap();
    let map = absent_map(&device);
    let step = absent_step(&device);
    let no_scale = seismic::Tensor::from_host(&charges, seismic::Element::f32(), &[0], &[]).unwrap();
    let glu_limit = no_limit(&device);
    let chunk_div = no_chunk_div(&device);
    let inv = read_i32(&inverse);

    for repr in ["q2g64", "q4g32s", "iq4g32s", "mxfp4g32"] {
        let (gate, _) = packed_weight(&device, repr, &[e as u64, f as u64, h as u64], 311);
        let (up, _) = packed_weight(&device, repr, &[e as u64, f as u64, h as u64], 312);
        let (down, _) = packed_weight(&device, repr, &[e as u64, h as u64, f as u64], 313);
        let entry = routed_experts::native_entry_with(routed_experts::Elements {
            A: seismic::Element::bf16(),
            EGW: gate.element(),
            EUW: up.element(),
            EDW: down.element(),
        });
        let statics = [
            ("H", h as u64),
            ("F", f as u64),
            ("T", 32),
            ("GS", 0),
            ("US", 0),
            ("LB", 0),
            ("CD", 1),
        ];
        let run = |params: &[(&'static str, u64)], check_default: bool| -> (Vec<f32>, f64) {
            let spec = specialization_on(&device, &statics, params);
            let kernel = declared::prepared(&device, &entry, &spec).unwrap();
            if check_default {
                let resolved = kernel.specialization();
                if device.forms_tensor_operations() {
                    assert_eq!(resolved.param("TALL"), Some(1), "{repr}: expected default TALL=1 on Metal 4 NAX");
                    assert_eq!(resolved.param("INT8"), Some(1), "{repr}: expected default INT8=1 on Metal 4 NAX");
                    assert_eq!(resolved.param("DOWN_TALL"), Some(1), "{repr}: expected default DOWN_TALL=1 on Metal 4 NAX");
                    assert_eq!(resolved.param("DOWN_INT8"), Some(1), "{repr}: expected default DOWN_INT8=1 on Metal 4 NAX");
                    assert_eq!(resolved.param("TILE_M"), Some(32), "{repr}: expected default TILE_M=32 on Metal 4 NAX");
                    assert_eq!(resolved.param("TILE_N"), Some(128), "{repr}: expected default TILE_N=128 on Metal 4 NAX");
                } else {
                    assert_eq!(resolved.param("INT8"), Some(0), "{repr}: non-NAX Metal 3 must keep INT8=0");
                    assert_eq!(resolved.param("DOWN_INT8"), Some(0), "{repr}: non-NAX Metal 3 must keep DOWN_INT8=0");
                }
            }
            let call = || {
                kernel
                    .call(
                        &charges,
                        routed_experts::Args {
                            first: &first,
                            rows: &grouped,
                            normalized: &norm_t,
                            order: &order,
                            blocks: &table,
                            used: &used,
                            expert_gate: &gate,
                            expert_up: &up,
                            expert_down: &down,
                            map: &map,
                            step: &step,
                            records_gate: &gate,
                            records_up: &up,
                            records_down: &down,
                            gate_scale: &no_scale,
                            up_scale: &no_scale,
                            activation: 0,
                            glu_limit: &glu_limit,
                            chunk_div: &chunk_div,
                        },
                    )
                    .unwrap()
                    .value
            };
            let out = call();
            let t0 = std::time::Instant::now();
            for _ in 0..5 {
                let _ = call();
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let raw = read_bf16(&out);
            let ordered: Vec<f32> = inv
                .iter()
                .flat_map(|&pos| raw[pos as usize * h..(pos as usize + 1) * h].iter().copied())
                .collect();
            (ordered, ms)
        };
        let (ref_vals, ref_ms) = run(&[("TALL", 0), ("INT8", 0), ("DOWN_TALL", 0), ("DOWN_INT8", 0)], false);
        let (int8_vals, int8_ms) = run(&[], true);
        let scale: f64 = ref_vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        let err: f64 = ref_vals
            .iter()
            .zip(&int8_vals)
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum();
        let rel_rms = (err / scale).sqrt();
        eprintln!(
            "metal_routed_experts_int8 {repr}: rel_rms={rel_rms:.4e} ref_ms={ref_ms:.3} default_int8_ms={int8_ms:.3} speedup={:.2}x",
            ref_ms / int8_ms
        );
        assert!(
            rel_rms < 0.025,
            "metal_routed_experts_int8 {repr} rel_rms={rel_rms:.4e} exceeded 0.025"
        );
    }
}

/// Boundary test (`astra` `mpppad` #3 & #4):
/// Splitting `routed_down_project` across `DecodeHits` (`mode=1`, VRAM hits
/// from `front_sources`, zeroing misses) and `DecodeBack` (`mode=2`, misses
/// from disjoint `back_sources`, preserving VRAM hits and CPU-sited zeros)
/// followed by ONE final `routed_down_sited` join MUST be bit-exact with the
/// unsplit `Whole` (`mode=0` + `routed_down_sited`) output across:
/// 1. Mixed VRAM hits + landed misses + tier-fallback misses + CPU-sited choices
/// 2. Repeated expert across multiple rows (`M = 3, K = 4`)
/// 3. All-hit / empty-DMA (final join still executes!)
/// 4. Partial final rows & non-4-aligned hidden width (`H = 10`, scalar tail + JOIN4)
#[test]
fn routed_down_project_and_sited_join_split_bit_exact_with_whole_boundary_cases() {
    let module = crate::common::kernels();
    let (m, h, e, k, f, tr) = (3usize, 10usize, 5usize, 4usize, 4usize, 3usize);
    let product: Vec<f32> = (0..m * k * f).map(|i| ((i as f32) * 0.37 - 1.5).sin()).collect();
    // Repeated experts across rows 0, 1, 2 (expert 1 and expert 2 repeated across rows).
    let routes: Vec<i32> = vec![
        0, 1, 2, 3, // row 0
        1, 2, 1, 0, // row 1 (expert 1 repeated twice!)
        2, 4, 1, 0, // row 2 (partial/final row)
    ];
    let weights: Vec<f32> = (0..m * k).map(|i| 0.1 + 0.07 * (i as f32)).collect();
    let base: Vec<f32> = (0..m * h).map(|i| ((i as f32) * 0.13 + 0.25).cos()).collect();
    let expert_down: Vec<f32> = (0..e * h * f).map(|i| ((i as f32) * 0.19 + 0.5).cos()).collect();
    let tier_down: Vec<f32> = (0..tr * h * f).map(|i| ((i as f32) * 0.29 - 0.7).sin()).collect();

    let flight = 2usize;
    let sw = 8usize;
    let seq = 1u64;
    let mut step = vec![0i32; magnitude_kernels::constants::STEP_WORDS as usize];
    step[magnitude_kernels::constants::STEP_LOW as usize] = seq as u32 as i32;
    step[magnitude_kernels::constants::STEP_HIGH as usize] = (seq >> 32) as u32 as i32;
    let mut site = vec![0i32; flight * sw];
    let slot = (seq as usize) % flight;
    // Mark site slot requested and answered with matching sequence for CPU-sited rows.
    let req = slot * sw + (magnitude_kernels::constants::SLOT_REQUEST as usize);
    let ans = slot * sw + (magnitude_kernels::constants::SLOT_ANSWER as usize);
    site[req] = seq as u32 as i32;
    site[req + 1] = (seq >> 32) as u32 as i32;
    site[ans] = seq as u32 as i32;
    site[ans + 1] = (seq >> 32) as u32 as i32;
    let verify_rows = magnitude_kernels::constants::VERIFY_ROWS as usize;
    let mut site_output = vec![0.0f32; flight * verify_rows * h];
    for r in 0..m {
        for c in 0..h {
            site_output[(slot * verify_rows + r) * h + c] = 0.05 * ((r * h + c + 1) as f32);
        }
    }

    let p = m * k;
    let routing_words = magnitude_kernels::constants::ROUTING_WORDS(p as u64) as usize;
    let routing_all_present = vec![0i32; flight * routing_words];
    let run_project = |sources: &[i32], routing: &[i32], mode: i32, published: &[f32]| -> Vec<f32> {
        let outcome = interpret(
            module,
            "routed_down_project",
            &[("A", DType::F32), ("EDW", DType::F32)],
            vec![
                floats(&[m, k, f], &product),
                ints(&[m, k], &routes),
                ints(&[2, m, k], sources),
                floats(&[e, h, f], &expert_down),
                floats(&[tr, h, f], &tier_down),
                ints(&[flight, routing_words], routing),
                ints(&[step.len()], &step),
                Input::I32(mode),
                floats(&[m, k, h], published),
            ],
        );
        input(&outcome, 8).into_iter().map(|v| v as f32).collect()
    };

    let run_join = |published: &[f32], sources: &[i32]| -> Vec<f32> {
        let outcome = interpret(
            module,
            "routed_down_sited",
            &[("A", DType::F32), ("R", DType::F32)],
            vec![
                floats(&[m, h], &base),
                floats(&[m, k, h], published),
                ints(&[2, m, k], sources),
                floats(&[m, k], &weights),
                ints(&[step.len()], &step),
                ints(&[flight, sw], &site),
                floats(&[flight, verify_rows, h], &site_output),
            ],
        );
        result(&outcome, 0).into_iter().map(|v| v as f32).collect()
    };

    // Case A: Mixed VRAM hits + landed misses (including repeated expert across rows)
    // + tier-fallback overflow miss + CPU-sited choice on row 0 and row 2.
    let mixed_front: Vec<i32> = vec![
        // SOURCE_RECORD:
        0, -2, -3, -1, // row 0: hit 0, miss tr=0, overflow tr=1, CPU-sited
        -2, 1, -2, 0,  // row 1: miss tr=0 (repeated!), hit 1, miss tr=0, hit 0
        1, -1, -2, 0,  // row 2: hit 1, CPU-sited, miss tr=0, hit 0
        // SOURCE_SITE:
        -1, -1, -1, 0,
        -1, -1, -1, -1,
        -1, 1, -1, -1,
    ];
    let mixed_back: Vec<i32> = vec![
        // SOURCE_RECORD (VRAM hits masked to -1; tr=0 landed at slot 4; tr=1 stays overflow -3):
        -1, 4, -3, -1,
        4, -1, 4, -1,
        -1, -1, 4, -1,
        // SOURCE_SITE (preserved identically for final join):
        -1, -1, -1, 0,
        -1, -1, -1, -1,
        -1, 1, -1, -1,
    ];
    let mixed_whole: Vec<i32> = vec![
        // SOURCE_RECORD:
        0, 4, -3, -1,
        4, 1, 4, 0,
        1, -1, 4, 0,
        // SOURCE_SITE:
        -1, -1, -1, 0,
        -1, -1, -1, -1,
        -1, 1, -1, -1,
    ];

    // Case B: All-hit / empty-DMA across all 3 rows (`back_sources` is all -1).
    let all_hit_front: Vec<i32> = vec![
        0, 1, 2, 3,
        1, 2, 1, 0,
        2, 4, 1, 0,
        -1, -1, -1, -1,
        -1, -1, -1, -1,
        -1, -1, -1, -1,
    ];
    let all_hit_back: Vec<i32> = vec![
        -1, -1, -1, -1,
        -1, -1, -1, -1,
        -1, -1, -1, -1,
        -1, -1, -1, -1,
        -1, -1, -1, -1,
        -1, -1, -1, -1,
    ];

    let sentinel = vec![99.5f32; m * k * h];
    for (label, front, back, whole) in [
        ("mixed_hits_repeated_misses_overflow_cpu_partial_row", &mixed_front, &mixed_back, &mixed_whole),
        ("all_hit_empty_dma", &all_hit_front, &all_hit_back, &all_hit_front),
    ] {
        let whole_pub = run_project(whole, &routing_all_present, 0, &sentinel);
        let hits_pub = run_project(front, &routing_all_present, 1, &sentinel);
        let split_pub = run_project(back, &routing_all_present, 2, &hits_pub);
        assert_eq!(
            split_pub.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            whole_pub.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label}: published cells must be bit-exact between Split and Whole"
        );
        let whole_out = run_join(&whole_pub, whole);
        let split_out = run_join(&split_pub, back);
        assert_eq!(
            split_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            whole_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "{label}: final routed_down_sited join must be bit-exact between Split and Whole"
        );
    }

    // Case C (`RunStage::Whole` UMA layer-local overlap):
    // Early `mode=0` over route-time sources (hits + absent=-1), then late
    // `mode=3` over settled sources (hits + landed misses), with `routing`
    // recording which choices were absent (-1) at route time. Must be bit-exact
    // with single-pass `mode=0`, and `routed_down_sited` with empty site ports
    // (`FLIGHT=0, SW=0`) must match.
    let uma_early: Vec<i32> = vec![
        // SOURCE_RECORD (hits present, misses absent=-1):
        0, -1, -1, -1,
        -1, 1, -1, 0,
        1, -1, -1, 0,
        // SOURCE_SITE (all -1 on UMA):
        -1, -1, -1, -1,
        -1, -1, -1, -1,
        -1, -1, -1, -1,
    ];
    let uma_settled: Vec<i32> = vec![
        // SOURCE_RECORD (misses landed at slot 4 and slot 2, one failed=-1):
        0, 4, 2, -1,
        4, 1, 4, 0,
        1, -1, 4, 0,
        // SOURCE_SITE (all -1 on UMA):
        -1, -1, -1, -1,
        -1, -1, -1, -1,
        -1, -1, -1, -1,
    ];
    let mut routing_uma = vec![0i32; flight * routing_words];
    for c in 0..p {
        let word = slot * routing_words + (magnitude_kernels::constants::ROUTING_SOURCE(p as u64, c as u64) as usize);
        routing_uma[word] = uma_early[c];
    }
    let uma_whole_pub = run_project(&uma_settled, &routing_uma, 0, &sentinel);
    let uma_early_pub = run_project(&uma_early, &routing_uma, 0, &sentinel);
    let uma_split_pub = run_project(&uma_settled, &routing_uma, 3, &uma_early_pub);
    assert_eq!(
        uma_split_pub.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        uma_whole_pub.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "uma_whole_mode0_plus_mode3: published cells must be bit-exact with single-pass mode=0"
    );
    let uma_whole_out = run_join(&uma_whole_pub, &uma_settled);
    let uma_empty_site_out: Vec<f32> = {
        let outcome = interpret(
            module,
            "routed_down_sited",
            &[("A", DType::F32), ("R", DType::F32)],
            vec![
                floats(&[m, h], &base),
                floats(&[m, k, h], &uma_split_pub),
                ints(&[2, m, k], &uma_settled),
                floats(&[m, k], &weights),
                ints(&[step.len()], &step),
                ints(&[0, 0], &[]),
                floats(&[0, verify_rows, h], &[]),
            ],
        );
        result(&outcome, 0).into_iter().map(|v| v as f32).collect()
    };
    assert_eq!(
        uma_empty_site_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        uma_whole_out.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "uma_empty_site_join: FLIGHT=0, SW=0 routed_down_sited must be bit-exact"
    );
}

/// 2x2 prefill diagnostic for `routed_experts` at Inkling 2 Mini shape
/// (`E=128, K=8, H=2304, F=1152, M in {1024, 4096}`):
///   weight repr  in {nvfp4g16, bf16}
///   input layout in {indexed (real routed order), expert-contiguous (pre-gathered [B*T, H])}
/// Times every launch (`grids`, `stage`, `expand`, `quantize`, `down`) separately
/// via `device.trace_submissions(TraceDetail::Launches)` and verifies exact
/// parity between `indexed` and `expert-contiguous` outputs for each repr.
#[test]
#[ignore]
fn routed_experts_prefill_2x2_diagnostic() {
    const E_DIAG: usize = 128;
    const K_DIAG: usize = 8;
    const H_DIAG: usize = 2304;
    const F_DIAG: usize = 1152;
    const T_DIAG: usize = 32;

    for device in seismic_native_tests::every_device() {
        if device.backend() == seismic::BackendName::Cpu {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let layout = resident_layout(&device);
        let nvfp4_id = registry::storage("nvfp4g16", layout).expect("nvfp4g16 storage");
        let nvfp4_el = seismic::Element::named(registry::representation_info(nvfp4_id).name).unwrap();
        let bf16_el = seismic::Element::bf16();

        let reprs: [(&str, seismic::Element); 2] = [
            ("nvfp4g16", nvfp4_el),
            ("bf16", bf16_el),
        ];

        let map = absent_map(&device);
        let step = absent_step(&device);
        let absent_scale = absent(&device);
        let glu_limit = no_limit(&device);
        let chunk_div = no_chunk_div(&device);

        for (repr_name, w_el) in reprs {
            // Allocate weights on GPU (zeros/constant bytes for speed; compute is data-independent,
            // and we still write non-trivial normalized activations to verify indexed vs contig parity).
            let gate = seismic::Tensor::zeros(&charges, w_el, &[E_DIAG as u64, F_DIAG as u64, H_DIAG as u64]).unwrap();
            let up = seismic::Tensor::zeros(&charges, w_el, &[E_DIAG as u64, F_DIAG as u64, H_DIAG as u64]).unwrap();
            let down = seismic::Tensor::zeros(&charges, w_el, &[E_DIAG as u64, H_DIAG as u64, F_DIAG as u64]).unwrap();
            let weight_bytes = gate.byte_len() + up.byte_len() + down.byte_len();

            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: w_el,
                EUW: w_el,
                EDW: w_el,
            });
            let statics_all = [
                ("H", H_DIAG as u64),
                ("F", F_DIAG as u64),
                ("T", T_DIAG as u64),
                ("GS", 0u64),
                ("US", 0u64),
                ("LB", 0u64),
                ("CD", 1u64),
            ];
            let impl_info = seismic::generated::native_implementation::<routed_experts::Entry>(&device)
                .unwrap()
                .unwrap();
            let statics: Vec<(&'static str, u64)> = statics_all
                .into_iter()
                .filter(|(name, _)| impl_info.statics.iter().any(|d| d == name))
                .collect();
            let op_modes: Vec<(&str, Vec<(&'static str, u64)>)> = if device.backend() == seismic::BackendName::Cuda {
                vec![("op0_bf16", vec![("OPERAND", 0)]), ("op1_f16acc", vec![("OPERAND", 1)])]
            } else {
                vec![("default", vec![])]
            };
            for (op_name, op_params) in op_modes {
                let kernel = declared::prepared(
                    &device,
                    &entry,
                    &specialization_on(&device, &statics, &op_params),
                )
                .unwrap_or_else(|e| panic!("{:?} {repr_name} {op_name} prepare failed: {e:?}", device.backend()));

            for m in [1024usize, 4096usize] {
                // Deterministic pseudo-random routing with distinct K experts per row.
                let mut routes_host = vec![0i32; m * K_DIAG];
                let mut state = 0x9e37_79b9u32 ^ (m as u32);
                for row in 0..m {
                    let mut chosen = [0i32; K_DIAG];
                    for slot in 0..K_DIAG {
                        loop {
                            state ^= state << 13;
                            state ^= state >> 17;
                            state ^= state << 5;
                            let e = (state as usize % E_DIAG) as i32;
                            if !chosen[..slot].contains(&e) {
                                chosen[slot] = e;
                                break;
                            }
                        }
                        routes_host[row * K_DIAG + slot] = chosen[slot];
                    }
                }
                // Group rows into [B, T] blocks using the exact same layout as routed_group.
                let mut per_expert: Vec<Vec<i32>> = vec![Vec::new(); E_DIAG];
                for row in 0..m {
                    for slot in 0..K_DIAG {
                        per_expert[routes_host[row * K_DIAG + slot] as usize].push(row as i32);
                    }
                }
                let mut blocks_host: Vec<i32> = Vec::new();
                let mut order_indexed_host: Vec<i32> = Vec::new();
                let mut order_contig_host: Vec<i32> = Vec::new();
                for (e, rows_for_e) in per_expert.iter().enumerate() {
                    for chunk in rows_for_e.chunks(T_DIAG) {
                        let b_idx = blocks_host.len();
                        blocks_host.push(e as i32);
                        for t in 0..T_DIAG {
                            if t < chunk.len() {
                                order_indexed_host.push(chunk[t]);
                                order_contig_host.push((b_idx * T_DIAG + t) as i32);
                            } else {
                                order_indexed_host.push(-1);
                                order_contig_host.push(-1);
                            }
                        }
                    }
                }
                let b_used = blocks_host.len();
                let first_t = i32_tensor(&device, &[1], &[0]);
                let rows_t = i32_tensor(&device, &[1], &[m as i32]);
                let rows_contig_t = i32_tensor(&device, &[1], &[(b_used * T_DIAG) as i32]);
                let used_t = i32_tensor(&device, &[1], &[b_used as i32]);
                let blocks_t = i32_tensor(&device, &[b_used as u64], &blocks_host);
                let order_indexed_t = i32_tensor(&device, &[b_used as u64, T_DIAG as u64], &order_indexed_host);
                let order_contig_t = i32_tensor(&device, &[b_used as u64, T_DIAG as u64], &order_contig_host);

                let norm_vals = pattern(m * H_DIAG, 1337 + m as u32, 0.5);
                let norm_indexed = bf16_tensor(&device, &[m as u64, H_DIAG as u64], &norm_vals);
                let mut norm_contig_vals = vec![0.0f32; b_used * T_DIAG * H_DIAG];
                for (pos, &row_idx) in order_indexed_host.iter().enumerate() {
                    if row_idx >= 0 {
                        let src = (row_idx as usize) * H_DIAG;
                        let dst = pos * H_DIAG;
                        norm_contig_vals[dst..dst + H_DIAG].copy_from_slice(&norm_vals[src..src + H_DIAG]);
                    }
                }
                let norm_contig = bf16_tensor(&device, &[(b_used * T_DIAG) as u64, H_DIAG as u64], &norm_contig_vals);

                let expand_flops = 2.0 * 2.0 * (m * K_DIAG) as f64 * (H_DIAG as f64) * (F_DIAG as f64);
                let down_flops = 2.0 * (m * K_DIAG) as f64 * (F_DIAG as f64) * (H_DIAG as f64);
                let mut indexed_out_bytes: Option<Vec<u8>> = None;

                for (layout_name, norm_t, order_t, rows_arg) in [
                    ("indexed", &norm_indexed, &order_indexed_t, &rows_t),
                    ("expert-contig", &norm_contig, &order_contig_t, &rows_contig_t),
                ] {
                    let make_args = || routed_experts::Args {
                        first: &first_t,
                        rows: rows_arg,
                        normalized: norm_t,
                        order: order_t,
                        blocks: &blocks_t,
                        used: &used_t,
                        expert_gate: &gate,
                        expert_up: &up,
                        expert_down: &down,
                        map: &map,
                        step: &step,
                        records_gate: &gate,
                        records_up: &up,
                        records_down: &down,
                        activation: 0,
                        glu_limit: &glu_limit,
                        chunk_div: &chunk_div,
                        gate_scale: &absent_scale,
                        up_scale: &absent_scale,
                    };
                    // 2 warmup runs
                    for _ in 0..2 {
                        let _ = kernel.call(&charges, make_args()).unwrap();
                    }
                    // 5 timed runs
                    let mut per_launch: std::collections::BTreeMap<usize, Vec<f64>> = std::collections::BTreeMap::new();
                    let mut totals_us = Vec::new();
                    let mut last_out = None;
                    for _ in 0..5 {
                        let trace = device.trace_submissions(seismic::TraceDetail::Launches).unwrap();
                        let out = kernel.call(&charges, make_args()).unwrap().value;
                        let subs = trace.collect().unwrap();
                        let mut tot = 0.0f64;
                        for sub in &subs {
                            for l in &sub.launches {
                                if let Some((s, e)) = l.device {
                                    let us = (e - s) * 1e6;
                                    tot += us;
                                    per_launch.entry(l.launch).or_default().push(us);
                                }
                            }
                        }
                        totals_us.push(tot);
                        last_out = Some(out);
                    }
                    let out_bytes = last_out.unwrap().read_to_host().unwrap();
                    if layout_name == "indexed" {
                        indexed_out_bytes = Some(out_bytes);
                    } else if let Some(ref expected) = indexed_out_bytes {
                        assert_eq!(
                            &out_bytes, expected,
                            "{:?} {repr_name} M={m}: expert-contig output must be bit-exact with indexed",
                            device.backend()
                        );
                    }
                    totals_us.sort_by(|a, b| a.total_cmp(b));
                    let med_tot = totals_us[totals_us.len() / 2];
                    let mut parts = Vec::new();
                    let mut launch_meds: Vec<(usize, f64)> = Vec::new();
                    for (ord, mut vals) in per_launch {
                        vals.sort_by(|a, b| a.total_cmp(b));
                        let med = vals[vals.len() / 2];
                        launch_meds.push((ord, med));
                        parts.push(format!("L{ord}={med:.1}us"));
                    }
                    // On CUDA: L0=grids, L1=stage, L2=expand, L3=quantize, L4=down.
                    // On Metal: report all launches + TFLOPS from the two largest GEMMs if L2/L4 absent.
                    let expand_us = launch_meds.iter().find(|(o, _)| *o == 2).map_or(0.0, |(_, v)| *v);
                    let down_us = launch_meds.iter().find(|(o, _)| *o == 4).map_or(0.0, |(_, v)| *v);
                    let exp_tf = if expand_us > 0.0 { expand_flops / (expand_us * 1e-6) / 1e12 } else { 0.0 };
                    let dwn_tf = if down_us > 0.0 { down_flops / (down_us * 1e-6) / 1e12 } else { 0.0 };
                    eprintln!(
                        "[2x2-routed] {:?} repr={repr_name:8} op={op_name:10} layout={layout_name:13} M={m:4} B={b_used:3} w_MiB={:.1} | total={med_tot:7.1}us | L2={expand_us:7.1}us ({exp_tf:5.1} TF) | L4={down_us:7.1}us ({dwn_tf:5.1} TF) | {}",
                        device.backend(),
                        weight_bytes as f64 / (1024.0 * 1024.0),
                        parts.join(", "),
                    );
                }
            }
            }
        }
    }
}

/// Verify CUDA `routed_experts` with `nvfp4g16` weights and `OPERAND=1`
/// (2x-rate FP16-acc MMA + 2^-8 prescale for UE4M3 scales) across `BM in [32, 64, 128]`
/// matches `OPERAND=0` with 0 non-finite values and `r_bf16 <= 8.0`.
#[test]
fn cuda_routed_nvfp4_operand1_f16_acc_parity() {
    use seismic_lang::lattice::RoundingCells;
    let cells = RoundingCells::of(DType::BF16).unwrap();
    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let (e, k, h, f, m, t) = (4usize, 2usize, 256usize, 128usize, 64usize, 32usize);
        let (gate, _) = packed_weight(&device, "nvfp4g16", &[e as u64, f as u64, h as u64], 501);
        let (up, _) = packed_weight(&device, "nvfp4g16", &[e as u64, f as u64, h as u64], 502);
        let (down, _) = packed_weight(&device, "nvfp4g16", &[e as u64, h as u64, f as u64], 503);
        let entry = routed_experts::native_entry_with(routed_experts::Elements {
            A: seismic::Element::bf16(),
            EGW: gate.element(),
            EUW: up.element(),
            EDW: down.element(),
        });
        let statics = [("H", h as u64), ("F", f as u64), ("GS", e as u64), ("US", e as u64), ("LB", 0u64), ("CD", 1u64)];
        let gate_scale = f32_tensor(&device, &[e as u64], &vec![1.0f32; e]);
        let up_scale = f32_tensor(&device, &[e as u64], &vec![1.0f32; e]);
        let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 505, 1.5));
        let mut blocks_host = Vec::new();
        let mut order_host = Vec::new();
        for ex in 0..e {
            blocks_host.push(ex as i32);
            for lane in 0..t {
                order_host.push(((ex * 16 + lane) % m) as i32);
            }
        }
        let b_used = blocks_host.len();
        let first_t = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let used_t = i32_tensor(&device, &[1], &[b_used as i32]);
        let blocks_t = i32_tensor(&device, &[b_used as u64], &blocks_host);
        let order_t = i32_tensor(&device, &[b_used as u64, t as u64], &order_host);
        let map = absent_map(&device);
        let step = absent_step(&device);
        let glu_limit = no_limit(&device);
        let chunk_div = no_chunk_div(&device);
        let make_args = || routed_experts::Args {
            first: &first_t,
            rows: &rows_t,
            normalized: &norm_t,
            order: &order_t,
            blocks: &blocks_t,
            used: &used_t,
            expert_gate: &gate,
            expert_up: &up,
            expert_down: &down,
            map: &map,
            step: &step,
            records_gate: &gate,
            records_up: &up,
            records_down: &down,
            activation: 0,
            glu_limit: &glu_limit,
            chunk_div: &chunk_div,
            gate_scale: &gate_scale,
            up_scale: &up_scale,
        };
        let k_ref = declared::prepared(&device, &entry, &specialization_on(&device, &statics, &[("BM", 64), ("OPERAND", 0)])).unwrap();
        let ref_vals = read_bf16(&k_ref.call(&charges, make_args()).unwrap().value);
        for bm in [32u64, 64, 128] {
            let k_cand = declared::prepared(&device, &entry, &specialization_on(&device, &statics, &[("BM", bm), ("OPERAND", 1)])).unwrap();
            let cand_vals = read_bf16(&k_cand.call(&charges, make_args()).unwrap().value);
            let mut err_pow = 0.0f64;
            let mut step_pow = 0.0f64;
            let mut non_finite = 0usize;
            for (&c, &r) in cand_vals.iter().zip(ref_vals.iter()) {
                if !c.is_finite() {
                    non_finite += 1;
                    continue;
                }
                let d = (f64::from(c) - f64::from(r)).abs();
                err_pow += d * d;
                let r_bits = (r.to_bits() >> 16) & 0xffff;
                let cw = cells.width(r_bits).unwrap();
                step_pow += cw * cw / 12.0;
            }
            let r_bf16 = if err_pow == 0.0 { 0.0 } else { (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt() };
            eprintln!("cuda_routed_nvfp4_op1 BM={bm}: non_finite={non_finite}, r_bf16={r_bf16:.4}");
            assert_eq!(non_finite, 0, "BM={bm}: {non_finite} non-finite values");
            assert!(r_bf16 <= 8.0, "BM={bm}: r_bf16={r_bf16:.4} > 8.0");
        }
    }
}

/// Stress-reproduce Metal M5 `routed_gate_up` `GATHERED=1, MATRIX=0` vs `GATHERED=0`
/// both directly on the `[M, K, F]` `product` tensor (with NaN-poisoned buffers) and
/// chained with `routed_down` (`GATHERED=0`) across 48 sequential layers (reusing workspace scratch)
/// for both `nvfp4g16` and `mxfp8g32` across `M in [2, 3, 4, 5, 6, 7, 8]`.
#[test]
fn metal_routed_gate_up_gathered_stress() {
    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Metal {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let (e, k, h, f) = (24usize, 8usize, 2304usize, 1152usize);
        let bf16 = seismic::Element::bf16();
        let f32_el = seismic::Element::f32();
        let to_bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
        let read_bf16_u16 = |t: &seismic::Tensor| -> Vec<u16> {
            t.read_to_host()
                .unwrap()
                .chunks_exact(2)
                .map(|b| u16::from_le_bytes([b[0], b[1]]))
                .collect()
        };
        let tiled_distinct_weight = |repr: &str, rows: u64, cols: u64, seeds: &[u32]| -> seismic::Tensor {
            let mut planes = Vec::with_capacity(seeds.len());
            let mut el_opt = None;
            for &seed in seeds {
                let (el, one_bytes, _) = packed_planes(&device, repr, &[1u64, rows, cols], seed);
                el_opt = Some(el);
                planes.push(one_bytes);
            }
            let el = el_opt.unwrap();
            let mut all_bytes = Vec::with_capacity(planes[0].len() * e);
            for ex in 0..e {
                all_bytes.extend_from_slice(&planes[ex % planes.len()]);
            }
            seismic::Tensor::from_host(&charges, el, &[e as u64, rows, cols], &all_bytes).unwrap()
        };
        let mut any_failure = false;
        for repr in ["nvfp4g16", "mxfp8g32"] {
            let has_scale = repr == "nvfp4g16";
            let gs_dim = if has_scale { e as u64 } else { 0u64 };
            let gate_stack = tiled_distinct_weight(repr, f as u64, h as u64, &[701, 711]);
            let up_stack = tiled_distinct_weight(repr, f as u64, h as u64, &[702, 712, 722]);
            let down_stack = tiled_distinct_weight(repr, h as u64, f as u64, &[704]);
            let gu_entry = routed_gate_up::native_entry_with(routed_gate_up::Elements {
                A: bf16,
                EGW: gate_stack.element(),
                EUW: up_stack.element(),
            });
            let dn_entry = routed_down::native_entry_with(routed_down::Elements {
                A: bf16,
                EDW: down_stack.element(),
                R: f32_el,
            });
            let lb_bits = 1082147272u64;
            let gu_statics = [("H", h as u64), ("K", k as u64), ("F", f as u64), ("GS", gs_dim), ("US", gs_dim), ("LB", lb_bits)];
            let dn_statics = [("H", h as u64), ("K", k as u64), ("F", f as u64)];
            let k_ref = declared::prepared(
                &device,
                &gu_entry,
                &decode_specialization::<routed_gate_up::Entry>(
                    &device,
                    &gu_statics,
                    &[("SIMDGROUPS", 8), ("ROWS", 1), ("LANES", 16), ("GATHERED", 0), ("MATRIX", 0)],
                ),
            )
            .unwrap();
            let k_cand = declared::prepared(
                &device,
                &gu_entry,
                &decode_specialization::<routed_gate_up::Entry>(
                    &device,
                    &gu_statics,
                    &[("SIMDGROUPS", 8), ("ROWS", 1), ("LANES", 16), ("GATHERED", 1), ("MATRIX", 0)],
                ),
            )
            .unwrap();
            let k_down = declared::prepared(
                &device,
                &dn_entry,
                &decode_specialization::<routed_down::Entry>(
                    &device,
                    &dn_statics,
                    &[("ROWS", 2), ("LANES", 8), ("GATHERED", 0), ("MATRIX", 0)],
                ),
            )
            .unwrap();
            let policy_t = shared_i32(&device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);
            let tier_g = no_tier(&gate_stack);
            let tier_u = no_tier(&up_stack);
            let tier_d = no_tier(&down_stack);
            let glu_limit = i32_tensor(&device, &[0, lb_bits], &[]);
            let gs_vals: Vec<f32> = (0..e).map(|ex| 0.5 + 0.05 * ex as f32).collect();
            let us_vals: Vec<f32> = (0..e).map(|ex| 0.4 + 0.04 * ex as f32).collect();
            let gate_scale = if has_scale { f32_tensor(&device, &[e as u64], &gs_vals) } else { absent(&device) };
            let up_scale = if has_scale { f32_tensor(&device, &[e as u64], &us_vals) } else { absent(&device) };

            for m in [2usize, 3, 4, 5, 6, 7, 8, 9, 16] {
                let norm_tensors: Vec<_> = (0..8usize)
                    .map(|layer| {
                        let mut vals = pattern(m * h, 703 + layer as u32 * 17, 0.35);
                        for row in 0..m {
                            let scale = 0.6 + 0.15 * row as f32;
                            for col in 0..h {
                                vals[row * h + col] *= scale;
                            }
                        }
                        bf16_tensor(&device, &[m as u64, h as u64], &vals)
                    })
                    .collect();
                let base_t = f32_tensor(&device, &[m as u64, h as u64], &vec![0.0f32; m * h]);
                let weight_tensors: Vec<_> = (0..8usize)
                    .map(|layer| {
                        let wv: Vec<f32> = pattern(m * k, 809 + layer as u32 * 13, 0.4)
                            .into_iter()
                            .map(|x| x.abs() + 0.05)
                            .collect();
                        f32_tensor(&device, &[m as u64, k as u64], &wv)
                    })
                    .collect();
                let sources_t = no_sources(&device, m as u64, k as u64);

                let mut route_hosts: Vec<Vec<i32>> = Vec::new();
                let mut route_tensors = Vec::new();
                for layer in 0..8usize {
                    let mut rv = Vec::with_capacity(m * k);
                    for row in 0..m {
                        let mut row_ex = Vec::with_capacity(k);
                        let push_unique = |vec: &mut Vec<i32>, mut cand: usize| {
                            cand %= e;
                            while vec.contains(&(cand as i32)) {
                                cand = (cand + 1) % e;
                            }
                            vec.push(cand as i32);
                        };
                        match layer {
                            0 => {
                                // All multis: every expert shared by all M rows (chunk == M).
                                for slot in 0..k {
                                    push_unique(&mut row_ex, slot * 3 + 1);
                                }
                            }
                            1 => {
                                // Mixed chunks: exact counts M, M-1, ..., 2, plus singletons.
                                for slot in 0..k {
                                    let target_chunk = m.saturating_sub(slot).max(2);
                                    if row < target_chunk && slot < m - 1 {
                                        push_unique(&mut row_ex, slot);
                                    } else {
                                        push_unique(&mut row_ex, 8 + row * 2 + slot);
                                    }
                                }
                            }
                            2 => {
                                // Split multis (when M >= 4: chunks of M/2 and M - M/2) + shared chunk M.
                                let grp = if row < m / 2 { 0 } else { 1 };
                                push_unique(&mut row_ex, 0);
                                for slot in 1..k {
                                    push_unique(&mut row_ex, 1 + grp * k + slot);
                                }
                            }
                            3 => {
                                // Singletons-heavy (all singletons when M * K <= E, else mostly singletons).
                                for slot in 0..k {
                                    push_unique(&mut row_ex, (row * k + slot) % e);
                                }
                            }
                            4 => {
                                // One chunk=3 (or M if M<3), one chunk=2, rest singletons/mixed.
                                push_unique(&mut row_ex, if row < 3 { 2 } else { 10 + row });
                                push_unique(&mut row_ex, if row < 2 { 5 } else { 14 + row });
                                for slot in 2..k {
                                    push_unique(&mut row_ex, (row * 5 + slot * 3 + 1) % e);
                                }
                            }
                            5 => {
                                // Non-contiguous rows sharing experts (even rows share, odd rows share).
                                let grp = row % 2;
                                for slot in 0..k {
                                    push_unique(&mut row_ex, grp * 10 + slot);
                                }
                            }
                            6 => {
                                // Reversed slot order with overlapping multis (chunks 2..=M).
                                for slot in 0..k {
                                    if row + slot < m {
                                        push_unique(&mut row_ex, e - 1 - slot);
                                    } else {
                                        push_unique(&mut row_ex, (row * 3 + slot * 2) % e);
                                    }
                                }
                            }
                            _ => {
                                // Pseudo-random realistic routing.
                                let mut s = (layer as u32 + 1) * 97 + (row as u32 + 1) * 31 + m as u32 * 7;
                                for _ in 0..k {
                                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                                    push_unique(&mut row_ex, ((s >> 16) as usize) % e);
                                }
                            }
                        }
                        rv.extend_from_slice(&row_ex);
                    }
                    route_tensors.push(i32_tensor(&device, &[m as u64, k as u64], &rv));
                    route_hosts.push(rv);
                }

                // 1) Direct `routed_gate_up` check on `[M, K, F]` product with NaN-poisoned output buffers!
                let build_gu = |gu_k: &seismic::NativeKernel<routed_gate_up::Entry>| {
                    let mut draft = device.native_graph();
                    let p_norm = draft.port(bf16, &[m as u64, h as u64]).unwrap();
                    let p_route = draft.port(route_tensors[0].element(), route_tensors[0].extents()).unwrap();
                    let p_src = draft.port(sources_t.element(), sources_t.extents()).unwrap();
                    let p_eg = draft.port(gate_stack.element(), gate_stack.extents()).unwrap();
                    let p_eu = draft.port(up_stack.element(), up_stack.extents()).unwrap();
                    let p_tg = draft.port(tier_g.element(), tier_g.extents()).unwrap();
                    let p_tu = draft.port(tier_u.element(), tier_u.extents()).unwrap();
                    let p_lim = draft.port(glu_limit.element(), glu_limit.extents()).unwrap();
                    let p_gs = draft.port(gate_scale.element(), gate_scale.extents()).unwrap();
                    let p_us = draft.port(up_scale.element(), up_scale.extents()).unwrap();
                    let prod = draft
                        .enqueue(gu_k, routed_gate_up::WorkflowArgs {
                            normalized: p_norm.tensor().into(),
                            routes: p_route.tensor().into(),
                            sources: p_src.tensor().into(),
                            expert_gate: p_eg.tensor().into(),
                            expert_up: p_eu.tensor().into(),
                            tier_gate: p_tg.tensor().into(),
                            tier_up: p_tu.tensor().into(),
                            activation: 3i32.into(),
                            glu_limit: p_lim.tensor().into(),
                            gate_scale: p_gs.tensor().into(),
                            up_scale: p_us.tensor().into(),
                        })
                        .unwrap()
                        .value;
                    let mut pout = draft.port(bf16, &[m as u64, k as u64, f as u64]).unwrap();
                    draft.store(&prod, &mut pout).unwrap();
                    let plan = draft.seal().unwrap();
                    let family = seismic::NativeGraphFamily::with_launches(&[plan.clone()], &[vec![plan.clone()]], 1, &[]).unwrap();
                    let slot = family.new_slot(&charges, &[]).unwrap();
                    (plan, slot, p_norm, p_route, p_src, p_eg, p_eu, p_tg, p_tu, p_lim, p_gs, p_us, pout)
                };
                let mut gu_ref = build_gu(&k_ref);
                let mut gu_cand = build_gu(&k_cand);
                let run_gu = |pt: &mut (seismic::NativeGraphPlan, seismic::NativeGraphFamilySlot, _, _, _, _, _, _, _, _, _, _, _), layer: usize| -> Vec<u16> {
                    let (plan, slot, p_norm, p_route, p_src, p_eg, p_eu, p_tg, p_tu, p_lim, p_gs, p_us, pout) = pt;
                    let nan_bytes: Vec<u8> = (0..(m * k * f)).flat_map(|_| 0x7fc0u16.to_le_bytes()).collect();
                    let out_t = seismic::Tensor::from_host(&charges, bf16, &[m as u64, k as u64, f as u64], &nan_bytes).unwrap();
                    let mut bindings = plan.bindings();
                    bindings.set(&charges, p_norm, &norm_tensors[layer]).unwrap();
                    bindings.set(&charges, p_route, &route_tensors[layer]).unwrap();
                    bindings.set(&charges, p_src, &sources_t).unwrap();
                    bindings.set(&charges, p_eg, &gate_stack).unwrap();
                    bindings.set(&charges, p_eu, &up_stack).unwrap();
                    bindings.set(&charges, p_tg, &tier_g).unwrap();
                    bindings.set(&charges, p_tu, &tier_u).unwrap();
                    bindings.set(&charges, p_lim, &glu_limit).unwrap();
                    bindings.set(&charges, p_gs, &gate_scale).unwrap();
                    bindings.set(&charges, p_us, &up_scale).unwrap();
                    bindings.set(&charges, pout, &out_t).unwrap();
                    let mut active = slot.activate(plan).unwrap();
                    let ready = active.attach(bindings, plan.new_outputs(&charges).unwrap()).unwrap();
                    let mut seq = device.native_sequence(seismic::NativeQueue::Compute);
                    let _ = ready.queue(&mut seq).unwrap();
                    seq.submit().unwrap().wait().unwrap();
                    read_bf16_u16(&out_t)
                };
                for layer in 0..8usize {
                    let ref_u16 = run_gu(&mut gu_ref, layer);
                    let cand_u16 = run_gu(&mut gu_cand, layer);
                    if cand_u16 != ref_u16 {
                        let first = cand_u16.iter().zip(&ref_u16).position(|(a, b)| a != b).unwrap();
                        let mismatches = cand_u16.iter().zip(&ref_u16).filter(|(a, b)| a != b).count();
                        let nan_count = cand_u16.iter().filter(|&&b| (b & 0x7fff) > 0x7f80).count();
                        let fm = first / (k * f);
                        let fk = (first / f) % k;
                        let ff = first % f;
                        let ex = route_hosts[layer][fm * k + fk];
                        let ex_count = route_hosts[layer].iter().filter(|&&r| r == ex).count();
                        let got_f = f32::from_bits(u32::from(cand_u16[first]) << 16);
                        let ref_f = f32::from_bits(u32::from(ref_u16[first]) << 16);
                        panic!(
                            "DIRECT product MISMATCH repr={repr} m={m} layer={layer}: mismatches={mismatches}/{} nans={nan_count} first=(m={fm}, k={fk}, f={ff}) expert={ex} (chunk={ex_count}) got=0x{:04x} ({got_f}) ref=0x{:04x} ({ref_f})",
                            cand_u16.len(), cand_u16[first], ref_u16[first]
                        );
                    }
                }

                // 2) 48-layer chained stress reusing workspace scratch + distinct norm/routes/weights per layer
                //    AND directly storing the last layer's `product` buffer (NaN-poisoned).
                let build_chain = |gu_k: &seismic::NativeKernel<routed_gate_up::Entry>| {
                    let mut draft = device.native_graph();
                    let p_norms: Vec<_> = norm_tensors
                        .iter()
                        .map(|nt| draft.port(nt.element(), nt.extents()).unwrap())
                        .collect();
                    let p_base = draft.port(f32_el, &[m as u64, h as u64]).unwrap();
                    let p_wts: Vec<_> = weight_tensors
                        .iter()
                        .map(|wt| draft.port(wt.element(), wt.extents()).unwrap())
                        .collect();
                    let p_src = draft.port(sources_t.element(), sources_t.extents()).unwrap();
                    let p_pol = draft.port(policy_t.element(), policy_t.extents()).unwrap();
                    let p_eg = draft.port(gate_stack.element(), gate_stack.extents()).unwrap();
                    let p_eu = draft.port(up_stack.element(), up_stack.extents()).unwrap();
                    let p_ed = draft.port(down_stack.element(), down_stack.extents()).unwrap();
                    let p_tg = draft.port(tier_g.element(), tier_g.extents()).unwrap();
                    let p_tu = draft.port(tier_u.element(), tier_u.extents()).unwrap();
                    let p_td = draft.port(tier_d.element(), tier_d.extents()).unwrap();
                    let p_lim = draft.port(glu_limit.element(), glu_limit.extents()).unwrap();
                    let p_gs = draft.port(gate_scale.element(), gate_scale.extents()).unwrap();
                    let p_us = draft.port(up_scale.element(), up_scale.extents()).unwrap();
                    let p_routes: Vec<_> = route_tensors
                        .iter()
                        .map(|rt| draft.port(rt.element(), rt.extents()).unwrap())
                        .collect();
                    let mut cur_res: Option<seismic::WorkflowTensor> = None;
                    let mut saved_prods: Vec<seismic::WorkflowTensor> = Vec::with_capacity(48);
                    for layer in 0..48usize {
                        let prod = draft
                            .enqueue(gu_k, routed_gate_up::WorkflowArgs {
                                normalized: p_norms[layer % 8].tensor().into(),
                                routes: p_routes[layer % 8].tensor().into(),
                                sources: p_src.tensor().into(),
                                expert_gate: p_eg.tensor().into(),
                                expert_up: p_eu.tensor().into(),
                                tier_gate: p_tg.tensor().into(),
                                tier_up: p_tu.tensor().into(),
                                activation: 3i32.into(),
                                glu_limit: p_lim.tensor().into(),
                                gate_scale: p_gs.tensor().into(),
                                up_scale: p_us.tensor().into(),
                            })
                            .unwrap()
                            .value;
                        let base_in = match &cur_res {
                            Some(t) => t.into(),
                            None => p_base.tensor().into(),
                        };
                        let next_res = draft
                            .enqueue(&k_down, routed_down::WorkflowArgs {
                                base: base_in,
                                product: (&prod).into(),
                                routes: p_routes[layer % 8].tensor().into(),
                                weights: p_wts[layer % 8].tensor().into(),
                                sources: p_src.tensor().into(),
                                expert_down: p_ed.tensor().into(),
                                tier_down: p_td.tensor().into(),
                                policy: p_pol.tensor().into(),
                            })
                            .unwrap()
                            .value;
                        cur_res = Some(next_res);
                        saved_prods.push(prod);
                    }
                    let mut pout = draft.port(f32_el, &[m as u64, h as u64]).unwrap();
                    draft.store(cur_res.as_ref().unwrap(), &mut pout).unwrap();
                    let plan = draft.seal().unwrap();
                    (plan, p_norms, p_base, p_wts, p_src, p_pol, p_eg, p_eu, p_ed, p_tg, p_tu, p_td, p_lim, p_gs, p_us, p_routes, pout)
                };

                let run_plan = |plan_tuple: &(seismic::NativeGraphPlan, Vec<_>, _, Vec<_>, _, _, _, _, _, _, _, _, _, _, _, Vec<_>, _), iters: usize| -> Vec<Vec<u32>> {
                    let (plan, p_norms, p_base, p_wts, p_src, p_pol, p_eg, p_eu, p_ed, p_tg, p_tu, p_td, p_lim, p_gs, p_us, p_routes, pout) = plan_tuple;
                    let family = seismic::NativeGraphFamily::with_launches(&[plan.clone()], &[vec![plan.clone()]], 1, &[]).unwrap();
                    let mut slot = family.new_slot(&charges, &[]).unwrap();
                    let mut results = Vec::with_capacity(iters);
                    for _ in 0..iters {
                        let out_t = f32_tensor(&device, &[m as u64, h as u64], &vec![f32::NAN; m * h]);
                        let mut bindings = plan.bindings();
                        for (pn, nt) in p_norms.iter().zip(&norm_tensors) {
                            bindings.set(&charges, pn, nt).unwrap();
                        }
                        bindings.set(&charges, p_base, &base_t).unwrap();
                        for (pw, wt) in p_wts.iter().zip(&weight_tensors) {
                            bindings.set(&charges, pw, wt).unwrap();
                        }
                        bindings.set(&charges, p_src, &sources_t).unwrap();
                        bindings.set(&charges, p_pol, &policy_t).unwrap();
                        bindings.set(&charges, p_eg, &gate_stack).unwrap();
                        bindings.set(&charges, p_eu, &up_stack).unwrap();
                        bindings.set(&charges, p_ed, &down_stack).unwrap();
                        bindings.set(&charges, p_tg, &tier_g).unwrap();
                        bindings.set(&charges, p_tu, &tier_u).unwrap();
                        bindings.set(&charges, p_td, &tier_d).unwrap();
                        bindings.set(&charges, p_lim, &glu_limit).unwrap();
                        bindings.set(&charges, p_gs, &gate_scale).unwrap();
                        bindings.set(&charges, p_us, &up_scale).unwrap();
                        for (pr, rt) in p_routes.iter().zip(&route_tensors) {
                            bindings.set(&charges, pr, rt).unwrap();
                        }
                        bindings.set(&charges, pout, &out_t).unwrap();
                        let mut active = slot.activate(plan).unwrap();
                        let ready = active.attach(bindings, plan.new_outputs(&charges).unwrap()).unwrap();
                        let mut seq = device.native_sequence(seismic::NativeQueue::Compute);
                        let _ = ready.queue(&mut seq).unwrap();
                        seq.submit().unwrap().wait().unwrap();
                        results.push(to_bits(&read_f32(&out_t)));
                    }
                    results
                };

                let ref_plan = build_chain(&k_ref);
                let cand_plan = build_chain(&k_cand);
                let ref_bits = &run_plan(&ref_plan, 1)[0];
                let iters = if m == 8 || m == 16 { 10 } else { 4 };
                let cand_runs = run_plan(&cand_plan, iters);
                let mut fail_iters = 0usize;
                for (iter, got) in cand_runs.iter().enumerate() {
                    if got != ref_bits {
                        fail_iters += 1;
                        any_failure = true;
                        let first = got.iter().zip(ref_bits).position(|(a, b)| a != b).unwrap();
                        let mismatches = got.iter().zip(ref_bits).filter(|(a, b)| a != b).count();
                        let bad_rows: Vec<usize> = (0..m)
                            .filter(|&r| got[r * h..(r + 1) * h] != ref_bits[r * h..(r + 1) * h])
                            .collect();
                        eprintln!(
                            "MISMATCH repr={repr} m={m} iter={iter}: mismatches={mismatches}/{} bad_rows={bad_rows:?} first=(row={}, col={}) got=0x{:08x} ({}) ref=0x{:08x} ({})",
                            got.len(), first / h, first % h, got[first], f32::from_bits(got[first]), ref_bits[first], f32::from_bits(ref_bits[first])
                        );
                    }
                }
                eprintln!("metal_routed_gate_up_gathered_stress repr={repr} m={m}: 8 direct + {iters}x48 chained ({fail_iters}/{iters} failed)");
            }
        }
        assert!(!any_failure, "saw mismatches in metal_routed_gate_up_gathered_stress");
    }
}

/// Adversarial ragged-row parity (`RoundingCells(BF16)` <= 8.0) for CUDA
/// SMEM-staged single-stream 16-bit dense GEMMs (`WM=2, WN=4`) across the
/// `wm` split (`M in [17..129]`) on `project_rows` and `project_segments`, plus
/// ragged-expert parity for `routed_experts` (`nvfp4g16`, `mxfp8g32`).
#[test]
fn cuda_dense_smem_staging_ragged_parity() {
    use magnitude_kernels::{project_rows, project_segments};
    use seismic::NativeSpecialization;
    use seismic_lang::lattice::RoundingCells;

    let cells = RoundingCells::of(DType::BF16).unwrap();
    let r_bf16_metric = |cand: &[f32], ref_v: &[f32]| -> (f64, usize) {
        let mut err_pow = 0.0f64;
        let mut step_pow = 0.0f64;
        let mut non_finite = 0usize;
        for (&c, &r) in cand.iter().zip(ref_v.iter()) {
            if !c.is_finite() || !r.is_finite() {
                non_finite += 1;
                continue;
            }
            let d = (f64::from(c) - f64::from(r)).abs();
            err_pow += d * d;
            let r_bits = (r.to_bits() >> 16) & 0xffff;
            let cw = cells.width(r_bits).unwrap();
            step_pow += cw * cw / 12.0;
        }
        let r_bf16 = if err_pow == 0.0 {
            0.0
        } else {
            (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt()
        };
        (r_bf16, non_finite)
    };

    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let empty_f32 = f32_tensor(&device, &[0], &[]);

        // --- 1. Ragged-row parity for project_rows (BF16, OPERAND=1 vs OPERAND=0) ---
        {
            let (k, n) = (512u64, 256u64);
            let entry = project_rows::native_entry_with(project_rows::Elements {
                A: seismic::Element::bf16(),
                W: seismic::Element::bf16(),
                Y: seismic::Element::bf16(),
            });
            let imp = entry.offered(&device).unwrap().expect("cuda project_rows");
            let base = NativeSpecialization::new()
                .with_static("G", 1)
                .with_static("K", k)
                .with_static("N", n)
                .with_static("WS", 0);
            let default_spec = imp.default_specialization(&base).unwrap();
            let gemm_launch = default_spec
                .launch_params()
                .keys()
                .find(|(_, n)| n == "BLOCKS")
                .map(|(ord, _)| *ord)
                .expect("gemm launch has BLOCKS");
            let k_ref = entry
                .prepare(&device, &default_spec.clone().with_param("OPERAND", 0))
                .unwrap();
            let w_t = bf16_tensor(&device, &[n, k], &pattern((n * k) as usize, 701, 0.25));
            for blocks in [1u64, 2] {
                for operand in [0u64, 1] {
                    let spec = default_spec
                        .clone()
                        .with_param("OPERAND", operand)
                        .with_launch_param(gemm_launch, "BLOCKS", blocks);
                    let k_cand = entry.prepare(&device, &spec).unwrap();
                    for m in [17usize, 31, 32, 33, 63, 64, 65, 95, 96, 97, 127, 129] {
                        let src_t =
                            bf16_tensor(&device, &[m as u64, k], &pattern(m * k as usize, 703 + m as u32, 1.5));
                        let args = || project_rows::Args {
                            source: &src_t,
                            weight: &w_t,
                            weight_scale: &empty_f32,
                            weight_bound: &empty_f32,
                        };
                        let r = read_bf16(&k_ref.call(&charges, args()).unwrap().value);
                        let c = read_bf16(&k_cand.call(&charges, args()).unwrap().value);
                        let (r_bf16, nf) = r_bf16_metric(&c, &r);
                        assert_eq!(nf, 0, "project_rows BLOCKS={blocks} OPERAND={operand} M={m} non-finite={nf}");
                        assert!(
                            r_bf16 <= 8.0,
                            "project_rows BLOCKS={blocks} OPERAND={operand} M={m} r_bf16={r_bf16:.4} > 8.0"
                        );
                    }
                }
            }
            eprintln!("[wave2c-parity] project_rows ragged M=[17..129] BLOCKS=[1,2] OPERAND=[0,1] PASS");
        }

        // --- 2. Ragged-row parity for project_segments (BF16, OPERAND=1 vs OPERAND=0) ---
        {
            let (k, ns) = (512u64, [256u64, 128, 128, 0]);
            let entry = project_segments::native_entry_with(project_segments::Elements {
                A: seismic::Element::bf16(),
                W0: seismic::Element::bf16(),
                W1: seismic::Element::bf16(),
                W2: seismic::Element::bf16(),
                W3: seismic::Element::bf16(),
                Y: seismic::Element::bf16(),
            });
            let imp = entry.offered(&device).unwrap().expect("cuda project_segments");
            let base = NativeSpecialization::new()
                .with_static("K", k)
                .with_static("N0", ns[0])
                .with_static("N1", ns[1])
                .with_static("N2", ns[2])
                .with_static("N3", ns[3])
                .with_static("WS0", 0)
                .with_static("WS1", 0)
                .with_static("WS2", 0)
                .with_static("WS3", 0);
            let default_spec = imp.default_specialization(&base).unwrap();
            let gemm_launch = default_spec
                .launch_params()
                .keys()
                .find(|(_, n)| n == "BLOCKS")
                .map(|(ord, _)| *ord)
                .expect("gemm launch has BLOCKS");
            let k_ref = entry
                .prepare(&device, &default_spec.clone().with_param("OPERAND", 0))
                .unwrap();
            let w0 = bf16_tensor(&device, &[ns[0], k], &pattern((ns[0] * k) as usize, 711, 0.25));
            let w1 = bf16_tensor(&device, &[ns[1], k], &pattern((ns[1] * k) as usize, 713, 0.25));
            let w2 = bf16_tensor(&device, &[ns[2], k], &pattern((ns[2] * k) as usize, 715, 0.25));
            let w3 = bf16_tensor(&device, &[0, k], &[]);
            for blocks in [1u64, 2] {
                for operand in [0u64, 1] {
                    let spec = default_spec
                        .clone()
                        .with_param("OPERAND", operand)
                        .with_launch_param(gemm_launch, "BLOCKS", blocks);
                    let k_cand = entry.prepare(&device, &spec).unwrap();
                    for m in [33usize, 65, 97, 129] {
                        let src_t =
                            bf16_tensor(&device, &[m as u64, k], &pattern(m * k as usize, 717 + m as u32, 1.5));
                        let args = || project_segments::Args {
                            source: &src_t,
                            w0: &w0,
                            w1: &w1,
                            w2: &w2,
                            w3: &w3,
                            w0_scale: &empty_f32,
                            w1_scale: &empty_f32,
                            w2_scale: &empty_f32,
                            w3_scale: &empty_f32,
                            w0_bound: &empty_f32,
                            w1_bound: &empty_f32,
                            w2_bound: &empty_f32,
                            w3_bound: &empty_f32,
                        };
                        let ro = k_ref.call(&charges, args()).unwrap();
                        let co = k_cand.call(&charges, args()).unwrap();
                        for (s, (rt, ct)) in [(&ro.r0, &co.r0), (&ro.r1, &co.r1), (&ro.r2, &co.r2)]
                            .into_iter()
                            .enumerate()
                        {
                            let (r_bf16, nf) = r_bf16_metric(&read_bf16(ct), &read_bf16(rt));
                            assert_eq!(
                                nf, 0,
                                "project_segments BLOCKS={blocks} OPERAND={operand} M={m} s={s} non-finite={nf}"
                            );
                            assert!(
                                r_bf16 <= 8.0,
                                "project_segments BLOCKS={blocks} OPERAND={operand} M={m} s={s} r_bf16={r_bf16:.4} > 8.0"
                            );
                        }
                    }
                }
            }
            eprintln!("[wave2c-parity] project_segments ragged M=[33,65,97,129] BLOCKS=[1,2] OPERAND=[0,1] PASS");
        }

        // --- 3. Ragged-expert parity for routed_experts (nvfp4g16 & mxfp8g32, BM=32/64/128) ---
        for repr in ["nvfp4g16", "mxfp8g32"] {
            let (e, h, f, m, t) = (4usize, 256usize, 128usize, 128usize, 32usize);
            let make_w = |shape: &[u64], seed: u32| -> seismic::Tensor {
                let (el, mut bytes, _) = packed_planes(&device, repr, shape, seed);
                if repr == "mxfp8g32" {
                    // random_packets can emit E4M3 NaN (0x7F / 0xFF); E8M0 scales are 117..120.
                    for b in &mut bytes {
                        if (*b & 0x7F) == 0x7F {
                            *b &= 0xFE;
                        }
                    }
                }
                seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap()
            };
            let gate = make_w(&[e as u64, f as u64, h as u64], 721);
            let up = make_w(&[e as u64, f as u64, h as u64], 723);
            let down = make_w(&[e as u64, h as u64, f as u64], 725);
            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let has_scale = repr == "nvfp4g16";
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let mut statics = vec![("H", h as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n), ("LB", 0u64), ("CD", 1u64)];
            if device.backend() == seismic::BackendName::Metal {
                statics.push(("T", t as u64));
            }
            let gate_scale = if has_scale { f32_tensor(&device, &[e as u64], &vec![1.0f32; e]) } else { absent(&device) };
            let up_scale = if has_scale { f32_tensor(&device, &[e as u64], &vec![1.0f32; e]) } else { absent(&device) };
            let x_scale = if repr == "nvfp4g16" { 1.5f32 } else { 0.25f32 };
            let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 727, x_scale));
            // Ragged expert row counts: 17, 31, 33, 65 (tests wm split & odd final experts!)
            let counts = [17usize, 31, 33, 65];
            let mut blocks_host = Vec::new();
            let mut order_host = Vec::new();
            for (ex, &cnt) in counts.iter().enumerate() {
                let mut rem = cnt;
                let mut offset = 0usize;
                while rem > 0 {
                    let take = rem.min(t);
                    blocks_host.push(ex as i32);
                    for lane in 0..t {
                        if lane < take {
                            order_host.push(((ex * 19 + offset + lane) % m) as i32);
                        } else {
                            order_host.push(-1);
                        }
                    }
                    offset += take;
                    rem -= take;
                }
            }
            let b_used = blocks_host.len();
            let first_t = i32_tensor(&device, &[1], &[0]);
            let rows_t = i32_tensor(&device, &[1], &[m as i32]);
            let used_t = i32_tensor(&device, &[1], &[b_used as i32]);
            let blocks_t = i32_tensor(&device, &[b_used as u64], &blocks_host);
            let order_t = i32_tensor(&device, &[b_used as u64, t as u64], &order_host);
            let map = absent_map(&device);
            let step = absent_step(&device);
            let glu_limit = no_limit(&device);
            let chunk_div = no_chunk_div(&device);
            let make_args = || routed_experts::Args {
                first: &first_t,
                rows: &rows_t,
                normalized: &norm_t,
                order: &order_t,
                blocks: &blocks_t,
                used: &used_t,
                expert_gate: &gate,
                expert_up: &up,
                expert_down: &down,
                map: &map,
                step: &step,
                records_gate: &gate,
                records_up: &up,
                records_down: &down,
                activation: 0,
                glu_limit: &glu_limit,
                chunk_div: &chunk_div,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            };
            let k_ref = declared::prepared(
                &device,
                &entry,
                &specialization_on(&device, &statics, &[("BM", 64), ("OPERAND", 0)]),
            )
            .unwrap();
            let ref_vals = read_bf16(&k_ref.call(&charges, make_args()).unwrap().value);
            for bm in [32u64, 64, 128] {
                let k_cand = declared::prepared(
                    &device,
                    &entry,
                    &specialization_on(&device, &statics, &[("BM", bm), ("OPERAND", 1)]),
                )
                .unwrap();
                let cand_vals = read_bf16(&k_cand.call(&charges, make_args()).unwrap().value);
                let (r_bf16, nf) = r_bf16_metric(&cand_vals, &ref_vals);
                eprintln!("[wave2c-parity] routed_experts {repr} BM={bm} ragged=[17,31,33,65]: nf={nf} r_bf16={r_bf16:.4}");
                assert_eq!(nf, 0, "{repr} BM={bm}: non-finite={nf}");
                assert!(r_bf16 <= 8.0, "{repr} BM={bm}: r_bf16={r_bf16:.4} > 8.0");
            }
        }
    }
}

/// Ragged-expert `RoundingCells(BF16)` parity + zero non-finite check for
/// Metal `routed_experts` (`nvfp4g16` and `mxfp8g32`) at Inkling-2-Mini
/// dimensions (`H=2304, F=1152, T=32`), covering `TILE_M=64, TILE_N=128`
/// (with `span_rows <= 32` dynamic half-tile dispatch), `TILE_M=32, TILE_N=128`,
/// and `DOWN_TALL=1` (`HalfPacket` tall staging).
#[test]
fn metal_routed_experts_inkling2_parity() {
    use seismic_lang::lattice::RoundingCells;

    let cells = RoundingCells::of(DType::BF16).unwrap();
    let r_bf16_metric = |cand: &[f32], ref_v: &[f32]| -> (f64, usize) {
        let mut err_pow = 0.0f64;
        let mut step_pow = 0.0f64;
        let mut non_finite = 0usize;
        for (&c, &r) in cand.iter().zip(ref_v.iter()) {
            if !c.is_finite() || !r.is_finite() {
                non_finite += 1;
                continue;
            }
            let d = (f64::from(c) - f64::from(r)).abs();
            err_pow += d * d;
            let r_bits = (r.to_bits() >> 16) & 0xffff;
            let cw = cells.width(r_bits).unwrap();
            step_pow += cw * cw / 12.0;
        }
        let r_bf16 = if err_pow == 0.0 {
            0.0
        } else {
            (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt()
        };
        (r_bf16, non_finite)
    };

    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Metal {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let (e, h, f, t, m) = (7usize, 512usize, 256usize, 32usize, 128usize);
        // Ragged expert counts covering span=1 (1, 17, 31, 32) and span=2/3 (33, 64, 65).
        let counts = [1usize, 17, 31, 32, 33, 64, 65];
        let mut blocks_host = Vec::new();
        let mut order_host = Vec::new();
        for (ex, &cnt) in counts.iter().enumerate() {
            let mut rem = cnt;
            let mut offset = 0usize;
            while rem > 0 {
                let take = rem.min(t);
                blocks_host.push(ex as i32);
                for lane in 0..t {
                    if lane < take {
                        order_host.push(((ex * 19 + offset + lane) % m) as i32);
                    } else {
                        order_host.push(-1);
                    }
                }
                offset += take;
                rem -= take;
            }
        }
        let b_used = blocks_host.len();
        let first_t = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let used_t = i32_tensor(&device, &[1], &[b_used as i32]);
        let blocks_t = i32_tensor(&device, &[b_used as u64], &blocks_host);
        let order_t = i32_tensor(&device, &[b_used as u64, t as u64], &order_host);
        let map = absent_map(&device);
        let step = absent_step(&device);
        let glu_limit = no_limit(&device);
        let chunk_div = no_chunk_div(&device);

        for repr in ["nvfp4g16", "mxfp8g32"] {
            let make_w = |shape: &[u64], seed: u32| -> seismic::Tensor {
                let (el, mut bytes, _) = packed_planes(&device, repr, shape, seed);
                if repr == "mxfp8g32" {
                    for b in &mut bytes {
                        if (*b & 0x7F) == 0x7F {
                            *b &= 0xFE;
                        }
                    }
                }
                seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap()
            };
            let gate = make_w(&[e as u64, f as u64, h as u64], 811);
            let up = make_w(&[e as u64, f as u64, h as u64], 823);
            let down = make_w(&[e as u64, h as u64, f as u64], 827);
            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let has_scale = repr == "nvfp4g16";
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let statics = [("H", h as u64), ("F", f as u64), ("T", t as u64), ("GS", sc_n), ("US", sc_n), ("LB", 0u64), ("CD", 1u64)];
            let gate_scale = if has_scale { f32_tensor(&device, &[e as u64], &vec![1.0f32; e]) } else { absent(&device) };
            let up_scale = if has_scale { f32_tensor(&device, &[e as u64], &vec![1.0f32; e]) } else { absent(&device) };
            let x_scale = if repr == "nvfp4g16" { 1.5f32 } else { 0.25f32 };
            let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 829, x_scale));
            let make_args = || routed_experts::Args {
                first: &first_t,
                rows: &rows_t,
                normalized: &norm_t,
                order: &order_t,
                blocks: &blocks_t,
                used: &used_t,
                expert_gate: &gate,
                expert_up: &up,
                expert_down: &down,
                map: &map,
                step: &step,
                records_gate: &gate,
                records_up: &up,
                records_down: &down,
                activation: 0,
                glu_limit: &glu_limit,
                chunk_div: &chunk_div,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            };

            let k_ref = declared::prepared(
                &device,
                &entry,
                &specialization_on(&device, &statics, &[("TILE_M", 32), ("TILE_N", 64), ("TALL", 0), ("DOWN_TALL", 0)]),
            )
            .unwrap();
            let ref_vals = read_bf16(&k_ref.call(&charges, make_args()).unwrap().value);
            let (_, ref_nf) = r_bf16_metric(&ref_vals, &ref_vals);
            assert_eq!(ref_nf, 0, "{repr} reference TILE_M=32 TILE_N=64 had {ref_nf} non-finite values");

            let configs: [(&str, &[(&str, u64)]); 4] = [
                ("default", &[]),
                ("TM=64,TN=128", &[("TILE_M", 64), ("TILE_N", 128), ("TALL", 0), ("DOWN_TALL", 0)]),
                ("TM=32,TN=128", &[("TILE_M", 32), ("TILE_N", 128), ("TALL", 0), ("DOWN_TALL", 0)]),
                ("DOWN_TALL=1,TM=64,TN=128", &[("TILE_M", 64), ("TILE_N", 128), ("TALL", 0), ("DOWN_TALL", 1), ("DOWN_PACK", 0)]),
            ];
            for (label, params) in configs {
                let cand_spec = specialization_on(&device, &statics, params);
                let resolved = declared::declared_at(&device, &entry, &cand_spec).unwrap();
                let packed_form = resolved.param("PACK") == Some(1) || resolved.param("DOWN_PACK") == Some(1);
                let k_cand = declared::prepared(&device, &entry, &cand_spec).unwrap();
                let cand_vals = read_bf16(&k_cand.call(&charges, make_args()).unwrap().value);
                let (r_bf16, nf) = r_bf16_metric(&cand_vals, &ref_vals);
                assert_eq!(nf, 0, "{repr} {label}: non-finite={nf}");
                if packed_form {
                    let ref_pow: f64 = ref_vals.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
                    let err_pow: f64 = cand_vals
                        .iter()
                        .zip(&ref_vals)
                        .map(|(&c, &r)| (f64::from(c) - f64::from(r)).powi(2))
                        .sum();
                    let rel = (err_pow / ref_pow.max(f64::MIN_POSITIVE)).sqrt();
                    eprintln!("[metal-inkling2-parity] routed_experts {repr} {label} (PACK): nf={nf} r_bf16={r_bf16:.4} rel={rel:.4}");
                    assert!(rel <= 0.025, "{repr} {label}: packed rel={rel:.4} > 0.025");
                } else {
                    eprintln!("[metal-inkling2-parity] routed_experts {repr} {label}: nf={nf} r_bf16={r_bf16:.4}");
                    assert!(r_bf16 <= 2.0, "{repr} {label}: r_bf16={r_bf16:.4} > 2.0");
                }
            }
        }
    }
}

/// GPU parity for `nvfp4g16a4f` (recipe 2, four-over-six MAE -> SM120 FP4 MMA on CUDA,
/// native on Metal) and `mxfp8g32a8` (recipe 3, MXFP8 staged on CUDA & Metal) against the
/// canonical CPU operand recipe oracle across ties (`15x 1.25 + 6.0`), scale-4 wins
/// (`15x 2.25 + 6.0`), zero blocks, outliers, and ragged expert blocks in `routed_experts`
/// (expand + down) and decode/verify `routed_expand` + `routed_down`.
#[test]
fn operand_recipes_a4f_and_a8_parity() {
    use seismic_lang::lattice::RoundingCells;
    let cells = RoundingCells::of(DType::BF16).unwrap();
    let r_bf16_metric = |cand: &[f32], reference: &[f32]| -> (f64, usize, f32) {
        let mut sse = 0.0f64;
        let mut yard = 0.0f64;
        let mut nf = 0usize;
        let mut max_abs = 0.0f32;
        for (&c, &r) in cand.iter().zip(reference) {
            if !c.is_finite() || !r.is_finite() {
                nf += 1;
                continue;
            }
            let d = (c - r).abs();
            if d > max_abs {
                max_abs = d;
            }
            let diff = f64::from(c) - f64::from(r);
            sse += diff * diff;
            let r_bits = (r.to_bits() >> 16) & 0xffff;
            let cell = cells.width(r_bits).unwrap();
            yard += cell * cell / 12.0;
        }
        let ratio = if sse == 0.0 { 0.0 } else { (sse / yard.max(f64::MIN_POSITIVE)).sqrt() };
        (ratio, nf, max_abs)
    };
    let round_bf16 = |v: f32| -> f32 {
        if !v.is_finite() {
            return v;
        }
        let bits = v.to_bits();
        let rounded = bits.wrapping_add(0x7fffu32 + ((bits >> 16) & 1)) & 0xffff_0000;
        f32::from_bits(rounded)
    };

    for device in &seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(device);
        for (repr, recipe) in [
            ("nvfp4g16a4f", registry::OperandRecipe::Nvfp4FourOverSixMae),
            ("mxfp8g32a8", registry::OperandRecipe::Mxfp8Rows),
        ] {
            let (e, h, f, m, t) = (4usize, 256usize, 128usize, 64usize, 32usize);
            let make_w = |shape: &[u64], seed: u32| -> (seismic::Tensor, Vec<f32>) {
                let (el, mut bytes, mut vals) = packed_planes(device, repr, shape, seed);
                if repr == "mxfp8g32a8" {
                    // Replace any E4M3 NaN bytes (0x7F / 0xFF) with 0.0 (0x00) to match `*v = 0.0`
                    // in decoded reference; E8M0 scales from random_packets are in 117..120.
                    for b in &mut bytes {
                        if (*b & 0x7F) == 0x7F {
                            *b = 0x00;
                        }
                    }
                    for v in &mut vals {
                        if !v.is_finite() {
                            *v = 0.0;
                        }
                    }
                }
                (seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap(), vals)
            };
            let (gate, gate_vals) = make_w(&[e as u64, f as u64, h as u64], 811);
            let (up, up_vals) = make_w(&[e as u64, f as u64, h as u64], 813);
            let (down, down_vals) = make_w(&[e as u64, h as u64, f as u64], 815);

            // Build activation rows with special edge cases:
            // row 0: tie row (15x 1.25 + 6.0 per 16-block -> scale-6 must win)
            // row 1: scale-4 win row (15x 2.25 + 6.0 per 16-block -> scale-4 must win)
            // row 2: all-zero row
            // row 3: mixed zero block + outlier block
            // rows 4..m: multi-binade pattern
            let x_scale = if repr == "nvfp4g16a4f" { 1.5f32 } else { 0.25f32 };
            let mut norm_host = pattern(m * h, 817, x_scale);
            for blk in 0..(h / 16) {
                for j in 0..16 {
                    norm_host[blk * 16 + j] = if j == 0 { 6.0 } else { 1.25 };
                    norm_host[1 * h + blk * 16 + j] = if j == 0 { 6.0 } else { 2.25 };
                    norm_host[2 * h + blk * 16 + j] = 0.0;
                    norm_host[3 * h + blk * 16 + j] = if blk % 2 == 0 { 0.0 } else if j == 0 { 12.0 } else { -0.75 };
                }
            }
            for v in &mut norm_host {
                *v = round_bf16(*v);
            }
            let norm_t = bf16_tensor(device, &[m as u64, h as u64], &norm_host);

            let has_scale = repr == "nvfp4g16a4f";
            let gate_scales: Vec<f32> = if has_scale { vec![1.0, 0.75, 1.25, 0.5] } else { vec![] };
            let up_scales: Vec<f32> = if has_scale { vec![1.0, 1.25, 0.75, 1.5] } else { vec![] };
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let gate_scale = if has_scale { f32_tensor(device, &[e as u64], &gate_scales) } else { absent(device) };
            let up_scale = if has_scale { f32_tensor(device, &[e as u64], &up_scales) } else { absent(device) };

            // Ragged expert blocks including rows 0..4 in every expert.
            let counts = [17usize, 31, 33, 37];
            let mut blocks_host = Vec::new();
            let mut order_host = Vec::new();
            for (ex, &cnt) in counts.iter().enumerate() {
                let mut rem = cnt;
                let mut offset = 0usize;
                while rem > 0 {
                    let take = rem.min(t);
                    blocks_host.push(ex as i32);
                    for lane in 0..t {
                        if lane < take {
                            let row = if offset + lane < 4 { offset + lane } else { (ex * 13 + offset + lane) % m };
                            order_host.push(row as i32);
                        } else {
                            order_host.push(-1);
                        }
                    }
                    offset += take;
                    rem -= take;
                }
            }
            let b_used = blocks_host.len();
            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let mut statics = vec![("H", h as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n), ("LB", 0u64), ("CD", 1u64)];
            if device.backend() == seismic::BackendName::Metal {
                statics.push(("T", t as u64));
            }
            let first_t = i32_tensor(device, &[1], &[0]);
            let rows_t = i32_tensor(device, &[1], &[m as i32]);
            let used_t = i32_tensor(device, &[1], &[b_used as i32]);
            let blocks_t = i32_tensor(device, &[b_used as u64], &blocks_host);
            let order_t = i32_tensor(device, &[b_used as u64, t as u64], &order_host);
            let map = absent_map(device);
            let step = absent_step(device);
            let glu_limit = no_limit(device);
            let chunk_div = no_chunk_div(device);

            let kernel = declared::prepared(device, &entry, &specialization_on(device, &statics, &[])).unwrap();
            let got = read_bf16(
                &kernel
                    .call(
                        &charges,
                        routed_experts::Args {
                            first: &first_t,
                            rows: &rows_t,
                            normalized: &norm_t,
                            order: &order_t,
                            blocks: &blocks_t,
                            used: &used_t,
                            expert_gate: &gate,
                            expert_up: &up,
                            expert_down: &down,
                            map: &map,
                            step: &step,
                            records_gate: &gate,
                            records_up: &up,
                            records_down: &down,
                            activation: 0,
                            glu_limit: &glu_limit,
                            chunk_div: &chunk_div,
                            gate_scale: &gate_scale,
                            up_scale: &up_scale,
                        },
                    )
                    .unwrap()
                    .value,
            );

            // Compute independent CPU oracle reference using `apply_recipe`.
            let mut ref_out = vec![0.0f32; b_used * t * h];
            let mut quant_norm = vec![vec![0.0f32; h]; m];
            for row in 0..m {
                quant_norm[row].copy_from_slice(&norm_host[row * h..(row + 1) * h]);
                seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut quant_norm[row]);
            }
            for (b, &ex_i) in blocks_host.iter().enumerate() {
                let ex = ex_i as usize;
                let gs = if has_scale { gate_scales[ex] } else { 1.0 };
                let us = if has_scale { up_scales[ex] } else { 1.0 };
                for lane in 0..t {
                    let row_i = order_host[b * t + lane];
                    if row_i < 0 {
                        continue;
                    }
                    let x = &quant_norm[row_i as usize];
                    let mut prod = vec![0.0f32; f];
                    for c in 0..f {
                        let mut g_acc = 0.0f32;
                        let mut u_acc = 0.0f32;
                        let g_row = &gate_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                        let u_row = &up_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                        for k in 0..h {
                            g_acc += x[k] * g_row[k];
                            u_acc += x[k] * u_row[k];
                        }
                        let g_s = round_bf16(g_acc * gs);
                        let u_s = round_bf16(u_acc * us);
                        let silu = round_bf16(g_s / (1.0 + (-g_s).exp()));
                        prod[c] = round_bf16(silu * u_s);
                    }
                    seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut prod);
                    for c in 0..h {
                        let mut d_acc = 0.0f32;
                        let d_row = &down_vals[(ex * h + c) * f..(ex * h + c + 1) * f];
                        for k in 0..f {
                            d_acc += prod[k] * d_row[k];
                        }
                        ref_out[(b * t + lane) * h + c] = round_bf16(d_acc);
                    }
                }
            }
            // Compare only live rows (padding lanes are unspecified).
            let mut live_got = Vec::new();
            let mut live_ref = Vec::new();
            for b in 0..b_used {
                for lane in 0..t {
                    if order_host[b * t + lane] >= 0 {
                        let base = (b * t + lane) * h;
                        live_got.extend_from_slice(&got[base..base + h]);
                        live_ref.extend_from_slice(&ref_out[base..base + h]);
                    }
                }
            }
            let (r_bf16, nf, max_abs) = r_bf16_metric(&live_got, &live_ref);
            eprintln!(
                "[operand-recipe-parity] {:?} routed_experts {repr}: nf={nf} r_bf16={r_bf16:.4} max_abs={max_abs:.6}",
                device.backend()
            );
            assert_eq!(nf, 0, "{:?} {repr}: non-finite={nf}", device.backend());
            assert!(
                r_bf16 <= 8.0,
                "{:?} {repr}: r_bf16={r_bf16:.4} > 8.0 (max_abs={max_abs:.6})",
                device.backend()
            );

            // M=1 decode parity (`routed_gate_up` + `routed_down`, exercising `shared_row` -> `form_row`)
            // across all edge-case rows (tie, scale-4 win, all-zero, mixed zero/outlier, multi-binade).
            let k_dec = 2usize;
            let gu_entry = routed_gate_up::native_entry_with(routed_gate_up::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
            });
            let gu_statics = vec![("H", h as u64), ("K", k_dec as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n)];
            let gu_kernel = declared::prepared(
                device,
                &gu_entry,
                &decode_specialization::<routed_gate_up::Entry>(device, &gu_statics, &[]),
            )
            .unwrap();
            let dn_entry = routed_down::native_entry_with(routed_down::Elements {
                A: seismic::Element::bf16(),
                R: seismic::Element::f32(),
                EDW: down.element(),
            });
            let dn_statics = vec![("H", h as u64), ("K", k_dec as u64), ("F", f as u64)];
            let dn_kernel = declared::prepared(
                device,
                &dn_entry,
                &decode_specialization::<routed_down::Entry>(device, &dn_statics, &[]),
            )
            .unwrap();
            let routes_dec = i32_tensor(device, &[1, k_dec as u64], &[0, 1]);
            let weights_dec = f32_tensor(device, &[1, k_dec as u64], &[0.6, 0.4]);
            let base_dec = f32_tensor(device, &[1, h as u64], &vec![0.0f32; h]);
            let policy_dec = i32_tensor(device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);
            let mut dec_got = Vec::new();
            let mut dec_ref = Vec::new();
            for row_idx in 0..5usize {
                let row_t = bf16_tensor(device, &[1, h as u64], &norm_host[row_idx * h..(row_idx + 1) * h]);
                let prod_t = gu_kernel
                    .call(
                        &charges,
                        routed_gate_up::Args {
                            normalized: &row_t,
                            routes: &routes_dec,
                            sources: &no_sources(device, 1, k_dec as u64),
                            expert_gate: &gate,
                            expert_up: &up,
                            tier_gate: &no_tier(&gate),
                            tier_up: &no_tier(&up),
                            activation: 0,
                            glu_limit: &glu_limit,
                            gate_scale: &gate_scale,
                            up_scale: &up_scale,
                        },
                    )
                    .unwrap()
                    .value;
                let out_t = dn_kernel
                    .call(
                        &charges,
                        routed_down::Args {
                            base: &base_dec,
                            product: &prod_t,
                            routes: &routes_dec,
                            sources: &no_sources(device, 1, k_dec as u64),
                            weights: &weights_dec,
                            expert_down: &down,
                            tier_down: &no_tier(&down),
                            policy: &policy_dec,
                        },
                    )
                    .unwrap()
                    .value;
                dec_got.extend_from_slice(&read_f32(&out_t));
                let x = &quant_norm[row_idx];
                let mut sum_h = vec![0.0f32; h];
                for (slot, (ex, wt)) in [(0usize, 0.6f32), (1usize, 0.4f32)].into_iter().enumerate() {
                    let _ = slot;
                    let gs = if has_scale { gate_scales[ex] } else { 1.0 };
                    let us = if has_scale { up_scales[ex] } else { 1.0 };
                    let mut prod = vec![0.0f32; f];
                    for c in 0..f {
                        let mut g_acc = 0.0f32;
                        let mut u_acc = 0.0f32;
                        let g_row = &gate_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                        let u_row = &up_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                        for k in 0..h {
                            g_acc += x[k] * g_row[k];
                            u_acc += x[k] * u_row[k];
                        }
                        let g_s = round_bf16(g_acc * gs);
                        let u_s = round_bf16(u_acc * us);
                        let silu = round_bf16(g_s / (1.0 + (-g_s).exp()));
                        prod[c] = round_bf16(silu * u_s);
                    }
                    seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut prod);
                    for c in 0..h {
                        let mut d_acc = 0.0f32;
                        let d_row = &down_vals[(ex * h + c) * f..(ex * h + c + 1) * f];
                        for k in 0..f {
                            d_acc += prod[k] * d_row[k];
                        }
                        sum_h[c] += round_bf16(d_acc) * wt;
                    }
                }
                dec_ref.extend_from_slice(&sum_h);
            }
            let (dr_bf16, dnf, dmax_abs) = r_bf16_metric(&dec_got, &dec_ref);
            eprintln!(
                "[operand-recipe-parity] {:?} decode_m1 {repr}: nf={dnf} r_bf16={dr_bf16:.4} max_abs={dmax_abs:.6}",
                device.backend()
            );
            assert_eq!(dnf, 0, "{:?} decode_m1 {repr}: non-finite={dnf}", device.backend());
            assert!(
                dr_bf16 <= 8.0,
                "{:?} decode_m1 {repr}: r_bf16={dr_bf16:.4} > 8.0 (max_abs={dmax_abs:.6})",
                device.backend()
            );
        }
    }
}

/// Isolated `routed_experts` timing (`M=1024, E=128, K=8, H=2304, F=1152`) comparing
/// `nvfp4g16` (W4A16) vs `nvfp4g16a4` (W4A4 amax/6 SM120 FP4 MMA) vs `nvfp4g16a4f`
/// (W4A4 four-over-six MAE SM120 FP4 MMA) vs `mxfp8g32a8` (MXFP8 staged).
#[test]
#[ignore]
fn routed_experts_sm120_w4a16_vs_w4a4_bench() {
    for device in &seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(device);
        let (e, k_top, h, f, t) = (128usize, 8usize, 2304usize, 1152usize, 32usize);
        for m in [1024usize, 4096usize] {
        let blocks_per_ex = (m * k_top) / (e * t);
        let mut blocks_host = Vec::with_capacity(e * blocks_per_ex);
        let mut order_host = Vec::with_capacity(e * blocks_per_ex * t);
        for ex in 0..e {
            for blk in 0..blocks_per_ex {
                blocks_host.push(ex as i32);
                for lane in 0..t {
                    order_host.push(((ex * (blocks_per_ex * t) + blk * t + lane) % m) as i32);
                }
            }
        }
        let b_used = blocks_host.len();
        let norm_t = bf16_tensor(device, &[m as u64, h as u64], &pattern(m * h, 901, 1.0));
        let first_t = i32_tensor(device, &[1], &[0]);
        let rows_t = i32_tensor(device, &[1], &[m as i32]);
        let used_t = i32_tensor(device, &[1], &[b_used as i32]);
        let blocks_t = i32_tensor(device, &[b_used as u64], &blocks_host);
        let order_t = i32_tensor(device, &[b_used as u64, t as u64], &order_host);
        let map = absent_map(device);
        let step = absent_step(device);
        let glu_limit = no_limit(device);
        let chunk_div = no_chunk_div(device);

        let layout = resident_layout(device);
        for repr in ["nvfp4g16", "nvfp4g16a4", "nvfp4g16a4f", "mxfp8g32", "mxfp8g32a8"] {
            let rows_id = registry::storage(repr, layout).unwrap();
            let info = registry::representation_info(rows_id);
            let el = seismic::Element::named(info.name).unwrap();
            let registry::RepresentationKind::PackedRows(rows) = &info.kind else {
                panic!("{repr} is not packed rows");
            };
            let make_w = |shape: &[u64]| -> seismic::Tensor {
                let bytes_len = rows.bytes(shape).unwrap() as usize;
                // Deterministic non-NaN packed pattern (0x33 = valid E2M1/UE4M3/E4M3/UE8M0 bytes).
                let bytes = vec![0x33u8; bytes_len];
                seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap()
            };
            let gate = make_w(&[e as u64, f as u64, h as u64]);
            let up = make_w(&[e as u64, f as u64, h as u64]);
            let down = make_w(&[e as u64, h as u64, f as u64]);
            let has_scale = repr.starts_with("nvfp4");
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let gate_scale = if has_scale { f32_tensor(device, &[e as u64], &vec![1.0f32; e]) } else { absent(device) };
            let up_scale = if has_scale { f32_tensor(device, &[e as u64], &vec![1.0f32; e]) } else { absent(device) };
            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let mut statics = vec![("H", h as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n), ("LB", 0u64), ("CD", 1u64)];
            if device.backend() == seismic::BackendName::Metal {
                statics.push(("T", t as u64));
            }
            let configs: &[(&str, &[(&str, u64)])] = if repr == "nvfp4g16" || repr == "mxfp8g32" {
                &[
                    ("op1-bm32", &[("INT8", 0), ("OPERAND", 1), ("BM", 32)]),
                    ("op1-bm64", &[("INT8", 0), ("OPERAND", 1), ("BM", 64)]),
                ]
            } else if repr == "mxfp8g32a8" {
                &[
                    ("mxfp8-bm32", &[("INT8", 0), ("OPERAND", 0), ("BM", 32)]),
                    ("mxfp8-bm64", &[("INT8", 0), ("OPERAND", 0), ("BM", 64)]),
                    ("mxfp8-bm128", &[("INT8", 0), ("OPERAND", 0), ("BM", 128)]),
                ]
            } else {
                &[
                    ("fp4-bm32", &[("INT8", 0), ("OPERAND", 0), ("BM", 32)]),
                    ("fp4-bm64", &[("INT8", 0), ("OPERAND", 0), ("BM", 64)]),
                    ("fp4-bm128", &[("INT8", 0), ("OPERAND", 0), ("BM", 128)]),
                ]
            };
            let total_flops = 6.0 * (m * k_top) as f64 * (h as f64) * (f as f64);
            for (cfg_label, params) in configs {
                let kernel = declared::prepared(device, &entry, &specialization_on(device, &statics, params)).unwrap();
                let make_args = || routed_experts::Args {
                    first: &first_t,
                    rows: &rows_t,
                    normalized: &norm_t,
                    order: &order_t,
                    blocks: &blocks_t,
                    used: &used_t,
                    expert_gate: &gate,
                    expert_up: &up,
                    expert_down: &down,
                    map: &map,
                    step: &step,
                    records_gate: &gate,
                    records_up: &up,
                    records_down: &down,
                    activation: 0,
                    glu_limit: &glu_limit,
                    chunk_div: &chunk_div,
                    gate_scale: &gate_scale,
                    up_scale: &up_scale,
                };
                for _ in 0..3 {
                    let _ = kernel.call(&charges, make_args()).unwrap();
                }
                let mut per_launch: std::collections::BTreeMap<usize, Vec<f64>> = std::collections::BTreeMap::new();
                let mut totals_us = Vec::with_capacity(10);
                for _ in 0..10 {
                    let trace = device.trace_submissions(seismic::TraceDetail::Launches).unwrap();
                    let _ = kernel.call(&charges, make_args()).unwrap();
                    let subs = trace.collect().unwrap();
                    let mut tot = 0.0f64;
                    for sub in &subs {
                        for l in &sub.launches {
                            if let Some((s, e)) = l.device {
                                let us = (e - s) * 1e6;
                                tot += us;
                                per_launch.entry(l.launch).or_default().push(us);
                            }
                        }
                    }
                    totals_us.push(tot);
                }
                totals_us.sort_by(|a, b| a.total_cmp(b));
                let med_us = totals_us[totals_us.len() / 2];
                let min_us = totals_us[0];
                let tflops = total_flops / (med_us * 1e-6) / 1e12;
                let mut breakdown = Vec::new();
                let programs = kernel.launch_programs();
                for (ord, mut vals) in per_launch {
                    vals.sort_by(|a, b| a.total_cmp(b));
                    let stat = |name: &str| -> Option<u64> {
                        let p = programs.get(ord)?.as_ref()?;
                        let s = p.statistics.iter().find(|s| s.name == name)?;
                        match s.value {
                            seismic::StatisticValue::Uint(v) => Some(v),
                            _ => None,
                        }
                    };
                    if let (Some(regs), Some(lmem)) = (stat("registers"), stat("local bytes")) {
                        breakdown.push(format!("L{ord}={:.1}us({regs}r/{lmem}B)", vals[vals.len() / 2]));
                    } else {
                        breakdown.push(format!("L{ord}={:.1}us", vals[vals.len() / 2]));
                    }
                }
                eprintln!(
                    "[sm120-bench] M={m:4} {repr:12} {cfg_label:9}: med={med_us:7.1} us ({tflops:5.1} TF) min={min_us:7.1} us | {}",
                    breakdown.join(" ")
                );
            }
        }
        }

        // M=1 decode GEMV timing (`routed_gate_up` + `routed_down`) for Inkling-2-Mini shape
        // (`E=128, K=8, H=2304, F=1152`) across W4A16 vs W4A4f and W8A16 vs W8A8.
        let layout = resident_layout(device);
        let norm_m1 = bf16_tensor(device, &[1, h as u64], &pattern(h, 911, 1.0));
        let prod_m1 = bf16_tensor(device, &[1, k_top as u64, f as u64], &pattern(k_top * f, 913, 1.0));
        let routes_m1 = i32_tensor(device, &[1, k_top as u64], &(0..k_top as i32).collect::<Vec<_>>());
        let weights_m1 = f32_tensor(device, &[1, k_top as u64], &vec![0.125f32; k_top]);
        let base_m1 = f32_tensor(device, &[1, h as u64], &vec![0.0f32; h]);
        let policy_m1 = i32_tensor(device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);
        let glu_limit = no_limit(device);
        for repr in ["nvfp4g16", "nvfp4g16a4f", "mxfp8g32", "mxfp8g32a8"] {
            let rows_id = registry::storage(repr, layout).unwrap();
            let info = registry::representation_info(rows_id);
            let el = seismic::Element::named(info.name).unwrap();
            let registry::RepresentationKind::PackedRows(rows) = &info.kind else {
                panic!("{repr} is not packed rows");
            };
            let make_w = |shape: &[u64]| -> seismic::Tensor {
                let bytes = vec![0x33u8; rows.bytes(shape).unwrap() as usize];
                seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap()
            };
            let gate = make_w(&[e as u64, f as u64, h as u64]);
            let up = make_w(&[e as u64, f as u64, h as u64]);
            let down = make_w(&[e as u64, h as u64, f as u64]);
            let has_scale = repr.starts_with("nvfp4");
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let gate_scale = if has_scale { f32_tensor(device, &[e as u64], &vec![1.0f32; e]) } else { absent(device) };
            let up_scale = if has_scale { f32_tensor(device, &[e as u64], &vec![1.0f32; e]) } else { absent(device) };
            let gu_entry = routed_gate_up::native_entry_with(routed_gate_up::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
            });
            let gu_statics = vec![("H", h as u64), ("K", k_top as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n)];
            let gu_k = declared::prepared(
                device,
                &gu_entry,
                &decode_specialization::<routed_gate_up::Entry>(device, &gu_statics, &[]),
            )
            .unwrap();
            let dn_entry = routed_down::native_entry_with(routed_down::Elements {
                A: seismic::Element::bf16(),
                R: seismic::Element::f32(),
                EDW: down.element(),
            });
            let dn_statics = vec![("H", h as u64), ("K", k_top as u64), ("F", f as u64)];
            let dn_k = declared::prepared(
                device,
                &dn_entry,
                &decode_specialization::<routed_down::Entry>(device, &dn_statics, &[]),
            )
            .unwrap();
            let time_us = |mut f_run: Box<dyn FnMut()>| -> f64 {
                for _ in 0..5 {
                    f_run();
                }
                let mut ts = Vec::with_capacity(20);
                for _ in 0..20 {
                    let trace = device.trace_submissions(seismic::TraceDetail::Launches).unwrap();
                    f_run();
                    let subs = trace.collect().unwrap();
                    let mut tot = 0.0f64;
                    for sub in &subs {
                        for l in &sub.launches {
                            if let Some((s, e)) = l.device {
                                tot += (e - s) * 1e6;
                            }
                        }
                    }
                    ts.push(tot);
                }
                ts.sort_by(|a, b| a.total_cmp(b));
                ts[ts.len() / 2]
            };
            let gu_us = time_us(Box::new(|| {
                let _ = gu_k
                    .call(
                        &charges,
                        routed_gate_up::Args {
                            normalized: &norm_m1,
                            routes: &routes_m1,
                            sources: &no_sources(device, 1, k_top as u64),
                            expert_gate: &gate,
                            expert_up: &up,
                            tier_gate: &no_tier(&gate),
                            tier_up: &no_tier(&up),
                            activation: 0,
                            glu_limit: &glu_limit,
                            gate_scale: &gate_scale,
                            up_scale: &up_scale,
                        },
                    )
                    .unwrap();
            }));
            let dn_us = time_us(Box::new(|| {
                let _ = dn_k
                    .call(
                        &charges,
                        routed_down::Args {
                            base: &base_m1,
                            product: &prod_m1,
                            routes: &routes_m1,
                            sources: &no_sources(device, 1, k_top as u64),
                            weights: &weights_m1,
                            expert_down: &down,
                            tier_down: &no_tier(&down),
                            policy: &policy_m1,
                        },
                    )
                    .unwrap();
            }));
            let kstat = |progs: &[Option<seismic::LaunchProgram>]| -> String {
                let mut parts = Vec::new();
                for (i, p) in progs.iter().enumerate() {
                    if let Some(p) = p.as_ref() {
                        let g = |n: &str| p.statistics.iter().find(|s| s.name == n).and_then(|s| match s.value {
                            seismic::StatisticValue::Uint(v) => Some(v),
                            _ => None,
                        });
                        if let (Some(r), Some(l)) = (g("registers"), g("local bytes")) {
                            parts.push(format!("L{i}:{r}r/{l}B"));
                        }
                    }
                }
                parts.join(",")
            };
            eprintln!(
                "[sm120-m1-decode] {repr:12}: gate_up={gu_us:6.2} us ({}) down={dn_us:6.2} us ({}) total={:6.2} us",
                kstat(&gu_k.launch_programs()),
                kstat(&dn_k.launch_programs()),
                gu_us + dn_us
            );
        }
    }
}

/// Bit-exact parity (`nf=0, r_bf16=0.0000`) for `routed_gate_up` and `routed_down`
/// at `M=1` (`choice`/`summed`) and `M=8` (`gathered`) across operand recipes
/// 0 (`nvfp4g16`), 1 (`nvfp4g16a4`), 2 (`nvfp4g16a4f`), and 3 (`mxfp8g32a8`).
#[test]
fn routed_m1_and_m8_operand_recipes_parity() {
    use seismic_lang::lattice::RoundingCells;
    let cells = RoundingCells::of(DType::BF16).unwrap();
    let r_bf16_metric = |cand: &[f32], reference: &[f32]| -> (f64, usize, f32) {
        let mut sse = 0.0f64;
        let mut yard = 0.0f64;
        let mut nf = 0usize;
        let mut max_abs = 0.0f32;
        for (&c, &r) in cand.iter().zip(reference) {
            if !c.is_finite() || !r.is_finite() {
                nf += 1;
                continue;
            }
            let d = (c - r).abs();
            if d > max_abs {
                max_abs = d;
            }
            let diff = f64::from(c) - f64::from(r);
            sse += diff * diff;
            let r_bits = (r.to_bits() >> 16) & 0xffff;
            let cell = cells.width(r_bits).unwrap();
            yard += cell * cell / 12.0;
        }
        let ratio = if sse == 0.0 { 0.0 } else { (sse / yard.max(f64::MIN_POSITIVE)).sqrt() };
        (ratio, nf, max_abs)
    };
    let round_bf16 = |v: f32| -> f32 {
        if !v.is_finite() {
            return v;
        }
        let bits = v.to_bits();
        let rounded = bits.wrapping_add(0x7fffu32 + ((bits >> 16) & 1)) & 0xffff_0000;
        f32::from_bits(rounded)
    };

    for device in &seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(device);
        for &(e, h, f, k_dec, m_list) in &[
            (8usize, 256usize, 128usize, 4usize, &[1usize, 8usize][..]),
            (8usize, 2048usize, 512usize, 8usize, &[1usize][..]),
        ] {
        for repr in ["nvfp4g16", "nvfp4g16a4", "nvfp4g16a4f", "mxfp8g32a8"] {
            let recipe = registry::representation_info(registry::representation(repr).unwrap()).operands;
            let make_w = |shape: &[u64], seed: u32| -> (seismic::Tensor, Vec<f32>) {
                let (el, mut bytes, mut vals) = packed_planes(device, repr, shape, seed);
                if repr == "mxfp8g32a8" {
                    for b in &mut bytes {
                        if (*b & 0x7F) == 0x7F {
                            *b = 0x00;
                        }
                    }
                    for v in &mut vals {
                        if !v.is_finite() {
                            *v = 0.0;
                        }
                    }
                }
                (seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap(), vals)
            };
            let (gate, gate_vals) = make_w(&[e as u64, f as u64, h as u64], 921);
            let (up, up_vals) = make_w(&[e as u64, f as u64, h as u64], 923);
            let (down, down_vals) = make_w(&[e as u64, h as u64, f as u64], 925);
            let has_scale = repr.starts_with("nvfp4");
            let gate_scales: Vec<f32> = if has_scale {
                (0..e).map(|i| 0.5 + 0.125 * (i as f32)).collect()
            } else {
                vec![]
            };
            let up_scales: Vec<f32> = if has_scale {
                (0..e).map(|i| 1.25 - 0.0625 * (i as f32)).collect()
            } else {
                vec![]
            };
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let gate_scale = if has_scale { f32_tensor(device, &[e as u64], &gate_scales) } else { absent(device) };
            let up_scale = if has_scale { f32_tensor(device, &[e as u64], &up_scales) } else { absent(device) };
            let glu_limit = no_limit(device);

            let gu_entry = routed_gate_up::native_entry_with(routed_gate_up::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
            });
            let gu_statics = vec![("H", h as u64), ("K", k_dec as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n)];
            // CPU defaults `INT8 = 1` (Q8-quantized activations) for rounded packed
            // weights (`nvfp4g16`), which carries ~0.4% Q8 quantization error vs the
            // exact BF16/F32 reference below. Pin `INT8 = 0` on CPU to check the exact
            // operand-recipe arithmetic within 1 BF16 ULP, and separately verify CPU's
            // default `INT8 = 1` Q8 path stays within the standard relative-L2 bound.
            let exact_params: &[(&'static str, u64)] = if is_cpu(device) { &[("INT8", 0)] } else { &[] };
            let gu_k = declared::prepared(
                device,
                &gu_entry,
                &decode_specialization::<routed_gate_up::Entry>(device, &gu_statics, exact_params),
            )
            .unwrap();
            let dn_entry = routed_down::native_entry_with(routed_down::Elements {
                A: seismic::Element::bf16(),
                R: seismic::Element::f32(),
                EDW: down.element(),
            });
            let dn_statics = vec![("H", h as u64), ("K", k_dec as u64), ("F", f as u64)];
            let dn_k = declared::prepared(
                device,
                &dn_entry,
                &decode_specialization::<routed_down::Entry>(device, &dn_statics, exact_params),
            )
            .unwrap();
            let cpu_q8 = (is_cpu(device) && repr == "nvfp4g16").then(|| {
                let gu_q8 = declared::prepared(
                    device,
                    &gu_entry,
                    &decode_specialization::<routed_gate_up::Entry>(device, &gu_statics, &[]),
                )
                .unwrap();
                let dn_q8 = declared::prepared(
                    device,
                    &dn_entry,
                    &decode_specialization::<routed_down::Entry>(device, &dn_statics, &[]),
                )
                .unwrap();
                (gu_q8, dn_q8)
            });
            let policy = i32_tensor(device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);

            for &m_rows in m_list {
                let x_scale = if repr == "mxfp8g32a8" { 0.25f32 } else { 1.5f32 };
                let mut norm_host = pattern(m_rows * h, 931 + m_rows as u32, x_scale);
                for v in &mut norm_host {
                    *v = round_bf16(*v);
                }
                let mut routes_host = Vec::with_capacity(m_rows * k_dec);
                let mut weights_host = Vec::with_capacity(m_rows * k_dec);
                for row in 0..m_rows {
                    for slot in 0..k_dec {
                        routes_host.push(((row * 3 + slot) % e) as i32);
                        weights_host.push(0.1 + 0.1 * (slot as f32));
                    }
                }
                let norm_t = bf16_tensor(device, &[m_rows as u64, h as u64], &norm_host);
                let routes_t = i32_tensor(device, &[m_rows as u64, k_dec as u64], &routes_host);
                let weights_t = f32_tensor(device, &[m_rows as u64, k_dec as u64], &weights_host);
                let base_t = f32_tensor(device, &[m_rows as u64, h as u64], &vec![0.0f32; m_rows * h]);

                let prod_t = gu_k
                    .call(
                        &charges,
                        routed_gate_up::Args {
                            normalized: &norm_t,
                            routes: &routes_t,
                            sources: &no_sources(device, m_rows as u64, k_dec as u64),
                            expert_gate: &gate,
                            expert_up: &up,
                            tier_gate: &no_tier(&gate),
                            tier_up: &no_tier(&up),
                            activation: 0,
                            glu_limit: &glu_limit,
                            gate_scale: &gate_scale,
                            up_scale: &up_scale,
                        },
                    )
                    .unwrap()
                    .value;
                let out_t = dn_k
                    .call(
                        &charges,
                        routed_down::Args {
                            base: &base_t,
                            product: &prod_t,
                            routes: &routes_t,
                            sources: &no_sources(device, m_rows as u64, k_dec as u64),
                            weights: &weights_t,
                            expert_down: &down,
                            tier_down: &no_tier(&down),
                            policy: &policy,
                        },
                    )
                    .unwrap()
                    .value;
                let got_prod = read_bf16(&prod_t);
                let got_out = read_f32(&out_t);

                let mut ref_prod = Vec::with_capacity(m_rows * k_dec * f);
                let mut ref_out = Vec::with_capacity(m_rows * h);
                for row in 0..m_rows {
                    let mut x = norm_host[row * h..(row + 1) * h].to_vec();
                    seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut x);
                    let mut sum_h = vec![0.0f32; h];
                    for slot in 0..k_dec {
                        let ex = routes_host[row * k_dec + slot] as usize;
                        let wt = weights_host[row * k_dec + slot];
                        let gs = if has_scale { gate_scales[ex] } else { 1.0 };
                        let us = if has_scale { up_scales[ex] } else { 1.0 };
                        let mut prod = vec![0.0f32; f];
                        for c in 0..f {
                            let mut g_acc = 0.0f32;
                            let mut u_acc = 0.0f32;
                            let g_row = &gate_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                            let u_row = &up_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                            for k in 0..h {
                                g_acc += x[k] * g_row[k];
                                u_acc += x[k] * u_row[k];
                            }
                            let g_s = round_bf16(g_acc * gs);
                            let u_s = round_bf16(u_acc * us);
                            let silu = round_bf16(g_s / (1.0 + (-g_s).exp()));
                            prod[c] = round_bf16(silu * u_s);
                        }
                        ref_prod.extend_from_slice(&prod);
                        seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut prod);
                        for c in 0..h {
                            let mut d_acc = 0.0f32;
                            let d_row = &down_vals[(ex * h + c) * f..(ex * h + c + 1) * f];
                            for k in 0..f {
                                d_acc += prod[k] * d_row[k];
                            }
                            sum_h[c] += round_bf16(d_acc) * wt;
                        }
                    }
                    ref_out.extend_from_slice(&sum_h);
                }
                let (pr, pnf, pmax) = r_bf16_metric(&got_prod, &ref_prod);
                let (dr, dnf, dmax) = r_bf16_metric(&got_out, &ref_out);
                eprintln!(
                    "[m1-m8-parity] {:?} H={h} F={f} K={k_dec} M={m_rows} {repr:12}: gate_up(nf={pnf} r_bf16={pr:.4} max_abs={pmax:.6}) down(nf={dnf} r_bf16={dr:.4} max_abs={dmax:.6})",
                    device.backend()
                );
                assert_eq!(pnf, 0, "{:?} M={m_rows} {repr} gate_up non-finite", device.backend());
                assert_eq!(dnf, 0, "{:?} M={m_rows} {repr} down non-finite", device.backend());
                assert!(pr <= 1.0, "{:?} M={m_rows} {repr} gate_up r_bf16={pr:.4}", device.backend());
                assert!(dr <= 1.0, "{:?} M={m_rows} {repr} down r_bf16={dr:.4}", device.backend());
                if let Some((gu_q8, dn_q8)) = &cpu_q8 {
                    let q8_prod_t = gu_q8
                        .call(
                            &charges,
                            routed_gate_up::Args {
                                normalized: &norm_t,
                                routes: &routes_t,
                                sources: &no_sources(device, m_rows as u64, k_dec as u64),
                                expert_gate: &gate,
                                expert_up: &up,
                                tier_gate: &no_tier(&gate),
                                tier_up: &no_tier(&up),
                                activation: 0,
                                glu_limit: &glu_limit,
                                gate_scale: &gate_scale,
                                up_scale: &up_scale,
                            },
                        )
                        .unwrap()
                        .value;
                    let q8_out_t = dn_q8
                        .call(
                            &charges,
                            routed_down::Args {
                                base: &base_t,
                                product: &q8_prod_t,
                                routes: &routes_t,
                                sources: &no_sources(device, m_rows as u64, k_dec as u64),
                                weights: &weights_t,
                                expert_down: &down,
                                tier_down: &no_tier(&down),
                                policy: &policy,
                            },
                        )
                        .unwrap()
                        .value;
                    let got_q8_prod = read_bf16(&q8_prod_t);
                    let got_q8_out = read_f32(&q8_out_t);
                    assert_arithmetic(
                        &format!("Cpu M={m_rows} {repr} INT8=1 gate_up"),
                        &got_q8_prod,
                        &ref_prod,
                        true,
                        &[],
                    );
                    assert_arithmetic(
                        &format!("Cpu M={m_rows} {repr} INT8=1 down"),
                        &got_q8_out,
                        &ref_out,
                        true,
                        &[],
                    );
                }
            }
        }
        }
    }
}

/// Discriminator bench for SM120 `routed_experts` (`H=2304, F=1152, E=128, K=8`)
/// across balanced (`M=2048`, 128 rows/expert), realistic skewed (`M=2048`, Zipf 0.5),
/// and short-expert skewed (`M=1024`, Zipf 0.5) routing distributions.
/// Prints per-launch timings (`L0`..`L4`), total med/min us, TFLOP/s, padded row counts
/// for `BM=64` vs `BM=128`, and CUBIN `registers`, `local bytes`, `static shared bytes`,
/// `max threads per block`, and launched grid/dynamic SMEM.
#[test]
#[ignore]
fn routed_experts_sm120_2cta_discriminator() {
    for device in &seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(device);
        let (e, k_top, h, f, t) = (128usize, 8usize, 2304usize, 1152usize, 32usize);

        // Build Zipf 1/(r+1)^0.5 routes matching `tuning/routed.rs` (distinct experts/row).
        let zipf_routes = |m: usize| -> Vec<i32> {
            let stride = 101usize;
            let popularity: Vec<f64> = (0..e).map(|r| 1.0 / ((r + 1) as f64).powf(0.5)).collect();
            let total: f64 = popularity.iter().sum();
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut out = Vec::with_capacity(m * k_top);
            for _ in 0..m {
                let mut taken = vec![false; e];
                let mut remaining = total;
                for _ in 0..k_top {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let mut target = (state >> 11) as f64 / (1_u64 << 53) as f64 * remaining;
                    let mut rank = 0;
                    for c in (0..e).filter(|&c| !taken[c]) {
                        rank = c;
                        target -= popularity[c];
                        if target < 0.0 {
                            break;
                        }
                    }
                    taken[rank] = true;
                    remaining -= popularity[rank];
                    out.push(((rank * stride) % e) as i32);
                }
            }
            out
        };

        let balanced_routes = |m: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(m * k_top);
            for row in 0..m {
                for slot in 0..k_top {
                    out.push(((row * k_top + slot) % e) as i32);
                }
            }
            out
        };

        let build_grouped = |routes: &[i32]| -> (Vec<i32>, Vec<i32>, Vec<usize>) {
            let mut by_ex: Vec<Vec<i32>> = vec![Vec::new(); e];
            for (flat, &ex) in routes.iter().enumerate() {
                by_ex[ex as usize].push((flat / k_top) as i32);
            }
            let counts: Vec<usize> = by_ex.iter().map(|v| v.len()).collect();
            let mut blocks_host = Vec::new();
            let mut order_host = Vec::new();
            for (ex, rows_of_ex) in by_ex.iter().enumerate() {
                for chunk in rows_of_ex.chunks(t) {
                    blocks_host.push(ex as i32);
                    for &r in chunk {
                        order_host.push(r);
                    }
                    for _ in chunk.len()..t {
                        order_host.push(-1);
                    }
                }
            }
            (blocks_host, order_host, counts)
        };

        let layout = resident_layout(device);
        let map = absent_map(device);
        let step = absent_step(device);
        let glu_limit = no_limit(device);
        let chunk_div = no_chunk_div(device);

        // Pre-allocate weights per repr once so we reuse across all 3 distributions.
        let reprs = ["nvfp4g16a4f", "mxfp8g32a8"];
        let mut weights = Vec::new();
        for repr in reprs {
            let rows_id = registry::storage(repr, layout).unwrap();
            let info = registry::representation_info(rows_id);
            let el = seismic::Element::named(info.name).unwrap();
            let registry::RepresentationKind::PackedRows(rows) = &info.kind else {
                panic!("{repr} is not packed rows");
            };
            let make_w = |shape: &[u64]| -> seismic::Tensor {
                let bytes = vec![0x33u8; rows.bytes(shape).unwrap() as usize];
                seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap()
            };
            let gate = make_w(&[e as u64, f as u64, h as u64]);
            let up = make_w(&[e as u64, f as u64, h as u64]);
            let down = make_w(&[e as u64, h as u64, f as u64]);
            let has_scale = repr.starts_with("nvfp4");
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let gate_scale = if has_scale {
                f32_tensor(device, &[e as u64], &vec![1.0f32; e])
            } else {
                absent(device)
            };
            let up_scale = if has_scale {
                f32_tensor(device, &[e as u64], &vec![1.0f32; e])
            } else {
                absent(device)
            };
            weights.push((repr, gate, up, down, sc_n, gate_scale, up_scale));
        }

        let scenarios: [(&str, usize, Vec<i32>); 4] = [
            ("balanced_M2048", 2048, balanced_routes(2048)),
            ("skewed_M2048", 2048, zipf_routes(2048)),
            ("short_M1024", 1024, zipf_routes(1024)),
            ("exact64_M1024", 1024, balanced_routes(1024)),
        ];

        for (dist_name, m, routes) in &scenarios {
            let (blocks_host, order_host, mut counts) = build_grouped(routes);
            let b_used = blocks_host.len();
            let pad64: usize = counts.iter().map(|&c| 64 * c.div_ceil(64)).sum();
            let pad128: usize = counts.iter().map(|&c| 128 * c.div_ceil(128)).sum();
            counts.sort_unstable();
            let active_rows = m * k_top;
            eprintln!(
                "\n[2cta-disc] === {dist_name} (M={m}, E={e}, K={k_top}, H={h}, F={f}, blocks={b_used}) rows/ex: min={} med={} max={} | padded_rows: BM64={pad64} ({:.1}% pad) BM128={pad128} ({:.1}% pad) ===",
                counts[0],
                counts[counts.len() / 2],
                counts[counts.len() - 1],
                100.0 * (pad64 - active_rows) as f64 / active_rows as f64,
                100.0 * (pad128 - active_rows) as f64 / active_rows as f64,
            );
            let norm_t = bf16_tensor(device, &[*m as u64, h as u64], &pattern(m * h, 901, 1.0));
            let first_t = i32_tensor(device, &[1], &[0]);
            let rows_t = i32_tensor(device, &[1], &[*m as i32]);
            let used_t = i32_tensor(device, &[1], &[b_used as i32]);
            let blocks_t = i32_tensor(device, &[b_used as u64], &blocks_host);
            let order_t = i32_tensor(device, &[b_used as u64, t as u64], &order_host);
            let total_flops = 6.0 * active_rows as f64 * (h as f64) * (f as f64);

            for (repr, gate, up, down, sc_n, gate_scale, up_scale) in &weights {
                let entry = routed_experts::native_entry_with(routed_experts::Elements {
                    A: seismic::Element::bf16(),
                    EGW: gate.element(),
                    EUW: up.element(),
                    EDW: down.element(),
                });
                let statics = vec![
                    ("H", h as u64),
                    ("F", f as u64),
                    ("GS", *sc_n),
                    ("US", *sc_n),
                    ("LB", 0u64),
                    ("CD", 1u64),
                ];
                for (bm, down_bm) in [(64u64, 64u64), (64u64, 128u64), (128u64, 128u64)] {
                    let params = [("INT8", 0u64), ("OPERAND", 0u64), ("BM", bm), ("DOWN_BM", down_bm)];
                    let kernel = declared::prepared(
                        device,
                        &entry,
                        &specialization_on(device, &statics, &params),
                    )
                    .unwrap();
                    let make_args = || routed_experts::Args {
                        first: &first_t,
                        rows: &rows_t,
                        normalized: &norm_t,
                        order: &order_t,
                        blocks: &blocks_t,
                        used: &used_t,
                        expert_gate: gate,
                        expert_up: up,
                        expert_down: down,
                        map: &map,
                        step: &step,
                        records_gate: gate,
                        records_up: up,
                        records_down: down,
                        activation: 0,
                        glu_limit: &glu_limit,
                        chunk_div: &chunk_div,
                        gate_scale,
                        up_scale,
                    };
                    for _ in 0..3 {
                        let _ = kernel.call(&charges, make_args()).unwrap();
                    }
                    let mut per_launch: std::collections::BTreeMap<usize, Vec<f64>> =
                        std::collections::BTreeMap::new();
                    let mut launch_geom: std::collections::BTreeMap<usize, ([u64; 3], u64)> =
                        std::collections::BTreeMap::new();
                    let mut totals_us = Vec::with_capacity(15);
                    for _ in 0..15 {
                        let trace = device
                            .trace_submissions(seismic::TraceDetail::Launches)
                            .unwrap();
                        let _ = kernel.call(&charges, make_args()).unwrap();
                        let subs = trace.collect().unwrap();
                        let mut tot = 0.0f64;
                        for sub in &subs {
                            for l in &sub.launches {
                                if let Some(geom) = &l.geometry {
                                    launch_geom
                                        .entry(l.launch)
                                        .or_insert((geom.workgroups, geom.shared_bytes));
                                }
                                if let Some((s, e)) = l.device {
                                    let us = (e - s) * 1e6;
                                    tot += us;
                                    per_launch.entry(l.launch).or_default().push(us);
                                }
                            }
                        }
                        totals_us.push(tot);
                    }
                    totals_us.sort_by(|a, b| a.total_cmp(b));
                    let med_us = totals_us[totals_us.len() / 2];
                    let min_us = totals_us[0];
                    let tflops = total_flops / (med_us * 1e-6) / 1e12;
                    let programs = kernel.launch_programs();
                    let mut breakdown = Vec::new();
                    for (ord, mut vals) in per_launch {
                        vals.sort_by(|a, b| a.total_cmp(b));
                        let stat = |name: &str| -> Option<u64> {
                            let p = programs.get(ord)?.as_ref()?;
                            let s = p.statistics.iter().find(|s| s.name == name)?;
                            match s.value {
                                seismic::StatisticValue::Uint(v) => Some(v),
                                _ => None,
                            }
                        };
                        let (wg, dsmem) = launch_geom.get(&ord).copied().unwrap_or(([0, 0, 0], 0));
                        if ord == 2 || ord == 4 {
                            let regs = stat("registers").unwrap_or(0);
                            let lmem = stat("local bytes").unwrap_or(0);
                            let ssmem = stat("static shared bytes").unwrap_or(0);
                            let mtpb = stat("max threads per block").unwrap_or(0);
                            breakdown.push(format!(
                                "L{ord}={:.1}us({regs}r/{lmem}B/ss={ssmem}B/ds={dsmem}B/tpb={mtpb}/g={}x{}x{})",
                                vals[vals.len() / 2],
                                wg[0], wg[1], wg[2]
                            ));
                        } else if ord == 1 || ord == 3 {
                            let regs = stat("registers").unwrap_or(0);
                            let lmem = stat("local bytes").unwrap_or(0);
                            breakdown.push(format!(
                                "L{ord}={:.1}us({regs}r/{lmem}B)",
                                vals[vals.len() / 2]
                            ));
                        } else {
                            breakdown.push(format!("L{ord}={:.1}us", vals[vals.len() / 2]));
                        }
                    }
                    eprintln!(
                        "[2cta-disc] {dist_name:14} {repr:11} BM={bm:3}/{down_bm:3}: med={med_us:7.1} us ({tflops:5.1} TF) min={min_us:7.1} us | {}",
                        breakdown.join(" ")
                    );
                }
            }
        }
    }
}

/// Focused W4A16 (`nvfp4g16` and `mxfp8g32`) `routed_experts` discriminator at
/// Inkling-2-Mini shapes (`E=128, K=8, H=2304, F=1152`) across `M in [2048, 4096]`
/// (balanced and Zipf-skewed) for `OPERAND in [0, 1]` and `(BM, DOWN_BM)` in
/// `[(64, 128), (128, 128)]`.
#[test]
#[ignore]
fn routed_experts_w4a16_discriminator() {
    for device in &seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(device);
        let (e, k_top, h, f, t) = (128usize, 8usize, 2304usize, 1152usize, 32usize);

        let zipf_routes = |m: usize| -> Vec<i32> {
            let stride = 101usize;
            let popularity: Vec<f64> = (0..e).map(|r| 1.0 / ((r + 1) as f64).powf(0.5)).collect();
            let total: f64 = popularity.iter().sum();
            let mut state = 0x9e37_79b9_7f4a_7c15_u64;
            let mut out = Vec::with_capacity(m * k_top);
            for _ in 0..m {
                let mut taken = vec![false; e];
                let mut remaining = total;
                for _ in 0..k_top {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    let mut target = (state >> 11) as f64 / (1_u64 << 53) as f64 * remaining;
                    let mut rank = 0;
                    for c in (0..e).filter(|&c| !taken[c]) {
                        rank = c;
                        target -= popularity[c];
                        if target < 0.0 {
                            break;
                        }
                    }
                    taken[rank] = true;
                    remaining -= popularity[rank];
                    out.push(((rank * stride) % e) as i32);
                }
            }
            out
        };

        let balanced_routes = |m: usize| -> Vec<i32> {
            let mut out = Vec::with_capacity(m * k_top);
            for row in 0..m {
                for slot in 0..k_top {
                    out.push(((row * k_top + slot) % e) as i32);
                }
            }
            out
        };

        let build_grouped = |routes: &[i32]| -> (Vec<i32>, Vec<i32>, Vec<usize>) {
            let mut by_ex: Vec<Vec<i32>> = vec![Vec::new(); e];
            for (flat, &ex) in routes.iter().enumerate() {
                by_ex[ex as usize].push((flat / k_top) as i32);
            }
            let counts: Vec<usize> = by_ex.iter().map(|v| v.len()).collect();
            let mut blocks_host = Vec::new();
            let mut order_host = Vec::new();
            for (ex, rows_of_ex) in by_ex.iter().enumerate() {
                for chunk in rows_of_ex.chunks(t) {
                    blocks_host.push(ex as i32);
                    for &r in chunk {
                        order_host.push(r);
                    }
                    for _ in chunk.len()..t {
                        order_host.push(-1);
                    }
                }
            }
            (blocks_host, order_host, counts)
        };

        let layout = resident_layout(device);
        let map = absent_map(device);
        let step = absent_step(device);
        let glu_limit = no_limit(device);
        let chunk_div = no_chunk_div(device);

        let reprs: [(&str, &[u64]); 2] = [
            ("nvfp4g16", &[0u64, 1u64]),
            ("mxfp8g32", &[0u64]),
        ];
        let mut prepared_weights = Vec::new();
        for &(repr, ops) in &reprs {
            let rows_id = registry::storage(repr, layout).unwrap();
            let info = registry::representation_info(rows_id);
            let el = seismic::Element::named(info.name).unwrap();
            let registry::RepresentationKind::PackedRows(rows) = &info.kind else {
                panic!("{repr} is not packed rows");
            };
            let make_w = |shape: &[u64]| -> seismic::Tensor {
                let bytes = vec![0x33u8; rows.bytes(shape).unwrap() as usize];
                seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap()
            };
            let gate = make_w(&[e as u64, f as u64, h as u64]);
            let up = make_w(&[e as u64, f as u64, h as u64]);
            let down = make_w(&[e as u64, h as u64, f as u64]);
            let has_scale = repr.starts_with("nvfp4");
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let gate_scale = if has_scale { f32_tensor(device, &[e as u64], &vec![1.0f32; e]) } else { absent(device) };
            let up_scale = if has_scale { f32_tensor(device, &[e as u64], &vec![1.0f32; e]) } else { absent(device) };
            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let statics = vec![
                ("H", h as u64),
                ("F", f as u64),
                ("GS", sc_n),
                ("US", sc_n),
                ("LB", 0u64),
                ("CD", 1u64),
            ];
            let mut kernels = Vec::new();
            for &op in ops {
                for (bm, down_bm) in [(64u64, 64u64), (64u64, 128u64), (128u64, 128u64)] {
                    let params = [("INT8", 0u64), ("OPERAND", op), ("BM", bm), ("DOWN_BM", down_bm)];
                    match declared::prepared(
                        device,
                        &entry,
                        &specialization_on(device, &statics, &params),
                    ) {
                        Ok(kernel) => kernels.push((op, bm, down_bm, kernel)),
                        Err(err) if format!("{err:?}").contains("NativeSpecialization") => eprintln!(
                            "[w4a16-disc] SKIP {repr} OP={op} BM={bm}/{down_bm}: {err:?}"
                        ),
                        Err(err) => panic!("failed to prepare {repr} OP={op} BM={bm}/{down_bm}: {err:?}"),
                    }
                }
            }
            prepared_weights.push((repr, gate, up, down, gate_scale, up_scale, kernels));
        }

        let scenarios: [(&str, usize, Vec<i32>); 4] = [
            ("balanced_M2048", 2048, balanced_routes(2048)),
            ("skewed_M2048", 2048, zipf_routes(2048)),
            ("balanced_M4096", 4096, balanced_routes(4096)),
            ("skewed_M4096", 4096, zipf_routes(4096)),
        ];

        for (dist_name, m, routes) in &scenarios {
            let (blocks_host, order_host, mut counts) = build_grouped(routes);
            let b_used = blocks_host.len();
            let pad64: usize = counts.iter().map(|&c| 64 * c.div_ceil(64)).sum();
            let pad128: usize = counts.iter().map(|&c| 128 * c.div_ceil(128)).sum();
            counts.sort_unstable();
            let active_rows = m * k_top;
            eprintln!(
                "\n[w4a16-disc] === {dist_name} (M={m}, E={e}, K={k_top}, H={h}, F={f}, blocks={b_used}) rows/ex: min={} med={} max={} | pad: BM64={:.1}% BM128={:.1}% ===",
                counts[0],
                counts[counts.len() / 2],
                counts[counts.len() - 1],
                100.0 * (pad64 - active_rows) as f64 / active_rows as f64,
                100.0 * (pad128 - active_rows) as f64 / active_rows as f64,
            );
            let norm_t = bf16_tensor(device, &[*m as u64, h as u64], &pattern(m * h, 901, 1.0));
            let first_t = i32_tensor(device, &[1], &[0]);
            let rows_t = i32_tensor(device, &[1], &[*m as i32]);
            let used_t = i32_tensor(device, &[1], &[b_used as i32]);
            let blocks_t = i32_tensor(device, &[b_used as u64], &blocks_host);
            let order_t = i32_tensor(device, &[b_used as u64, t as u64], &order_host);
            let total_flops = 6.0 * active_rows as f64 * (h as f64) * (f as f64);

            for (repr, gate, up, down, gate_scale, up_scale, kernels) in &prepared_weights {
                for (op, bm, down_bm, kernel) in kernels {
                    let make_args = || routed_experts::Args {
                        first: &first_t,
                        rows: &rows_t,
                        normalized: &norm_t,
                        order: &order_t,
                        blocks: &blocks_t,
                        used: &used_t,
                        expert_gate: gate,
                        expert_up: up,
                        expert_down: down,
                        map: &map,
                        step: &step,
                        records_gate: gate,
                        records_up: up,
                        records_down: down,
                        activation: 0,
                        glu_limit: &glu_limit,
                        chunk_div: &chunk_div,
                        gate_scale,
                        up_scale,
                    };
                    for _ in 0..3 {
                        let _ = kernel.call(&charges, make_args()).unwrap();
                    }
                    let mut per_launch: std::collections::BTreeMap<usize, Vec<f64>> =
                        std::collections::BTreeMap::new();
                    let mut launch_geom: std::collections::BTreeMap<usize, ([u64; 3], u64)> =
                        std::collections::BTreeMap::new();
                    let mut totals_us = Vec::with_capacity(15);
                    for _ in 0..15 {
                        let trace = device
                            .trace_submissions(seismic::TraceDetail::Launches)
                            .unwrap();
                        let _ = kernel.call(&charges, make_args()).unwrap();
                        let subs = trace.collect().unwrap();
                        let mut tot = 0.0f64;
                        for sub in &subs {
                            for l in &sub.launches {
                                if let Some(geom) = &l.geometry {
                                    launch_geom
                                        .entry(l.launch)
                                        .or_insert((geom.workgroups, geom.shared_bytes));
                                }
                                if let Some((s, e)) = l.device {
                                    let us = (e - s) * 1e6;
                                    tot += us;
                                    per_launch.entry(l.launch).or_default().push(us);
                                }
                            }
                        }
                        totals_us.push(tot);
                    }
                    totals_us.sort_by(|a, b| a.total_cmp(b));
                    let med_us = totals_us[totals_us.len() / 2];
                    let min_us = totals_us[0];
                    let tflops = total_flops / (med_us * 1e-6) / 1e12;
                    let programs = kernel.launch_programs();
                    let mut breakdown = Vec::new();
                    for (ord, mut vals) in per_launch {
                        vals.sort_by(|a, b| a.total_cmp(b));
                        let stat = |name: &str| -> Option<u64> {
                            let p = programs.get(ord)?.as_ref()?;
                            let s = p.statistics.iter().find(|s| s.name == name)?;
                            match s.value {
                                seismic::StatisticValue::Uint(v) => Some(v),
                                _ => None,
                            }
                        };
                        let (wg, dsmem) = launch_geom.get(&ord).copied().unwrap_or(([0, 0, 0], 0));
                        if ord == 2 || ord == 4 {
                            let fmt_stat = |name: &str, unit: &str| -> String {
                                stat(name).map_or_else(|| "unknown".to_string(), |v| format!("{v}{unit}"))
                            };
                            let regs = fmt_stat("registers", "r");
                            let lmem = fmt_stat("local bytes", "B");
                            let ssmem = fmt_stat("static shared bytes", "B");
                            let mtpb = fmt_stat("max threads per block", "");
                            breakdown.push(format!(
                                "L{ord}={:.3}ms({regs}/{lmem}/ss={ssmem}/ds={dsmem}B/tpb={mtpb}/g={}x{}x{})",
                                vals[vals.len() / 2] / 1000.0,
                                wg[0], wg[1], wg[2]
                            ));
                        } else {
                            breakdown.push(format!("L{ord}={:.3}ms", vals[vals.len() / 2] / 1000.0));
                        }
                    }
                    eprintln!(
                        "[w4a16-disc] {dist_name:14} {repr:9} OP={op} BM={bm:3}/{down_bm:3}: med={:.3}ms ({tflops:5.1} TF) min={:.3}ms | {}",
                        med_us / 1000.0,
                        min_us / 1000.0,
                        breakdown.join(" ")
                    );
                }
            }
        }
    }
}

/// Bit-exact / rounding-cell parity for SM120 2-CTA/SM `routed_experts` across
/// `BM=64` and `BM=128` with both full (`64`, `128`) and ragged (`17`, `95`)
/// live expert row counts for `nvfp4g16a4f`, `nvfp4g16a4`, `mxfp8g32a8`, and `nvfp4g16`.
#[test]
fn routed_experts_sm120_2cta_parity() {
    use seismic_lang::lattice::RoundingCells;
    let cells = RoundingCells::of(DType::BF16).unwrap();
    let r_bf16_metric = |cand: &[f32], reference: &[f32]| -> (f64, usize, f32) {
        let mut sse = 0.0f64;
        let mut yard = 0.0f64;
        let mut nf = 0usize;
        let mut max_abs = 0.0f32;
        for (&c, &r) in cand.iter().zip(reference) {
            if !c.is_finite() || !r.is_finite() {
                nf += 1;
                continue;
            }
            let d = (c - r).abs();
            if d > max_abs {
                max_abs = d;
            }
            let diff = f64::from(c) - f64::from(r);
            sse += diff * diff;
            let r_bits = (r.to_bits() >> 16) & 0xffff;
            let cell = cells.width(r_bits).unwrap();
            yard += cell * cell / 12.0;
        }
        let ratio = if sse == 0.0 { 0.0 } else { (sse / yard.max(f64::MIN_POSITIVE)).sqrt() };
        (ratio, nf, max_abs)
    };
    let round_bf16 = |v: f32| -> f32 {
        if !v.is_finite() {
            return v;
        }
        let bits = v.to_bits();
        f32::from_bits(bits.wrapping_add(0x7fffu32 + ((bits >> 16) & 1)) & 0xffff_0000)
    };

    for device in &seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(device);
        let (e, h, f, m, t) = (4usize, 256usize, 128usize, 128usize, 32usize);
        // Mix ragged (17, 95) and exact full (64, 128) live row counts to exercise
        // both `full_tiles == true` and `full_tiles == false` in BM=64 and BM=128.
        let counts = [17usize, 64, 95, 128];
        let mut blocks_host = Vec::new();
        let mut order_host = Vec::new();
        for (ex, &cnt) in counts.iter().enumerate() {
            let mut rem = cnt;
            let mut offset = 0usize;
            while rem > 0 {
                let take = rem.min(t);
                blocks_host.push(ex as i32);
                for lane in 0..t {
                    if lane < take {
                        order_host.push(((ex * 19 + offset + lane) % m) as i32);
                    } else {
                        order_host.push(-1);
                    }
                }
                offset += take;
                rem -= take;
            }
        }
        let b_used = blocks_host.len();
        let first_t = i32_tensor(device, &[1], &[0]);
        let rows_t = i32_tensor(device, &[1], &[m as i32]);
        let used_t = i32_tensor(device, &[1], &[b_used as i32]);
        let blocks_t = i32_tensor(device, &[b_used as u64], &blocks_host);
        let order_t = i32_tensor(device, &[b_used as u64, t as u64], &order_host);
        let map = absent_map(device);
        let step = absent_step(device);
        let glu_limit = no_limit(device);
        let chunk_div = no_chunk_div(device);

        for (repr, recipe) in [
            ("nvfp4g16a4f", Some(registry::OperandRecipe::Nvfp4FourOverSixMae)),
            ("nvfp4g16a4", Some(registry::OperandRecipe::Nvfp4Rows)),
            ("mxfp8g32a8", Some(registry::OperandRecipe::Mxfp8Rows)),
            ("nvfp4g16", None),
        ] {
            let make_w = |shape: &[u64], seed: u32| -> (seismic::Tensor, Vec<f32>) {
                let (el, mut bytes, mut vals) = packed_planes(device, repr, shape, seed);
                if repr == "mxfp8g32a8" {
                    for b in &mut bytes {
                        if (*b & 0x7F) == 0x7F {
                            *b = 0x00;
                        }
                    }
                    for v in &mut vals {
                        if !v.is_finite() {
                            *v = 0.0;
                        }
                    }
                }
                (seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap(), vals)
            };
            let (gate, gate_vals) = make_w(&[e as u64, f as u64, h as u64], 911);
            let (up, up_vals) = make_w(&[e as u64, f as u64, h as u64], 913);
            let (down, down_vals) = make_w(&[e as u64, h as u64, f as u64], 915);
            let x_scale = if repr == "mxfp8g32a8" { 0.25f32 } else { 1.0f32 };
            let mut norm_host = pattern(m * h, 917, x_scale);
            for v in &mut norm_host {
                *v = round_bf16(*v);
            }
            let norm_t = bf16_tensor(device, &[m as u64, h as u64], &norm_host);
            let has_scale = repr.starts_with("nvfp4");
            let gate_scales: Vec<f32> = if has_scale { vec![1.0, 0.75, 1.25, 0.5] } else { vec![] };
            let up_scales: Vec<f32> = if has_scale { vec![1.0, 1.25, 0.75, 1.5] } else { vec![] };
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let gate_scale = if has_scale { f32_tensor(device, &[e as u64], &gate_scales) } else { absent(device) };
            let up_scale = if has_scale { f32_tensor(device, &[e as u64], &up_scales) } else { absent(device) };

            let mut ref_live = Vec::new();
            for b in 0..b_used {
                let ex = blocks_host[b] as usize;
                let gs = if has_scale { gate_scales[ex] } else { 1.0 };
                let us = if has_scale { up_scales[ex] } else { 1.0 };
                for lane in 0..t {
                    let row_idx = order_host[b * t + lane];
                    if row_idx < 0 {
                        continue;
                    }
                    let mut x = norm_host[row_idx as usize * h..(row_idx as usize + 1) * h].to_vec();
                    if let Some(r) = recipe {
                        seismic::cpu::quant::nvfp4::apply_recipe(r, &mut x);
                    }
                    let mut prod = vec![0.0f32; f];
                    for c in 0..f {
                        let (mut ga, mut ua) = (0.0f32, 0.0f32);
                        let gr = &gate_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                        let ur = &up_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                        for k in 0..h {
                            ga += x[k] * gr[k];
                            ua += x[k] * ur[k];
                        }
                        let g_s = round_bf16(ga * gs);
                        let u_s = round_bf16(ua * us);
                        let silu = round_bf16(g_s / (1.0 + (-g_s).exp()));
                        prod[c] = round_bf16(silu * u_s);
                    }
                    if let Some(r) = recipe {
                        seismic::cpu::quant::nvfp4::apply_recipe(r, &mut prod);
                    }
                    for c in 0..h {
                        let mut da = 0.0f32;
                        let dr = &down_vals[(ex * h + c) * f..(ex * h + c + 1) * f];
                        for k in 0..f {
                            da += prod[k] * dr[k];
                        }
                        ref_live.push(round_bf16(da));
                    }
                }
            }

            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let statics = vec![("H", h as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n), ("LB", 0u64), ("CD", 1u64)];
            for bm in [64u64, 128u64] {
                let params = [("INT8", 0u64), ("OPERAND", 0u64), ("BM", bm)];
                let kernel = declared::prepared(device, &entry, &specialization_on(device, &statics, &params)).unwrap();
                let got = read_bf16(
                    &kernel
                        .call(
                            &charges,
                            routed_experts::Args {
                                first: &first_t,
                                rows: &rows_t,
                                normalized: &norm_t,
                                order: &order_t,
                                blocks: &blocks_t,
                                used: &used_t,
                                expert_gate: &gate,
                                expert_up: &up,
                                expert_down: &down,
                                map: &map,
                                step: &step,
                                records_gate: &gate,
                                records_up: &up,
                                records_down: &down,
                                activation: 0,
                                glu_limit: &glu_limit,
                                chunk_div: &chunk_div,
                                gate_scale: &gate_scale,
                                up_scale: &up_scale,
                            },
                        )
                        .unwrap()
                        .value,
                );
                let mut got_live = Vec::with_capacity(ref_live.len());
                for b in 0..b_used {
                    for lane in 0..t {
                        if order_host[b * t + lane] >= 0 {
                            let off = (b * t + lane) * h;
                            got_live.extend_from_slice(&got[off..off + h]);
                        }
                    }
                }
                let (r_bf16, nf, max_abs) = r_bf16_metric(&got_live, &ref_live);
                eprintln!(
                    "[2cta-parity] {repr:11} BM={bm:3}: nf={nf} r_bf16={r_bf16:.4} max_abs={max_abs:.6}"
                );
                assert_eq!(nf, 0, "{repr} BM={bm} non-finite outputs");
                assert!(r_bf16 <= 1.0, "{repr} BM={bm} r_bf16={r_bf16:.4} exceeds 1.0");
            }
        }
    }
}

/// Adversarial boundary parity for decoupled `BM=64, DOWN_BM=128`: verifies
/// exact-once row coverage and zero cross-expert bleed when experts with `65`,
/// `127`, `129`, `64`, and `1` rows sit directly adjacent to each other (plus
/// an exact-64-only batch exercising `expand_row_tiles == 1`), across
/// `nvfp4g16a4f`, `mxfp8g32a8`, and `nvfp4g16`.
#[test]
fn routed_experts_decoupled_64_128_boundary_parity() {
    use seismic_lang::lattice::RoundingCells;
    let cells = RoundingCells::of(DType::BF16).unwrap();
    let r_bf16_metric = |cand: &[f32], reference: &[f32]| -> (f64, usize, f32) {
        let mut sse = 0.0f64;
        let mut yard = 0.0f64;
        let mut nf = 0usize;
        let mut max_abs = 0.0f32;
        for (&c, &r) in cand.iter().zip(reference) {
            if !c.is_finite() || !r.is_finite() {
                nf += 1;
                continue;
            }
            let d = (c - r).abs();
            if d > max_abs {
                max_abs = d;
            }
            let diff = f64::from(c) - f64::from(r);
            sse += diff * diff;
            let r_bits = (r.to_bits() >> 16) & 0xffff;
            let cell = cells.width(r_bits).unwrap();
            yard += cell * cell / 12.0;
        }
        let ratio = if sse == 0.0 { 0.0 } else { (sse / yard.max(f64::MIN_POSITIVE)).sqrt() };
        (ratio, nf, max_abs)
    };
    let round_bf16 = |v: f32| -> f32 {
        if !v.is_finite() {
            return v;
        }
        let bits = v.to_bits();
        f32::from_bits(bits.wrapping_add(0x7fffu32 + ((bits >> 16) & 1)) & 0xffff_0000)
    };

    for device in &seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(device);
        let (e, h, f, m, t) = (8usize, 256usize, 128usize, 160usize, 32usize);
        let layouts: [(&str, Vec<usize>); 2] = [
            ("adversarial", vec![65, 1, 127, 64, 129, 32, 64, 1]),
            ("exact64", vec![64, 64, 64, 64, 64, 64, 64, 64]),
        ];
        let map = absent_map(device);
        let step = absent_step(device);
        let glu_limit = no_limit(device);
        let chunk_div = no_chunk_div(device);

        for (repr, recipe) in [
            ("nvfp4g16a4f", Some(registry::OperandRecipe::Nvfp4FourOverSixMae)),
            ("mxfp8g32a8", Some(registry::OperandRecipe::Mxfp8Rows)),
            ("nvfp4g16", None),
        ] {
            let make_w = |shape: &[u64], seed: u32| -> (seismic::Tensor, Vec<f32>) {
                let (el, mut bytes, mut vals) = packed_planes(device, repr, shape, seed);
                if repr == "mxfp8g32a8" {
                    for b in &mut bytes {
                        if (*b & 0x7F) == 0x7F {
                            *b = 0x00;
                        }
                    }
                    for v in &mut vals {
                        if !v.is_finite() {
                            *v = 0.0;
                        }
                    }
                }
                (seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap(), vals)
            };
            let (gate, gate_vals) = make_w(&[e as u64, f as u64, h as u64], 1011);
            let (up, up_vals) = make_w(&[e as u64, f as u64, h as u64], 1013);
            let (down, down_vals) = make_w(&[e as u64, h as u64, f as u64], 1015);
            let x_scale = if repr == "mxfp8g32a8" { 0.25f32 } else { 1.0f32 };
            let mut norm_host = pattern(m * h, 1017, x_scale);
            for v in &mut norm_host {
                *v = round_bf16(*v);
            }
            let norm_t = bf16_tensor(device, &[m as u64, h as u64], &norm_host);
            let has_scale = repr.starts_with("nvfp4");
            let gate_scales: Vec<f32> = if has_scale {
                vec![1.0, 0.5, 1.25, 0.75, 1.5, 0.625, 1.125, 0.875]
            } else {
                vec![]
            };
            let up_scales: Vec<f32> = if has_scale {
                vec![0.875, 1.5, 0.75, 1.25, 0.5, 1.125, 0.625, 1.0]
            } else {
                vec![]
            };
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let gate_scale = if has_scale { f32_tensor(device, &[e as u64], &gate_scales) } else { absent(device) };
            let up_scale = if has_scale { f32_tensor(device, &[e as u64], &up_scales) } else { absent(device) };

            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let statics = vec![("H", h as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n), ("LB", 0u64), ("CD", 1u64)];
            let params = [("INT8", 0u64), ("OPERAND", 0u64), ("BM", 64u64), ("DOWN_BM", 128u64)];
            let kernel = declared::prepared(device, &entry, &specialization_on(device, &statics, &params)).unwrap();

            for (layout_name, counts) in &layouts {
                let mut blocks_host = Vec::new();
                let mut order_host = Vec::new();
                for (ex, &cnt) in counts.iter().enumerate() {
                    let mut rem = cnt;
                    let mut offset = 0usize;
                    while rem > 0 {
                        let take = rem.min(t);
                        blocks_host.push(ex as i32);
                        for lane in 0..t {
                            if lane < take {
                                order_host.push(((ex * 23 + offset + lane) % m) as i32);
                            } else {
                                order_host.push(-1);
                            }
                        }
                        offset += take;
                        rem -= take;
                    }
                }
                let b_used = blocks_host.len();
                let first_t = i32_tensor(device, &[1], &[0]);
                let rows_t = i32_tensor(device, &[1], &[m as i32]);
                let used_t = i32_tensor(device, &[1], &[b_used as i32]);
                let blocks_t = i32_tensor(device, &[b_used as u64], &blocks_host);
                let order_t = i32_tensor(device, &[b_used as u64, t as u64], &order_host);

                let mut ref_live = Vec::new();
                for b in 0..b_used {
                    let ex = blocks_host[b] as usize;
                    let gs = if has_scale { gate_scales[ex] } else { 1.0 };
                    let us = if has_scale { up_scales[ex] } else { 1.0 };
                    for lane in 0..t {
                        let row_idx = order_host[b * t + lane];
                        if row_idx < 0 {
                            continue;
                        }
                        let mut x = norm_host[row_idx as usize * h..(row_idx as usize + 1) * h].to_vec();
                        if let Some(r) = recipe {
                            seismic::cpu::quant::nvfp4::apply_recipe(r, &mut x);
                        }
                        let mut prod = vec![0.0f32; f];
                        for c in 0..f {
                            let (mut ga, mut ua) = (0.0f32, 0.0f32);
                            let gr = &gate_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                            let ur = &up_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                            for k in 0..h {
                                ga += x[k] * gr[k];
                                ua += x[k] * ur[k];
                            }
                            let g_s = round_bf16(ga * gs);
                            let u_s = round_bf16(ua * us);
                            let silu = round_bf16(g_s / (1.0 + (-g_s).exp()));
                            prod[c] = round_bf16(silu * u_s);
                        }
                        if let Some(r) = recipe {
                            seismic::cpu::quant::nvfp4::apply_recipe(r, &mut prod);
                        }
                        for c in 0..h {
                            let mut da = 0.0f32;
                            let dr = &down_vals[(ex * h + c) * f..(ex * h + c + 1) * f];
                            for k in 0..f {
                                da += prod[k] * dr[k];
                            }
                            ref_live.push(round_bf16(da));
                        }
                    }
                }

                let got = read_bf16(
                    &kernel
                        .call(
                            &charges,
                            routed_experts::Args {
                                first: &first_t,
                                rows: &rows_t,
                                normalized: &norm_t,
                                order: &order_t,
                                blocks: &blocks_t,
                                used: &used_t,
                                expert_gate: &gate,
                                expert_up: &up,
                                expert_down: &down,
                                map: &map,
                                step: &step,
                                records_gate: &gate,
                                records_up: &up,
                                records_down: &down,
                                activation: 0,
                                glu_limit: &glu_limit,
                                chunk_div: &chunk_div,
                                gate_scale: &gate_scale,
                                up_scale: &up_scale,
                            },
                        )
                        .unwrap()
                        .value,
                );
                let mut got_live = Vec::with_capacity(ref_live.len());
                for b in 0..b_used {
                    for lane in 0..t {
                        if order_host[b * t + lane] >= 0 {
                            let off = (b * t + lane) * h;
                            got_live.extend_from_slice(&got[off..off + h]);
                        }
                    }
                }
                let (r_bf16, nf, max_abs) = r_bf16_metric(&got_live, &ref_live);
                eprintln!(
                    "[decoupled-64-128-parity] {layout_name:11} {repr:11}: nf={nf} r_bf16={r_bf16:.4} max_abs={max_abs:.6}"
                );
                assert_eq!(nf, 0, "{layout_name} {repr} non-finite outputs");
                assert!(
                    r_bf16 <= 1.0,
                    "{layout_name} {repr} r_bf16={r_bf16:.4} exceeds 1.0"
                );
            }
        }
    }
}

/// Adversarial bit-exact parity for coalesced packed quantize (`form_packed_row`,
/// `form_packed_row_warp`, `form_packed_mxfp8_row`, `form_packed_mxfp8_row_warp`):
/// exercises exact MAE ties (`15x 1.25 + 6.0`), peak-block saturation (`15x 768 + 2048`),
/// max element at `k = K - 1`, and wide-K in-place aliasing (`F = 1152` single-pass
/// `PASSES = 9 <= 16` and `F = 4096` two-pass `PASSES = 32 > 16`).
#[test]
fn routed_experts_packed_quantize_adversarial_parity() {
    use seismic_lang::lattice::RoundingCells;
    let cells = RoundingCells::of(DType::BF16).unwrap();
    let r_bf16_metric = |cand: &[f32], reference: &[f32]| -> (f64, usize, f32) {
        let mut sse = 0.0f64;
        let mut yard = 0.0f64;
        let mut nf = 0usize;
        let mut max_abs = 0.0f32;
        for (&c, &r) in cand.iter().zip(reference) {
            if !c.is_finite() || !r.is_finite() {
                nf += 1;
                continue;
            }
            let d = (c - r).abs();
            if d > max_abs {
                max_abs = d;
            }
            let diff = f64::from(c) - f64::from(r);
            sse += diff * diff;
            let r_bits = (r.to_bits() >> 16) & 0xffff;
            let cell = cells.width(r_bits).unwrap();
            yard += cell * cell / 12.0;
        }
        let ratio = if sse == 0.0 { 0.0 } else { (sse / yard.max(f64::MIN_POSITIVE)).sqrt() };
        (ratio, nf, max_abs)
    };
    let round_bf16 = |v: f32| -> f32 {
        if !v.is_finite() {
            return v;
        }
        let bits = v.to_bits();
        f32::from_bits(bits.wrapping_add(0x7fffu32 + ((bits >> 16) & 1)) & 0xffff_0000)
    };

    for device in &seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(device);
        let (e, m, t) = (1usize, 4usize, 32usize);
        let blocks_host = vec![0i32];
        let mut order_host = vec![-1i32; t];
        for lane in 0..m {
            order_host[lane] = lane as i32;
        }
        let first_t = i32_tensor(device, &[1], &[0]);
        let rows_t = i32_tensor(device, &[1], &[m as i32]);
        let used_t = i32_tensor(device, &[1], &[1]);
        let blocks_t = i32_tensor(device, &[1], &blocks_host);
        let order_t = i32_tensor(device, &[1, t as u64], &order_host);
        let map = absent_map(device);
        let step = absent_step(device);
        let glu_limit = no_limit(device);
        let chunk_div = no_chunk_div(device);

        for (h, f) in [(2304usize, 1152usize), (4096usize, 4096usize)] {
            for (repr, recipe) in [
                ("nvfp4g16a4f", registry::OperandRecipe::Nvfp4FourOverSixMae),
                ("nvfp4g16a4", registry::OperandRecipe::Nvfp4Rows),
                ("mxfp8g32a8", registry::OperandRecipe::Mxfp8Rows),
            ] {
                let make_w = |shape: &[u64], seed: u32| -> (seismic::Tensor, Vec<f32>) {
                    let (el, mut bytes, mut vals) = packed_planes(device, repr, shape, seed);
                    if repr == "mxfp8g32a8" {
                        for b in &mut bytes {
                            if (*b & 0x7F) == 0x7F {
                                *b = 0x00;
                            }
                        }
                        for v in &mut vals {
                            if !v.is_finite() {
                                *v = 0.0;
                            }
                        }
                    }
                    (seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap(), vals)
                };
                let (gate, gate_vals) = make_w(&[e as u64, f as u64, h as u64], 941);
                let (up, up_vals) = make_w(&[e as u64, f as u64, h as u64], 943);
                let (down, down_vals) = make_w(&[e as u64, h as u64, f as u64], 945);

                let x_scale = if repr == "mxfp8g32a8" { 0.25f32 } else { 1.0f32 };
                let mut norm_host = pattern(m * h, 947, x_scale);
                // row 0: exact MAE tie (15x 1.25 + 6.0 per 16-block)
                for blk in 0..(h / 16) {
                    for j in 0..16 {
                        norm_host[blk * 16 + j] = if j == 0 { 6.0 } else { 1.25 };
                    }
                }
                // row 1: peak-block saturation (15x 768 + 2048 per 16-block)
                for blk in 0..(h / 16) {
                    for j in 0..16 {
                        norm_host[1 * h + blk * 16 + j] = if j == 0 { 2048.0 } else { 768.0 };
                    }
                }
                // row 2: max element strictly at final column k = H - 1
                for k in 0..h {
                    norm_host[2 * h + k] = if k + 1 == h { 192.0 } else { 0.25 * ((k % 7) as f32 - 3.0) };
                }
                // row 3: all-zero row
                for k in 0..h {
                    norm_host[3 * h + k] = 0.0;
                }
                for v in &mut norm_host {
                    *v = round_bf16(*v);
                }
                let norm_t = bf16_tensor(device, &[m as u64, h as u64], &norm_host);
                let has_scale = repr.starts_with("nvfp4");
                let sc_n = if has_scale { e as u64 } else { 0u64 };
                let gate_scale = if has_scale { f32_tensor(device, &[1], &[1.0]) } else { absent(device) };
                let up_scale = if has_scale { f32_tensor(device, &[1], &[1.0]) } else { absent(device) };

                let mut ref_live = Vec::with_capacity(m * h);
                for lane in 0..m {
                    let mut x = norm_host[lane * h..(lane + 1) * h].to_vec();
                    seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut x);
                    let mut prod = vec![0.0f32; f];
                    for c in 0..f {
                        let (mut ga, mut ua) = (0.0f32, 0.0f32);
                        let gr = &gate_vals[c * h..(c + 1) * h];
                        let ur = &up_vals[c * h..(c + 1) * h];
                        for k in 0..h {
                            ga += x[k] * gr[k];
                            ua += x[k] * ur[k];
                        }
                        let g_s = round_bf16(ga);
                        let u_s = round_bf16(ua);
                        let silu = round_bf16(g_s / (1.0 + (-g_s).exp()));
                        prod[c] = round_bf16(silu * u_s);
                    }
                    seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut prod);
                    for c in 0..h {
                        let mut da = 0.0f32;
                        let dr = &down_vals[c * f..(c + 1) * f];
                        for k in 0..f {
                            da += prod[k] * dr[k];
                        }
                        ref_live.push(round_bf16(da));
                    }
                }

                let entry = routed_experts::native_entry_with(routed_experts::Elements {
                    A: seismic::Element::bf16(),
                    EGW: gate.element(),
                    EUW: up.element(),
                    EDW: down.element(),
                });
                let statics = vec![("H", h as u64), ("F", f as u64), ("GS", sc_n), ("US", sc_n), ("LB", 0u64), ("CD", 1u64)];
                let params = [("INT8", 0u64), ("OPERAND", 0u64), ("BM", 64u64)];
                let kernel = declared::prepared(device, &entry, &specialization_on(device, &statics, &params)).unwrap();
                let got = read_bf16(
                    &kernel
                        .call(
                            &charges,
                            routed_experts::Args {
                                first: &first_t,
                                rows: &rows_t,
                                normalized: &norm_t,
                                order: &order_t,
                                blocks: &blocks_t,
                                used: &used_t,
                                expert_gate: &gate,
                                expert_up: &up,
                                expert_down: &down,
                                map: &map,
                                step: &step,
                                records_gate: &gate,
                                records_up: &up,
                                records_down: &down,
                                activation: 0,
                                glu_limit: &glu_limit,
                                chunk_div: &chunk_div,
                                gate_scale: &gate_scale,
                                up_scale: &up_scale,
                            },
                        )
                        .unwrap()
                        .value,
                );
                let got_live = &got[..m * h];
                let (r_bf16, nf, max_abs) = r_bf16_metric(got_live, &ref_live);
                eprintln!(
                    "[packed-quantize-adv] H={h:4} F={f:4} {repr:11}: nf={nf} r_bf16={r_bf16:.4} max_abs={max_abs:.6}"
                );
                assert_eq!(nf, 0, "H={h} F={f} {repr} non-finite outputs");
                assert!(r_bf16 <= 1.0, "H={h} F={f} {repr} r_bf16={r_bf16:.4} exceeds 1.0");
            }
        }
    }
}

/// Verify SM120 grouped `nvfp4g16a4f` launch contract and numerical parity for
/// both `routed_experts` (paired expand) and `routed_experts_up` (single expand)
/// when `OPERAND=1` vs `OPERAND=0`:
/// - `OPERAND=0` uses fused NVFP4 intermediate publication in `expand` (no standalone `quantize` launch).
/// - `OPERAND=1` disables fused publication and MUST run standalone `quantize` (exactly one producer),
///   matching `OPERAND=0` numerically with 0 non-finite values and `r_bf16 <= 8.0`.
#[test]
fn cuda_routed_nvfp4_operand1_quantize_contract_parity() {
    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Cuda {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let (e, h, f, m, t) = (4usize, 256usize, 128usize, 64usize, 32usize);
        let (gate, _) = packed_weight(&device, "nvfp4g16a4f", &[e as u64, f as u64, h as u64], 601);
        let (up, _) = packed_weight(&device, "nvfp4g16a4f", &[e as u64, f as u64, h as u64], 602);
        let (down, _) = packed_weight(&device, "nvfp4g16a4f", &[e as u64, h as u64, f as u64], 603);
        let gate_scale = f32_tensor(&device, &[e as u64], &vec![1.0f32; e]);
        let up_scale = f32_tensor(&device, &[e as u64], &vec![1.0f32; e]);
        let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &pattern(m * h, 605, 1.5));
        let mut blocks_host = Vec::new();
        let mut order_host = Vec::new();
        for ex in 0..e {
            blocks_host.push(ex as i32);
            for lane in 0..t {
                order_host.push(((ex * 16 + lane) % m) as i32);
            }
        }
        let b_used = blocks_host.len();
        let first_t = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let used_t = i32_tensor(&device, &[1], &[b_used as i32]);
        let blocks_t = i32_tensor(&device, &[b_used as u64], &blocks_host);
        let order_t = i32_tensor(&device, &[b_used as u64, t as u64], &order_host);
        let map = absent_map(&device);
        let step = absent_step(&device);
        let glu_limit = no_limit(&device);
        let chunk_div = no_chunk_div(&device);
        let collect_launches = |subs: &[seismic::TracedSubmission]| -> Vec<usize> {
            subs.iter()
                .flat_map(|s| s.launches.iter().filter(|l| l.geometry.is_some()).map(|l| l.launch))
                .collect()
        };
        let cells = seismic_lang::lattice::RoundingCells::of(DType::BF16).unwrap();
        let r_bf16_metric = |got: &[f32], reference: &[f32]| -> (f64, usize, f64) {
            let mut err_pow = 0.0f64;
            let mut step_pow = 0.0f64;
            let mut non_finite = 0usize;
            let mut max_abs = 0.0f64;
            for (&c, &r) in got.iter().zip(reference.iter()) {
                if !c.is_finite() {
                    non_finite += 1;
                    continue;
                }
                let d = (f64::from(c) - f64::from(r)).abs();
                if d > max_abs {
                    max_abs = d;
                }
                err_pow += d * d;
                let r_bits = (r.to_bits() >> 16) & 0xffff;
                let cw = cells.width(r_bits).unwrap();
                step_pow += cw * cw / 12.0;
            }
            let r = if err_pow == 0.0 { 0.0 } else { (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt() };
            (r, non_finite, max_abs)
        };

        let fp4_mma = seismic_lang::device::DeviceValues::value(device.properties(), "fp4_mma") != 0;
        let assert_quantize_contract = |label: &str, impl_info: &seismic::NativeImplementation, l0: &[usize], l1: &[usize]| {
            let quantize_id = impl_info
                .launches
                .iter()
                .position(|l| l.kernel.ends_with("_quantize"))
                .unwrap_or_else(|| panic!("{label}: declared quantize launch missing ({:?})", impl_info.launches.iter().map(|l| l.kernel.as_str()).collect::<Vec<_>>()));
            let down_ids: Vec<usize> = impl_info
                .launches
                .iter()
                .enumerate()
                .filter_map(|(i, l)| l.kernel.ends_with("_down").then_some(i))
                .collect();
            let q0 = l0.iter().filter(|&&id| id == quantize_id).count();
            let q1 = l1.iter().filter(|&&id| id == quantize_id).count();
            assert_eq!(q1, 1, "{label}: OPERAND=1 must launch standalone quantize exactly once (quantize_id={quantize_id}, l1={l1:?})");
            let q1_pos = l1.iter().position(|&id| id == quantize_id).unwrap();
            let d1_pos = l1
                .iter()
                .position(|id| down_ids.contains(id))
                .unwrap_or_else(|| panic!("{label}: OPERAND=1 missing down launch (l1={l1:?})"));
            assert!(q1_pos < d1_pos, "{label}: OPERAND=1 quantize ({q1_pos}) must precede down ({d1_pos}) in {l1:?}");
            if fp4_mma {
                assert_eq!(q0, 0, "{label}: SM120 OPERAND=0 must skip standalone quantize (quantize_id={quantize_id}, l0={l0:?})");
            } else {
                assert_eq!(q0, 1, "{label}: non-SM120 OPERAND=0 must launch standalone quantize once (quantize_id={quantize_id}, l0={l0:?})");
            }
        };

        // 1. Paired expand (`routed_experts`).
        {
            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let impl_info = entry.offered(&device).unwrap().unwrap();
            let statics = [("H", h as u64), ("F", f as u64), ("GS", e as u64), ("US", e as u64), ("LB", 0u64), ("CD", 1u64)];
            let make_args = || routed_experts::Args {
                first: &first_t,
                rows: &rows_t,
                normalized: &norm_t,
                order: &order_t,
                blocks: &blocks_t,
                used: &used_t,
                expert_gate: &gate,
                expert_up: &up,
                expert_down: &down,
                map: &map,
                step: &step,
                records_gate: &gate,
                records_up: &up,
                records_down: &down,
                activation: 0,
                glu_limit: &glu_limit,
                chunk_div: &chunk_div,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            };
            let k_op0 = declared::prepared(&device, &entry, &specialization_on(&device, &statics, &[("INT8", 0), ("BM", 64), ("OPERAND", 0)])).unwrap();
            let k_op1 = declared::prepared(&device, &entry, &specialization_on(&device, &statics, &[("INT8", 0), ("BM", 64), ("OPERAND", 1)])).unwrap();
            let (v0, l0) = {
                let trace = device.trace_submissions(seismic::TraceDetail::Launches).unwrap();
                let v = read_bf16(&k_op0.call(&charges, make_args()).unwrap().value);
                let l = collect_launches(&trace.collect().unwrap());
                (v, l)
            };
            let (v1, l1) = {
                let trace = device.trace_submissions(seismic::TraceDetail::Launches).unwrap();
                let v = read_bf16(&k_op1.call(&charges, make_args()).unwrap().value);
                let l = collect_launches(&trace.collect().unwrap());
                (v, l)
            };
            let (r_bf16, nf, max_abs) = r_bf16_metric(&v1, &v0);
            eprintln!("[nvfp4-op1-contract] routed_experts (fp4_mma={fp4_mma}): l0={l0:?} l1={l1:?} nf={nf} r_bf16={r_bf16:.4} max_abs={max_abs:.6}");
            assert_eq!(nf, 0, "routed_experts OPERAND=1 produced non-finite values");
            assert!(r_bf16 <= 8.0, "routed_experts OPERAND=1 r_bf16={r_bf16:.4} > 8.0");
            assert_quantize_contract("routed_experts", &impl_info, &l0, &l1);
        }

        // 2. Single expand (`routed_experts_up`).
        {
            let entry = routed_experts_up::native_entry_with(routed_experts_up::Elements {
                A: seismic::Element::bf16(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let impl_info = entry.offered(&device).unwrap().unwrap();
            let statics = [("H", h as u64), ("F", f as u64), ("US", e as u64), ("CD", 1u64), ("RHT", 0u64)];
            let rht_off = i32_tensor(&device, &[0, 0], &[]);
            let make_args = || routed_experts_up::Args {
                first: &first_t,
                rows: &rows_t,
                normalized: &norm_t,
                order: &order_t,
                blocks: &blocks_t,
                used: &used_t,
                expert_up: &up,
                expert_down: &down,
                map: &map,
                step: &step,
                records_up: &up,
                records_down: &down,
                up_scale: &up_scale,
                chunk_div: &chunk_div,
                rht: &rht_off,
                rht_seed: 0,
                rht_layer: 0,
                activation: 2,
            };
            let k_op0 = declared::prepared(&device, &entry, &specialization_on(&device, &statics, &[("INT8", 0), ("BM", 64), ("OPERAND", 0)])).unwrap();
            let k_op1 = declared::prepared(&device, &entry, &specialization_on(&device, &statics, &[("INT8", 0), ("BM", 64), ("OPERAND", 1)])).unwrap();
            let (v0, l0) = {
                let trace = device.trace_submissions(seismic::TraceDetail::Launches).unwrap();
                let v = read_bf16(&k_op0.call(&charges, make_args()).unwrap().value);
                let l = collect_launches(&trace.collect().unwrap());
                (v, l)
            };
            let (v1, l1) = {
                let trace = device.trace_submissions(seismic::TraceDetail::Launches).unwrap();
                let v = read_bf16(&k_op1.call(&charges, make_args()).unwrap().value);
                let l = collect_launches(&trace.collect().unwrap());
                (v, l)
            };
            let (r_bf16, nf, max_abs) = r_bf16_metric(&v1, &v0);
            eprintln!("[nvfp4-op1-contract] routed_experts_up (fp4_mma={fp4_mma}): l0={l0:?} l1={l1:?} nf={nf} r_bf16={r_bf16:.4} max_abs={max_abs:.6}");
            assert_eq!(nf, 0, "routed_experts_up OPERAND=1 produced non-finite values");
            assert!(r_bf16 <= 8.0, "routed_experts_up OPERAND=1 r_bf16={r_bf16:.4} > 8.0");
            assert_quantize_contract("routed_experts_up", &impl_info, &l0, &l1);
        }
    }
}

/// Vulkan `routed_experts` and `routed_experts_up` at `T = 96, TILE_M = 128`
/// (`TILE_M > T` but `floor(TILE_M / T) == 1`): the writer does not coalesce
/// blocks or populate `spans`, so the reader must agree (`routed_expert_coalesced`)
/// and ignore poisoned scratch bytes left by an earlier call in the same
/// `NativeTensorBatch`.
#[test]
fn vulkan_routed_experts_t96_tm128_poisoned_scratch_matches_uncoalesced() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == BackendName::Vulkan)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let block = PackedBlock::new(&device, Experts::Q2);
    let (h, e, k, f) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::EXPERTS as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
    );
    let [gate_scale, up_scale] = block.routed.expansion_scales(&device);
    let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);

    // Helper to group `rows` tokens into tiles of size `tile`.
    let group_rows = |rows: usize, tile: u64, seed: u32| {
        let routing = PackedBlock::routing(rows, seed);
        let m = rows as u64;
        let blocks = group_blocks(m * k, e, tile);
        let (mut counts, mut order, mut inverse, mut table, mut used) =
            (fill(&[e]), fill(&[blocks, tile]), fill(&[m, k]), fill(&[blocks]), fill(&[1]));
        let grouped = i32_tensor(&device, &[1], &[m as i32]);
        routed_group::native_for_device(&device, &default_group_specialization(&device, e, k))
            .unwrap()
            .call(&charges, routed_group::Args {
                first: &first_row(&device),
                rows: &grouped,
                routes: &i32_tensor(&device, &[m, k], &routing.routes),
                counts: &mut counts,
                order: &mut order,
                inverse: &mut inverse,
                blocks: &mut table,
                used: &mut used,
            })
            .unwrap();
        let normalized = bf16_tensor(&device, &[m, h], &routing.normalized);
        (blocks, grouped, normalized, order, table, used)
    };

    // Earlier call (`T = 32, TILE_M = 64`) has a strictly larger `product` scratch
    // than the `T = 96` target's `product + spans`, poisoning the shared
    // `NativeTensorBatch` scratch arena with non-zero values across `spans`.
    let (p_blocks, p_grouped, p_norm, p_order, p_table, p_used) = group_rows(256, 32, 311);
    let (t_blocks, t_grouped, t_norm, t_order, t_table, t_used) = group_rows(48, 96, 317);
    let t_used_val = read_i32(&t_used)[0] as usize;
    let t_order_host = read_i32(&t_order);

    let gated_spec_of = |tile: u64, tm: u64, sub_m: u64| {
        specialize(
            &[[("H", h), ("F", f), ("T", tile), ("LB", 0), ("CD", 1)].as_slice(), &block.routed.expansion_statics()].concat(),
            &[("TILE_M", tm), ("TILE_N", 128), ("SUB_M", sub_m), ("SUB_N", 32)],
        )
    };
    let up_spec_of = |tile: u64, tm: u64, sub_m: u64| {
        specialize(
            &[[("H", h), ("F", f), ("T", tile), ("CD", 1), ("RHT", 0)].as_slice(), &block.routed.expansion_statics()].concat(),
            &[("TILE_M", tm), ("TILE_N", 128), ("SUB_M", sub_m), ("SUB_N", 32)],
        )
    };
    let gated_entry = routed_experts::native_entry_with(routed_experts::Elements {
        A: seismic::Element::bf16(),
        EGW: block.expert_gate.element(),
        EUW: block.expert_up.element(),
        EDW: block.expert_down.element(),
    });
    let up_entry = routed_experts_up::native_entry_with(routed_experts_up::Elements {
        A: seismic::Element::bf16(),
        EUW: block.expert_up.element(),
        EDW: block.expert_down.element(),
    });

    // 1. Gated `routed_experts`: poisoned `T=96, TILE_M=128` vs uncoalesced `T=96, TILE_M=64`.
    let gated_poison = declared::prepared(&device, &gated_entry, &gated_spec_of(32, 64, 32)).unwrap();
    let gated_tm128 = declared::prepared(&device, &gated_entry, &gated_spec_of(96, 128, 64)).unwrap();
    let gated_tm64 = declared::prepared(&device, &gated_entry, &gated_spec_of(96, 64, 32)).unwrap();
    let mut gated_p_out = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[p_blocks, 32, h]).unwrap();
    let mut gated_actual = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[t_blocks, 96, h]).unwrap();
    let mut batch = seismic::NativeTensorBatch::new(&charges);
    batch
        .push(
            &gated_poison,
            routed_experts::Args {
                first: &first_row(&device),
                rows: &p_grouped,
                normalized: &p_norm,
                order: &p_order,
                blocks: &p_table,
                used: &p_used,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_gate: &block.expert_gate,
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
                activation: 0,
                glu_limit: &no_limit(&device),
                chunk_div: &no_chunk_div(&device),
            },
            routed_experts::OutputArgs { value: &mut gated_p_out },
        )
        .unwrap();
    batch
        .push(
            &gated_tm128,
            routed_experts::Args {
                first: &first_row(&device),
                rows: &t_grouped,
                normalized: &t_norm,
                order: &t_order,
                blocks: &t_table,
                used: &t_used,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_gate: &block.expert_gate,
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
                activation: 0,
                glu_limit: &no_limit(&device),
                chunk_div: &no_chunk_div(&device),
            },
            routed_experts::OutputArgs { value: &mut gated_actual },
        )
        .unwrap();
    batch.submit().unwrap().wait().unwrap();
    let gated_ref = gated_tm64
        .call(&charges, routed_experts::Args {
            first: &first_row(&device),
            rows: &t_grouped,
            normalized: &t_norm,
            order: &t_order,
            blocks: &t_table,
            used: &t_used,
            expert_gate: &block.expert_gate,
            expert_up: &block.expert_up,
            expert_down: &block.expert_down,
            map: &absent_map(&device),
            step: &absent_step(&device),
            records_gate: &block.expert_gate,
            records_up: &block.expert_up,
            records_down: &block.expert_down,
            gate_scale: &gate_scale,
            up_scale: &up_scale,
            activation: 0,
            glu_limit: &no_limit(&device),
            chunk_div: &no_chunk_div(&device),
        })
        .unwrap()
        .value;
    let (ga, gr) = (read_bf16(&gated_actual), read_bf16(&gated_ref));
    for b in 0..t_used_val {
        for r in 0..96usize {
            if t_order_host[b * 96 + r] < 0 {
                continue;
            }
            let row_off = (b * 96 + r) * h as usize;
            assert_eq!(
                &ga[row_off..row_off + h as usize],
                &gr[row_off..row_off + h as usize],
                "routed_experts T=96, TILE_M=128 mismatch at block {b} row {r}"
            );
        }
    }

    // 2. Ungated `routed_experts_up`: poisoned `T=96, TILE_M=128` vs uncoalesced `T=96, TILE_M=64`.
    let up_poison = declared::prepared(&device, &up_entry, &up_spec_of(32, 64, 32)).unwrap();
    let up_tm128 = declared::prepared(&device, &up_entry, &up_spec_of(96, 128, 64)).unwrap();
    let up_tm64 = declared::prepared(&device, &up_entry, &up_spec_of(96, 64, 32)).unwrap();
    let mut up_p_out = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[p_blocks, 32, h]).unwrap();
    let mut up_actual = seismic::Tensor::zeros(&charges, seismic::Element::bf16(), &[t_blocks, 96, h]).unwrap();
    let mut batch = seismic::NativeTensorBatch::new(&charges);
    batch
        .push(
            &up_poison,
            routed_experts_up::Args {
                first: &first_row(&device),
                rows: &p_grouped,
                normalized: &p_norm,
                order: &p_order,
                blocks: &p_table,
                used: &p_used,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                up_scale: &up_scale,
                activation: 2,
                chunk_div: &no_chunk_div(&device),
                rht: &i32_tensor(&device, &[0, 0], &[]),
                rht_seed: 0,
                rht_layer: 0,
            },
            routed_experts_up::OutputArgs { value: &mut up_p_out },
        )
        .unwrap();
    batch
        .push(
            &up_tm128,
            routed_experts_up::Args {
                first: &first_row(&device),
                rows: &t_grouped,
                normalized: &t_norm,
                order: &t_order,
                blocks: &t_table,
                used: &t_used,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                up_scale: &up_scale,
                activation: 2,
                chunk_div: &no_chunk_div(&device),
                rht: &i32_tensor(&device, &[0, 0], &[]),
                rht_seed: 0,
                rht_layer: 0,
            },
            routed_experts_up::OutputArgs { value: &mut up_actual },
        )
        .unwrap();
    batch.submit().unwrap().wait().unwrap();
    let up_ref = up_tm64
        .call(&charges, routed_experts_up::Args {
            first: &first_row(&device),
            rows: &t_grouped,
            normalized: &t_norm,
            order: &t_order,
            blocks: &t_table,
            used: &t_used,
            expert_up: &block.expert_up,
            expert_down: &block.expert_down,
            map: &absent_map(&device),
            step: &absent_step(&device),
            records_up: &block.expert_up,
            records_down: &block.expert_down,
            up_scale: &up_scale,
            activation: 2,
            chunk_div: &no_chunk_div(&device),
            rht: &i32_tensor(&device, &[0, 0], &[]),
            rht_seed: 0,
            rht_layer: 0,
        })
        .unwrap()
        .value;
    let (ua, ur) = (read_bf16(&up_actual), read_bf16(&up_ref));
    for b in 0..t_used_val {
        for r in 0..96usize {
            if t_order_host[b * 96 + r] < 0 {
                continue;
            }
            let row_off = (b * 96 + r) * h as usize;
            assert_eq!(
                &ua[row_off..row_off + h as usize],
                &ur[row_off..row_off + h as usize],
                "routed_experts_up T=96, TILE_M=128 mismatch at block {b} row {r}"
            );
        }
    }
}

/// Vulkan `routed_experts` and `routed_experts_up`:
/// 1. Keeps grouped GEMM defaults within `<= 512` threads while still admitting
///    legal `<= device.max_group_threads` overrides (e.g. 1024-thread
///    `(TILE_M=128, TILE_N=128, SUB_M=16, SUB_N=32)` when supported).
/// 2. Filters out skipped (`slot == -1`) experts in `routed_expert_grids` across
///    coalesced (`T=32, TILE_M=64`), uncoalesced (`T=32, TILE_M=32`), and
///    multi-subtile (`T=96, TILE_M=32`, 3 subtiles per block) paths — including
///    an all-skipped `span_count == 0` pass — matching the resident reference
///    bit-for-bit on active blocks while leaving skipped blocks untouched.
#[test]
fn vulkan_routed_experts_filters_skipped_experts_and_subtiles() {
    let Some(device) = seismic_native_tests::every_device()
        .into_iter()
        .find(|device| device.backend() == BackendName::Vulkan)
    else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let block = PackedBlock::new(&device, Experts::Q2);
    let (h, e, k, f) = (
        PackedBlock::HIDDEN as u64,
        PackedBlock::EXPERTS as u64,
        PackedBlock::CHOICES as u64,
        block.routed.features as u64,
    );
    let [gate_scale, up_scale] = block.routed.expansion_scales(&device);
    let gated_entry = routed_experts::native_entry_with(routed_experts::Elements {
        A: seismic::Element::bf16(),
        EGW: block.expert_gate.element(),
        EUW: block.expert_up.element(),
        EDW: block.expert_down.element(),
    });
    let up_entry = routed_experts_up::native_entry_with(routed_experts_up::Elements {
        A: seismic::Element::bf16(),
        EUW: block.expert_up.element(),
        EDW: block.expert_down.element(),
    });

    // 1. Default stays <= 512 threads (including at TILE_M=128, TILE_N=128, SUB_N=32
    //    where SUB_M must default to 32 rather than 16), while a legal <= max_group_threads
    //    override (1024-thread (128, 128, 16, 32) when device capabilities admit it) is
    //    unconditionally admitted.
    use seismic::device::DeviceValues;
    let gated_statics =
        [[("H", h), ("F", f), ("LB", 0)].as_slice(), &block.routed.expansion_statics()].concat();
    let imp = gated_entry.offered(&device).unwrap().expect("Vulkan routed_experts offered");
    let props = device.properties();
    let gemm_128_wide = u64::from((128 + 128) * 144 <= props.value("shared_bytes_per_group"));
    let gemm_128_region = (128 + 128) * (80 + 64 * gemm_128_wide);
    if props.value("shared_bytes_per_group") >= gemm_128_region && props.value("max_group_threads") >= 512 {
        let def_128 = declared::declared_at(
            &device,
            &gated_entry,
            &specialize(&gated_statics, &[("TILE_M", 128), ("TILE_N", 128), ("SUB_N", 32)]),
        )
        .unwrap();
        assert_eq!(
            def_128.param("SUB_M"),
            Some(32),
            "TILE_M=128, TILE_N=128, SUB_N=32 must default SUB_M=32 (<= 512 threads)"
        );
    }
    let gated_1024 = specialize(
        &gated_statics,
        &[("TILE_M", 128), ("TILE_N", 128), ("SUB_M", 16), ("SUB_N", 32)],
    );
    if props.value("matrix") == 1
        && props.value("max_group_threads") >= 1024
        && props.value("shared_bytes_per_group") >= gemm_128_region
    {
        assert!(
            imp.prepared(gated_1024.clone()).is_ok(),
            "device supporting 1024 threads and {gemm_128_region} shared bytes must admit (128, 128, 16, 32)"
        );
        let _ = declared::prepared(&device, &gated_entry, &gated_1024)
            .expect("admitted 1024-thread override must prepare cleanly");
    }

    // 2. Group 192 rows so active and skipped experts both have multi-block and partial spans.
    let rows = 192usize;
    let m = rows as u64;
    let tile = 32u64;
    let routing = PackedBlock::routing(rows, 509);
    let blocks = group_blocks(m * k, e, tile);
    let fill = |shape: &[u64]| i32_tensor(&device, shape, &vec![-9; shape.iter().product::<u64>() as usize]);
    let (mut counts, mut order, mut inverse, mut table, mut used) =
        (fill(&[e]), fill(&[blocks, tile]), fill(&[m, k]), fill(&[blocks]), fill(&[1]));
    let grouped = i32_tensor(&device, &[1], &[m as i32]);
    routed_group::native_for_device(&device, &default_group_specialization(&device, e, k))
        .unwrap()
        .call(&charges, routed_group::Args {
            first: &first_row(&device),
            rows: &grouped,
            routes: &i32_tensor(&device, &[m, k], &routing.routes),
            counts: &mut counts,
            order: &mut order,
            inverse: &mut inverse,
            blocks: &mut table,
            used: &mut used,
        })
        .unwrap();
    let normalized = bf16_tensor(&device, &[m, h], &routing.normalized);
    let used_val = read_i32(&used)[0] as usize;
    let table_host = read_i32(&table);
    let order_host = read_i32(&order);

    let step = streaming_step(&device);
    let words = constants::MAP_WORDS as usize;
    let (from, until, record) = (
        constants::MAP_FROM as usize,
        constants::MAP_UNTIL as usize,
        constants::MAP_RECORD as usize,
    );
    let make_map = |keep_even: bool, all_skip: bool| {
        let data: Vec<i32> = (0..e)
            .flat_map(|ex| {
                let mut w = vec![0i32; words];
                let end = u64::MAX;
                w[from..from + 2].copy_from_slice(&[1, 0]);
                w[until..until + 2].copy_from_slice(&[end as u32 as i32, (end >> 32) as u32 as i32]);
                w[record] = if all_skip || ((ex % 2 == 0) != keep_even) {
                    -1
                } else {
                    -2 - ex as i32
                };
                w
            })
            .collect();
        shared_i32(&device, &[e, words as u64], &data)
    };
    let even_map = make_map(true, false);
    let empty_map = make_map(true, true);

    let gated_spec_of = |tm: u64| {
        specialize(
            &[[("H", h), ("F", f), ("T", tile), ("LB", 0), ("CD", 1)].as_slice(), &block.routed.expansion_statics()].concat(),
            &[("TILE_M", tm), ("TILE_N", 128), ("SUB_M", 32), ("SUB_N", 32)],
        )
    };
    let up_spec_of = |tm: u64| {
        specialize(
            &[[("H", h), ("F", f), ("T", tile), ("CD", 1), ("RHT", 0)].as_slice(), &block.routed.expansion_statics()].concat(),
            &[("TILE_M", tm), ("TILE_N", 128), ("SUB_M", 32), ("SUB_N", 32)],
        )
    };

    let gated_ref_k = declared::prepared(&device, &gated_entry, &gated_spec_of(64)).unwrap();
    let gated_ref = read_bf16(
        &gated_ref_k
            .call(&charges, routed_experts::Args {
                first: &first_row(&device),
                rows: &grouped,
                normalized: &normalized,
                order: &order,
                blocks: &table,
                used: &used,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_gate: &block.expert_gate,
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
                activation: 0,
                glu_limit: &no_limit(&device),
                chunk_div: &no_chunk_div(&device),
            })
            .unwrap()
            .value,
    );
    let up_ref_k = declared::prepared(&device, &up_entry, &up_spec_of(64)).unwrap();
    let up_ref = read_bf16(
        &up_ref_k
            .call(&charges, routed_experts_up::Args {
                first: &first_row(&device),
                rows: &grouped,
                normalized: &normalized,
                order: &order,
                blocks: &table,
                used: &used,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                up_scale: &up_scale,
                activation: 2,
                chunk_div: &no_chunk_div(&device),
                rht: &i32_tensor(&device, &[0, 0], &[]),
                rht_seed: 0,
                rht_layer: 0,
            })
            .unwrap()
            .value,
    );

    let poison = vec![3.25f32; (blocks * tile * h) as usize];
    for tm in [32u64, 64] {
        let gk = declared::prepared(&device, &gated_entry, &gated_spec_of(tm)).unwrap();
        let uk = declared::prepared(&device, &up_entry, &up_spec_of(tm)).unwrap();

        // Active even experts + skipped odd experts.
        let mut g_out = bf16_tensor(&device, &[blocks, tile, h], &poison);
        let mut u_out = bf16_tensor(&device, &[blocks, tile, h], &poison);
        let mut batch = seismic::NativeTensorBatch::new(&charges);
        batch
            .push(
                &gk,
                routed_experts::Args {
                    first: &first_row(&device),
                    rows: &grouped,
                    normalized: &normalized,
                    order: &order,
                    blocks: &table,
                    used: &used,
                    expert_gate: &block.expert_gate,
                    expert_up: &block.expert_up,
                    expert_down: &block.expert_down,
                    map: &even_map,
                    step: &step,
                    records_gate: &block.expert_gate,
                    records_up: &block.expert_up,
                    records_down: &block.expert_down,
                    gate_scale: &gate_scale,
                    up_scale: &up_scale,
                    activation: 0,
                    glu_limit: &no_limit(&device),
                    chunk_div: &no_chunk_div(&device),
                },
                routed_experts::OutputArgs { value: &mut g_out },
            )
            .unwrap();
        batch
            .push(
                &uk,
                routed_experts_up::Args {
                    first: &first_row(&device),
                    rows: &grouped,
                    normalized: &normalized,
                    order: &order,
                    blocks: &table,
                    used: &used,
                    expert_up: &block.expert_up,
                    expert_down: &block.expert_down,
                    map: &even_map,
                    step: &step,
                    records_up: &block.expert_up,
                    records_down: &block.expert_down,
                    up_scale: &up_scale,
                    activation: 2,
                    chunk_div: &no_chunk_div(&device),
                    rht: &i32_tensor(&device, &[0, 0], &[]),
                    rht_seed: 0,
                    rht_layer: 0,
                },
                routed_experts_up::OutputArgs { value: &mut u_out },
            )
            .unwrap();
        batch.submit().unwrap().wait().unwrap();
        let (ga, ua) = (read_bf16(&g_out), read_bf16(&u_out));
        for b in 0..used_val {
            let ex = table_host[b];
            for r in 0..tile as usize {
                let row_off = (b * tile as usize + r) * h as usize;
                if ex % 2 != 0 {
                    assert!(
                        ga[row_off..row_off + h as usize].iter().all(|&v| v == 3.25),
                        "routed_experts TM={tm} touched skipped block {b} (expert {ex})"
                    );
                    assert!(
                        ua[row_off..row_off + h as usize].iter().all(|&v| v == 3.25),
                        "routed_experts_up TM={tm} touched skipped block {b} (expert {ex})"
                    );
                } else if order_host[b * tile as usize + r] >= 0 {
                    assert_eq!(
                        &ga[row_off..row_off + h as usize],
                        &gated_ref[row_off..row_off + h as usize],
                        "routed_experts TM={tm} active mismatch at block {b} row {r}"
                    );
                    assert_eq!(
                        &ua[row_off..row_off + h as usize],
                        &up_ref[row_off..row_off + h as usize],
                        "routed_experts_up TM={tm} active mismatch at block {b} row {r}"
                    );
                }
            }
        }

        // All-skipped pass (`span_count == 0` indirect dispatch).
        let mut g_empty = bf16_tensor(&device, &[blocks, tile, h], &poison);
        let mut batch = seismic::NativeTensorBatch::new(&charges);
        batch
            .push(
                &gk,
                routed_experts::Args {
                    first: &first_row(&device),
                    rows: &grouped,
                    normalized: &normalized,
                    order: &order,
                    blocks: &table,
                    used: &used,
                    expert_gate: &block.expert_gate,
                    expert_up: &block.expert_up,
                    expert_down: &block.expert_down,
                    map: &empty_map,
                    step: &step,
                    records_gate: &block.expert_gate,
                    records_up: &block.expert_up,
                    records_down: &block.expert_down,
                    gate_scale: &gate_scale,
                    up_scale: &up_scale,
                    activation: 0,
                    glu_limit: &no_limit(&device),
                    chunk_div: &no_chunk_div(&device),
                },
                routed_experts::OutputArgs { value: &mut g_empty },
            )
            .unwrap();
        batch.submit().unwrap().wait().unwrap();
        assert!(
            read_bf16(&g_empty).iter().all(|&v| v == 3.25),
            "routed_experts TM={tm} all-skipped pass must leave output untouched"
        );
    }

    // 3. Mapped multi-subtile (`T = 96, TILE_M = 32` -> 3 subtiles per block) with
    //    skipped odd experts and distinctive rows populating all 3 subtiles (0..32,
    //    32..64, 64..96) of active even experts.
    let sub_tile = 96u64;
    let sub_rows = 256usize;
    let sub_m = sub_rows as u64;
    let sub_routing = PackedBlock::routing(sub_rows, 521);
    let sub_blocks = group_blocks(sub_m * k, e, sub_tile);
    let (mut scounts, mut sorder, mut sinverse, mut stable, mut sused) = (
        fill(&[e]),
        fill(&[sub_blocks, sub_tile]),
        fill(&[sub_m, k]),
        fill(&[sub_blocks]),
        fill(&[1]),
    );
    let sgrouped = i32_tensor(&device, &[1], &[sub_m as i32]);
    routed_group::native_for_device(&device, &default_group_specialization(&device, e, k))
        .unwrap()
        .call(&charges, routed_group::Args {
            first: &first_row(&device),
            rows: &sgrouped,
            routes: &i32_tensor(&device, &[sub_m, k], &sub_routing.routes),
            counts: &mut scounts,
            order: &mut sorder,
            inverse: &mut sinverse,
            blocks: &mut stable,
            used: &mut sused,
        })
        .unwrap();
    let snormalized = bf16_tensor(&device, &[sub_m, h], &sub_routing.normalized);
    let sused_val = read_i32(&sused)[0] as usize;
    let stable_host = read_i32(&stable);
    let sorder_host = read_i32(&sorder);
    let has_three_subtiles = (0..sused_val).any(|b| {
        stable_host[b] % 2 == 0
            && sorder_host[b * sub_tile as usize] >= 0
            && sorder_host[b * sub_tile as usize + 32] >= 0
            && sorder_host[b * sub_tile as usize + 64] >= 0
    });
    assert!(has_three_subtiles, "T=96 witness must populate all 3 subtiles of an active block");

    let gated_t96_tm32 = declared::prepared(
        &device,
        &gated_entry,
        &specialize(
            &[[("H", h), ("F", f), ("T", sub_tile), ("LB", 0), ("CD", 1)].as_slice(), &block.routed.expansion_statics()].concat(),
            &[("TILE_M", 32), ("TILE_N", 128), ("SUB_M", 32), ("SUB_N", 32)],
        ),
    )
    .unwrap();
    let sub_ref = read_bf16(
        &gated_t96_tm32
            .call(&charges, routed_experts::Args {
                first: &first_row(&device),
                rows: &sgrouped,
                normalized: &snormalized,
                order: &sorder,
                blocks: &stable,
                used: &sused,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &absent_map(&device),
                step: &absent_step(&device),
                records_gate: &block.expert_gate,
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
                activation: 0,
                glu_limit: &no_limit(&device),
                chunk_div: &no_chunk_div(&device),
            })
            .unwrap()
            .value,
    );
    let sub_poison = vec![3.25f32; (sub_blocks * sub_tile * h) as usize];
    let mut sub_out = bf16_tensor(&device, &[sub_blocks, sub_tile, h], &sub_poison);
    let mut batch = seismic::NativeTensorBatch::new(&charges);
    batch
        .push(
            &gated_t96_tm32,
            routed_experts::Args {
                first: &first_row(&device),
                rows: &sgrouped,
                normalized: &snormalized,
                order: &sorder,
                blocks: &stable,
                used: &sused,
                expert_gate: &block.expert_gate,
                expert_up: &block.expert_up,
                expert_down: &block.expert_down,
                map: &even_map,
                step: &step,
                records_gate: &block.expert_gate,
                records_up: &block.expert_up,
                records_down: &block.expert_down,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
                activation: 0,
                glu_limit: &no_limit(&device),
                chunk_div: &no_chunk_div(&device),
            },
            routed_experts::OutputArgs { value: &mut sub_out },
        )
        .unwrap();
    batch.submit().unwrap().wait().unwrap();
    let sub_actual = read_bf16(&sub_out);
    for b in 0..sused_val {
        let ex = stable_host[b];
        for r in 0..sub_tile as usize {
            let row_off = (b * sub_tile as usize + r) * h as usize;
            if ex % 2 != 0 {
                assert!(
                    sub_actual[row_off..row_off + h as usize].iter().all(|&v| v == 3.25),
                    "T=96, TM=32 touched skipped block {b} (expert {ex}) row {r}"
                );
            } else if sorder_host[b * sub_tile as usize + r] >= 0 {
                assert_eq!(
                    &sub_actual[row_off..row_off + h as usize],
                    &sub_ref[row_off..row_off + h as usize],
                    "T=96, TM=32 active mismatch at block {b} row {r}"
                );
            }
        }
    }
}


#[test]
fn streaming_stage_host_zero_e_respects_mask_hits() {
    let Some(device) = streaming_device() else {
        return;
    };
    if device.backend() != BackendName::Cuda {
        return;
    }
    let charges = seismic::Charges::tally(&device);
    let (m, k, f, h) = (1u64, 3u64, 64u64, 64u64);
    let bf16 = seismic::Element::bf16();
    let kernel = routed_stage_host::native_for_device_with(
        &device,
        routed_stage_host::Elements { UG: bf16, UU: bf16, UD: bf16 },
        &specialization_on(&device, &[("K", k)], &[]),
    )
    .unwrap();

    // Mixed sources: VRAM hit 1, host-RAM tier record 3 (-2 - 3 = -5), VRAM hit 2.
    let front_records = [1i32, -5, 2];
    let front_sources = decode_sources(&device, m, k, &front_records);
    let land_grid = i32_tensor(&device, &[3], &[0, 0, 0]);
    let mut policy_data = vec![0i32; constants::POLICY_WORDS as usize];
    policy_data[constants::POLICY_CE_MIN_EXPERTS as usize] = 2;
    let policy = i32_tensor(&device, &[constants::POLICY_WORDS], &policy_data);
    let step = shared_i32(&device, &[constants::STEP_WORDS], &step_words(9));

    let tier_gate = seismic::Tensor::zeros(&charges, bf16, &[1, f, h]).unwrap();
    let tier_up = seismic::Tensor::zeros(&charges, bf16, &[1, f, h]).unwrap();
    let tier_down = seismic::Tensor::zeros(&charges, bf16, &[1, h, f]).unwrap();
    let mut expert_gate = seismic::Tensor::zeros(&charges, bf16, &[0, f, h]).unwrap();
    let mut expert_up = seismic::Tensor::zeros(&charges, bf16, &[0, f, h]).unwrap();
    let mut expert_down = seismic::Tensor::zeros(&charges, bf16, &[0, h, f]).unwrap();

    let mut run_case = |direct_tier: i32, mask_hits: i32, gen: u64| {
        let gate = seismic::Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let file_gate = seismic::Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let gate_addr = gate.device_address().expect("CUDA gate timeline has device address");
        let file_gate_addr = file_gate.device_address().expect("CUDA file gate timeline has device address");
        let mut ready_words = vec![0i32; constants::READY_RING_WORDS as usize];
        ready_words[constants::READY_RING_GEN as usize] = gen as i32;
        ready_words[constants::READY_RING_GEN as usize + 1] = (gen >> 32) as i32;
        ready_words[constants::READY_RING_MASK_HITS as usize] = mask_hits;
        ready_words[constants::READY_RING_STAGE_BASE as usize] = 4;
        ready_words[constants::READY_RING_GATE_ADDR as usize] = gate_addr as i32;
        ready_words[constants::READY_RING_GATE_ADDR as usize + 1] = (gate_addr >> 32) as i32;
        ready_words[constants::READY_RING_FILE_GATE_ADDR as usize] = file_gate_addr as i32;
        ready_words[constants::READY_RING_FILE_GATE_ADDR as usize + 1] = (file_gate_addr >> 32) as i32;
        let mut ready_slot = shared_i32(&device, &[constants::READY_RING_WORDS], &ready_words);
        let init_sentinel = vec![-99i32; (constants::SOURCE_ROWS * m * k) as usize];
        let mut front_sources_host = shared_i32(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        let mut back_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        let mut file_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        kernel
            .call(
                &charges,
                routed_stage_host::Args {
                    front_sources: &front_sources,
                    front_sources_host: &mut front_sources_host,
                    back_sources: &mut back_sources,
                    file_sources: &mut file_sources,
                    policy: &policy,
                    step: &step,
                    land_grid: &land_grid,
                    ready_slot: &mut ready_slot,
                    tier_gate: &tier_gate,
                    tier_up: &tier_up,
                    tier_down: &tier_down,
                    expert_gate: &mut expert_gate,
                    expert_up: &mut expert_up,
                    expert_down: &mut expert_down,
                    direct_tier,
                },
            )
            .unwrap();

        // Run the exact same `E == 0` fixture through the portable Seismic reference.
        let module = crate::common::kernels();
        let bindings = ElementBindings::new()
            .bind("UG", registry::dense(DType::BF16))
            .bind("UU", registry::dense(DType::BF16))
            .bind("UD", registry::dense(DType::BF16));
        let entry = module.entry(module.entry_named("routed_stage_host").unwrap(), &bindings).unwrap();
        let mut interp = Interpreter::new(&entry);
        let mut front_ref_data = vec![0.0f64; (constants::SOURCE_ROWS * m * k) as usize];
        for (i, &rec) in front_records.iter().enumerate() {
            front_ref_data[i] = f64::from(rec);
            front_ref_data[k as usize + i] = -1.0;
        }
        let sentinel_f64: Vec<f64> = init_sentinel.iter().map(|&v| f64::from(v)).collect();
        let t_front = interp.add_tensor(TensorData::dense(
            DType::I32,
            vec![constants::SOURCE_ROWS as usize, m as usize, k as usize],
            front_ref_data,
        ));
        let t_fhost = interp.add_tensor(TensorData::dense(
            DType::I32,
            vec![constants::SOURCE_ROWS as usize, m as usize, k as usize],
            sentinel_f64.clone(),
        ));
        let t_back = interp.add_tensor(TensorData::dense(
            DType::I32,
            vec![constants::SOURCE_ROWS as usize, m as usize, k as usize],
            sentinel_f64.clone(),
        ));
        let t_file = interp.add_tensor(TensorData::dense(
            DType::I32,
            vec![constants::SOURCE_ROWS as usize, m as usize, k as usize],
            sentinel_f64,
        ));
        let t_pol = interp.add_tensor(TensorData::dense(
            DType::I32,
            vec![constants::POLICY_WORDS as usize],
            policy_data.iter().map(|&v| f64::from(v)).collect(),
        ));
        let t_step = interp.add_tensor(TensorData::dense(
            DType::I32,
            vec![constants::STEP_WORDS as usize],
            step_words(9).iter().map(|&v| f64::from(v)).collect(),
        ));
        let t_grid = interp.add_tensor(TensorData::dense(DType::I32, vec![3], vec![0.0, 0.0, 0.0]));
        let t_ready = interp.add_tensor(TensorData::dense(
            DType::I32,
            vec![constants::READY_RING_WORDS as usize],
            ready_words.iter().map(|&v| f64::from(v)).collect(),
        ));
        let t_tg = interp.add_tensor(TensorData::dense(DType::BF16, vec![1, f as usize, h as usize], vec![0.0; (f * h) as usize]));
        let t_tu = interp.add_tensor(TensorData::dense(DType::BF16, vec![1, f as usize, h as usize], vec![0.0; (f * h) as usize]));
        let t_td = interp.add_tensor(TensorData::dense(DType::BF16, vec![1, h as usize, f as usize], vec![0.0; (h * f) as usize]));
        let t_eg = interp.add_tensor(TensorData::dense(DType::BF16, vec![0, f as usize, h as usize], vec![]));
        let t_eu = interp.add_tensor(TensorData::dense(DType::BF16, vec![0, f as usize, h as usize], vec![]));
        let t_ed = interp.add_tensor(TensorData::dense(DType::BF16, vec![0, h as usize, f as usize], vec![]));
        let outcome = interp
            .run(&[
                Arg::Tensor(t_front),
                Arg::Tensor(t_fhost),
                Arg::Tensor(t_back),
                Arg::Tensor(t_file),
                Arg::Tensor(t_pol),
                Arg::Tensor(t_step),
                Arg::Tensor(t_grid),
                Arg::Tensor(t_ready),
                Arg::Tensor(t_tg),
                Arg::Tensor(t_tu),
                Arg::Tensor(t_td),
                Arg::Tensor(t_eg),
                Arg::Tensor(t_eu),
                Arg::Tensor(t_ed),
                Arg::Scalar(ReferenceScalar::I32(direct_tier)),
            ])
            .unwrap();
        let ref_i32 = |ordinal: usize| -> Vec<i32> {
            let input = outcome.inputs().find(|inp| inp.ordinal() == ordinal).unwrap();
            let reader = input.tensor();
            (0..reader.element_count()).map(|i| reader.read(i).unwrap() as i32).collect()
        };
        let back_vals = read_i32(&back_sources);
        let file_vals = read_i32(&file_sources);
        let host_vals = read_i32(&front_sources_host);
        assert_eq!(back_vals, ref_i32(2), "CUDA back_sources must match portable reference (direct={direct_tier}, mask={mask_hits})");
        assert_eq!(file_vals, ref_i32(3), "CUDA file_sources must match portable reference (direct={direct_tier}, mask={mask_hits})");
        assert_eq!(host_vals, ref_i32(1), "CUDA front_sources_host must match portable reference (direct={direct_tier}, mask={mask_hits})");

        let ready_out = read_i32(&ready_slot);
        let ready_gen = (ready_out[constants::READY_RING_READY_GEN as usize] as u32 as u64)
            | ((ready_out[constants::READY_RING_READY_GEN as usize + 1] as u32 as u64) << 32);
        let flags = ready_out[constants::READY_RING_FLAGS as usize];
        let stage_count = ready_out[constants::READY_RING_STAGE_COUNT as usize];
        let gate_signalled = gate.signalled(gen).unwrap();
        let file_gate_signalled = file_gate.signalled(gen).unwrap();
        (
            back_vals[..k as usize].to_vec(),
            file_vals[..k as usize].to_vec(),
            host_vals[..k as usize].to_vec(),
            ready_gen,
            flags,
            stage_count,
            gate_signalled,
            file_gate_signalled,
        )
    };

    // Case 1: explicit direct-tier (`direct_tier == 1, mask_hits == 0`) with `E == 0`.
    let (back_d, file_d, host_d, ready_gen_d, flags_d, stage_count_d, gate_d, file_gate_d) = run_case(1, 0, 7);
    assert_eq!(back_d, vec![1, -5, 2], "direct-tier preserves VRAM hits and host-RAM in back_sources");
    assert_eq!(file_d, vec![-1, -1, -1], "direct-tier leaves file_sources empty when no file miss");
    assert_eq!(host_d, vec![-99, -99, -99], "direct-tier with no file/site work leaves front_sources_host untouched");
    assert_eq!(ready_gen_d, 0, "direct-tier with no file/site work must not wake DecodeReactor");
    assert_eq!(flags_d, 0);
    assert_eq!(stage_count_d, 0, "direct-tier must publish stage_count == 0");
    assert!(gate_d, "direct-tier must self-signal land_gate");
    assert!(file_gate_d, "direct-tier must self-signal file_gate");

    // Case 2: non-direct (`direct_tier == 0, mask_hits == 1`) with `E == 0` (`stage_slots == 0`).
    let (back_s, file_s, host_s, ready_gen_s, flags_s, stage_count_s, gate_s, file_gate_s) = run_case(0, 1, 11);
    assert_eq!(back_s, vec![-1, -5, -1], "non-direct E==0 must mask VRAM hits and keep host-RAM for CE DMA");
    assert_eq!(file_s, vec![-1, -1, -1]);
    assert_eq!(host_s, vec![1, -5, 2], "non-direct E==0 must publish front_sources_host for DecodeReactor");
    assert_eq!(ready_gen_s, 11, "non-direct E==0 with host-RAM miss must wake DecodeReactor");
    assert_eq!(flags_s, constants::READY_FLAG_CE_DMA as i32, "non-direct E==0 must set READY_FLAG_CE_DMA");
    assert_eq!(stage_count_s, 0, "CE DMA fallback must publish stage_count == 0");
    assert!(!gate_s, "non-direct E==0 must NOT self-signal land_gate");
    assert!(!file_gate_s, "non-direct E==0 must NOT self-signal file_gate");
}

/// CUDA `routed_stage_host` contract across multi-row bursts exceeding
/// `DECODE_STAGE_SLOTS` (64) and CPU-sited SM staging:
/// 1. `direct_tier == 1` with 75 unique host-RAM misses + CPU-sited (`M=9, K=10`):
///    sets `READY_FLAG_CPU_SITED`, publishes `READY_RING_STAGE_COUNT == 0`, leaves
///    `front_sources_host` untouched, and preserves all 75 `-2 - tr` records in
///    `back_sources` with zero SMEM/scratch overflow.
/// 2. `direct_tier == 0`, `E == 64` with 65 unique host-RAM misses (`> 64`):
///    falls back cleanly to `READY_FLAG_CE_DMA` with `READY_RING_STAGE_COUNT == 0`,
///    publishes `front_sources_host`, and preserves `-2 - tr` in `back_sources`.
/// 3. `direct_tier == 0`, `E == 4`, `ce_min == 65` with 3 unique host-RAM misses +
///    CPU-sited: SM-stages all 3 into `stage_base + 0..3`, sets
///    `READY_FLAG_CPU_SITED`, publishes `READY_RING_STAGE_COUNT == 3`, and leaves
///    `front_sources_host` untouched.
#[test]
fn streaming_stage_host_large_burst_and_stage_count() {
    let Some(device) = streaming_device() else {
        return;
    };
    if device.backend() != BackendName::Cuda {
        return;
    }
    let charges = seismic::Charges::tally(&device);
    let bf16 = seismic::Element::bf16();
    let (f, h) = (64u64, 64u64);

    // Cases 1 & 2: M = 9, K = 10 (90 choices, > DECODE_STAGE_SLOTS = 64).
    let (m, k) = (9u64, 10u64);
    let kernel_10 = routed_stage_host::native_for_device_with(
        &device,
        routed_stage_host::Elements { UG: bf16, UU: bf16, UD: bf16 },
        &specialization_on(&device, &[("K", k)], &[]),
    )
    .unwrap();
    let land_grid = i32_tensor(&device, &[3], &[0, 0, 0]);
    let mut policy_data = vec![0i32; constants::POLICY_WORDS as usize];
    policy_data[constants::POLICY_CE_MIN_EXPERTS as usize] = (constants::DECODE_STAGE_SLOTS + 1) as i32;
    let policy = i32_tensor(&device, &[constants::POLICY_WORDS], &policy_data);
    let step = shared_i32(&device, &[constants::STEP_WORDS], &step_words(21));

    let tier_count = 80u64;
    let tier_gate = seismic::Tensor::zeros(&charges, bf16, &[tier_count, f, h]).unwrap();
    let tier_up = seismic::Tensor::zeros(&charges, bf16, &[tier_count, f, h]).unwrap();
    let tier_down = seismic::Tensor::zeros(&charges, bf16, &[tier_count, h, f]).unwrap();

    // Case 1: direct_tier = 1, E = 0, 75 unique host-RAM misses + 1 CPU-sited choice.
    {
        let choices = (m * k) as usize;
        let mut front_data = vec![-1i32; (constants::SOURCE_ROWS as usize) * choices];
        for c in 0..choices {
            front_data[c] = if c < 75 { -2 - (c as i32) } else { (c - 75) as i32 };
            front_data[choices + c] = if c == 89 { 0 } else { -1 };
        }
        let front_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &front_data);
        let mut expert_gate = seismic::Tensor::zeros(&charges, bf16, &[0, f, h]).unwrap();
        let mut expert_up = seismic::Tensor::zeros(&charges, bf16, &[0, f, h]).unwrap();
        let mut expert_down = seismic::Tensor::zeros(&charges, bf16, &[0, h, f]).unwrap();
        let gate = seismic::Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let file_gate = seismic::Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let gate_addr = gate.device_address().unwrap();
        let file_gate_addr = file_gate.device_address().unwrap();
        let gen = 31u64;
        let mut ready_words = vec![0i32; constants::READY_RING_WORDS as usize];
        ready_words[constants::READY_RING_GEN as usize] = gen as i32;
        ready_words[constants::READY_RING_GEN as usize + 1] = (gen >> 32) as i32;
        ready_words[constants::READY_RING_MASK_HITS as usize] = 0;
        ready_words[constants::READY_RING_STAGE_BASE as usize] = 100;
        ready_words[constants::READY_RING_GATE_ADDR as usize] = gate_addr as i32;
        ready_words[constants::READY_RING_GATE_ADDR as usize + 1] = (gate_addr >> 32) as i32;
        ready_words[constants::READY_RING_FILE_GATE_ADDR as usize] = file_gate_addr as i32;
        ready_words[constants::READY_RING_FILE_GATE_ADDR as usize + 1] = (file_gate_addr >> 32) as i32;
        let mut ready_slot = shared_i32(&device, &[constants::READY_RING_WORDS], &ready_words);
        let init_sentinel = vec![-99i32; (constants::SOURCE_ROWS as usize) * choices];
        let mut front_sources_host = shared_i32(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        let mut back_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        let mut file_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        kernel_10
            .call(
                &charges,
                routed_stage_host::Args {
                    front_sources: &front_sources,
                    front_sources_host: &mut front_sources_host,
                    back_sources: &mut back_sources,
                    file_sources: &mut file_sources,
                    policy: &policy,
                    step: &step,
                    land_grid: &land_grid,
                    ready_slot: &mut ready_slot,
                    tier_gate: &tier_gate,
                    tier_up: &tier_up,
                    tier_down: &tier_down,
                    expert_gate: &mut expert_gate,
                    expert_up: &mut expert_up,
                    expert_down: &mut expert_down,
                    direct_tier: 1,
                },
            )
            .unwrap();
        let ready_out = read_i32(&ready_slot);
        let ready_gen = (ready_out[constants::READY_RING_READY_GEN as usize] as u32 as u64)
            | ((ready_out[constants::READY_RING_READY_GEN as usize + 1] as u32 as u64) << 32);
        assert_eq!(ready_gen, gen);
        assert_eq!(ready_out[constants::READY_RING_FLAGS as usize], constants::READY_FLAG_CPU_SITED as i32);
        assert_eq!(ready_out[constants::READY_RING_STAGE_COUNT as usize], 0, "direct_tier must publish stage_count == 0");
        assert!(!gate.signalled(gen).unwrap());
        let host_vals = read_i32(&front_sources_host);
        assert_eq!(host_vals, init_sentinel, "direct_tier CPU-sited-only flight must not mirror front_sources_host");
        let back_vals = read_i32(&back_sources);
        assert_eq!(&back_vals[..choices], &front_data[..choices], "direct_tier must preserve all 75 host-RAM records");
    }

    // Case 2: direct_tier = 0, E = 64, 65 unique host-RAM misses (> DECODE_STAGE_SLOTS = 64).
    {
        let choices = (m * k) as usize;
        let mut front_data = vec![-1i32; (constants::SOURCE_ROWS as usize) * choices];
        for c in 0..choices {
            front_data[c] = if c < 65 { -2 - (c as i32) } else { (c - 65) as i32 };
            front_data[choices + c] = -1;
        }
        let front_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &front_data);
        let e_cap = constants::DECODE_STAGE_SLOTS;
        let mut expert_gate = seismic::Tensor::zeros(&charges, bf16, &[e_cap, f, h]).unwrap();
        let mut expert_up = seismic::Tensor::zeros(&charges, bf16, &[e_cap, f, h]).unwrap();
        let mut expert_down = seismic::Tensor::zeros(&charges, bf16, &[e_cap, h, f]).unwrap();
        let gate = seismic::Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let file_gate = seismic::Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let gate_addr = gate.device_address().unwrap();
        let file_gate_addr = file_gate.device_address().unwrap();
        let gen = 37u64;
        let mut ready_words = vec![0i32; constants::READY_RING_WORDS as usize];
        ready_words[constants::READY_RING_GEN as usize] = gen as i32;
        ready_words[constants::READY_RING_GEN as usize + 1] = (gen >> 32) as i32;
        ready_words[constants::READY_RING_MASK_HITS as usize] = 1;
        ready_words[constants::READY_RING_STAGE_BASE as usize] = 100;
        ready_words[constants::READY_RING_GATE_ADDR as usize] = gate_addr as i32;
        ready_words[constants::READY_RING_GATE_ADDR as usize + 1] = (gate_addr >> 32) as i32;
        ready_words[constants::READY_RING_FILE_GATE_ADDR as usize] = file_gate_addr as i32;
        ready_words[constants::READY_RING_FILE_GATE_ADDR as usize + 1] = (file_gate_addr >> 32) as i32;
        let mut ready_slot = shared_i32(&device, &[constants::READY_RING_WORDS], &ready_words);
        let init_sentinel = vec![-99i32; (constants::SOURCE_ROWS as usize) * choices];
        let mut front_sources_host = shared_i32(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        let mut back_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        let mut file_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m, k], &init_sentinel);
        kernel_10
            .call(
                &charges,
                routed_stage_host::Args {
                    front_sources: &front_sources,
                    front_sources_host: &mut front_sources_host,
                    back_sources: &mut back_sources,
                    file_sources: &mut file_sources,
                    policy: &policy,
                    step: &step,
                    land_grid: &land_grid,
                    ready_slot: &mut ready_slot,
                    tier_gate: &tier_gate,
                    tier_up: &tier_up,
                    tier_down: &tier_down,
                    expert_gate: &mut expert_gate,
                    expert_up: &mut expert_up,
                    expert_down: &mut expert_down,
                    direct_tier: 0,
                },
            )
            .unwrap();
        let ready_out = read_i32(&ready_slot);
        let ready_gen = (ready_out[constants::READY_RING_READY_GEN as usize] as u32 as u64)
            | ((ready_out[constants::READY_RING_READY_GEN as usize + 1] as u32 as u64) << 32);
        assert_eq!(ready_gen, gen);
        assert_eq!(ready_out[constants::READY_RING_FLAGS as usize], constants::READY_FLAG_CE_DMA as i32);
        assert_eq!(ready_out[constants::READY_RING_STAGE_COUNT as usize], 0, ">64 unique host-RAM misses must fall back to CE DMA with stage_count == 0");
        assert!(!gate.signalled(gen).unwrap());
        let host_vals = read_i32(&front_sources_host);
        assert_eq!(&host_vals[..choices], &front_data[..choices], "CE DMA fallback must publish front_sources_host");
        let back_vals = read_i32(&back_sources);
        for c in 0..choices {
            let expected = if c < 65 { -2 - (c as i32) } else { -1 };
            assert_eq!(back_vals[c], expected, "choice {c}: CE DMA fallback back_sources mismatch");
        }
    }

    // Case 3: direct_tier = 0, E = 4, 3 unique host-RAM misses + CPU-sited + sm_beats_ce (ce_min = 65).
    {
        let (m3, k3) = (2u64, 3u64);
        let kernel_3 = routed_stage_host::native_for_device_with(
            &device,
            routed_stage_host::Elements { UG: bf16, UU: bf16, UD: bf16 },
            &specialization_on(&device, &[("K", k3)], &[]),
        )
        .unwrap();
        let choices = (m3 * k3) as usize;
        // 3 unique tier records: 2 (-4), 5 (-7), 2 (-4 dup), 1 (-3), plus 2 VRAM hits (0, 1).
        let records = [-4i32, -7, -4, -3, 0, 1];
        let mut front_data = vec![-1i32; (constants::SOURCE_ROWS as usize) * choices];
        for c in 0..choices {
            front_data[c] = records[c];
            front_data[choices + c] = if c == 5 { 0 } else { -1 };
        }
        let front_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m3, k3], &front_data);
        let mut expert_gate = seismic::Tensor::zeros(&charges, bf16, &[4, f, h]).unwrap();
        let mut expert_up = seismic::Tensor::zeros(&charges, bf16, &[4, f, h]).unwrap();
        let mut expert_down = seismic::Tensor::zeros(&charges, bf16, &[4, h, f]).unwrap();
        let gate = seismic::Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let file_gate = seismic::Timeline::<seismic::timeline::Gate>::new(&device).unwrap();
        let gate_addr = gate.device_address().unwrap();
        let file_gate_addr = file_gate.device_address().unwrap();
        let gen = 41u64;
        let stage_base = 100i32;
        let mut ready_words = vec![0i32; constants::READY_RING_WORDS as usize];
        ready_words[constants::READY_RING_GEN as usize] = gen as i32;
        ready_words[constants::READY_RING_GEN as usize + 1] = (gen >> 32) as i32;
        ready_words[constants::READY_RING_MASK_HITS as usize] = 1;
        ready_words[constants::READY_RING_STAGE_BASE as usize] = stage_base;
        ready_words[constants::READY_RING_GATE_ADDR as usize] = gate_addr as i32;
        ready_words[constants::READY_RING_GATE_ADDR as usize + 1] = (gate_addr >> 32) as i32;
        ready_words[constants::READY_RING_FILE_GATE_ADDR as usize] = file_gate_addr as i32;
        ready_words[constants::READY_RING_FILE_GATE_ADDR as usize + 1] = (file_gate_addr >> 32) as i32;
        let mut ready_slot = shared_i32(&device, &[constants::READY_RING_WORDS], &ready_words);
        let init_sentinel = vec![-99i32; (constants::SOURCE_ROWS as usize) * choices];
        let mut front_sources_host = shared_i32(&device, &[constants::SOURCE_ROWS, m3, k3], &init_sentinel);
        let mut back_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m3, k3], &init_sentinel);
        let mut file_sources = i32_tensor(&device, &[constants::SOURCE_ROWS, m3, k3], &init_sentinel);
        kernel_3
            .call(
                &charges,
                routed_stage_host::Args {
                    front_sources: &front_sources,
                    front_sources_host: &mut front_sources_host,
                    back_sources: &mut back_sources,
                    file_sources: &mut file_sources,
                    policy: &policy,
                    step: &step,
                    land_grid: &land_grid,
                    ready_slot: &mut ready_slot,
                    tier_gate: &tier_gate,
                    tier_up: &tier_up,
                    tier_down: &tier_down,
                    expert_gate: &mut expert_gate,
                    expert_up: &mut expert_up,
                    expert_down: &mut expert_down,
                    direct_tier: 0,
                },
            )
            .unwrap();
        let ready_out = read_i32(&ready_slot);
        let ready_gen = (ready_out[constants::READY_RING_READY_GEN as usize] as u32 as u64)
            | ((ready_out[constants::READY_RING_READY_GEN as usize + 1] as u32 as u64) << 32);
        assert_eq!(ready_gen, gen);
        assert_eq!(ready_out[constants::READY_RING_FLAGS as usize], constants::READY_FLAG_CPU_SITED as i32);
        assert_eq!(ready_out[constants::READY_RING_STAGE_COUNT as usize], 3, "SM-staged CPU-sited flight must publish exact unique stage_count");
        let host_vals = read_i32(&front_sources_host);
        assert_eq!(host_vals, init_sentinel, "SM-staged CPU-sited-only flight must not mirror front_sources_host");
        let back_vals = read_i32(&back_sources);
        assert_eq!(
            &back_vals[..choices],
            &[stage_base, stage_base + 1, stage_base, stage_base + 2, -1, -1],
            "SM-staged host-RAM misses must deduplicate into stage_base + 0..3"
        );
    }
}

/// CUDA direct-tier `DecodeBack` (`routed_gate_up_part`, `late == 3`) gated on
/// `WhileClear(POLICY_RESOLVED)`:
/// - Replay 1 (`POLICY_RESOLVED == 1`): `DecodeBack` is omitted, leaving a
///   poisoned `product` slice untouched for an absent file choice.
/// - Replay 2 (`POLICY_RESOLVED == 0`, same graph family re-encoded after
///   eviction): `DecodeBack` executes and overwrites the poisoned file choice
///   bit-for-bit with the exact one-pass `routed_gate_up` product.
#[test]
fn streaming_direct_tier_decode_back_while_clear_policy_resolved_replay() {
    let Some(device) = streaming_device() else {
        return;
    };
    if device.backend() != BackendName::Cuda {
        return;
    }
    let charges = seismic::Charges::tally(&device);
    let bf16 = seismic::Element::bf16();
    let kinds = StreamedKind::qwen35b(&device);
    let (m, h, f, k, e) = (1u64, Qwen35b::HIDDEN as u64, Qwen35b::FEATURES as u64, Qwen35b::CHOICES as u64, 16u64);
    let serving = TierServing::new(&device, &kinds, e);
    let (gate, tier_gate) = serving.stores(0, Served::Bank);
    let (up, tier_up) = serving.stores(1, Served::Bank);
    let decode = decode_mappings(&device);
    let mapping = &decode[0];
    let one = routed_gate_up::native_for_device_with(
        &device,
        routed_gate_up::Elements { A: bf16, EGW: kinds[0].resident, EUW: kinds[1].resident },
        &decode_specialization::<routed_gate_up::Entry>(&device, &[("H", h), ("K", k), ("F", f)], mapping),
    )
    .unwrap();
    let part = routed_gate_up_part::native_for_device_with(
        &device,
        routed_gate_up_part::Elements { A: bf16, EGW: kinds[0].resident, EUW: kinds[1].resident },
        &decode_specialization::<routed_gate_up_part::Entry>(&device, &[("H", h), ("K", k), ("F", f)], mapping),
    )
    .unwrap();

    let routes_values = (0..k as i32).collect::<Vec<_>>();
    let routes = i32_tensor(&device, &[m, k], &routes_values);
    let normalized = bf16_tensor(&device, &[m, h], &pattern((m * h) as usize, 107, 0.75));
    let (limit, gate_scale, up_scale) = (no_limit(&device), absent(&device), absent(&device));
    let bank_records = routes_values
        .iter()
        .map(|&expert| serving.bank_record(expert as u64) as i32)
        .collect::<Vec<_>>();
    // Choice 0 is the file miss (landed into bank_records[0]); remaining choices are -1 in file_sources.
    let mut file_records = vec![-1i32; k as usize];
    file_records[0] = bank_records[0];
    let file_sources = decode_sources(&device, m, k, &file_records);
    let full_sources = decode_sources(&device, m, k, &bank_records);

    let ref_product = read_bf16(
        &one.call(
            &charges,
            routed_gate_up::Args {
                normalized: &normalized,
                routes: &routes,
                sources: &full_sources,
                expert_gate: gate,
                expert_up: up,
                tier_gate,
                tier_up,
                activation: 0,
                glu_limit: &limit,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            },
        )
        .unwrap()
        .value,
    );

    let flight = 2u64;
    let width = constants::ROUTING_WORDS(k) as usize;
    let routing = shared_i32(&device, &[flight, width as u64], &vec![0i32; flight as usize * width]);
    let step = shared_i32(&device, &[constants::STEP_WORDS], &step_words(5));
    let policy_proto = shared_i32(&device, &[constants::POLICY_WORDS], &policy_words(1, 0, [0, 0, 0]));
    let product_proto = bf16_tensor(&device, &[m, k, f], &vec![0.0f32; (m * k * f) as usize]);

    let mut graph = device.native_graph();
    let mut port = |tensor: &seismic::Tensor| graph.port(tensor.element(), &tensor.extents()).unwrap();
    let norm_p = port(&normalized);
    let routes_p = port(&routes);
    let sources_p = port(&file_sources);
    let gate_p = port(gate);
    let up_p = port(up);
    let tgate_p = port(tier_gate);
    let tup_p = port(tier_up);
    let limit_p = port(&limit);
    let gscale_p = port(&gate_scale);
    let uscale_p = port(&up_scale);
    let routing_p = port(&routing);
    let step_p = port(&step);
    let policy_p = port(&policy_proto);
    let mut product_p = port(&product_proto);

    graph
        .enqueue_under(
            &part,
            routed_gate_up_part::WorkflowArgs {
                normalized: norm_p.tensor().into(),
                routes: routes_p.tensor().into(),
                sources: sources_p.tensor().into(),
                expert_gate: gate_p.tensor().into(),
                expert_up: up_p.tensor().into(),
                tier_gate: tgate_p.tensor().into(),
                tier_up: tup_p.tensor().into(),
                activation: 0.into(),
                glu_limit: limit_p.tensor().into(),
                gate_scale: gscale_p.tensor().into(),
                up_scale: uscale_p.tensor().into(),
                routing: routing_p.tensor().into(),
                step: step_p.tensor().into(),
                late: 3.into(),
                product: product_p.tensor_mut().into(),
            },
            &policy_p,
            constants::POLICY_RESOLVED as u64,
            seismic::LaunchEncoding::WhileClear,
        )
        .unwrap();

    let plan = graph.seal().unwrap();
    let family = seismic::NativeGraphFamily::new(std::slice::from_ref(&plan), 1).unwrap();
    let arena = seismic::NativeExecutionArena::new(&charges, family.workspace_bytes()).unwrap();
    let mut slot = family.new_slot_in(&charges, &arena, &[family.upload_bytes()]).unwrap();
    family.record_decode().unwrap();

    let run_replay = |slot: &mut seismic::NativeGraphFamilySlot, resolved: i32| -> Vec<u32> {
        let policy = shared_i32(&device, &[constants::POLICY_WORDS], &policy_words(resolved, 0, [0, 0, 0]));
        let product = bf16_tensor(&device, &[m, k, f], &vec![3.5f32; (m * k * f) as usize]);
        let mut bindings = plan.bindings();
        for (p, t) in [
            (&norm_p, &normalized),
            (&routes_p, &routes),
            (&sources_p, &file_sources),
            (&gate_p, gate),
            (&up_p, up),
            (&tgate_p, tier_gate),
            (&tup_p, tier_up),
            (&limit_p, &limit),
            (&gscale_p, &gate_scale),
            (&uscale_p, &up_scale),
            (&routing_p, &routing),
            (&step_p, &step),
            (&policy_p, &policy),
            (&product_p, &product),
        ] {
            bindings.set(&charges, p, t).unwrap();
        }
        let mut seq = device.native_sequence(seismic::NativeQueue::Compute);
        let mut active = slot.activate(&plan).unwrap();
        active
            .attach(bindings, plan.new_outputs(&charges).unwrap())
            .unwrap()
            .queue(&mut seq)
            .unwrap();
        seq.submit().unwrap().wait().unwrap();
        read_bf16(&product).into_iter().map(f32::to_bits).collect()
    };

    let poison_bits = 3.5f32.to_bits();
    let fu = f as usize;

    // Replay 1 (`POLICY_RESOLVED == 1`): DecodeBack is omitted; poisoned choice 0 remains untouched.
    let out_resolved = run_replay(&mut slot, 1);
    assert!(
        out_resolved[..fu].iter().all(|&b| b == poison_bits),
        "POLICY_RESOLVED=1 must omit DecodeBack and leave poisoned product untouched"
    );

    // Replay 2 (`POLICY_RESOLVED == 0`): DecodeBack executes and overwrites choice 0 bit-for-bit.
    let out_unresolved = run_replay(&mut slot, 0);
    let expected_c0 = ref_product[..fu].iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    assert_eq!(
        &out_unresolved[..fu],
        &expected_c0[..],
        "POLICY_RESOLVED=0 replay must execute DecodeBack and overwrite poisoned file choice bit-for-bit"
    );
    assert!(
        out_unresolved[fu..].iter().all(|&b| b == poison_bits),
        "DecodeBack (late=3) must leave non-file (-1) choices untouched"
    );
}

#[test]
fn metal_routed_experts_nax_tile_n_default_and_fused_paired_parity() {
    use seismic_lang::lattice::RoundingCells;

    let cells = RoundingCells::of(DType::BF16).unwrap();
    let r_bf16_metric = |cand: &[f32], ref_v: &[f32]| -> (f64, usize) {
        let mut err_pow = 0.0f64;
        let mut step_pow = 0.0f64;
        let mut non_finite = 0usize;
        for (&c, &r) in cand.iter().zip(ref_v.iter()) {
            if !c.is_finite() || !r.is_finite() {
                non_finite += 1;
                continue;
            }
            let d = (f64::from(c) - f64::from(r)).abs();
            err_pow += d * d;
            let r_bits = (r.to_bits() >> 16) & 0xffff;
            let cw = cells.width(r_bits).unwrap();
            step_pow += cw * cw / 12.0;
        }
        let r_bf16 = if err_pow == 0.0 {
            0.0
        } else {
            (err_pow / step_pow.max(f64::MIN_POSITIVE)).sqrt()
        };
        (r_bf16, non_finite)
    };

    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Metal {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        // Short K (96 = 3 steps) and non-64-multiple F (96) exercise partial N-tile
        // handling in fused paired `matmul2d` epilogue and pre-decoded `HalfPacket`.
        let (e, h, f, t, m) = (4usize, 96usize, 96usize, 32usize, 128usize);
        let counts = [5usize, 32usize, 47usize, 64usize];
        let mut blocks_host = Vec::new();
        let mut order_host = Vec::new();
        for (ex, &cnt) in counts.iter().enumerate() {
            let mut rem = cnt;
            let mut offset = 0usize;
            while rem > 0 {
                let take = rem.min(t);
                blocks_host.push(ex as i32);
                for lane in 0..t {
                    if lane < take {
                        order_host.push(((ex * 13 + offset + lane) % m) as i32);
                    } else {
                        order_host.push(-1);
                    }
                }
                offset += take;
                rem -= take;
            }
        }
        let b_used = blocks_host.len();
        let first_t = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let used_t = i32_tensor(&device, &[1], &[b_used as i32]);
        let blocks_t = i32_tensor(&device, &[b_used as u64], &blocks_host);
        let order_t = i32_tensor(&device, &[b_used as u64, t as u64], &order_host);
        let map = absent_map(&device);
        let step = absent_step(&device);
        let glu_limit = no_limit(&device);
        let chunk_div = no_chunk_div(&device);

        for repr in ["nvfp4g16", "mxfp8g32"] {
            let make_w = |shape: &[u64], seed: u32| -> (seismic::Tensor, Vec<f32>) {
                let (el, mut bytes, decoded) = packed_planes(&device, repr, shape, seed);
                if repr == "mxfp8g32" {
                    for b in &mut bytes {
                        if (*b & 0x7F) == 0x7F {
                            *b &= 0xFE;
                        }
                    }
                }
                (seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap(), decoded)
            };
            let (gate, gate_f32) = make_w(&[e as u64, f as u64, h as u64], 911);
            let (up, up_f32) = make_w(&[e as u64, f as u64, h as u64], 923);
            let (down, down_f32) = make_w(&[e as u64, h as u64, f as u64], 927);
            let entry = routed_experts::native_entry_with(routed_experts::Elements {
                A: seismic::Element::bf16(),
                EGW: gate.element(),
                EUW: up.element(),
                EDW: down.element(),
            });
            let has_scale = repr == "nvfp4g16";
            let sc_n = if has_scale { e as u64 } else { 0u64 };
            let statics = [
                ("H", h as u64),
                ("F", f as u64),
                ("T", t as u64),
                ("GS", sc_n),
                ("US", sc_n),
                ("LB", 0u64),
                ("CD", 1u64),
            ];
            let gate_scale_host: Vec<f32> = (0..e).map(|ex| 0.75 + 0.25 * (ex as f32)).collect();
            let up_scale_host: Vec<f32> = (0..e).map(|ex| 1.25 - 0.125 * (ex as f32)).collect();
            let gate_scale = if has_scale {
                f32_tensor(&device, &[e as u64], &gate_scale_host)
            } else {
                absent(&device)
            };
            let up_scale = if has_scale {
                f32_tensor(&device, &[e as u64], &up_scale_host)
            } else {
                absent(&device)
            };
            let x_scale = if repr == "nvfp4g16" { 1.25f32 } else { 0.25f32 };
            let norm_host = pattern(m * h, 929, x_scale);
            let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &norm_host);

            // 1. Verify resolved TILE_N default on Metal 4 NAX vs Metal 3.
            let k_def = declared::prepared(&device, &entry, &specialization_on(&device, &statics, &[])).unwrap();
            let resolved = k_def.specialization();
            if device.forms_tensor_operations() {
                assert_eq!(resolved.param("TALL"), Some(0), "{repr}: expected TALL=0 on Metal 4 NAX");
                assert_eq!(resolved.param("DOWN_TALL"), Some(0), "{repr}: expected DOWN_TALL=0 on Metal 4 NAX");
                assert_eq!(resolved.param("TILE_M"), Some(64), "{repr}: expected TILE_M=64 on Metal 4 NAX");
                assert_eq!(resolved.param("TILE_N"), Some(64), "{repr}: expected TILE_N=64 default on Metal 4 NAX");
            } else {
                assert_eq!(resolved.param("TILE_M"), Some(32), "{repr}: non-NAX Metal 3 must keep TILE_M=32");
                let expected_tn = if resolved.param("TALL") == Some(0) || resolved.param("DOWN_TALL") == Some(0) {
                    64
                } else {
                    128
                };
                assert_eq!(
                    resolved.param("TILE_N"),
                    Some(expected_tn),
                    "{repr}: non-NAX Metal 3 must preserve TILE_N={expected_tn} default"
                );
            }

            // 2. Verify TALL=0 fused paired matmul2d + pre-decoded HalfPacket parity against
            //    an independent decoded-weight CPU oracle (for nvfp4g16, where packed_planes
            //    bytes are unmodified and distinct gate/up weights + asymmetric gate/up scales
            //    catch any stream swap or tail-column error) and against (32, 64) for mxfp8g32.
            let round_bf16 = |x: f32| -> f32 {
                let bits = x.to_bits();
                let lsb = (bits >> 16) & 1;
                let rounded = bits.wrapping_add(0x7fff + lsb) & 0xffff_0000;
                f32::from_bits(rounded)
            };
            let cpu_oracle = if repr == "nvfp4g16" {
                let norm_bf16: Vec<f32> = norm_host.iter().map(|&v| round_bf16(v)).collect();
                let mut out = vec![0.0f32; b_used * t * h];
                for b in 0..b_used {
                    let ex = blocks_host[b] as usize;
                    let gs = gate_scale_host[ex];
                    let us = up_scale_host[ex];
                    let g_base = ex * f * h;
                    let u_base = ex * f * h;
                    let d_base = ex * h * f;
                    for lane in 0..t {
                        let src = order_host[b * t + lane];
                        if src < 0 {
                            continue;
                        }
                        let x_row = &norm_bf16[(src as usize) * h..(src as usize + 1) * h];
                        let mut prod = vec![0.0f32; f];
                        for col in 0..f {
                            let mut g_acc = 0.0f32;
                            let mut u_acc = 0.0f32;
                            let gw = &gate_f32[g_base + col * h..g_base + (col + 1) * h];
                            let uw = &up_f32[u_base + col * h..u_base + (col + 1) * h];
                            for k_idx in 0..h {
                                g_acc += x_row[k_idx] * gw[k_idx];
                                u_acc += x_row[k_idx] * uw[k_idx];
                            }
                            let g_r = round_bf16(g_acc * gs);
                            let u_r = round_bf16(u_acc * us);
                            let act = round_bf16(g_r / (1.0f32 + (-g_r).exp()));
                            prod[col] = round_bf16(act * u_r);
                        }
                        let dst_row = &mut out[(b * t + lane) * h..(b * t + lane + 1) * h];
                        for ch in 0..h {
                            let mut d_acc = 0.0f32;
                            let dw = &down_f32[d_base + ch * f..d_base + (ch + 1) * f];
                            for col in 0..f {
                                d_acc += prod[col] * dw[col];
                            }
                            dst_row[ch] = round_bf16(d_acc);
                        }
                    }
                }
                Some(out)
            } else {
                None
            };

            let make_args = || routed_experts::Args {
                first: &first_t,
                rows: &rows_t,
                normalized: &norm_t,
                order: &order_t,
                blocks: &blocks_t,
                used: &used_t,
                expert_gate: &gate,
                expert_up: &up,
                expert_down: &down,
                map: &map,
                step: &step,
                records_gate: &gate,
                records_up: &up,
                records_down: &down,
                activation: 0,
                glu_limit: &glu_limit,
                chunk_div: &chunk_div,
                gate_scale: &gate_scale,
                up_scale: &up_scale,
            };
            let k_ref = declared::prepared(
                &device,
                &entry,
                &specialization_on(&device, &statics, &[("TILE_M", 32), ("TILE_N", 64), ("TALL", 0), ("DOWN_TALL", 0)]),
            )
            .unwrap();
            let ref_vals = read_bf16(&k_ref.call(&charges, make_args()).unwrap().value);
            if let Some(ref oracle) = cpu_oracle {
                let (r_ref, nf_ref) = r_bf16_metric(&ref_vals, oracle);
                eprintln!("[metal-nax-fused-paired] {repr} TM=32,TN=64 vs CPU oracle: nf={nf_ref} r_bf16={r_ref:.4}");
                assert_eq!(nf_ref, 0, "{repr} TM=32,TN=64 vs CPU oracle: non-finite={nf_ref}");
                assert!(r_ref <= 2.0, "{repr} TM=32,TN=64 vs CPU oracle: r_bf16={r_ref:.4} > 2.0");
            }
            for (label, tn) in [("TM=64,TN=64", 64u64), ("TM=64,TN=128", 128u64)] {
                let k_cand = declared::prepared(
                    &device,
                    &entry,
                    &specialization_on(&device, &statics, &[("TILE_M", 64), ("TILE_N", tn), ("TALL", 0), ("DOWN_TALL", 0)]),
                )
                .unwrap();
                let cand_vals = read_bf16(&k_cand.call(&charges, make_args()).unwrap().value);
                let target = cpu_oracle.as_deref().unwrap_or(&ref_vals);
                let (r_bf16, nf) = r_bf16_metric(&cand_vals, target);
                eprintln!("[metal-nax-fused-paired] {repr} {label}: nf={nf} r_bf16={r_bf16:.4}");
                assert_eq!(nf, 0, "{repr} {label}: non-finite={nf}");
                assert!(r_bf16 <= 2.0, "{repr} {label}: r_bf16={r_bf16:.4} > 2.0");
            }
        }
    }
}

#[test]
fn metal_routed_decode_gathered_matrix_adaptive_rows_parity() {
    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Metal {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let bf16 = seismic::Element::bf16();
        let (m, e, h, f, k) = (5u64, 10u64, 256u64, 128u64, 4u64);
        let norm = bf16_tensor(&device, &[m, h], &pattern((m * h) as usize, 401, 0.5));
        // Mixed collision counts in one batch covering every bucket and cutoff:
        // expert 0 has r=5 (matrix on both Metal 3 & 4), expert 1 has r=4 (matrix on
        // Metal 3, non-matrix on Metal 4), expert 2 has r=3, expert 3 has r=2 (both
        // non-matrix), experts 4..9 have r=1 (singleton).
        let routes_mixed = i32_tensor(
            &device,
            &[m, k],
            &[0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 4, 0, 1, 5, 6, 0, 7, 8, 9],
        );
        // Strictly low-reuse batch: every active expert has r in {1, 2, 3} (<4), so
        // MATRIX=1 must execute the non-matrix GEMV path and match GATHERED=0 bit-for-bit.
        let routes_low = i32_tensor(
            &device,
            &[m, k],
            &[0, 1, 2, 3, 0, 1, 4, 5, 0, 2, 6, 7, 1, 3, 4, 8, 2, 5, 9, 3],
        );

        for repr in ["nvfp4g16", "q2g64"] {
            let (elem, gate_bytes, _) = packed_planes(&device, repr, &[e, f, h], 411);
            let (_, up_bytes, _) = packed_planes(&device, repr, &[e, f, h], 413);
            let expert_gate = seismic::Tensor::from_host(&charges, elem, &[e, f, h], &gate_bytes).unwrap();
            let expert_up = seismic::Tensor::from_host(&charges, elem, &[e, f, h], &up_bytes).unwrap();
            let has_scale = repr == "nvfp4g16";
            let sc_n = if has_scale { e } else { 0 };
            let gate_scale = if has_scale {
                f32_tensor(&device, &[e], &vec![1.0f32; e as usize])
            } else {
                absent(&device)
            };
            let up_scale = if has_scale {
                f32_tensor(&device, &[e], &vec![1.0f32; e as usize])
            } else {
                absent(&device)
            };
            let entry = routed_gate_up::native_entry_with(routed_gate_up::Elements {
                A: bf16,
                EGW: elem,
                EUW: elem,
            });
            let statics = [("H", h), ("K", k), ("F", f), ("GS", sc_n), ("US", sc_n), ("LB", 0), ("XS", 0)];
            let k_g0 = declared::prepared(
                &device,
                &entry,
                &specialization_on(&device, &statics, &[("GATHERED", 0), ("MATRIX", 0)]),
            )
            .unwrap();
            let k_m1 = declared::prepared(
                &device,
                &entry,
                &specialization_on(&device, &statics, &[("GATHERED", 1), ("MATRIX", 1)]),
            )
            .unwrap();
            let sources = no_sources(&device, m, k);
            let tier_gate = no_tier(&expert_gate);
            let tier_up = no_tier(&expert_up);
            let glu_limit = no_limit(&device);
            let call_with = |r: &seismic::Tensor, use_m1: bool| {
                let kern = if use_m1 { &k_m1 } else { &k_g0 };
                read_bf16(
                    &kern
                        .call(
                            &charges,
                            routed_gate_up::Args {
                                normalized: &norm,
                                routes: r,
                                sources: &sources,
                                expert_gate: &expert_gate,
                                expert_up: &expert_up,
                                tier_gate: &tier_gate,
                                tier_up: &tier_up,
                                activation: 0,
                                glu_limit: &glu_limit,
                                gate_scale: &gate_scale,
                                up_scale: &up_scale,
                            },
                        )
                        .unwrap()
                        .value,
                )
            };
            // Low-reuse (r < 4): bit-for-bit identical to GATHERED=0.
            let v_low_g0 = call_with(&routes_low, false);
            let v_low_m1 = call_with(&routes_low, true);
            assert_eq!(v_low_m1, v_low_g0, "{repr}: routed_gate_up MATRIX=1 (r < 4) must match GATHERED=0 bit-for-bit");

            // Mixed (r=5,4,3,2,1 across all three buckets & M4/M5 cutoff): tight parity with GATHERED=0.
            let v_mix_g0 = call_with(&routes_mixed, false);
            let v_mix_m1 = call_with(&routes_mixed, true);
            assert!(
                v_mix_m1.iter().all(|v| v.is_finite()) && v_mix_g0.iter().all(|v| v.is_finite()),
                "{repr}: routed_gate_up MATRIX=1 mixed produced non-finite value"
            );
            let max_abs = v_mix_m1
                .iter()
                .zip(v_mix_g0.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 0.05, "{repr}: routed_gate_up MATRIX=1 mixed max_abs={max_abs}");
        }

        // Execute summed `routed_output` parity for both low-reuse (r < 4, bit-exact) and mixed (r = 4 matrix).
        let (elem, down_bytes, _) = packed_planes(&device, "q2g64", &[e, h, f], 419);
        let (_, shared_bytes, _) = packed_planes(&device, "q2g64", &[h, f], 421);
        let expert_down = seismic::Tensor::from_host(&charges, elem, &[e, h, f], &down_bytes).unwrap();
        let shared_down = seismic::Tensor::from_host(&charges, elem, &[h, f], &shared_bytes).unwrap();
        let tier_down = no_tier(&expert_down);
        let residual = f32_tensor(&device, &[m, h], &pattern((m * h) as usize, 431, 0.25));
        let expert_product = bf16_tensor(&device, &[m, k, f], &pattern((m * k * f) as usize, 433, 0.5));
        let shared_product = bf16_tensor(&device, &[m, f], &pattern((m * f) as usize, 435, 0.5));
        let scores = f32_tensor(&device, &[m, k], &vec![0.25f32; (m * k) as usize]);
        let coeff = f32_tensor(&device, &[m], &vec![0.5f32; m as usize]);
        let no_inject = f32_tensor(&device, &[m, 0], &[]);
        let no_norm = bf16_tensor(&device, &[0], &[]);
        let sources = no_sources(&device, m, k);
        let entry_out = routed_output::native_entry_with(routed_output::Elements {
            A: bf16,
            EDW: elem,
            SDW: elem,
            NW: bf16,
        });
        let statics_out = [("H", h), ("K", k), ("F", f), ("S", f), ("SN", 1), ("IN", 0), ("ES", 0), ("SS", 0), ("XS", 0)];
        let k_out_g0 = declared::prepared(
            &device,
            &entry_out,
            &specialization_on(&device, &statics_out, &[("ROWS", 2), ("LANES", 8), ("GATHERED", 0), ("MATRIX", 0)]),
        )
        .unwrap();
        let k_out_m1 = declared::prepared(
            &device,
            &entry_out,
            &specialization_on(&device, &statics_out, &[("ROWS", 2), ("LANES", 8), ("GATHERED", 1), ("MATRIX", 1)]),
        )
        .unwrap();
        let run_out = |r: &seismic::Tensor, use_m1: bool| {
            let kern = if use_m1 { &k_out_m1 } else { &k_out_g0 };
            read_f32(
                &kern
                    .call(
                        &charges,
                        routed_output::Args {
                            residual: &residual,
                            inject: &no_inject,
                            expert_product: &expert_product,
                            shared_product: &shared_product,
                            routes: r,
                            sources: &sources,
                            scores: &scores,
                            coefficient: &coeff,
                            expert_down: &expert_down,
                            tier_down: &tier_down,
                            shared_down: &shared_down,
                            operand_norm: &no_norm,
                            operand_epsilon: 0.0,
                        },
                    )
                    .unwrap()
                    .value,
            )
        };
        // Low-reuse routes (all expert r < 4; shared expert has m_rows = 4 -> matrix):
        // check tight parity on both routes_low and routes_mixed.
        for (label, r) in [("low", &routes_low), ("mixed", &routes_mixed)] {
            let v_g0 = run_out(r, false);
            let v_m1 = run_out(r, true);
            assert!(
                v_m1.iter().all(|v| v.is_finite()) && v_g0.iter().all(|v| v.is_finite()),
                "routed_output MATRIX=1 ({label}) produced non-finite value"
            );
            let max_abs = v_m1
                .iter()
                .zip(v_g0.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_abs < 0.05, "routed_output MATRIX=1 ({label}) max_abs={max_abs}");
        }
    }
}

/// Live Metal parity across narrow (<= 3-bit, default GATHERED=0 / ROWS=2 on
/// choice) and >= 4-bit (default GATHERED=1 preserved) routed decode kernels,
/// including mixed routed/shared element formats on `routed_output`.
#[test]
fn metal_routed_narrow_vs_gathered_decode_defaults_parity() {
    for device in seismic_native_tests::every_device() {
        if device.backend() != seismic::BackendName::Metal {
            continue;
        }
        let charges = seismic::Charges::tally(&device);
        let bf16 = seismic::Element::bf16();
        let (e, h, f, k) = (16u64, 256u64, 128u64, 4u64);

        for (repr, exp_gathered, exp_rows) in [("q2g64", 0u64, 2u64), ("nvfp4g16", 1u64, 1u64)] {
            let (elem, gate_bytes, _) = packed_planes(&device, repr, &[e, f, h], 611);
            let (_, up_bytes, _) = packed_planes(&device, repr, &[e, f, h], 613);
            let expert_gate = seismic::Tensor::from_host(&charges, elem, &[e, f, h], &gate_bytes).unwrap();
            let expert_up = seismic::Tensor::from_host(&charges, elem, &[e, f, h], &up_bytes).unwrap();
            let has_scale = repr == "nvfp4g16";
            let sc_n = if has_scale { e } else { 0 };
            let gate_scale = if has_scale { f32_tensor(&device, &[e], &vec![1.0f32; e as usize]) } else { absent(&device) };
            let up_scale = if has_scale { f32_tensor(&device, &[e], &vec![1.0f32; e as usize]) } else { absent(&device) };
            let tier_gate = no_tier(&expert_gate);
            let tier_up = no_tier(&expert_up);
            let glu_limit = no_limit(&device);

            let entry = routed_gate_up::native_entry_with(routed_gate_up::Elements {
                A: bf16,
                EGW: elem,
                EUW: elem,
            });
            let statics = [("H", h), ("K", k), ("F", f), ("GS", sc_n), ("US", sc_n), ("LB", 0)];
            let imp = entry.offered(&device).unwrap().expect("Metal routed_gate_up offered");
            let default_spec = imp
                .default_specialization(&specialize(&statics, &[]))
                .unwrap_or_else(|err| panic!("{repr} routed_gate_up default_specialization failed: {err:?}"));
            assert_eq!(default_spec.param("GATHERED"), Some(exp_gathered), "{repr} routed_gate_up GATHERED");
            assert_eq!(default_spec.param("ROWS"), Some(exp_rows), "{repr} routed_gate_up ROWS");

            let k_def = declared::prepared(&device, &entry, &default_spec).unwrap();
            let k_alt = declared::prepared(
                &device,
                &entry,
                &specialization_on(&device, &statics, &[("GATHERED", 1 - exp_gathered), ("ROWS", 1), ("MATRIX", 0)]),
            )
            .unwrap();

            for (m, repeat) in [(1u64, false), (2, false), (4, true)] {
                let norm = bf16_tensor(&device, &[m, h], &pattern((m * h) as usize, 621 + m as u32, 0.5));
                let route_ids: Vec<i32> = (0..m as usize)
                    .flat_map(|row| {
                        (0..k as usize).map(move |c| if repeat { c as i32 } else { ((row * k as usize + c) % e as usize) as i32 })
                    })
                    .collect();
                let routes = i32_tensor(&device, &[m, k], &route_ids);
                let sources = no_sources(&device, m, k);
                let run = |kern: &seismic::NativeKernel<routed_gate_up::Entry>| {
                    read_bf16(
                        &kern
                            .call(&charges, routed_gate_up::Args {
                                normalized: &norm,
                                routes: &routes,
                                sources: &sources,
                                expert_gate: &expert_gate,
                                expert_up: &expert_up,
                                tier_gate: &tier_gate,
                                tier_up: &tier_up,
                                activation: 0,
                                glu_limit: &glu_limit,
                                gate_scale: &gate_scale,
                                up_scale: &up_scale,
                            })
                            .unwrap()
                            .value,
                    )
                };
                let vd = run(&k_def);
                let va = run(&k_alt);
                assert!(vd.iter().all(|v| v.is_finite()), "{repr} M={m} default non-finite");
                let max_abs = vd.iter().zip(va.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_abs < 0.05, "{repr} routed_gate_up M={m} max_abs={max_abs}");
            }
        }

        // Mixed routed/shared elements (q2g64 EDW + iq4g32s SDW -> GATHERED=0) vs nvfp4g16 (GATHERED=1).
        for (edw_repr, sdw_repr, exp_gathered) in [("q2g64", "iq4g32s", 0u64), ("nvfp4g16", "nvfp4g16", 1u64)] {
            let (edw_elem, down_bytes, _) = packed_planes(&device, edw_repr, &[e, h, f], 631);
            let (sdw_elem, shared_bytes, _) = packed_planes(&device, sdw_repr, &[h, f], 633);
            let expert_down = seismic::Tensor::from_host(&charges, edw_elem, &[e, h, f], &down_bytes).unwrap();
            let shared_down = seismic::Tensor::from_host(&charges, sdw_elem, &[h, f], &shared_bytes).unwrap();
            let tier_down = no_tier(&expert_down);
            let entry = routed_output::native_entry_with(routed_output::Elements {
                A: bf16,
                EDW: edw_elem,
                SDW: sdw_elem,
                NW: bf16,
            });
            let statics = [("H", h), ("SN", 1), ("IN", 0), ("K", k), ("F", f), ("S", f)];
            let imp = entry.offered(&device).unwrap().expect("Metal routed_output offered");
            let default_spec = imp
                .default_specialization(&specialize(&statics, &[]))
                .unwrap_or_else(|err| panic!("{edw_repr}/{sdw_repr} routed_output default_specialization failed: {err:?}"));
            assert_eq!(default_spec.param("GATHERED"), Some(exp_gathered), "{edw_repr}/{sdw_repr} routed_output GATHERED");
            assert_eq!(default_spec.param("LANES"), Some(8), "{edw_repr}/{sdw_repr} routed_output LANES");
            assert_eq!(default_spec.param("ROWS"), Some(2), "{edw_repr}/{sdw_repr} routed_output ROWS");

            let k_def = declared::prepared(&device, &entry, &default_spec).unwrap();
            let k_alt = declared::prepared(
                &device,
                &entry,
                &specialization_on(&device, &statics, &[("ROWS", 2), ("LANES", 8), ("GATHERED", 1 - exp_gathered), ("MATRIX", 0)]),
            )
            .unwrap();
            let no_norm = bf16_tensor(&device, &[0], &[]);

            for m in [1u64, 2, 4] {
                let residual = f32_tensor(&device, &[m, h], &pattern((m * h) as usize, 641 + m as u32, 0.25));
                let expert_product = bf16_tensor(&device, &[m, k, f], &pattern((m * k * f) as usize, 643 + m as u32, 0.5));
                let shared_product = bf16_tensor(&device, &[m, f], &pattern((m * f) as usize, 645 + m as u32, 0.5));
                let route_ids: Vec<i32> = (0..m as usize)
                    .flat_map(|row| (0..k as usize).map(move |c| ((row + c) % e as usize) as i32))
                    .collect();
                let routes = i32_tensor(&device, &[m, k], &route_ids);
                let sources = no_sources(&device, m, k);
                let scores = f32_tensor(&device, &[m, k], &vec![0.25f32; (m * k) as usize]);
                let coeff = f32_tensor(&device, &[m], &vec![0.5f32; m as usize]);
                let no_inject = f32_tensor(&device, &[m, 0], &[]);
                let run = |kern: &seismic::NativeKernel<routed_output::Entry>| {
                    read_f32(
                        &kern
                            .call(&charges, routed_output::Args {
                                residual: &residual,
                                inject: &no_inject,
                                expert_product: &expert_product,
                                shared_product: &shared_product,
                                routes: &routes,
                                sources: &sources,
                                scores: &scores,
                                coefficient: &coeff,
                                expert_down: &expert_down,
                                tier_down: &tier_down,
                                shared_down: &shared_down,
                                operand_norm: &no_norm,
                                operand_epsilon: 0.0,
                            })
                            .unwrap()
                            .value,
                    )
                };
                let vd = run(&k_def);
                let va = run(&k_alt);
                assert!(vd.iter().all(|v| v.is_finite()), "{edw_repr}/{sdw_repr} M={m} default non-finite");
                let max_abs = vd.iter().zip(va.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_abs < 0.05, "{edw_repr}/{sdw_repr} routed_output M={m} max_abs={max_abs}");
            }
        }
    }
}

/// `routed_experts_up` with quantized `iq2xxs` experts and `RHT=1` (exercising
/// the CUDA `INT8=1` `rht_product` + `routed_experts_up_rht` + `routed_experts_up_rht_quantize`
/// path) must match an exact FP32 reference applying `rht::transform_row_f32`.
#[test]
fn routed_experts_up_iq2xxs_rht256_matches_reference() {
    use magnitude_kernels::cpu_library::cpu::lib::core::rht;
    let m = 6usize;
    let h = 256usize;
    let f = 256usize;
    let e = 4usize;
    let k = 2usize;
    let tile = 32usize;
    let blocks = m * k;
    let seed = 0x4552_474F_5248_5431u64;
    let layer = 3u32;

    let x_vals = pattern(m * h, 7101, 0.5);
    let routes: Vec<i32> = (0..m * k).map(|i| ((i * 3 + 1) % e) as i32).collect();

    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let bf16 = seismic::Element::bf16();
        let (up_t, up_vals) = packed_weight(&device, "iq2xxs", &[e as u64, f as u64, h as u64], 7102);
        let (down_t, down_vals) = packed_weight(&device, "iq2xxs", &[e as u64, h as u64, f as u64], 7103);

        // Group routes.
        let group_entry = routed_group::native_entry();
        let group_spec = if device.backend() == seismic::BackendName::Cpu {
            seismic::NativeSpecialization::new()
        } else {
            seismic::NativeSpecialization::new()
                .with_static("E", e as u64)
                .with_static("K", k as u64)
        };
        let group_kernel = declared::prepared(&device, &group_entry, &group_spec).unwrap();
        let first = i32_tensor(&device, &[1], &[0]);
        let rows_t = i32_tensor(&device, &[1], &[m as i32]);
        let routes_t = i32_tensor(&device, &[m as u64, k as u64], &routes);
        let mut counts = i32_tensor(&device, &[e as u64], &vec![0; e]);
        let mut order = i32_tensor(&device, &[blocks as u64, tile as u64], &vec![-1; blocks * tile]);
        let mut inverse = i32_tensor(&device, &[m as u64, k as u64], &vec![0; m * k]);
        let mut block_experts = i32_tensor(&device, &[blocks as u64], &vec![0; blocks]);
        let mut used = i32_tensor(&device, &[1], &[0]);
        group_kernel
            .call(
                &charges,
                routed_group::Args {
                    first: &first,
                    rows: &rows_t,
                    routes: &routes_t,
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut block_experts,
                    used: &mut used,
                },
            )
            .unwrap();

        let entry = routed_experts_up::native_entry_with(routed_experts_up::Elements {
            A: bf16,
            EUW: up_t.element(),
            EDW: down_t.element(),
        });
        let spec = if device.backend() == seismic::BackendName::Cpu {
            seismic::NativeSpecialization::new()
        } else {
            let mut s = seismic::NativeSpecialization::new()
                .with_static("H", h as u64)
                .with_static("F", f as u64)
                .with_static("US", 0)
                .with_static("RHT", 1);
            if device.backend() == seismic::BackendName::Metal {
                s = s.with_static("T", tile as u64);
            }
            if device.backend() == seismic::BackendName::Cuda {
                s = s.with_static("CD", 2);
            }
            s
        };
        let kernel = declared::prepared(&device, &entry, &spec).unwrap();
        let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &x_vals);
        let map = i32_tensor(&device, &[0, constants::MAP_WORDS], &[]);
        let step = i32_tensor(&device, &[0], &[]);
        let no_scale = f32_tensor(&device, &[0], &[]);
        let chunk_div = i32_tensor(&device, &[0, if device.backend() == seismic::BackendName::Cuda { 2 } else { 1 }], &[]);
        let rht_t = i32_tensor(&device, &[0, 1], &[]);
        let out = kernel
            .call(
                &charges,
                routed_experts_up::Args {
                    first: &first,
                    rows: &rows_t,
                    normalized: &norm_t,
                    order: &order,
                    blocks: &block_experts,
                    used: &used,
                    expert_up: &up_t,
                    expert_down: &down_t,
                    map: &map,
                    step: &step,
                    records_up: &up_t,
                    records_down: &down_t,
                    up_scale: &no_scale,
                    activation: 2, // ReLU^2
                    chunk_div: &chunk_div,
                    rht: &rht_t,
                    rht_seed: seed,
                    rht_layer: layer,
                },
            )
            .unwrap()
            .value;
        let got = read_bf16(&out);

        let used_blocks = i32::from_le_bytes(used.read_to_host().unwrap()[..4].try_into().unwrap()) as usize;
        let order_host: Vec<i32> = order
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let experts_host: Vec<i32> = block_experts
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for b in 0..used_blocks {
            let ex = experts_host[b] as usize;
            for t in 0..tile {
                let row = order_host[b * tile + t];
                if row < 0 {
                    continue;
                }
                let x = &x_vals[(row as usize) * h..(row as usize + 1) * h];
                let mut prod = vec![0.0f32; f];
                for fi in 0..f {
                    let w = &up_vals[(ex * f + fi) * h..(ex * f + fi + 1) * h];
                    let dot: f32 = x.iter().zip(w).map(|(a, b)| a * b).sum();
                    let r = dot.max(0.0);
                    prod[fi] = r * r;
                }
                rht::transform_row_f32(&mut prod, seed, layer, rht::ROLE_DOWN, 0);
                let base = (b * tile + t) * h;
                for c in 0..h {
                    let w = &down_vals[(ex * h + c) * f..(ex * h + c + 1) * f];
                    let expected: f64 = prod.iter().zip(w).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                    let actual = f64::from(got[base + c]);
                    sq_err += (actual - expected).powi(2);
                    sq_ref += expected.powi(2);
                }
            }
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        eprintln!("[iq2xxs-rht256] {:?} rel_l2={rel_l2:.5}", device.backend());
        assert!(
            rel_l2 < 5.0e-2,
            "routed_experts_up iq2xxs RHT=1 failed on {:?}: rel_l2={rel_l2}",
            device.backend()
        );
    }
}

/// `routed_up` and `routed_up_part` with `iq2xxs` weights and `ReLU^2` on CUDA
/// must match the FP32 reference.
#[test]
fn routed_up_and_part_iq2xxs_match_reference() {
    let m = 1usize;
    let h = 256usize;
    let f = 256usize;
    let e = 4usize;
    let k = 2usize;
    let x_vals = pattern(m * h, 7201, 0.5);
    let routes_vals: Vec<i32> = vec![1, 3];

    for device in seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(&device);
        let bf16 = seismic::Element::bf16();
        let (up_t, up_vals) = packed_weight(&device, "iq2xxs", &[e as u64, f as u64, h as u64], 7202);
        let norm_t = bf16_tensor(&device, &[m as u64, h as u64], &x_vals);
        let routes_t = i32_tensor(&device, &[m as u64, k as u64], &routes_vals);
        let sources_t = i32_tensor(&device, &[0, m as u64, k as u64], &[]);
        let tier_up_t = seismic::Tensor::from_host(&charges, up_t.element(), &[0, f as u64, h as u64], &[]).unwrap();
        let no_scale = f32_tensor(&device, &[0], &[]);

        let entry = routed_up::native_entry_with(routed_up::Elements {
            A: bf16,
            EUW: up_t.element(),
        });
        let spec = if device.backend() == seismic::BackendName::Cpu {
            seismic::NativeSpecialization::new()
        } else {
            seismic::NativeSpecialization::new()
                .with_static("H", h as u64)
                .with_static("K", k as u64)
                .with_static("F", f as u64)
                .with_static("US", 0)
        };
        let kernel = declared::prepared(&device, &entry, &spec).unwrap();
        let out = kernel
            .call(
                &charges,
                routed_up::Args {
                    normalized: &norm_t,
                    routes: &routes_t,
                    sources: &sources_t,
                    expert_up: &up_t,
                    tier_up: &tier_up_t,
                    up_scale: &no_scale,
                    activation: 2, // ReLU^2
                },
            )
            .unwrap()
            .value;
        let got = read_bf16(&out);

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        for (ki, &ex) in routes_vals.iter().enumerate() {
            let ex = ex as usize;
            for fi in 0..f {
                let w = &up_vals[(ex * f + fi) * h..(ex * f + fi + 1) * h];
                let dot: f32 = x_vals.iter().zip(w).map(|(a, b)| a * b).sum();
                let r = dot.max(0.0);
                let expected = f64::from(r * r);
                let actual = f64::from(got[ki * f + fi]);
                sq_err += (actual - expected).powi(2);
                sq_ref += expected.powi(2);
            }
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        eprintln!("[routed_up iq2xxs] {:?} rel_l2={rel_l2:.5}", device.backend());
        assert!(
            rel_l2 < 5.0e-2,
            "routed_up iq2xxs failed on {:?}: rel_l2={rel_l2}",
            device.backend()
        );
    }
}

/// Regression test for CUDA `form_packed_row` single-pass register path
/// (`lib/projection/stage.cuh`): at `blockDim.x = 128` (`routed::DECODE_THREADS`),
/// 4 register passes cover `4 * 128 * 4 = 2048` elements, not `4096`.
/// Previously, `if (K <= 4096ull)` admitted `2048 < K <= 4096` (e.g.
/// `qwen3.8-flash-next:gguf:nvfp4` with `H = 2560`) into the 4-pass loop,
/// dropping `k >= 2048` and leaving packed nibbles and UE4M3 scales in shared
/// memory uninitialized (producing `NaN` logits on `sm_120`).
///
/// Exercises both `routed_gate_up` (`H = 2560`) and `routed_down` (`F = 2560`)
/// at `M = 1` for both `nvfp4g16a4` (recipe 1) and `nvfp4g16a4f` (recipe 2)
/// with signal and the row peak placed in the `k >= 2048` tail.
#[test]
fn routed_nvfp4_wide_k_128_threads_parity() {
    let round_bf16 = |v: f32| -> f32 {
        if !v.is_finite() {
            return v;
        }
        let bits = v.to_bits();
        let rounded = bits.wrapping_add(0x7fffu32 + ((bits >> 16) & 1)) & 0xffff_0000;
        f32::from_bits(rounded)
    };

    for device in &seismic_native_tests::every_device() {
        if device.backend() == seismic::BackendName::Vulkan {
            continue;
        }
        let charges = seismic::Charges::tally(device);
        let bf16 = seismic::Element::bf16();
        let glu_limit = no_limit(device);

        for (repr, recipe) in [
            ("nvfp4g16a4", registry::OperandRecipe::Nvfp4Rows),
            ("nvfp4g16a4f", registry::OperandRecipe::Nvfp4FourOverSixMae),
        ] {
            // --- 1. `routed_gate_up` at M=1, H=2560 (> 4 * 128 * 4 = 2048), F=128 ---
            {
                let (e, h, f, k_dec) = (2usize, 2560usize, 128usize, 2usize);
                let (gate_el, gate_bytes, gate_vals) =
                    packed_planes(device, repr, &[e as u64, f as u64, h as u64], 9101);
                let (up_el, up_bytes, up_vals) =
                    packed_planes(device, repr, &[e as u64, f as u64, h as u64], 9103);
                let gate = seismic::Tensor::from_host(&charges, gate_el, &[e as u64, f as u64, h as u64], &gate_bytes).unwrap();
                let up = seismic::Tensor::from_host(&charges, up_el, &[e as u64, f as u64, h as u64], &up_bytes).unwrap();

                let mut x_host = pattern(h, 9107, 0.5);
                // Place dominant signal + row peak in the k >= 2048 tail so dropping pass 4 is guaranteed to fail.
                for (k, val) in x_host.iter_mut().enumerate().skip(2048) {
                    *val = if k % 16 == 0 { 6.0 } else { ((k % 7) as f32 - 3.0) * 0.75 };
                }
                for v in &mut x_host {
                    *v = round_bf16(*v);
                }

                let gate_scales = vec![0.85f32, 1.15f32];
                let up_scales = vec![1.1f32, 0.9f32];
                let gate_scale = f32_tensor(device, &[e as u64], &gate_scales);
                let up_scale = f32_tensor(device, &[e as u64], &up_scales);
                let x_t = bf16_tensor(device, &[1, h as u64], &x_host);
                let routes_t = i32_tensor(device, &[1, k_dec as u64], &[0, 1]);

                let gu_entry = routed_gate_up::native_entry_with(routed_gate_up::Elements {
                    A: bf16,
                    EGW: gate.element(),
                    EUW: up.element(),
                });
                let gu_statics = vec![
                    ("H", h as u64),
                    ("K", k_dec as u64),
                    ("F", f as u64),
                    ("GS", e as u64),
                    ("US", e as u64),
                ];
                let gu_kernel = declared::prepared(
                    device,
                    &gu_entry,
                    &decode_specialization::<routed_gate_up::Entry>(device, &gu_statics, &[]),
                )
                .unwrap();

                let prod_t = gu_kernel
                    .call(
                        &charges,
                        routed_gate_up::Args {
                            normalized: &x_t,
                            routes: &routes_t,
                            sources: &no_sources(device, 1, k_dec as u64),
                            expert_gate: &gate,
                            expert_up: &up,
                            tier_gate: &no_tier(&gate),
                            tier_up: &no_tier(&up),
                            activation: 0,
                            glu_limit: &glu_limit,
                            gate_scale: &gate_scale,
                            up_scale: &up_scale,
                        },
                    )
                    .unwrap()
                    .value;
                let got = read_bf16(&prod_t);

                let mut x_q = x_host.clone();
                seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut x_q);
                let mut sq_err = 0.0f64;
                let mut sq_ref = 0.0f64;
                let mut nf = 0usize;
                for ex in 0..k_dec {
                    for c in 0..f {
                        let g_row = &gate_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                        let u_row = &up_vals[(ex * f + c) * h..(ex * f + c + 1) * h];
                        let mut g_acc = 0.0f32;
                        let mut u_acc = 0.0f32;
                        for k in 0..h {
                            g_acc += x_q[k] * g_row[k];
                            u_acc += x_q[k] * u_row[k];
                        }
                        let g_s = round_bf16(g_acc * gate_scales[ex]);
                        let u_s = round_bf16(u_acc * up_scales[ex]);
                        let silu = round_bf16(g_s / (1.0 + (-g_s).exp()));
                        let expected = round_bf16(silu * u_s);
                        let actual = got[ex * f + c];
                        if !actual.is_finite() {
                            nf += 1;
                            continue;
                        }
                        let diff = f64::from(actual) - f64::from(expected);
                        sq_err += diff * diff;
                        sq_ref += f64::from(expected) * f64::from(expected);
                    }
                }
                let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
                eprintln!(
                    "[routed-wide-k-128] {:?} routed_gate_up {repr} H={h}: nf={nf} rel_l2={rel_l2:.6}",
                    device.backend()
                );
                assert_eq!(nf, 0, "{:?} routed_gate_up {repr} H={h}: non_finite={nf}", device.backend());
                assert!(
                    rel_l2 < 1.5e-2,
                    "{:?} routed_gate_up {repr} H={h}: rel_l2={rel_l2:.6} (expected < 0.015)",
                    device.backend()
                );
            }

            // --- 2. `routed_down` at M=1, F=2560 (> 4 * 128 * 4 = 2048), H=128 ---
            {
                let (e, h, f, k_dec) = (2usize, 128usize, 2560usize, 2usize);
                let (down_el, down_bytes, down_vals) =
                    packed_planes(device, repr, &[e as u64, h as u64, f as u64], 9201);
                let down = seismic::Tensor::from_host(&charges, down_el, &[e as u64, h as u64, f as u64], &down_bytes).unwrap();

                let mut prod_host = pattern(k_dec * f, 9207, 0.5);
                for slot in 0..k_dec {
                    for k in 2048..f {
                        prod_host[slot * f + k] =
                            if k % 16 == 0 { 6.0 } else { (((k + slot) % 7) as f32 - 3.0) * 0.75 };
                    }
                }
                for v in &mut prod_host {
                    *v = round_bf16(*v);
                }

                let prod_t = bf16_tensor(device, &[1, k_dec as u64, f as u64], &prod_host);
                let routes_t = i32_tensor(device, &[1, k_dec as u64], &[0, 1]);
                let weights = [0.6f32, 0.4f32];
                let weights_t = f32_tensor(device, &[1, k_dec as u64], &weights);
                let base_t = f32_tensor(device, &[1, h as u64], &vec![0.0f32; h]);
                let policy_t = i32_tensor(device, &[constants::POLICY_WORDS], &[0; constants::POLICY_WORDS as usize]);

                let dn_entry = routed_down::native_entry_with(routed_down::Elements {
                    A: bf16,
                    R: seismic::Element::f32(),
                    EDW: down.element(),
                });
                let dn_statics = vec![("H", h as u64), ("K", k_dec as u64), ("F", f as u64)];
                let dn_kernel = declared::prepared(
                    device,
                    &dn_entry,
                    &decode_specialization::<routed_down::Entry>(device, &dn_statics, &[]),
                )
                .unwrap();

                let out_t = dn_kernel
                    .call(
                        &charges,
                        routed_down::Args {
                            base: &base_t,
                            product: &prod_t,
                            routes: &routes_t,
                            sources: &no_sources(device, 1, k_dec as u64),
                            weights: &weights_t,
                            expert_down: &down,
                            tier_down: &no_tier(&down),
                            policy: &policy_t,
                        },
                    )
                    .unwrap()
                    .value;
                let got = read_f32(&out_t);

                let mut ref_out = vec![0.0f32; h];
                for (ex, &wt) in weights.iter().enumerate() {
                    let mut p_q = prod_host[ex * f..(ex + 1) * f].to_vec();
                    seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut p_q);
                    for c in 0..h {
                        let d_row = &down_vals[(ex * h + c) * f..(ex * h + c + 1) * f];
                        let mut acc = 0.0f32;
                        for k in 0..f {
                            acc += p_q[k] * d_row[k];
                        }
                        ref_out[c] += wt * round_bf16(acc);
                    }
                }
                let mut sq_err = 0.0f64;
                let mut sq_ref = 0.0f64;
                let mut nf = 0usize;
                for (&actual, &expected) in got.iter().zip(&ref_out) {
                    if !actual.is_finite() {
                        nf += 1;
                        continue;
                    }
                    let diff = f64::from(actual) - f64::from(expected);
                    sq_err += diff * diff;
                    sq_ref += f64::from(expected) * f64::from(expected);
                }
                let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
                eprintln!(
                    "[routed-wide-k-128] {:?} routed_down {repr} F={f}: nf={nf} rel_l2={rel_l2:.6}",
                    device.backend()
                );
                assert_eq!(nf, 0, "{:?} routed_down {repr} F={f}: non_finite={nf}", device.backend());
                assert!(
                    rel_l2 < 1.5e-2,
                    "{:?} routed_down {repr} F={f}: rel_l2={rel_l2:.6} (expected < 0.015)",
                    device.backend()
                );
            }
        }
    }
}

/// `routed_experts_up` with `RHT=1` and `mxfp8g32a8` (recipe 3) must match an
/// independent CPU oracle applying `apply_recipe(Mxfp8Rows)` -> `ReLU^2` ->
/// `rht::transform_row_f32` -> `apply_recipe(Mxfp8Rows)` -> down projection.
#[test]
fn routed_experts_up_mxfp8_rht256_matches_reference() {
    use magnitude_kernels::cpu_library::cpu::lib::core::rht;
    let m = 6usize;
    let h = 256usize;
    let f = 256usize;
    let e = 4usize;
    let k = 2usize;
    let tile = 32usize;
    let blocks = m * k;
    let seed = 0x4552_474F_5248_5431u64;
    let layer = 3u32;

    let round_bf16 = |v: f32| -> f32 {
        if !v.is_finite() {
            return v;
        }
        let bits = v.to_bits();
        f32::from_bits(bits.wrapping_add(0x7fffu32 + ((bits >> 16) & 1)) & 0xffff_0000)
    };

    let mut x_vals = pattern(m * h, 7201, 0.25);
    for v in &mut x_vals {
        *v = round_bf16(*v);
    }
    let routes: Vec<i32> = (0..m * k).map(|i| ((i * 3 + 1) % e) as i32).collect();

    for device in &seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(device);
        let bf16 = seismic::Element::bf16();
        let make_mxfp8 = |shape: &[u64], wseed: u32| -> (seismic::Tensor, Vec<f32>) {
            let (el, mut bytes, mut vals) = packed_planes(device, "mxfp8g32a8", shape, wseed);
            for b in &mut bytes {
                if (*b & 0x7F) == 0x7F {
                    *b = 0x00;
                }
            }
            for v in &mut vals {
                if !v.is_finite() {
                    *v = 0.0;
                }
            }
            (seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap(), vals)
        };
        let (up_t, up_vals) = make_mxfp8(&[e as u64, f as u64, h as u64], 7202);
        let (down_t, down_vals) = make_mxfp8(&[e as u64, h as u64, f as u64], 7203);

        let group_entry = routed_group::native_entry();
        let group_spec = if device.backend() == seismic::BackendName::Cpu {
            seismic::NativeSpecialization::new()
        } else {
            seismic::NativeSpecialization::new()
                .with_static("E", e as u64)
                .with_static("K", k as u64)
        };
        let group_kernel = declared::prepared(device, &group_entry, &group_spec).unwrap();
        let first = i32_tensor(device, &[1], &[0]);
        let rows_t = i32_tensor(device, &[1], &[m as i32]);
        let routes_t = i32_tensor(device, &[m as u64, k as u64], &routes);
        let mut counts = i32_tensor(device, &[e as u64], &vec![0; e]);
        let mut order = i32_tensor(device, &[blocks as u64, tile as u64], &vec![-1; blocks * tile]);
        let mut inverse = i32_tensor(device, &[m as u64, k as u64], &vec![0; m * k]);
        let mut block_experts = i32_tensor(device, &[blocks as u64], &vec![0; blocks]);
        let mut used = i32_tensor(device, &[1], &[0]);
        group_kernel
            .call(
                &charges,
                routed_group::Args {
                    first: &first,
                    rows: &rows_t,
                    routes: &routes_t,
                    counts: &mut counts,
                    order: &mut order,
                    inverse: &mut inverse,
                    blocks: &mut block_experts,
                    used: &mut used,
                },
            )
            .unwrap();

        let entry = routed_experts_up::native_entry_with(routed_experts_up::Elements {
            A: bf16,
            EUW: up_t.element(),
            EDW: down_t.element(),
        });
        let spec = if device.backend() == seismic::BackendName::Cpu {
            seismic::NativeSpecialization::new()
        } else {
            let mut s = seismic::NativeSpecialization::new()
                .with_static("H", h as u64)
                .with_static("F", f as u64)
                .with_static("US", 0)
                .with_static("RHT", 1);
            if device.backend() == seismic::BackendName::Metal {
                s = s.with_static("T", tile as u64);
            }
            if device.backend() == seismic::BackendName::Cuda {
                s = s.with_static("CD", 1);
            }
            s
        };
        let kernel = declared::prepared(device, &entry, &spec).unwrap();
        let norm_t = bf16_tensor(device, &[m as u64, h as u64], &x_vals);
        let map = i32_tensor(device, &[0, constants::MAP_WORDS], &[]);
        let step = i32_tensor(device, &[0], &[]);
        let no_scale = f32_tensor(device, &[0], &[]);
        let chunk_div = i32_tensor(device, &[0, 1], &[]);
        let rht_t = i32_tensor(device, &[0, 1], &[]);
        let out = kernel
            .call(
                &charges,
                routed_experts_up::Args {
                    first: &first,
                    rows: &rows_t,
                    normalized: &norm_t,
                    order: &order,
                    blocks: &block_experts,
                    used: &used,
                    expert_up: &up_t,
                    expert_down: &down_t,
                    map: &map,
                    step: &step,
                    records_up: &up_t,
                    records_down: &down_t,
                    up_scale: &no_scale,
                    activation: 2, // ReLU^2
                    chunk_div: &chunk_div,
                    rht: &rht_t,
                    rht_seed: seed,
                    rht_layer: layer,
                },
            )
            .unwrap()
            .value;
        let got = read_bf16(&out);

        let used_blocks = i32::from_le_bytes(used.read_to_host().unwrap()[..4].try_into().unwrap()) as usize;
        let order_host: Vec<i32> = order
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        let experts_host: Vec<i32> = block_experts
            .read_to_host()
            .unwrap()
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect();

        let mut quant_x = vec![vec![0.0f32; h]; m];
        for row in 0..m {
            quant_x[row].copy_from_slice(&x_vals[row * h..(row + 1) * h]);
            seismic::cpu::quant::nvfp4::apply_recipe(registry::OperandRecipe::Mxfp8Rows, &mut quant_x[row]);
        }

        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        let mut nf = 0usize;
        for b in 0..used_blocks {
            let ex = experts_host[b] as usize;
            for ti in 0..tile {
                let row = order_host[b * tile + ti];
                if row < 0 {
                    continue;
                }
                let x = &quant_x[row as usize];
                let mut prod = vec![0.0f32; f];
                for fi in 0..f {
                    let w = &up_vals[(ex * f + fi) * h..(ex * f + fi + 1) * h];
                    let dot: f32 = x.iter().zip(w).map(|(a, b)| a * b).sum();
                    let r = round_bf16(dot).max(0.0);
                    prod[fi] = round_bf16(r * r);
                }
                rht::transform_row_f32(&mut prod, seed, layer, rht::ROLE_DOWN, 0);
                for v in &mut prod {
                    *v = round_bf16(*v);
                }
                seismic::cpu::quant::nvfp4::apply_recipe(registry::OperandRecipe::Mxfp8Rows, &mut prod);
                let base = (b * tile + ti) * h;
                for c in 0..h {
                    let w = &down_vals[(ex * h + c) * f..(ex * h + c + 1) * f];
                    let expected: f64 = prod.iter().zip(w).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                    let actual = got[base + c];
                    if !actual.is_finite() {
                        nf += 1;
                        continue;
                    }
                    sq_err += (f64::from(actual) - expected).powi(2);
                    sq_ref += expected * expected;
                }
            }
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        eprintln!("[mxfp8-rht256] {:?} nf={nf} rel_l2={rel_l2:.5}", device.backend());
        assert_eq!(nf, 0, "routed_experts_up mxfp8 RHT=1 non-finite on {:?}", device.backend());
        assert!(
            rel_l2 < 2.0e-2,
            "routed_experts_up mxfp8 RHT=1 failed on {:?}: rel_l2={rel_l2}",
            device.backend()
        );
    }
}

/// Live GPU parity for dense projections (`dense_up`, `project_rows`,
/// `attention_project`, `readout_head_rows`, `per_layer_gate`) with
/// `mxfp8g32a8` (recipe 3) and `nvfp4g16a4f` (recipe 2) at both GEMV (`M=1`)
/// and GEMM (`M=16`) row counts against the CPU `apply_recipe` oracle.
#[test]
fn dense_projections_operand_recipes_a4f_and_a8_parity() {
    use magnitude_kernels::{attention_project, dense_up, per_layer_gate, project_rows, readout_head_rows};

    let round_bf16 = |v: f32| -> f32 {
        if !v.is_finite() {
            return v;
        }
        let bits = v.to_bits();
        f32::from_bits(bits.wrapping_add(0x7fffu32 + ((bits >> 16) & 1)) & 0xffff_0000)
    };
    let check = |label: &str, got: &[f32], reference: &[f32]| {
        let mut sq_err = 0.0f64;
        let mut sq_ref = 0.0f64;
        let mut nf = 0usize;
        for (&g, &r) in got.iter().zip(reference) {
            if !g.is_finite() || !r.is_finite() {
                nf += 1;
                continue;
            }
            sq_err += (f64::from(g) - f64::from(r)).powi(2);
            sq_ref += f64::from(r) * f64::from(r);
        }
        let rel_l2 = (sq_err / sq_ref.max(1e-12)).sqrt();
        eprintln!("[dense-recipe-parity] {label}: nf={nf} rel_l2={rel_l2:.5}");
        assert_eq!(nf, 0, "{label}: non-finite={nf}");
        assert!(rel_l2 < 2.0e-2, "{label}: rel_l2={rel_l2:.5} >= 0.02");
    };

    let (k, n) = (256usize, 128usize);
    let eps = 1e-5f32;
    let norm_w: Vec<f32> = (0..k).map(|i| 0.75 + 0.01 * ((i % 13) as f32)).collect();

    for device in &seismic_native_tests::every_device() {
        let charges = seismic::Charges::tally(device);
        let bf16 = seismic::Element::bf16();
        let f32_el = seismic::Element::f32();
        let empty_f32 = f32_tensor(device, &[0], &[]);
        let norm_t = f32_tensor(device, &[k as u64], &norm_w);

        for (repr, recipe) in [
            ("nvfp4g16a4f", registry::OperandRecipe::Nvfp4FourOverSixMae),
            ("mxfp8g32a8", registry::OperandRecipe::Mxfp8Rows),
        ] {
            let make_w = |shape: &[u64], seed: u32| -> (seismic::Tensor, Vec<f32>) {
                let (el, mut bytes, mut vals) = packed_planes(device, repr, shape, seed);
                if repr == "mxfp8g32a8" {
                    for b in &mut bytes {
                        if (*b & 0x7F) == 0x7F {
                            *b = 0x00;
                        }
                    }
                    for v in &mut vals {
                        if !v.is_finite() {
                            *v = 0.0;
                        }
                    }
                }
                (seismic::Tensor::from_host(&charges, el, shape, &bytes).unwrap(), vals)
            };
            let (w_t, w_vals) = make_w(&[n as u64, k as u64], 8301);
            let (w_k_t, w_k_vals) = make_w(&[64u64, k as u64], 8302);
            let (w_v_t, w_v_vals) = make_w(&[64u64, k as u64], 8303);
            let w_empty = {
                let el = w_t.element();
                seismic::Tensor::from_host(&charges, el, &[0, k as u64], &[]).unwrap()
            };

            let x_scale = if repr == "nvfp4g16a4f" { 1.5f32 } else { 0.25f32 };

            for m in [1usize, 16usize] {
                let mut src_f32 = pattern(m * k, 8310 + m as u32, x_scale);
                for j in 0..16 {
                    src_f32[j] = if j == 0 { 6.0 } else { 1.25 };
                    src_f32[16 + j] = if j == 0 { 6.0 } else { 2.25 };
                }
                let src_bf16: Vec<f32> = src_f32.iter().map(|&v| round_bf16(v)).collect();
                let src_bf16_t = bf16_tensor(device, &[m as u64, k as u64], &src_bf16);
                let src_f32_t = f32_tensor(device, &[m as u64, k as u64], &src_f32);
                let out_rows_host: Vec<i32> = (0..m as i32).collect();
                let out_rows_t = i32_tensor(device, &[m as u64], &out_rows_host);

                let mut plain_q = vec![vec![0.0f32; k]; m];
                let mut rms_q = vec![vec![0.0f32; k]; m];
                for r in 0..m {
                    plain_q[r].copy_from_slice(&src_bf16[r * k..(r + 1) * k]);
                    seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut plain_q[r]);
                    let sq: f32 = src_f32[r * k..(r + 1) * k].iter().map(|v| v * v).sum();
                    let inv = 1.0f32 / (sq / (k as f32) + eps).sqrt();
                    for c in 0..k {
                        rms_q[r][c] = round_bf16(src_f32[r * k + c] * inv * norm_w[c]);
                    }
                    seismic::cpu::quant::nvfp4::apply_recipe(recipe, &mut rms_q[r]);
                }

                // 1. project_rows
                {
                    let entry = project_rows::native_entry_with(project_rows::Elements {
                        A: bf16,
                        W: w_t.element(),
                        Y: bf16,
                    });
                    let statics = [("G", 1u64), ("K", k as u64), ("N", n as u64), ("WS", 0), ("WB", 0)];
                    let kernel = declared::prepared(device, &entry, &specialize(&statics, &[])).unwrap();
                    let out = kernel
                        .call(
                            &charges,
                            project_rows::Args {
                                source: &src_bf16_t,
                                weight: &w_t,
                                weight_scale: &empty_f32,
                                weight_bound: &empty_f32,
                            },
                        )
                        .unwrap()
                        .value;
                    let got = read_bf16(&out);
                    let mut expected = vec![0.0f32; m * n];
                    for r in 0..m {
                        for c in 0..n {
                            let dot: f32 = plain_q[r].iter().zip(&w_vals[c * k..(c + 1) * k]).map(|(a, b)| a * b).sum();
                            expected[r * n + c] = round_bf16(dot);
                        }
                    }
                    check(&format!("{:?} project_rows {repr} M={m}", device.backend()), &got, &expected);
                }

                // 2. dense_up
                {
                    let entry = dense_up::native_entry_with(dense_up::Elements {
                        A: bf16,
                        NW: f32_el,
                        UW: w_t.element(),
                    });
                    let statics = [("H", k as u64), ("F", n as u64), ("US", 0)];
                    let kernel = declared::prepared(device, &entry, &specialize(&statics, &[])).unwrap();
                    let out = kernel
                        .call(
                            &charges,
                            dense_up::Args {
                                residual: &src_f32_t,
                                norm: &norm_t,
                                up_weight: &w_t,
                                out_rows: &out_rows_t,
                                eps,
                                activation: 2, // ReLU^2
                                up_scale: &empty_f32,
                            },
                        )
                        .unwrap()
                        .value;
                    let got = read_bf16(&out);
                    let mut expected = vec![0.0f32; m * n];
                    for r in 0..m {
                        for c in 0..n {
                            let dot: f32 = rms_q[r].iter().zip(&w_vals[c * k..(c + 1) * k]).map(|(a, b)| a * b).sum();
                            let v = round_bf16(dot).max(0.0);
                            expected[r * n + c] = round_bf16(v * v);
                        }
                    }
                    check(&format!("{:?} dense_up {repr} M={m}", device.backend()), &got, &expected);
                }

                // 3. attention_project
                {
                    let el = w_t.element();
                    let entry = attention_project::native_entry_with(attention_project::Elements {
                        A: bf16,
                        Y: bf16,
                        IY: bf16,
                        NW: f32_el,
                        QW: el,
                        GW: el,
                        KW: el,
                        VW: el,
                        IQW: el,
                        IKW: el,
                    });
                    let statics = [
                        ("D", k as u64),
                        ("PT", 1),
                        ("NM", k as u64),
                        ("Q", n as u64),
                        ("GR", 0),
                        ("K", 64),
                        ("V", 64),
                        ("IQ", 0),
                        ("IK", 0),
                        ("QS", 0),
                        ("GS", 0),
                        ("KS", 0),
                        ("VS", 0),
                        ("QB", 0),
                        ("GB", 0),
                        ("KB", 0),
                        ("VB", 0),
                    ];
                    let kernel = declared::prepared(device, &entry, &specialize(&statics, &[])).unwrap();
                    let out = kernel
                        .call(
                            &charges,
                            attention_project::Args {
                                hidden: &src_f32_t,
                                input_norm: &norm_t,
                                query_weight: &w_t,
                                gate_weight: &w_empty,
                                key_weight: &w_k_t,
                                value_weight: &w_v_t,
                                indexer_query_weight: &w_empty,
                                indexer_key_weight: &w_empty,
                                epsilon: eps,
                                project_mode: 0,
                                query_scale: &empty_f32,
                                gate_scale: &empty_f32,
                                key_scale: &empty_f32,
                                value_scale: &empty_f32,
                                query_bound: &empty_f32,
                                gate_bound: &empty_f32,
                                key_bound: &empty_f32,
                                value_bound: &empty_f32,
                            },
                        )
                        .unwrap();
                    let got_q = read_bf16(&out.r0);
                    let got_k = read_bf16(&out.r2);
                    let got_v = read_bf16(&out.r3);
                    let mut exp_q = vec![0.0f32; m * n];
                    let mut exp_k = vec![0.0f32; m * 64];
                    let mut exp_v = vec![0.0f32; m * 64];
                    for r in 0..m {
                        for c in 0..n {
                            let dot: f32 = rms_q[r].iter().zip(&w_vals[c * k..(c + 1) * k]).map(|(a, b)| a * b).sum();
                            exp_q[r * n + c] = round_bf16(dot);
                        }
                        for c in 0..64 {
                            let dk: f32 = rms_q[r].iter().zip(&w_k_vals[c * k..(c + 1) * k]).map(|(a, b)| a * b).sum();
                            let dv: f32 = rms_q[r].iter().zip(&w_v_vals[c * k..(c + 1) * k]).map(|(a, b)| a * b).sum();
                            exp_k[r * 64 + c] = round_bf16(dk);
                            exp_v[r * 64 + c] = round_bf16(dv);
                        }
                    }
                    check(&format!("{:?} attention_project(Q) {repr} M={m}", device.backend()), &got_q, &exp_q);
                    check(&format!("{:?} attention_project(K) {repr} M={m}", device.backend()), &got_k, &exp_k);
                    check(&format!("{:?} attention_project(V) {repr} M={m}", device.backend()), &got_v, &exp_v);
                }

                // 4. readout_head_rows
                {
                    let entry = readout_head_rows::native_entry_with(readout_head_rows::Elements {
                        A: bf16,
                        NW: f32_el,
                        OW: w_t.element(),
                    });
                    let statics = [("V", n as u64), ("D", k as u64), ("PT", 1), ("NM", k as u64), ("WS", 0), ("WB", 0)];
                    let kernel = declared::prepared(device, &entry, &specialize(&statics, &[])).unwrap();
                    let out = kernel
                        .call(
                            &charges,
                            readout_head_rows::Args {
                                hidden: &src_f32_t,
                                norm: &norm_t,
                                weight: &w_t,
                                out_rows: &out_rows_t,
                                epsilon: eps,
                                softcap: 0.0,
                                weight_scale: &empty_f32,
                            },
                        )
                        .unwrap()
                        .value;
                    let got = read_f32(&out);
                    let mut expected = vec![0.0f32; m * n];
                    for r in 0..m {
                        for c in 0..n {
                            expected[r * n + c] = rms_q[r].iter().zip(&w_vals[c * k..(c + 1) * k]).map(|(a, b)| a * b).sum();
                        }
                    }
                    check(&format!("{:?} readout_head_rows {repr} M={m}", device.backend()), &got, &expected);
                }

                // 5. per_layer_gate
                {
                    let layers = 2usize;
                    let inputs_host = pattern(m * layers * n, 8340 + m as u32, 0.5);
                    let inputs_t = f32_tensor(device, &[m as u64, layers as u64, n as u64], &inputs_host);
                    let entry = per_layer_gate::native_entry_with(per_layer_gate::Elements {
                        GW: w_t.element(),
                        A: bf16,
                    });
                    let statics = [("D", k as u64), ("L", layers as u64), ("P", n as u64), ("GS", 0)];
                    let kernel = declared::prepared(device, &entry, &specialize(&statics, &[])).unwrap();
                    let out = kernel
                        .call(
                            &charges,
                            per_layer_gate::Args {
                                hidden: &src_f32_t,
                                gate_weight: &w_t,
                                inputs: &inputs_t,
                                layer: 0,
                                activation: 2, // ReLU^2
                                gate_scale: &empty_f32,
                            },
                        )
                        .unwrap()
                        .value;
                    let got = read_bf16(&out);
                    let mut expected = vec![0.0f32; m * n];
                    for r in 0..m {
                        for c in 0..n {
                            let dot: f32 = plain_q[r].iter().zip(&w_vals[c * k..(c + 1) * k]).map(|(a, b)| a * b).sum();
                            let v = round_bf16(dot).max(0.0);
                            let act = round_bf16(v * v);
                            expected[r * n + c] = round_bf16(act * inputs_host[(r * layers) * n + c]);
                        }
                    }
                    check(&format!("{:?} per_layer_gate {repr} M={m}", device.backend()), &got, &expected);
                }
            }
        }
    }
}


/// `routed_route_streamed` with `S = 0` (`PT = 1`, `NM = 0`) — the plain-input
/// (`LowRankGated` `HyperConnections`) streamed decode route used on non-owner
/// multi-GPU ranks where the shared expert is stripped (#453, #483).
/// Verifies both the Seismic interpreter (`route_shared` with `S = 0`) and the
/// native GPU kernel agree bit-for-bit on routes, file, sources, routing, and
/// land grid.
#[test]
fn routed_route_streamed_plain_input_zero_shared_matches_interpreter() {
    let (m, h, e, k) = (2u64, 64u64, 512u64, 10u64);
    let (mu, hu, eu, ku) = (m as usize, h as usize, e as usize, k as usize);
    let choices = m * k;
    let routing_words = constants::ROUTING_WORDS(choices);
    let table = SlotTable::file(FLIGHT, choices);
    let [slots, width] = table.extents().map(|v| v as usize);
    let residual = (0..mu * hu)
        .map(|i| if i < hu || (i * 7 + i / hu) % 3 != 0 { 1.0f32 } else { -1.0f32 })
        .collect::<Vec<f32>>();
    let router = (0..eu * hu)
        .map(|i| ((i * 37 + (i / hu) * (i % hu) * 11) % 33) as f32 / 512.0 - 16.0 / 512.0)
        .collect::<Vec<f32>>();
    let shared_router = vec![0.0f32; hu];
    let step = guessed_step(0b10);
    let held = map_words(&one_held(e));
    let policy = policy_words(0, 0, [0; 3]);
    let bf16s = |shape: &[usize], values: &[f32]| {
        Input::Tensor(DType::BF16, shape.to_vec(), values.iter().map(|&v| f64::from(v)).collect())
    };
    let inputs = vec![
        floats(&[mu, hu], &residual),
        floats(&[0], &[]),
        bf16s(&[eu, hu], &router),
        floats(&[hu], &shared_router),
        bf16s(&[0, hu], &[]),
        bf16s(&[0, hu], &[]),
        ints(&[mu, ku], &vec![0; mu * ku]),
        floats(&[mu, ku], &vec![0.0; mu * ku]),
        Input::F32(1e-5),
        Input::I32(1),
        floats(&[0], &[]),
        ints(&[eu, constants::MAP_WORDS as usize], &held),
        ints(&[eu], &vec![-1; eu]),
        ints(&[constants::POLICY_WORDS as usize], &policy),
        Input::I32(0),
        ints(&[constants::STEP_WORDS as usize], &step),
        ints(&[slots, width], &vec![0; slots * width]),
        ints(&[constants::SOURCE_ROWS as usize, mu, ku], &vec![0; constants::SOURCE_ROWS as usize * mu * ku]),
        ints(&[FLIGHT as usize, routing_words as usize], &vec![0; FLIGHT as usize * routing_words as usize]),
        ints(&[FLIGHT as usize, constants::VERIFY_ROWS as usize, eu], &vec![0; (FLIGHT * constants::VERIFY_ROWS * e) as usize]),
        ints(&[constants::HINT_ENTRY(choices) as usize], &vec![0; constants::HINT_ENTRY(choices) as usize]),
        ints(&[3], &[0; 3]),
        Input::I32(LANDING),
        ints(&[0, 0], &[]),
        floats(&[0, constants::VERIFY_ROWS as usize, hu], &[]),
    ];
    let bindings = [
        ("NW", DType::F32),
        ("RW", DType::BF16),
        ("SRW", DType::F32),
        ("SGW", DType::BF16),
        ("SUW", DType::BF16),
        ("A", DType::BF16),
    ];
    let outcome = interpret(crate::common::kernels(), "routed_route_streamed", &bindings, inputs);
    let ref_routes = as_i32(input(&outcome, 6));
    let ref_file = as_i32(input(&outcome, 16));
    let ref_sources = as_i32(input(&outcome, 17));
    let ref_routing = as_i32(input(&outcome, 18));
    let ref_grid = as_i32(input(&outcome, 21));

    let Some(device) = streaming_device() else {
        return;
    };
    let charges = seismic::Charges::tally(&device);
    let (f32_el, bf16_el, i32_el) = (seismic::Element::f32(), seismic::Element::bf16(), seismic::Element::i32());
    let zeros = |element, shape: &[u64]| seismic::Tensor::zeros(&charges, element, shape).unwrap();
    let words = |shape: &[u64]| shared_i32(&device, shape, &vec![0; shape.iter().product::<u64>() as usize]);
    let entry = routed_route_streamed::native_entry_with(routed_route_streamed::Elements {
        NW: f32_el,
        RW: bf16_el,
        SRW: f32_el,
        SGW: bf16_el,
        SUW: bf16_el,
        A: bf16_el,
    });
    let imp = entry.offered(&device).unwrap().unwrap();
    let statics = imp.statics.iter().fold(seismic::NativeSpecialization::new(), |spec, name| {
        let val = [("H", h), ("PT", 1), ("NM", 0), ("E", e), ("K", k), ("S", 0), ("ES", 0), ("TM", e)]
            .into_iter()
            .find(|(cand, _)| *cand == name.as_str())
            .unwrap()
            .1;
        spec.with_static(name.clone(), val)
    });
    let kernel = entry.prepare(&device, &imp.default_specialization(&statics).unwrap()).unwrap();
    let mut routes = zeros(i32_el, &[m, k]);
    let mut scores = zeros(f32_el, &[m, k]);
    let mut file = words(&table.extents());
    let mut sources = zeros(i32_el, &[constants::SOURCE_ROWS, m, k]);
    let mut routing = words(&[FLIGHT, routing_words]);
    let mut keys = key_records(&device, e);
    let mut front_ring = words(&[constants::HINT_ENTRY(choices)]);
    let mut land_grid = shared_i32(&device, &[3], &[0; 3]);
    let mut empty_site = zeros(i32_el, &[0, 0]);
    let mut empty_site_rows = zeros(f32_el, &[0, constants::VERIFY_ROWS, h]);
    kernel
        .call(&charges, routed_route_streamed::Args {
            residual: &f32_tensor(&device, &[m, h], &residual),
            norm: &zeros(f32_el, &[0]),
            router: &bf16_tensor(&device, &[e, h], &router),
            shared_router: &f32_tensor(&device, &[h], &shared_router),
            shared_gate: &zeros(bf16_el, &[0, h]),
            shared_up: &zeros(bf16_el, &[0, h]),
            routes: &mut routes,
            scores: &mut scores,
            eps: 1e-5,
            normalize: 1,
            expert_scale: &absent(&device),
            map: &shared_i32(&device, &[e, constants::MAP_WORDS], &held),
            tier: &shared_i32(&device, &[e], &vec![-1; eu]),
            policy: &shared_i32(&device, &[constants::POLICY_WORDS], &policy),
            sited: 0,
            step: &i32_tensor(&device, &[constants::STEP_WORDS], &step),
            file: &mut file,
            sources: &mut sources,
            routing: &mut routing,
            keys: &mut keys,
            front: &mut front_ring,
            land_grid: &mut land_grid,
            land_groups: LANDING,
            site: &mut empty_site,
            site_rows: &mut empty_site_rows,
        })
        .unwrap();
    assert_eq!(read_i32(&routes), ref_routes, "S=0 plain-input GPU routes match interpreter");
    assert_eq!(read_i32(&file), ref_file, "S=0 plain-input GPU file matches interpreter");
    assert_eq!(read_i32(&sources), ref_sources, "S=0 plain-input GPU sources match interpreter");
    assert_eq!(read_i32(&routing), ref_routing, "S=0 plain-input GPU routing matches interpreter");
    assert_eq!(read_i32(&land_grid), ref_grid, "S=0 plain-input GPU land_grid matches interpreter");
}
