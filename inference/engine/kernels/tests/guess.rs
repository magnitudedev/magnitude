//! Two-row decode's chain (`guess_chain` in guess.seismic) on every backend
//! the host has: the guesses each slot's front rows and the head make, and
//! the token rows and kinds of the pass queued behind.

use magnitude_kernels::entries::guess_chain;
use seismic::{PrecisionContract, Tensor, kernel::CertifiedTensor};
#[path = "common/tensors.rs"]
mod tensors;
use tensors::{i32_tensor, read_i32, u32_tensor};

fn devices() -> Vec<seismic::Device> {
    use seismic::BackendName::*;
    seismic_native_tests::devices(&[Cpu, Metal, Vulkan, Cuda])
}

// Ordinals of GuessKind in guess.seismic.
const CHAINED: i32 = 1;
const HEAD: i32 = 2;
const ABSENT: i32 = -1;

/// The chaining words of a slot's exact row at token row `row` with `front`
/// front rows behind it.
fn chains(row: i32, front: i32) -> [i32; 2] {
    [row, front]
}

/// The chaining words of a row that does not chain (a front row's).
const FRONT: [i32; 2] = [-1, 0];

/// The pass's outputs: its guesses, and the queued pass's token rows and
/// kinds.
struct Chain {
    guesses: Vec<i32>,
    next_selected: Vec<i32>,
    next_guesses: Vec<i32>,
}

/// Chain the pass of token rows `tokens`, and of selected rows `chaining`,
/// `selected` and `drafted` (one each per selected row), for the queued pass
/// of `continuing` rows. Every output starts as words no clear leaves.
fn chain(
    device: &seismic::Device,
    tokens: &[i32],
    chaining: &[[i32; 2]],
    selected: &[i32],
    drafted: &[i32],
    continuing: &[[i32; 2]],
) -> Chain {
    let (rows, continued) = (selected.len() as u64, continuing.len() as u64);
    assert_eq!(
        (chaining.len(), drafted.len()),
        (selected.len(), selected.len()),
        "one chaining and drafted row per selected row"
    );
    let ints = |values: &[i32]| i32_tensor(device, &[values.len() as u64], values);
    let ids = |x: &[[i32; 2]]| ints(&x.iter().map(|v| v[0]).collect::<Vec<_>>());
    let counts = |x: &[[i32; 2]]| {
        u32_tensor(
            device,
            &[x.len() as u64],
            &x.iter()
                .map(|v| u32::try_from(v[1]).unwrap())
                .collect::<Vec<_>>(),
        )
    };
    let stale = |rows: u64| ints(&vec![-7; rows as usize]);
    let kinds = |rows: u64| u32_tensor(device, &[rows], &vec![9; rows as usize]);
    let mut guesses = stale(rows);
    let mut guess_kinds = kinds(rows);
    let mut next_selected = stale(continued);
    let mut next_guesses = stale(continued);
    let mut next_guess_kinds = kinds(continued);
    device
        .prepare_kernel::<guess_chain::Entry>(&guess_chain::Spec {
            precision: PrecisionContract::Exact,
        })
        .unwrap()
        .dispatch_with_dims(
            &guess_chain::Args {
                tokens: CertifiedTensor::host(&ints(tokens)),
                chaining_row: CertifiedTensor::host(&ids(chaining)),
                chaining_front: &counts(chaining),
                selected: CertifiedTensor::host(&ints(selected)),
                drafted: CertifiedTensor::host(&ints(drafted)),
                continuing_slot: CertifiedTensor::host(&ids(continuing)),
                continuing_depth: &counts(continuing),
                guesses: &mut guesses,
                guess_kinds: &mut guess_kinds,
                next_selected: &mut next_selected,
                next_guesses: &mut next_guesses,
                next_guess_kinds: &mut next_guess_kinds,
            },
            &Default::default(),
            &[("V", 128)],
        )
        .unwrap();
    let pairs = |ids: &Tensor, kinds: &Tensor| {
        read_i32(ids)
            .into_iter()
            .zip(tensors::read_u32(kinds))
            .flat_map(|(id, kind)| [id, kind as i32])
            .collect()
    };
    Chain {
        guesses: pairs(&guesses, &guess_kinds),
        next_selected: read_i32(&next_selected),
        next_guesses: pairs(&next_guesses, &next_guess_kinds),
    }
}

/// A slot's consistent front rows chain their selections, then the head's
/// selection on the deepest of them follows: k chained and the head's where
/// every front row stands; j - 1 chained and the head's on row j - 1 where
/// front row j falls (its guess not the selection under it, or its own
/// selection failed); nothing of an unverified exact selection; the head's
/// alone of the prompt's closing chunk (no front rows); and the chain stops
/// where the head selected nothing. Each guess lands at guesses row
/// s + depth - 1, every other row cleared.
#[test]
fn a_pass_chains_its_consistent_front_rows_then_the_heads_selection() {
    for device in devices() {
        let backend = device.backend();
        // (token row, chaining, selected, drafted) per row; token rows are
        // 1:1 with the selected rows.
        type Row = (i32, [i32; 2], i32, i32);
        let rows: [Row; 16] = [
            // Rows 0-2: both front rows stand (6 = y, 7 = f_1).
            (5, chains(0, 2), 6, 20),
            (6, FRONT, 7, 21),
            (7, FRONT, 8, 22),
            // Rows 3-5: front row 2 falls (9 guessed for f_1 = 7).
            (5, chains(3, 2), 6, 30),
            (6, FRONT, 7, 31),
            (9, FRONT, 8, 32),
            // Rows 6-7: front row 1 falls (4 guessed for y = 6).
            (5, chains(6, 1), 6, 40),
            (4, FRONT, 9, 41),
            // Rows 8-9: y unverified.
            (5, chains(8, 1), ABSENT, 45),
            (6, FRONT, 7, 46),
            // Row 10: the closing chunk's one selecting row.
            (5, chains(10, 0), 3, 50),
            // Rows 11-12: front row 1 stands, the head selected nothing on it.
            (5, chains(11, 1), 6, 55),
            (6, FRONT, 7, ABSENT),
            // Rows 13-14: front row 1's own selection failed.
            (5, chains(13, 1), 6, 60),
            (6, FRONT, ABSENT, 61),
            // Row 15: a row that chains nothing.
            (5, FRONT, 6, 65),
        ];
        let pass = chain(
            &device,
            &rows.map(|r| r.0),
            &rows.map(|r| r.1),
            &rows.map(|r| r.2),
            &rows.map(|r| r.3),
            &[],
        );
        #[rustfmt::skip]
        let expected = [
            7, CHAINED, 8, CHAINED, 22, HEAD,
            7, CHAINED, 31, HEAD, ABSENT, 0,
            40, HEAD, ABSENT, 0,
            ABSENT, 0, ABSENT, 0,
            50, HEAD,
            7, CHAINED, ABSENT, 0,
            60, HEAD, ABSENT, 0,
            ABSENT, 0,
        ];
        assert_eq!(pass.guesses, expected, "{backend:?}: guesses");
    }
}

/// The queued pass's rows continue the chain: its exact row runs on the
/// slot's selection, including absence; its front row j on n_j where the chain
/// holds it, one deeper than the pass's own front rows included, else on
/// y as an idle row of no guess; and front row r's kind lands at
/// next_guesses row r - 1, the row `routed_step` reads it from. A row that
/// continues no slot stays cleared.
#[test]
fn a_queued_pass_runs_on_the_chain_and_idles_past_it() {
    for device in devices() {
        let backend = device.backend();
        // Slot 0 (rows 0-1): front row 1 stands, chain 7, then the head's 21
        // (two deep, one past the pass's front row). Slot 2 (rows 2-3):
        // front row 1 falls, chain the head's 30 alone. Slot 4: y
        // unverified, no chain.
        let tokens = [5, 6, 5, 4, 5];
        let chaining = [chains(0, 1), FRONT, chains(2, 1), FRONT, chains(4, 0)];
        let selected = [6, 7, 8, 9, ABSENT];
        let drafted = [20, 21, 30, 31, 40];
        let continuing = [
            [0, 0],
            [0, 1],
            [0, 2],
            [2, 0],
            [2, 1],
            [2, 2],
            [4, 0],
            [4, 1],
            [-1, 0],
        ];
        let pass = chain(
            &device,
            &tokens,
            &chaining,
            &selected,
            &drafted,
            &continuing,
        );
        assert_eq!(
            pass.guesses,
            [7, CHAINED, 21, HEAD, 30, HEAD, ABSENT, 0, ABSENT, 0],
            "{backend:?}: guesses"
        );
        #[rustfmt::skip]
        let next_selected = [6,7,21,8,30,8,ABSENT,ABSENT,ABSENT];
        assert_eq!(
            pass.next_selected, next_selected,
            "{backend:?}: the queued pass's token rows"
        );
        #[rustfmt::skip]
        let next_guesses = [
            7, CHAINED, 21, HEAD, ABSENT, 0,
            30, HEAD, ABSENT, 0, ABSENT, 0,
            ABSENT, 0, ABSENT, 0,
            ABSENT, 0,
        ];
        assert_eq!(
            pass.next_guesses, next_guesses,
            "{backend:?}: the queued pass's front rows' kinds, each at row r - 1"
        );
    }
}
