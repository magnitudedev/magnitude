//! The CPU's executable form of a conversion recipe
//! (`registry::PacketRepackRecipe`): its bit routes and its values' source
//! fields compiled into byte moves, its computed values' postfix programs
//! (`seismic_lang::repack::PacketValues`) grouped by shape, as plain integer
//! records (no pointers, lookup tables by registered id), and the executor
//! over that form.
//!
//! A program reads some consecutive source packets and writes one output:
//! their packet forms ([`PacketForms`]), or wherever else a `destination`
//! map of [`RepackProgram::compile`] puts the packet forms' bits. Its input
//! is the source packets, then a slot per computed value; a slot per field a
//! value reads lies apart. It runs in three steps:
//!
//! 1. Field moves copy every field's source bits into its slot. A field is
//!    any part of an expression that only places source bits (a source
//!    field, shifted, or an OR of such with disjoint bits); a value that is
//!    one is routed from the source like a bit route, and has no slot.
//! 2. The values of each program shape are evaluated together, op by op
//!    over the slots of their fields, into their slots.
//! 3. Output moves move every output bit from its input bit: a bit route's
//!    source bit, or a value's bit.
//!
//! Moves ([`ByteMoves`]) are vector steps of [`BLOCK`] bytes: a span of
//! whole bytes consecutive on both sides is copied, and every other output
//! block is the OR of terms (zero of none), each picking bytes of one input
//! window and shifting and masking each. Moves that recur at fixed input
//! and output strides (across packets and rows) are executed as one
//! [`Repeat`].
//!
//! Inputs and outputs are segments, each addressed from its own base when
//! the program runs: the input's are the source packets of each of its rows
//! ([`SourceRows`]: a row's packets, or under a grid its codes and its
//! scales) and the value slots, the output's are the caller's (a
//! destination's planes). A program so reads its source and writes its
//! destination in place ([`RepackExecutor::run_into`]), or stages both in
//! its own buffers ([`RepackExecutor::run`]).

use seismic_lang::registry::{self, ExternalPacketLayout, RepresentationConversion};
use seismic_lang::repack::{slot, PacketBit, PacketValues, RepackOp, RepackShape, STACK};
use std::num::NonZeroU32;

/// Bytes of a vector step: an output block, a term's input window, a
/// span's least length.
pub const BLOCK: usize = 16;

/// Source bytes one execution of a program reads at least: an execution has
/// fixed costs (dispatching its moves and values), which a few packets
/// would not amortize. Measured (`repack_throughput`, M4 Max): fewer bytes
/// slow every conversion; twice as many speed most a little but slow `q8_0`
/// into `rows16`, whose moves are nearly all copies, by up to a quarter.
pub const EXECUTION_BYTES: usize = 4096;

/// Source bytes each thread converts at least. Measured (whole tensors of 64
/// KiB to 16 MiB of `q8_0`, `q4_k`, `iq4_xs` and `q3_k` packets into their
/// packet forms, M4 Max): a quarter or half of it speeds tensors of 1 MiB
/// (`q3_k` 730 to 270 µs at a quarter) but slows the fastest of 4 MiB
/// (`q8_0` 215 to 300 µs at a quarter, 245 µs at half); four times it slows
/// every tensor of 4 MiB or more (`q3_k` 1.0 to 3.0 ms at 4 MiB). A
/// scaled-codes placement of a progressive head runs every core at any of
/// these: a `q8_0` head of 32768 × 4096 (136 MiB), all its planes with the
/// radii mapped, takes 19.0 ms at it, 19.3 ms at half and 19.2 ms at four
/// times (best of 5, alternating, M4 Max).
const BYTES_PER_THREAD: usize = 1 << 20;

/// Threads converting `bytes` source bytes: every one the process may run
/// (`seismic_threads::share`), but none for fewer than [`BYTES_PER_THREAD`]
/// bytes of its own.
pub fn threads(bytes: usize) -> usize {
    seismic_threads::share()
        .get()
        .min(bytes.div_ceil(BYTES_PER_THREAD))
        .max(1)
}

/// `bytes` (at least [`BLOCK`]) bytes of input segment `input_segment` from
/// byte `input` copied to output segment `output_segment` from byte
/// `output`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ByteSpan {
    input_segment: u32,
    input: u32,
    output_segment: u32,
    output: u32,
    bytes: u32,
}

/// One input window's part of an output block: lane `l` takes byte
/// `input + indices[l]` of input segment `segment` (nothing for an index of
/// `0x80`), shifted left by `shifts[l]` (right when negative), under
/// `masks[l]`. The window is the [`BLOCK`] bytes from `input`.
/// `uniform_shift` is non-zero (`-7..=-1 | 1..=7`) when every active lane
/// shares one identical shift, enabling a single-instruction uniform shift
/// instead of per-lane variable-shift emulation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ByteTerm {
    segment: u32,
    input: u32,
    indices: [u8; BLOCK],
    shifts: [i8; BLOCK],
    masks: [u8; BLOCK],
    uniform_shift: i8,
}

/// The [`BLOCK`] bytes of output segment `segment` from byte `output`: the
/// OR of the terms from `terms` on, zero where none has bits; the first
/// `whole` take every lane's byte whole (no shift, every mask bit), the next
/// `masked` take bits unshifted, and the next `shifted` take bits shifted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ByteBlock {
    segment: u32,
    output: u32,
    terms: u32,
    whole: u32,
    masked: u32,
    shifted: u32,
}

/// How a term takes its lanes' bytes (a [`ByteBlock`]'s kinds of term).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Taking {
    Whole,
    Masked,
    Shifted,
}

/// How far a repetition moves its moves: by `input_segments` input
/// segments and `input` bytes, and `output_segments` output segments and
/// `output` bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Step {
    input_segments: u32,
    input: u32,
    output_segments: u32,
    output: u32,
}

impl Step {
    fn times(self, times: u32) -> Self {
        Self {
            input_segments: self.input_segments * times,
            input: self.input * times,
            output_segments: self.output_segments * times,
            output: self.output * times,
        }
    }

    /// Whether the step moves segments.
    fn segmented(self) -> bool {
        (self.input_segments, self.output_segments) != (0, 0)
    }
}

/// The moves `first..first + length` executed `count` times, the `i`-th
/// time moved `i` steps `step`, and all of that `outer` times, the `o`-th
/// time moved `o` steps `outer_step` (the repetitions of rows, say, of the
/// repetitions within a row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Repeat {
    first: u32,
    length: u32,
    count: u32,
    step: Step,
    outer: u32,
    outer_step: Step,
}

/// Where a repetition of moves starts: input and output segments and bytes
/// past the moves' own.
#[derive(Clone, Copy)]
struct Origin {
    input_segment: usize,
    input: usize,
    output_segment: usize,
    output: usize,
}

impl Origin {
    fn of(step: Step, times: usize) -> Self {
        Self {
            input_segment: step.input_segments as usize * times,
            input: step.input as usize * times,
            output_segment: step.output_segments as usize * times,
            output: step.output as usize * times,
        }
    }

    fn then(self, step: Step, times: usize) -> Self {
        let more = Self::of(step, times);
        Self {
            input_segment: self.input_segment + more.input_segment,
            input: self.input + more.input,
            output_segment: self.output_segment + more.output_segment,
            output: self.output + more.output,
        }
    }
}

/// Moves from segmented input into segmented output: every block, then
/// every span (whose bytes a block covering them leaves zero). A block lies
/// within its segment's whole blocks.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ByteMoves {
    spans: Vec<ByteSpan>,
    span_repeats: Vec<Repeat>,
    blocks: Vec<ByteBlock>,
    terms: Vec<ByteTerm>,
    block_repeats: Vec<Repeat>,
}

/// The `count` values of one shape. Value `v` is the low `bytes` (1, 2 or
/// 4) bytes of value slot bytes `values + v * bytes`; its field of op
/// `Field { prefix, width }` is field slot bytes
/// `fields + prefix * count + v * slot(width)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ValueGroup {
    shape: u32,
    count: u32,
    fields: u32,
    values: u32,
    bytes: u32,
}

/// Where a program's slots lie ([`RepackProgram::layout`]): the recipe's
/// computed values, its value groups (one per shape), each with the
/// computed values of its shape, which every packet holds one of each of
/// (the group's members, packet by packet), the bytes of its field slots
/// (whole blocks) and value slots, and the input bit the value slots start
/// at, past every row's source packets (its source rows').
struct SlotLayout<'a> {
    source_rows: SourceRows<'a>,
    values: PacketValues<'a>,
    groups: Vec<(ValueGroup, Vec<usize>)>,
    field_bytes: u32,
    value_bytes: u32,
    values_at: u32,
}

/// Values evaluated together, a lane each.
const LANES: usize = 64;
/// The longest period of moves one [`Repeat`] recurs.
const PERIOD: usize = 256;

/// The executable form of one recipe over `packets` consecutive source
/// packets of each of `rows` rows into segments of output (module docs).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RepackProgram {
    packet_bytes: u32,
    /// Source rows, and packets of each.
    rows: u32,
    packets: u32,
    /// Input bytes of a source row, and where each of its segments starts
    /// in them ([`SourceRows`]).
    row_bytes: u32,
    row_segments: Vec<u32>,
    /// Where each output segment starts in the output of a staged execution
    /// (the segments one after another), and that output's bytes.
    output_starts: Vec<u32>,
    output_bytes: u32,
    shapes: Vec<RepackShape>,
    ops: Vec<RepackOp>,
    groups: Vec<ValueGroup>,
    /// Bytes of the field slots (whole blocks) and of the value slots.
    field_bytes: u32,
    value_bytes: u32,
    /// Source bits into the field slots.
    fields: ByteMoves,
    /// Input bits into the output.
    output: ByteMoves,
}

/// The repeats covering `items`, a move each, in any order (they write
/// disjoint bytes): the items in order of their `shape` (a key equal for
/// moves equal but for where they move), a period of items recurs while
/// every item equals its first occurrence's moved by a multiple of one
/// [`Step`] (`step(first, later)`, `None` when no step makes them equal),
/// the period recurring most often taken; then a repeat recurs, in turn, as
/// later ones equal it moved by multiples of one step. `items` keeps one
/// period of each, which the repeats address.
fn repeats<T: Copy, K: Ord>(
    items: &mut Vec<T>,
    shape: impl Fn(&T) -> K,
    step: impl Fn(&T, &T) -> Option<Step>,
) -> Vec<Repeat> {
    let mut shaped = items
        .iter()
        .enumerate()
        .map(|(index, item)| (shape(item), index))
        .collect::<Vec<_>>();
    shaped.sort();
    *items = shaped.into_iter().map(|(_, index)| items[index]).collect();
    let count = items.len();
    let mut repeats: Vec<Repeat> = Vec::new();
    let mut first = 0;
    while first < count {
        let mut best = (1, 1, Step::default());
        for length in 1..=PERIOD.min((count - first) / 2) {
            let Some(once) = step(&items[first], &items[first + length]) else {
                continue;
            };
            let mut times = 1;
            while first + length * (times + 1) <= count
                && (0..length).all(|item| {
                    step(&items[first + item], &items[first + length * times + item])
                        == Some(once.times(times as u32))
                })
            {
                times += 1;
            }
            // The most repetitions, then the most moves: a short period
            // repeated many times before a long one repeated few.
            if times > 1 && (times, length * times) > (best.1, best.0 * best.1) {
                best = (length, times, once);
            }
        }
        let (length, times, once) = best;
        let repeat = Repeat {
            first: first as u32,
            length: length as u32,
            count: times as u32,
            step: once,
            outer: 1,
            outer_step: Step::default(),
        };
        first += length * times;
        // The repeat recurs as an earlier one's next outer time.
        let shape = |repeat: &Repeat| (repeat.length, repeat.count, repeat.step);
        let earlier = repeats.iter_mut().rev().find_map(|earlier| {
            if shape(earlier) != shape(&repeat) {
                return None;
            }
            let outer = (0..repeat.length as usize)
                .map(|item| {
                    step(
                        &items[earlier.first as usize + item],
                        &items[repeat.first as usize + item],
                    )
                })
                .reduce(|a, b| if a == b { a } else { None })
                .flatten()?;
            (earlier.outer == 1 || outer == earlier.outer_step.times(earlier.outer))
                .then_some((earlier, outer))
        });
        if let Some((earlier, outer)) = earlier {
            if earlier.outer == 1 {
                earlier.outer_step = outer;
            }
            earlier.outer += 1;
            continue;
        }
        repeats.push(repeat);
    }
    // One period of each repeat.
    let mut kept = Vec::new();
    for repeat in &mut repeats {
        let first = kept.len() as u32;
        kept.extend_from_slice(&items[repeat.first as usize..][..repeat.length as usize]);
        repeat.first = first;
    }
    *items = kept;
    repeats
}

/// The segment holding byte `byte` of a space whose segments start at
/// `starts` (the first at 0), and the byte within it.
fn segment(starts: &[u32], byte: u32) -> (u32, u32) {
    let segment = starts.partition_point(|start| *start <= byte) - 1;
    (segment as u32, byte - starts[segment])
}

/// ORs into `bytes` (`VECS` packed vectors, each holding `S::PACK` consecutive
/// 16-byte repetitions from `origin` moving `step` each), the bits `terms`
/// take as `taking`; `SEGMENTED` when the step moves segments.
///
/// # Safety
/// As [`ByteMoves::execute`]'s.
#[inline(always)]
unsafe fn take_packed<S: vector::Simd, const VECS: usize, const SEGMENTED: bool>(
    bytes: &mut [S::Vec; VECS],
    terms: &[ByteTerm],
    inputs: &[*const u8],
    origin: Origin,
    step: Step,
    taking: Taking,
) {
    let contiguous_in = !SEGMENTED && step.input as usize == BLOCK;
    for term in terms {
        // SAFETY: (all below) the term's window lies in its segment, every
        // operand holds a block, and the host has the features of `S`.
        let indices = unsafe { S::broadcast_16(term.indices.as_ptr()) };
        let masks = unsafe { S::broadcast_16(term.masks.as_ptr()) };
        let window = |origin: Origin| unsafe {
            inputs[term.segment as usize + origin.input_segment]
                .add(term.input as usize + origin.input)
        };
        let mut next = window(origin);
        let load_vec = |vec_idx: usize, next_ptr: &mut *const u8| -> S::Vec {
            if SEGMENTED {
                let mut ptrs = [std::ptr::null(); 4];
                for lane in 0..S::PACK {
                    ptrs[lane] = window(origin.then(step, vec_idx * S::PACK + lane));
                }
                unsafe { S::load_packed(&ptrs) }
            } else if contiguous_in {
                let ptr = *next_ptr;
                *next_ptr = ptr.wrapping_add(S::PACK * BLOCK);
                unsafe { S::load_contiguous(ptr) }
            } else {
                let mut ptrs = [std::ptr::null(); 4];
                for lane in 0..S::PACK {
                    ptrs[lane] = *next_ptr;
                    *next_ptr = (*next_ptr).wrapping_add(step.input as usize);
                }
                unsafe { S::load_packed(&ptrs) }
            }
        };
        match taking {
            Taking::Whole => {
                for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::or(*acc, picked) };
                }
            }
            Taking::Masked => {
                for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, picked, *acc) };
                }
            }
            Taking::Shifted => match term.uniform_shift {
                1 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_left::<1, 1>(picked), *acc) };
                },
                2 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_left::<2, 2>(picked), *acc) };
                },
                3 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_left::<3, 3>(picked), *acc) };
                },
                4 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_left::<4, 4>(picked), *acc) };
                },
                5 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_left::<5, 5>(picked), *acc) };
                },
                6 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_left::<6, 6>(picked), *acc) };
                },
                7 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_left::<7, 7>(picked), *acc) };
                },
                -1 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_right::<1, 1>(picked), *acc) };
                },
                -2 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_right::<2, 2>(picked), *acc) };
                },
                -3 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_right::<3, 3>(picked), *acc) };
                },
                -4 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_right::<4, 4>(picked), *acc) };
                },
                -5 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_right::<5, 5>(picked), *acc) };
                },
                -6 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_right::<6, 6>(picked), *acc) };
                },
                -7 => for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                    let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                    *acc = unsafe { S::select(masks, S::shift_right::<7, 7>(picked), *acc) };
                },
                _ => {
                    // Hoist per-lane shift factors ONCE per term outside the
                    // `for vec_idx in 0..VECS` loop.
                    let factors = unsafe { S::prepare_shift(term.shifts.as_ptr().cast()) };
                    for (vec_idx, acc) in bytes.iter_mut().enumerate() {
                        let picked = unsafe { S::pick(load_vec(vec_idx, &mut next), indices) };
                        let shifted = unsafe { S::shift_mixed(picked, factors) };
                        *acc = unsafe { S::select(masks, shifted, *acc) };
                    }
                }
            },
        }
    }
}

impl ByteMoves {
    /// The moves writing every output bit `output` whose input bit is
    /// `inputs[output]` and zero every other; `inputs` covers whole bytes.
    /// The input's and the output's segments start at the bytes
    /// `input_starts` and `output_starts`; every output segment is whole
    /// blocks (a program's outputs, which `RepackProgram::compile` asserts,
    /// and its field slots, which it ends at a block).
    fn of(inputs: &[Option<u32>], input_starts: &[u32], output_starts: &[u32]) -> Self {
        let bytes = inputs.len() / 8;
        let ends = output_starts[1..]
            .iter()
            .map(|end| *end as usize)
            .chain([bytes])
            .collect::<Vec<_>>();
        // The input byte an output byte copies whole.
        let whole = |byte: usize| {
            let first = inputs[byte * 8]?;
            (first % 8 == 0 && (1..8).all(|bit| inputs[byte * 8 + bit] == Some(first + bit as u32)))
                .then_some(first / 8)
        };
        // Maximal spans of whole bytes consecutive on both sides, each in one
        // segment of each; those of a block or more are copied.
        let mut spans = Vec::new();
        let mut copied = vec![false; bytes];
        let mut byte = 0;
        while byte < bytes {
            let Some(input) = whole(byte) else {
                byte += 1;
                continue;
            };
            let (input_segment, input_byte) = segment(input_starts, input);
            let (output_segment, output_byte) = segment(output_starts, byte as u32);
            let mut end = byte + 1;
            while end < bytes
                && whole(end) == Some(input + (end - byte) as u32)
                && segment(input_starts, input + (end - byte) as u32).0 == input_segment
                && segment(output_starts, end as u32).0 == output_segment
            {
                end += 1;
            }
            if end - byte >= BLOCK {
                spans.push(ByteSpan {
                    input_segment,
                    input: input_byte,
                    output_segment,
                    output: output_byte,
                    bytes: (end - byte) as u32,
                });
                copied[byte..end].fill(true);
            }
            byte = end;
        }
        // Every other output byte's bits by (input byte, lane, shift), as
        // terms: each lane of a term takes one input byte of its window.
        let mut blocks = Vec::new();
        let mut terms: Vec<ByteTerm> = Vec::new();
        for (output_segment, (start, end)) in output_starts.iter().zip(&ends).enumerate() {
            for block in (*start as usize..*end).step_by(BLOCK) {
                // Each kind's pieces into terms of that kind: a term taking
                // fewer kinds of piece costs fewer operations.
                let mut pieces = std::collections::BTreeMap::<_, u8>::new();
                for byte in block..(block + BLOCK).min(*end) {
                    if copied[byte] {
                        continue;
                    }
                    for bit in 0..8 {
                        if let Some(input) = inputs[byte * 8 + bit] {
                            let shift = bit as i8 - (input % 8) as i8;
                            let (input_segment, input) = segment(input_starts, input / 8);
                            *pieces
                                .entry((input_segment, input, byte - block, shift))
                                .or_default() |= 1 << bit;
                        }
                    }
                }
                // A block of no bits is written (zero) unless spans copy all
                // of it.
                if pieces.is_empty() && copied[block..(block + BLOCK).min(*end)].iter().all(|c| *c)
                {
                    continue;
                }
                let mut pieces = pieces
                    .into_iter()
                    .map(|((segment, input, lane, shift), mask)| {
                        let taking = match (shift, mask) {
                            (0, 0xff) => Taking::Whole,
                            (0, _) => Taking::Masked,
                            _ => Taking::Shifted,
                        };
                        (taking, segment, input, lane, shift, mask)
                    })
                    .collect::<Vec<_>>();
                pieces.sort();
                let first = terms.len();
                let mut kinds = Vec::new();
                for (taking, segment, input, lane, shift, mask) in pieces {
                    let index = (first..terms.len()).find(|index| {
                        let term = &terms[*index];
                        kinds[index - first] == taking
                            && term.segment == segment
                            && term.indices[lane] == 0x80
                            && input - term.input < BLOCK as u32
                    });
                    let index = index.unwrap_or_else(|| {
                        terms.push(ByteTerm {
                            segment,
                            input,
                            indices: [0x80; BLOCK],
                            shifts: [0; BLOCK],
                            masks: [0; BLOCK],
                            uniform_shift: 0,
                        });
                        kinds.push(taking);
                        terms.len() - 1
                    });
                    let term = &mut terms[index];
                    term.indices[lane] = (input - term.input) as u8;
                    term.shifts[lane] = shift;
                    term.masks[lane] = mask;
                }
                for (term, kind) in terms[first..].iter_mut().zip(&kinds) {
                    if *kind == Taking::Shifted {
                        let mut uniform: Option<i8> = None;
                        let mut mixed = false;
                        for lane in 0..BLOCK {
                            if term.indices[lane] != 0x80 {
                                let s = term.shifts[lane];
                                match uniform {
                                    None => uniform = Some(s),
                                    Some(prev) if prev == s => {}
                                    Some(_) => {
                                        mixed = true;
                                        break;
                                    }
                                }
                            }
                        }
                        term.uniform_shift = if mixed { 0 } else { uniform.unwrap_or(0) };
                    }
                }
                let of = |taking| kinds.iter().filter(|kind| **kind == taking).count() as u32;
                blocks.push(ByteBlock {
                    segment: output_segment as u32,
                    output: block as u32 - start,
                    terms: first as u32,
                    whole: of(Taking::Whole),
                    masked: of(Taking::Masked),
                    shifted: of(Taking::Shifted),
                });
            }
        }
        // A later move is an earlier one moved by a step whose segment
        // steps are not negative.
        let after = |first: u32, later: u32| later.checked_sub(first);
        let span_repeats = repeats(
            &mut spans,
            |span| span.bytes,
            |first, later| {
                (first.bytes == later.bytes)
                    .then(|| {
                        Some(Step {
                            input_segments: after(first.input_segment, later.input_segment)?,
                            input: after(first.input, later.input)?,
                            output_segments: after(first.output_segment, later.output_segment)?,
                            output: after(first.output, later.output)?,
                        })
                    })
                    .flatten()
            },
        );
        fn terms_of<'t>(terms: &'t [ByteTerm], block: &ByteBlock) -> &'t [ByteTerm] {
            &terms[block.terms as usize..][..(block.whole + block.masked + block.shifted) as usize]
        }
        // A block's shape: its kinds of term and its terms but for where
        // they read.
        let shape = |block: &ByteBlock| {
            let terms = terms_of(&terms, block);
            (
                (block.whole, block.masked, block.shifted),
                terms
                    .iter()
                    .map(|term| {
                        (
                            term.segment.wrapping_sub(terms[0].segment),
                            term.input.wrapping_sub(terms[0].input),
                            term.indices,
                            term.shifts,
                            term.masks,
                        )
                    })
                    .collect::<Vec<_>>(),
            )
        };
        let block_repeats = repeats(&mut blocks, shape, |first, later| {
            let kinds = |block: &ByteBlock| (block.whole, block.masked, block.shifted);
            let output = (
                after(first.segment, later.segment)?,
                after(first.output, later.output)?,
            );
            let (first_kinds, later_kinds) = (kinds(first), kinds(later));
            let (first, later) = (terms_of(&terms, first), terms_of(&terms, later));
            let input = match (first.first(), later.first()) {
                (Some(a), Some(b)) => (after(a.segment, b.segment)?, after(a.input, b.input)?),
                // Blocks of no terms read nothing.
                _ => (0, 0),
            };
            (first_kinds == later_kinds
                && first.iter().zip(later).all(|(a, b)| {
                    (after(a.segment, b.segment), after(a.input, b.input))
                        == (Some(input.0), Some(input.1))
                        && (a.indices, a.shifts, a.masks) == (b.indices, b.shifts, b.masks)
                }))
            .then_some(Step {
                input_segments: input.0,
                input: input.1,
                output_segments: output.0,
                output: output.1,
            })
        });
        // The terms of the blocks kept.
        let mut kept = Vec::new();
        for block in &mut blocks {
            let first = kept.len() as u32;
            kept.extend_from_slice(terms_of(&terms, block));
            block.terms = first;
        }
        let terms = kept;
        Self {
            spans,
            span_repeats,
            blocks,
            terms,
            block_repeats,
        }
    }

    /// Writes `count` repetitions of `blocks` from `origin`, moving `step`
    /// each: as many at a time as the registers of `S` hold, then by halves,
    /// falling back to narrower vector widths for small tails (`< S::PACK`).
    ///
    /// # Safety
    /// As [`execute`](Self::execute)'s.
    #[inline(always)]
    unsafe fn write_repeat<S: vector::Simd, const SEGMENTED: bool>(
        &self,
        blocks: &[ByteBlock],
        inputs: &[*const u8],
        outputs: &[*mut u8],
        origin: Origin,
        count: u32,
        step: Step,
    ) {
        let count = count as usize;
        let mut time = 0;
        let max_batch = S::MAX_VECS * S::PACK;
        // SAFETY: (all below) as this function's.
        while count - time >= max_batch {
            let origin = origin.then(step, time);
            unsafe {
                match S::MAX_VECS {
                    16 => self.write_blocks_packed::<S, 16, SEGMENTED>(blocks, inputs, outputs, origin, step),
                    8 => self.write_blocks_packed::<S, 8, SEGMENTED>(blocks, inputs, outputs, origin, step),
                    4 => self.write_blocks_packed::<S, 4, SEGMENTED>(blocks, inputs, outputs, origin, step),
                    2 => self.write_blocks_packed::<S, 2, SEGMENTED>(blocks, inputs, outputs, origin, step),
                    _ => self.write_blocks_packed::<S, 1, SEGMENTED>(blocks, inputs, outputs, origin, step),
                }
            };
            time += max_batch;
        }
        if S::MAX_VECS > 8 && count - time >= 8 * S::PACK {
            let origin = origin.then(step, time);
            unsafe { self.write_blocks_packed::<S, 8, SEGMENTED>(blocks, inputs, outputs, origin, step) };
            time += 8 * S::PACK;
        }
        if S::MAX_VECS > 4 && count - time >= 4 * S::PACK {
            let origin = origin.then(step, time);
            unsafe { self.write_blocks_packed::<S, 4, SEGMENTED>(blocks, inputs, outputs, origin, step) };
            time += 4 * S::PACK;
        }
        if S::MAX_VECS > 2 && count - time >= 2 * S::PACK {
            let origin = origin.then(step, time);
            unsafe { self.write_blocks_packed::<S, 2, SEGMENTED>(blocks, inputs, outputs, origin, step) };
            time += 2 * S::PACK;
        }
        if count - time >= S::PACK {
            let origin = origin.then(step, time);
            unsafe { self.write_blocks_packed::<S, 1, SEGMENTED>(blocks, inputs, outputs, origin, step) };
            time += S::PACK;
        }
        // Handle sub-`S::PACK` remainder (`1..S::PACK`) using narrower SIMD
        // widths inside the same `#[target_feature]` boundary.
        #[cfg(target_arch = "x86_64")]
        {
            if S::PACK > 2 && count - time >= 2 {
                let origin = origin.then(step, time);
                unsafe {
                    self.write_blocks_packed::<vector::Avx2, 1, SEGMENTED>(
                        blocks, inputs, outputs, origin, step,
                    )
                };
                time += 2;
            }
            if count > time {
                let origin = origin.then(step, time);
                unsafe {
                    self.write_blocks_packed::<vector::Ssse3, 1, SEGMENTED>(
                        blocks, inputs, outputs, origin, step,
                    )
                };
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            debug_assert_eq!(count, time, "NEON has PACK == 1");
        }
    }

    /// Writes `blocks` of `VECS * S::PACK` consecutive repetitions from
    /// `origin` moving `step` each; `SEGMENTED` when the step moves segments.
    ///
    /// # Safety
    /// As [`execute`](Self::execute)'s.
    #[inline(always)]
    unsafe fn write_blocks_packed<S: vector::Simd, const VECS: usize, const SEGMENTED: bool>(
        &self,
        blocks: &[ByteBlock],
        inputs: &[*const u8],
        outputs: &[*mut u8],
        origin: Origin,
        step: Step,
    ) {
        let contiguous_out = !SEGMENTED && step.output as usize == BLOCK;
        for block in blocks {
            let mut bytes = [unsafe { S::zero() }; VECS];
            let terms = &self.terms[block.terms as usize..];
            let (whole, terms) = terms.split_at(block.whole as usize);
            let (masked, terms) = terms.split_at(block.masked as usize);
            let shifted = &terms[..block.shifted as usize];
            // SAFETY: as this function's.
            unsafe {
                take_packed::<S, VECS, SEGMENTED>(&mut bytes, whole, inputs, origin, step, Taking::Whole);
                take_packed::<S, VECS, SEGMENTED>(&mut bytes, masked, inputs, origin, step, Taking::Masked);
                take_packed::<S, VECS, SEGMENTED>(&mut bytes, shifted, inputs, origin, step, Taking::Shifted);
            }
            // SAFETY: (all below) the block lies in its segment.
            let output = |origin: Origin| unsafe {
                outputs[block.segment as usize + origin.output_segment]
                    .add(block.output as usize + origin.output)
            };
            let mut next = output(origin);
            for (vec_idx, vec_bytes) in bytes.into_iter().enumerate() {
                if SEGMENTED {
                    let mut ptrs = [std::ptr::null_mut(); 4];
                    for lane in 0..S::PACK {
                        ptrs[lane] = output(origin.then(step, vec_idx * S::PACK + lane));
                    }
                    unsafe { S::store_packed(&ptrs, vec_bytes) };
                } else if contiguous_out {
                    let ptr = next;
                    next = ptr.wrapping_add(S::PACK * BLOCK);
                    unsafe { S::store_contiguous(ptr, vec_bytes) };
                } else {
                    let mut ptrs = [std::ptr::null_mut(); 4];
                    for lane in 0..S::PACK {
                        ptrs[lane] = next;
                        next = next.wrapping_add(step.output as usize);
                    }
                    unsafe { S::store_packed(&ptrs, vec_bytes) };
                }
            }
        }
    }

    /// Writes the output segments at `outputs` from the input segments at
    /// `inputs`.
    ///
    /// # Safety
    /// Each input segment's bytes the moves read, and [`BLOCK`] bytes past
    /// them, are readable at its base; each output segment's bytes the moves
    /// write are writable at its base; the host has the features of `S`.
    #[inline(always)]
    unsafe fn execute<S: vector::Simd>(&self, inputs: &[*const u8], outputs: &[*mut u8]) {
        for repeat in &self.block_repeats {
            let blocks = &self.blocks[repeat.first as usize..][..repeat.length as usize];
            for outer in 0..repeat.outer as usize {
                let origin = Origin::of(repeat.outer_step, outer);
                // SAFETY: as this function's.
                unsafe {
                    if repeat.step.segmented() {
                        self.write_repeat::<S, true>(
                            blocks,
                            inputs,
                            outputs,
                            origin,
                            repeat.count,
                            repeat.step,
                        )
                    } else {
                        self.write_repeat::<S, false>(
                            blocks,
                            inputs,
                            outputs,
                            origin,
                            repeat.count,
                            repeat.step,
                        )
                    }
                }
            }
        }
        for repeat in &self.span_repeats {
            let spans = &self.spans[repeat.first as usize..][..repeat.length as usize];
            for outer in 0..repeat.outer as usize {
                let origin = Origin::of(repeat.outer_step, outer);
                for span in spans {
                    let (count, step) = (repeat.count as usize, repeat.step);
                    // SAFETY: as this function's.
                    unsafe {
                        // A span of up to four blocks is copied by as many
                        // loads and stores, unrolled.
                        match span.bytes.div_ceil(BLOCK as u32) {
                            1 => copy_spans::<S, 1>(span, inputs, outputs, origin, count, step),
                            2 => copy_spans::<S, 2>(span, inputs, outputs, origin, count, step),
                            3 => copy_spans::<S, 3>(span, inputs, outputs, origin, count, step),
                            4 => copy_spans::<S, 4>(span, inputs, outputs, origin, count, step),
                            _ => copy_spans::<S, 0>(span, inputs, outputs, origin, count, step),
                        }
                    }
                }
            }
        }
    }
}

/// Copies `count` repetitions of `span` from `origin`, moving `step` each,
/// as [`copy_span`] copies `BLOCKS` blocks.
///
/// # Safety
/// As [`ByteMoves::execute`]'s.
#[inline(always)]
unsafe fn copy_spans<S: vector::Simd, const BLOCKS: usize>(
    span: &ByteSpan,
    inputs: &[*const u8],
    outputs: &[*mut u8],
    origin: Origin,
    count: usize,
    step: Step,
) {
    let bytes = span.bytes as usize;
    // SAFETY: (all below) every repetition's bytes lie in its segments.
    unsafe {
        if step.segmented() {
            for time in 0..count {
                let (input, output) = span_at(span, inputs, outputs, origin.then(step, time));
                copy_span::<S, BLOCKS>(input, output, bytes);
            }
        } else {
            let (mut input, mut output) = span_at(span, inputs, outputs, origin);
            for _ in 0..count {
                copy_span::<S, BLOCKS>(input, output, bytes);
                // As `take`'s next window.
                input = input.wrapping_add(step.input as usize);
                output = output.wrapping_add(step.output as usize);
            }
        }
    }
}

/// The first input and output byte of `span` moved to `origin`.
///
/// # Safety
/// The span's bytes lie in its segments.
#[inline(always)]
unsafe fn span_at(
    span: &ByteSpan,
    inputs: &[*const u8],
    outputs: &[*mut u8],
    origin: Origin,
) -> (*const u8, *mut u8) {
    unsafe {
        (
            inputs[span.input_segment as usize + origin.input_segment]
                .add(span.input as usize + origin.input),
            outputs[span.output_segment as usize + origin.output_segment]
                .add(span.output as usize + origin.output),
        )
    }
}

/// Copies the `bytes` (at least [`BLOCK`]) bytes at `input` to `output`:
/// as `BLOCKS` blocks, the last ending at the span's end, when `bytes` takes
/// that many; any length wide-vectorized when `BLOCKS` is 0.
///
/// # Safety
/// The bytes are readable at `input` and writable at `output`; the host has
/// the features of `S`.
#[inline(always)]
unsafe fn copy_span<S: vector::Simd, const BLOCKS: usize>(
    input: *const u8,
    output: *mut u8,
    bytes: usize,
) {
    let last = bytes - BLOCK;
    // SAFETY: (all below) every block lies in the span.
    unsafe {
        if BLOCKS > 0 {
            if S::PACK >= 4 && BLOCKS == 4 && bytes == 4 * BLOCK {
                S::store_contiguous(output, S::load_contiguous(input));
                return;
            }
            if S::PACK >= 2 && BLOCKS == 2 && bytes == 2 * BLOCK {
                S::store_32(output, S::load_32(input));
                return;
            }
            let at = |block: usize| {
                if block + 1 == BLOCKS {
                    last
                } else {
                    block * BLOCK
                }
            };
            let blocks: [S::Block16; BLOCKS] =
                std::array::from_fn(|block| S::load_16(input.add(at(block))));
            for (block, bytes) in blocks.into_iter().enumerate() {
                S::store_16(output.add(at(block)), bytes);
            }
            return;
        }
        let wide = S::PACK * BLOCK;
        let mut at = 0;
        while at + 4 * wide <= bytes {
            let b0 = S::load_contiguous(input.add(at));
            let b1 = S::load_contiguous(input.add(at + wide));
            let b2 = S::load_contiguous(input.add(at + 2 * wide));
            let b3 = S::load_contiguous(input.add(at + 3 * wide));
            S::store_contiguous(output.add(at), b0);
            S::store_contiguous(output.add(at + wide), b1);
            S::store_contiguous(output.add(at + 2 * wide), b2);
            S::store_contiguous(output.add(at + 3 * wide), b3);
            at += 4 * wide;
        }
        while at + wide <= bytes {
            S::store_contiguous(output.add(at), S::load_contiguous(input.add(at)));
            at += wide;
        }
        while at < last {
            S::store_16(output.add(at), S::load_16(input.add(at)));
            at += BLOCK;
        }
        if at < bytes {
            S::store_16(output.add(last), S::load_16(input.add(last)));
        }
    }
}

/// The vector operations of the executor, parameterized by SIMD backend `S`:
/// NEON on aarch64, and runtime-dispatched SSSE3 / AVX2+F16C / AVX-512BW on
/// x86-64.
mod vector {
    use super::CHUNK;

    /// Vector backend for [`super::ByteMoves`] and value evaluation.
    /// Each `Self::Vec` packs `Self::PACK` independent 16-byte blocks.
    pub trait Simd: Copy {
        type Vec: Copy;
        type Block16: Copy;
        type Block32: Copy;
        type ShiftFactors: Copy;

        /// Number of 16-byte blocks packed into one `Self::Vec` (1, 2, or 4).
        const PACK: usize;
        /// Maximum simultaneous `Self::Vec` accumulators in `write_blocks_packed`.
        const MAX_VECS: usize;

        unsafe fn zero() -> Self::Vec;
        unsafe fn load_16(at: *const u8) -> Self::Block16;
        unsafe fn store_16(at: *mut u8, v: Self::Block16);
        unsafe fn load_32(at: *const u8) -> Self::Block32;
        unsafe fn store_32(at: *mut u8, v: Self::Block32);
        unsafe fn load_contiguous(at: *const u8) -> Self::Vec;
        unsafe fn store_contiguous(at: *mut u8, v: Self::Vec);
        unsafe fn broadcast_16(at: *const u8) -> Self::Vec;
        unsafe fn load_packed(ptrs: &[*const u8; 4]) -> Self::Vec;
        unsafe fn store_packed(ptrs: &[*mut u8; 4], v: Self::Vec);
        unsafe fn or(a: Self::Vec, b: Self::Vec) -> Self::Vec;
        unsafe fn select(mask: Self::Vec, a: Self::Vec, b: Self::Vec) -> Self::Vec;
        unsafe fn pick(table: Self::Vec, indices: Self::Vec) -> Self::Vec;
        unsafe fn shift_left<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec;
        unsafe fn shift_right<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec;
        unsafe fn prepare_shift(shifts: *const u8) -> Self::ShiftFactors;
        unsafe fn shift_mixed(bytes: Self::Vec, factors: Self::ShiftFactors) -> Self::Vec;
        /// 16-byte table lookup on one 16-byte block (used by `evaluate_bytes`).
        unsafe fn pick_16(table: Self::Block16, indices: Self::Block16) -> Self::Block16;
        /// Widen a `CHUNK` (16) of binary16 words in place to binary32 bits.
        unsafe fn widen_halves_chunk(chunk: &mut [u32; CHUNK]);
        /// Scale a `CHUNK` (16) of binary32 bits in place by `factor`.
        unsafe fn scale_f32_chunk(chunk: &mut [u32; CHUNK], factor: f32);
    }

    #[cfg(target_arch = "aarch64")]
    pub use neon::Neon;
    #[cfg(target_arch = "x86_64")]
    pub use x86::{Avx2, Avx512, Ssse3};

    #[cfg(test)]
    pub fn widen_halves(halves: &mut [u32; 4]) {
        let mut chunk = [0u32; CHUNK];
        chunk[..4].copy_from_slice(halves);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            Neon::widen_halves_chunk(&mut chunk);
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            Ssse3::widen_halves_chunk(&mut chunk);
        }
        halves.copy_from_slice(&chunk[..4]);
    }

    #[cfg(target_arch = "aarch64")]
    mod neon {
        use super::{Simd, CHUNK};
        use std::arch::aarch64::*;

        #[derive(Clone, Copy)]
        pub struct Neon;

        impl Simd for Neon {
            type Vec = uint8x16_t;
            type Block16 = uint8x16_t;
            type Block32 = (uint8x16_t, uint8x16_t);
            type ShiftFactors = int8x16_t;

            const PACK: usize = 1;
            const MAX_VECS: usize = 16;

            #[inline(always)]
            unsafe fn zero() -> Self::Vec {
                unsafe { vdupq_n_u8(0) }
            }
            #[inline(always)]
            unsafe fn load_16(at: *const u8) -> Self::Block16 {
                unsafe { vld1q_u8(at) }
            }
            #[inline(always)]
            unsafe fn store_16(at: *mut u8, v: Self::Block16) {
                unsafe { vst1q_u8(at, v) }
            }
            #[inline(always)]
            unsafe fn load_32(at: *const u8) -> Self::Block32 {
                unsafe { (vld1q_u8(at), vld1q_u8(at.add(16))) }
            }
            #[inline(always)]
            unsafe fn store_32(at: *mut u8, v: Self::Block32) {
                unsafe {
                    vst1q_u8(at, v.0);
                    vst1q_u8(at.add(16), v.1);
                }
            }
            #[inline(always)]
            unsafe fn load_contiguous(at: *const u8) -> Self::Vec {
                unsafe { vld1q_u8(at) }
            }
            #[inline(always)]
            unsafe fn store_contiguous(at: *mut u8, v: Self::Vec) {
                unsafe { vst1q_u8(at, v) }
            }
            #[inline(always)]
            unsafe fn broadcast_16(at: *const u8) -> Self::Vec {
                unsafe { vld1q_u8(at) }
            }
            #[inline(always)]
            unsafe fn load_packed(ptrs: &[*const u8; 4]) -> Self::Vec {
                unsafe { vld1q_u8(ptrs[0]) }
            }
            #[inline(always)]
            unsafe fn store_packed(ptrs: &[*mut u8; 4], v: Self::Vec) {
                unsafe { vst1q_u8(ptrs[0], v) }
            }
            #[inline(always)]
            unsafe fn or(a: Self::Vec, b: Self::Vec) -> Self::Vec {
                unsafe { vorrq_u8(a, b) }
            }
            #[inline(always)]
            unsafe fn select(mask: Self::Vec, a: Self::Vec, b: Self::Vec) -> Self::Vec {
                unsafe { vbslq_u8(mask, a, b) }
            }
            #[inline(always)]
            unsafe fn pick(table: Self::Vec, indices: Self::Vec) -> Self::Vec {
                unsafe { vqtbl1q_u8(table, indices) }
            }
            #[inline(always)]
            unsafe fn shift_left<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec {
                unsafe { vshlq_n_u8::<S_I32>(bytes) }
            }
            #[inline(always)]
            unsafe fn shift_right<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec {
                unsafe { vshrq_n_u8::<S_I32>(bytes) }
            }
            #[inline(always)]
            unsafe fn prepare_shift(shifts: *const u8) -> Self::ShiftFactors {
                unsafe { vreinterpretq_s8_u8(vld1q_u8(shifts)) }
            }
            #[inline(always)]
            unsafe fn shift_mixed(bytes: Self::Vec, factors: Self::ShiftFactors) -> Self::Vec {
                unsafe { vshlq_u8(bytes, factors) }
            }
            #[inline(always)]
            unsafe fn pick_16(table: Self::Block16, indices: Self::Block16) -> Self::Block16 {
                unsafe { vqtbl1q_u8(table, indices) }
            }
            #[inline(always)]
            unsafe fn widen_halves_chunk(chunk: &mut [u32; CHUNK]) {
                for halves in chunk.as_chunks_mut::<4>().0 {
                    unsafe {
                        let words = vld1q_u32(halves.as_ptr());
                        let magnitude = vshlq_n_u32::<13>(vandq_u32(words, vdupq_n_u32(0x7fff)));
                        let exponent = vandq_u32(magnitude, vdupq_n_u32(0x0f80_0000));
                        let normal = vaddq_u32(magnitude, vdupq_n_u32(0x3800_0000));
                        let special = vaddq_u32(normal, vdupq_n_u32(0x3800_0000));
                        let subnormal = vreinterpretq_u32_f32(vsubq_f32(
                            vreinterpretq_f32_u32(vaddq_u32(normal, vdupq_n_u32(0x0080_0000))),
                            vreinterpretq_f32_u32(vdupq_n_u32(0x3880_0000)),
                        ));
                        let bits = vbslq_u32(
                            vceqq_u32(exponent, vdupq_n_u32(0x0f80_0000)),
                            special,
                            vbslq_u32(vceqzq_u32(exponent), subnormal, normal),
                        );
                        let sign = vshlq_n_u32::<16>(vandq_u32(words, vdupq_n_u32(0x8000)));
                        vst1q_u32(halves.as_mut_ptr(), vorrq_u32(bits, sign));
                    }
                }
            }
            #[inline(always)]
            unsafe fn scale_f32_chunk(chunk: &mut [u32; CHUNK], factor: f32) {
                unsafe {
                    let f = vdupq_n_f32(factor);
                    for words in chunk.as_chunks_mut::<4>().0 {
                        let v = vld1q_f32(words.as_ptr().cast());
                        vst1q_f32(words.as_mut_ptr().cast(), vmulq_f32(v, f));
                    }
                }
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    mod x86 {
        use super::{Simd, CHUNK};
        use std::arch::x86_64::*;

        #[derive(Clone, Copy)]
        pub struct Ssse3;

        impl Simd for Ssse3 {
            type Vec = __m128i;
            type Block16 = __m128i;
            type Block32 = (__m128i, __m128i);
            type ShiftFactors = (__m128i, __m128i);

            const PACK: usize = 1;
            const MAX_VECS: usize = 8;

            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn zero() -> Self::Vec {
                _mm_setzero_si128()
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn load_16(at: *const u8) -> Self::Block16 {
                unsafe { _mm_loadu_si128(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn store_16(at: *mut u8, v: Self::Block16) {
                unsafe { _mm_storeu_si128(at.cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn load_32(at: *const u8) -> Self::Block32 {
                unsafe { (_mm_loadu_si128(at.cast()), _mm_loadu_si128(at.add(16).cast())) }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn store_32(at: *mut u8, v: Self::Block32) {
                unsafe {
                    _mm_storeu_si128(at.cast(), v.0);
                    _mm_storeu_si128(at.add(16).cast(), v.1);
                }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn load_contiguous(at: *const u8) -> Self::Vec {
                unsafe { _mm_loadu_si128(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn store_contiguous(at: *mut u8, v: Self::Vec) {
                unsafe { _mm_storeu_si128(at.cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn broadcast_16(at: *const u8) -> Self::Vec {
                unsafe { _mm_loadu_si128(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn load_packed(ptrs: &[*const u8; 4]) -> Self::Vec {
                unsafe { _mm_loadu_si128(ptrs[0].cast()) }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn store_packed(ptrs: &[*mut u8; 4], v: Self::Vec) {
                unsafe { _mm_storeu_si128(ptrs[0].cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn or(a: Self::Vec, b: Self::Vec) -> Self::Vec {
                _mm_or_si128(a, b)
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn select(mask: Self::Vec, a: Self::Vec, b: Self::Vec) -> Self::Vec {
                _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b))
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn pick(table: Self::Vec, indices: Self::Vec) -> Self::Vec {
                _mm_shuffle_epi8(table, indices)
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn shift_left<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec {
                // Caller masks with `ByteTerm::masks` where every active lane
                // has `bit >= S_I32`, so cross-byte bleed in bits `0..S_I32` is masked.
                _mm_slli_epi16::<S_I32>(bytes)
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn shift_right<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec {
                // Caller masks with `ByteTerm::masks` where every active lane
                // has `bit < 8 - S_I32`, so cross-byte bleed in bits `8-S_I32..8` is masked.
                _mm_srli_epi16::<S_I32>(bytes)
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn prepare_shift(shifts: *const u8) -> Self::ShiftFactors {
                let shifts = unsafe { _mm_loadu_si128(shifts.cast()) };
                let t = _mm_add_epi8(shifts, _mm_set1_epi8(8));
                let low = _mm_shuffle_epi8(
                    _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, -128, 0, 0, 0, 0, 0, 0, 0, 0),
                    t,
                );
                let high = _mm_shuffle_epi8(
                    _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8, 16, 32, 64, -128),
                    t,
                );
                let even_bytes = _mm_set1_epi16(0x00ff);
                let even_factor =
                    _mm_or_si128(_mm_and_si128(low, even_bytes), _mm_slli_epi16::<8>(high));
                let odd_factor =
                    _mm_or_si128(_mm_srli_epi16::<8>(low), _mm_andnot_si128(even_bytes, high));
                (even_factor, odd_factor)
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn shift_mixed(
                bytes: Self::Vec,
                (even_factor, odd_factor): Self::ShiftFactors,
            ) -> Self::Vec {
                let even_bytes = _mm_set1_epi16(0x00ff);
                let even = _mm_srli_epi16::<8>(_mm_mullo_epi16(
                    _mm_and_si128(bytes, even_bytes),
                    even_factor,
                ));
                let odd = _mm_andnot_si128(
                    even_bytes,
                    _mm_mullo_epi16(_mm_srli_epi16::<8>(bytes), odd_factor),
                );
                _mm_or_si128(even, odd)
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn pick_16(table: Self::Block16, indices: Self::Block16) -> Self::Block16 {
                _mm_shuffle_epi8(table, indices)
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn widen_halves_chunk(chunk: &mut [u32; CHUNK]) {
                let word = |bits: u32| _mm_set1_epi32(bits as i32);
                for halves in chunk.as_chunks_mut::<4>().0 {
                    let words = unsafe { _mm_loadu_si128(halves.as_ptr().cast()) };
                    let magnitude = _mm_slli_epi32::<13>(_mm_and_si128(words, word(0x7fff)));
                    let exponent = _mm_and_si128(magnitude, word(0x0f80_0000));
                    let normal = _mm_add_epi32(magnitude, word(0x3800_0000));
                    let special = _mm_add_epi32(normal, word(0x3800_0000));
                    let subnormal = _mm_castps_si128(_mm_sub_ps(
                        _mm_castsi128_ps(_mm_add_epi32(normal, word(0x0080_0000))),
                        _mm_castsi128_ps(word(0x3880_0000)),
                    ));
                    let bits = Self::select(
                        _mm_cmpeq_epi32(exponent, word(0x0f80_0000)),
                        special,
                        Self::select(
                            _mm_cmpeq_epi32(exponent, _mm_setzero_si128()),
                            subnormal,
                            normal,
                        ),
                    );
                    let sign = _mm_slli_epi32::<16>(_mm_and_si128(words, word(0x8000)));
                    unsafe {
                        _mm_storeu_si128(halves.as_mut_ptr().cast(), _mm_or_si128(bits, sign));
                    }
                }
            }
            #[inline]
            #[target_feature(enable = "ssse3")]
            unsafe fn scale_f32_chunk(chunk: &mut [u32; CHUNK], factor: f32) {
                let f = _mm_set1_ps(factor);
                for words in chunk.as_chunks_mut::<4>().0 {
                    let v = unsafe { _mm_loadu_ps(words.as_ptr().cast()) };
                    unsafe { _mm_storeu_ps(words.as_mut_ptr().cast(), _mm_mul_ps(v, f)) };
                }
            }
        }

        /// 256-bit AVX2 + F16C backend: packs 2× 16-byte blocks per `__m256i`.
        #[derive(Clone, Copy)]
        pub struct Avx2;

        impl Simd for Avx2 {
            type Vec = __m256i;
            type Block16 = __m128i;
            type Block32 = __m256i;
            type ShiftFactors = (__m256i, __m256i);

            const PACK: usize = 2;
            const MAX_VECS: usize = 4;

            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn zero() -> Self::Vec {
                _mm256_setzero_si256()
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn load_16(at: *const u8) -> Self::Block16 {
                unsafe { _mm_loadu_si128(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn store_16(at: *mut u8, v: Self::Block16) {
                unsafe { _mm_storeu_si128(at.cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn load_32(at: *const u8) -> Self::Block32 {
                unsafe { _mm256_loadu_si256(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn store_32(at: *mut u8, v: Self::Block32) {
                unsafe { _mm256_storeu_si256(at.cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn load_contiguous(at: *const u8) -> Self::Vec {
                unsafe { _mm256_loadu_si256(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn store_contiguous(at: *mut u8, v: Self::Vec) {
                unsafe { _mm256_storeu_si256(at.cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn broadcast_16(at: *const u8) -> Self::Vec {
                unsafe { _mm256_broadcastsi128_si256(_mm_loadu_si128(at.cast())) }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn load_packed(ptrs: &[*const u8; 4]) -> Self::Vec {
                unsafe {
                    let lo = _mm_loadu_si128(ptrs[0].cast());
                    let hi = _mm_loadu_si128(ptrs[1].cast());
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi)
                }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn store_packed(ptrs: &[*mut u8; 4], v: Self::Vec) {
                unsafe {
                    _mm_storeu_si128(ptrs[0].cast(), _mm256_castsi256_si128(v));
                    _mm_storeu_si128(ptrs[1].cast(), _mm256_extracti128_si256::<1>(v));
                }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn or(a: Self::Vec, b: Self::Vec) -> Self::Vec {
                _mm256_or_si256(a, b)
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn select(mask: Self::Vec, a: Self::Vec, b: Self::Vec) -> Self::Vec {
                _mm256_or_si256(_mm256_and_si256(mask, a), _mm256_andnot_si256(mask, b))
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn pick(table: Self::Vec, indices: Self::Vec) -> Self::Vec {
                _mm256_shuffle_epi8(table, indices)
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn shift_left<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec {
                _mm256_slli_epi16::<S_I32>(bytes)
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn shift_right<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec {
                _mm256_srli_epi16::<S_I32>(bytes)
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn prepare_shift(shifts: *const u8) -> Self::ShiftFactors {
                let (even_128, odd_128) = unsafe { Ssse3::prepare_shift(shifts) };
                (
                    _mm256_broadcastsi128_si256(even_128),
                    _mm256_broadcastsi128_si256(odd_128),
                )
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn shift_mixed(
                bytes: Self::Vec,
                (even_factor, odd_factor): Self::ShiftFactors,
            ) -> Self::Vec {
                let even_bytes = _mm256_set1_epi16(0x00ff);
                let even = _mm256_srli_epi16::<8>(_mm256_mullo_epi16(
                    _mm256_and_si256(bytes, even_bytes),
                    even_factor,
                ));
                let odd = _mm256_andnot_si256(
                    even_bytes,
                    _mm256_mullo_epi16(_mm256_srli_epi16::<8>(bytes), odd_factor),
                );
                _mm256_or_si256(even, odd)
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn pick_16(table: Self::Block16, indices: Self::Block16) -> Self::Block16 {
                _mm_shuffle_epi8(table, indices)
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn widen_halves_chunk(chunk: &mut [u32; CHUNK]) {
                // Pack 8× low-16-bit half-floats into 128-bit and convert in 1 F16C instruction.
                let mask16 = _mm256_set1_epi32(0xffff);
                for group in chunk.as_chunks_mut::<8>().0 {
                    let lo4 = unsafe { _mm_loadu_si128(group.as_ptr().cast()) };
                    let hi4 = unsafe { _mm_loadu_si128(group.as_ptr().add(4).cast()) };
                    let v8 = _mm256_and_si256(
                        _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo4), hi4),
                        mask16,
                    );
                    let packed = _mm_packus_epi32(
                        _mm256_castsi256_si128(v8),
                        _mm256_extracti128_si256::<1>(v8),
                    );
                    let f32s = _mm256_cvtph_ps(packed);
                    unsafe { _mm256_storeu_ps(group.as_mut_ptr().cast(), f32s) };
                }
            }
            #[inline]
            #[target_feature(enable = "avx2,f16c")]
            unsafe fn scale_f32_chunk(chunk: &mut [u32; CHUNK], factor: f32) {
                let f = _mm256_set1_ps(factor);
                for group in chunk.as_chunks_mut::<8>().0 {
                    let v = unsafe { _mm256_loadu_ps(group.as_ptr().cast()) };
                    unsafe { _mm256_storeu_ps(group.as_mut_ptr().cast(), _mm256_mul_ps(v, f)) };
                }
            }
        }

        /// 512-bit AVX-512BW + AVX-512VL + F16C backend: packs 4× 16-byte
        /// blocks per `__m512i`, fusing `select` into 1× `vpternlogd`.
        #[derive(Clone, Copy)]
        pub struct Avx512;

        impl Simd for Avx512 {
            type Vec = __m512i;
            type Block16 = __m128i;
            type Block32 = __m256i;
            type ShiftFactors = (__m512i, __m512i);

            const PACK: usize = 4;
            const MAX_VECS: usize = 4;

            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn zero() -> Self::Vec {
                _mm512_setzero_si512()
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn load_16(at: *const u8) -> Self::Block16 {
                unsafe { _mm_loadu_si128(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn store_16(at: *mut u8, v: Self::Block16) {
                unsafe { _mm_storeu_si128(at.cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn load_32(at: *const u8) -> Self::Block32 {
                unsafe { _mm256_loadu_si256(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn store_32(at: *mut u8, v: Self::Block32) {
                unsafe { _mm256_storeu_si256(at.cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn load_contiguous(at: *const u8) -> Self::Vec {
                unsafe { _mm512_loadu_si512(at.cast()) }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn store_contiguous(at: *mut u8, v: Self::Vec) {
                unsafe { _mm512_storeu_si512(at.cast(), v) }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn broadcast_16(at: *const u8) -> Self::Vec {
                unsafe { _mm512_broadcast_i32x4(_mm_loadu_si128(at.cast())) }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn load_packed(ptrs: &[*const u8; 4]) -> Self::Vec {
                unsafe {
                    let b0 = _mm_loadu_si128(ptrs[0].cast());
                    let b1 = _mm_loadu_si128(ptrs[1].cast());
                    let b2 = _mm_loadu_si128(ptrs[2].cast());
                    let b3 = _mm_loadu_si128(ptrs[3].cast());
                    let lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b0), b1);
                    let hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(b2), b3);
                    _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
                }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn store_packed(ptrs: &[*mut u8; 4], v: Self::Vec) {
                unsafe {
                    let lo = _mm512_castsi512_si256(v);
                    let hi = _mm512_extracti64x4_epi64::<1>(v);
                    _mm_storeu_si128(ptrs[0].cast(), _mm256_castsi256_si128(lo));
                    _mm_storeu_si128(ptrs[1].cast(), _mm256_extracti128_si256::<1>(lo));
                    _mm_storeu_si128(ptrs[2].cast(), _mm256_castsi256_si128(hi));
                    _mm_storeu_si128(ptrs[3].cast(), _mm256_extracti128_si256::<1>(hi));
                }
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn or(a: Self::Vec, b: Self::Vec) -> Self::Vec {
                _mm512_or_si512(a, b)
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn select(mask: Self::Vec, a: Self::Vec, b: Self::Vec) -> Self::Vec {
                // `0xCA` = (A & B) | (~A & C) with A=mask, B=a, C=b in 1 instruction (`vpternlogd`).
                _mm512_ternarylogic_epi32::<0xCA>(mask, a, b)
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn pick(table: Self::Vec, indices: Self::Vec) -> Self::Vec {
                _mm512_shuffle_epi8(table, indices)
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn shift_left<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec {
                _mm512_slli_epi16::<S_U32>(bytes)
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn shift_right<const S_I32: i32, const S_U32: u32>(bytes: Self::Vec) -> Self::Vec {
                _mm512_srli_epi16::<S_U32>(bytes)
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn prepare_shift(shifts: *const u8) -> Self::ShiftFactors {
                let (even_128, odd_128) = unsafe { Ssse3::prepare_shift(shifts) };
                (
                    _mm512_broadcast_i32x4(even_128),
                    _mm512_broadcast_i32x4(odd_128),
                )
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn shift_mixed(
                bytes: Self::Vec,
                (even_factor, odd_factor): Self::ShiftFactors,
            ) -> Self::Vec {
                let even_bytes = _mm512_set1_epi16(0x00ff);
                let even = _mm512_srli_epi16::<8>(_mm512_mullo_epi16(
                    _mm512_and_si512(bytes, even_bytes),
                    even_factor,
                ));
                let odd = _mm512_andnot_si512(
                    even_bytes,
                    _mm512_mullo_epi16(_mm512_srli_epi16::<8>(bytes), odd_factor),
                );
                _mm512_or_si512(even, odd)
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn pick_16(table: Self::Block16, indices: Self::Block16) -> Self::Block16 {
                _mm_shuffle_epi8(table, indices)
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn widen_halves_chunk(chunk: &mut [u32; CHUNK]) {
                let v16 = unsafe { _mm512_loadu_si512(chunk.as_ptr().cast()) };
                let packed16 = _mm512_cvtepi32_epi16(v16);
                let f32s = _mm512_cvtph_ps(packed16);
                unsafe { _mm512_storeu_ps(chunk.as_mut_ptr().cast(), f32s) };
            }
            #[inline]
            #[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
            unsafe fn scale_f32_chunk(chunk: &mut [u32; CHUNK], factor: f32) {
                let f = _mm512_set1_ps(factor);
                let v = unsafe { _mm512_loadu_ps(chunk.as_ptr().cast()) };
                unsafe { _mm512_storeu_ps(chunk.as_mut_ptr().cast(), _mm512_mul_ps(v, f)) };
            }
        }
    }
}

/// A program's source rows as its input lays them: each the bytes of a
/// matrix of that one row of `packets` packets, which the registry
/// addresses (`ExternalPacketLayout::packet_byte`). A source of one plane's
/// row is its packets one after another, one input segment; under a grid
/// (`registry::GridPlanes`) its codes, then its scales, two segments, which
/// an execution reads where the source holds them (the codes plane's, and
/// the grid's), from its row's first packet: an execution starts on a scale
/// of its own ([`starts_on_scales`]).
struct SourceRows<'a> {
    layout: &'a ExternalPacketLayout,
    /// Values of a row.
    columns: u64,
    /// Bytes of a row, and where each of its segments starts in them.
    bytes: u32,
    segments: Vec<u32>,
}

impl<'a> SourceRows<'a> {
    /// Rows of `packets` packets of `layout`; `None` where a row's bytes
    /// leave `u32`.
    fn of(layout: &'a ExternalPacketLayout, packets: u32) -> Option<Self> {
        let columns = u64::from(packets) * u64::from(layout.logical_group);
        let bytes = u32::try_from(layout.matrix_bytes(1, columns)?).ok()?;
        // Under a grid, the scales start where packet 0's does.
        let scales = layout.packet_pieces(1, columns, 0, 0).scale.map(|scale| scale as u32);
        Some(Self { layout, columns, bytes, segments: std::iter::once(0).chain(scales).collect() })
    }

    /// The input bit of bit `bit` of packet `packet` of row `row`.
    fn bit(&self, row: u32, packet: u32, bit: u32) -> u32 {
        let byte = self.layout.packet_byte(1, self.columns, 0, u64::from(packet), bit / 8) as u32;
        (row * self.bytes + byte) * 8 + bit % 8
    }
}

/// Whether executions of `packets` packets of a row of `layout`, from the
/// row's first packet, each start on a scale of their own: under a grid the
/// first packet of a tile's columns, which a program's row assumes
/// ([`SourceRows`]); always for a source of one plane.
pub fn starts_on_scales(layout: &ExternalPacketLayout, packets: usize) -> bool {
    layout.planes.is_none_or(|planes| {
        (packets as u64 * u64::from(layout.logical_group)).is_multiple_of(u64::from(planes.tile[1]))
    })
}

impl RepackProgram {
    /// The program of `conversion`'s recipe over `packets` consecutive
    /// source packets of each of `rows` rows (each its input segments,
    /// [`SourceRows`]), writing output segments of `outputs` bytes, each
    /// whole blocks: bit `bit` of plane `plane` of the packet form of
    /// packet `p` of row `r`
    /// goes to bit `b` of output segment `s` for
    /// `destination(r, p, plane, bit) = Some((s, b))`, or nowhere for
    /// `None`. Output bits nothing maps to are zero. `None` where the
    /// program does not fit ([`fits`](Self::fits)).
    pub fn compile(
        conversion: &RepresentationConversion,
        rows: u32,
        packets: u32,
        outputs: &[u32],
        destination: impl Fn(u32, u32, usize, u32) -> Option<(usize, u32)>,
    ) -> Option<Self> {
        assert!(
            outputs
                .iter()
                .all(|bytes| (*bytes as usize).is_multiple_of(BLOCK)),
            "a repack output's segments are whole blocks"
        );
        let SlotLayout {
            source_rows,
            values,
            groups,
            field_bytes,
            value_bytes,
            values_at,
        } = Self::layout(conversion, rows, packets, outputs)?;
        let output_starts = outputs
            .iter()
            .scan(0, |start, bytes| {
                *start += bytes;
                Some(*start - bytes)
            })
            .collect::<Vec<_>>();
        let source = conversion.source_layout;
        let packet = conversion.destination_layout.packet();
        let (row_packets, packets) = (packets, rows * packets);
        let source_bit = |p: u32, bit| source_rows.bit(p / row_packets, p % row_packets, bit);
        let (shapes, computed) = (values.shapes(), values.computed());
        // A group's members: packet by packet, its shape's computed values;
        // the input bit of computed value `v` of packet `p` is
        // `slots[p * computed values + v]`.
        fn members(packets: u32, of_shape: &[usize]) -> impl Iterator<Item = (u32, usize)> + '_ {
            (0..packets).flat_map(move |p| of_shape.iter().map(move |v| (p, *v)))
        }
        let mut slots = vec![0u32; computed.len() * packets as usize];
        let mut field_inputs: Vec<Option<u32>> = vec![None; field_bytes as usize * 8];
        for (group, of_shape) in &groups {
            for (lane, (p, v)) in members(packets, of_shape).enumerate() {
                let lane = lane as u32;
                slots[p as usize * computed.len() + v] =
                    values_at + (group.values + lane * group.bytes) * 8;
                // Each field's slot column, as its shape's `Field` op places
                // it.
                let shape = shapes[computed[v].shape];
                let columns = values.ops()[shape.ops as usize..][..shape.length as usize]
                    .iter()
                    .filter_map(|op| match op {
                        RepackOp::Field { prefix, width } => Some((*prefix, slot(*width))),
                        _ => None,
                    });
                for ((prefix, bytes), field) in columns.zip(&computed[v].fields) {
                    let at = (group.fields + prefix * group.count + lane * bytes) * 8;
                    for (offset, bit) in field {
                        field_inputs[(at + offset) as usize] = Some(source_bit(p, *bit));
                    }
                }
            }
        }
        // The input bit of every output bit.
        let output_bits = outputs.iter().sum::<u32>() as usize * 8;
        let mut inputs: Vec<Option<u32>> = vec![None; output_bits];
        let mut claimed = vec![false; output_bits];
        for p in 0..packets {
            for (index, plane) in packet.planes.iter().enumerate() {
                for bit in 0..plane.bytes_per_group * 8 {
                    let input = values.bit(index, bit).map(|input| match input {
                        PacketBit::Source(bit) => source_bit(p, bit),
                        PacketBit::Value { value, bit } => {
                            slots[p as usize * computed.len() + value] + bit
                        }
                    });
                    if let Some((segment, output)) =
                        destination(p / row_packets, p % row_packets, index, bit)
                    {
                        assert!(
                            output < outputs[segment] * 8,
                            "a packet bit maps past its output segment"
                        );
                        let output = (output_starts[segment] * 8 + output) as usize;
                        assert!(
                            !claimed[output],
                            "two packet bits map to output bit {output}"
                        );
                        claimed[output] = true;
                        inputs[output] = input;
                    }
                }
            }
        }
        // The input segments: each row's, then the value slots.
        let input_starts = (0..rows)
            .flat_map(|row| {
                let source_rows = &source_rows;
                source_rows.segments.iter().map(move |start| row * source_rows.bytes + start)
            })
            .chain([values_at / 8])
            .collect::<Vec<_>>();
        let output = ByteMoves::of(&inputs, &input_starts, &output_starts);
        Some(Self {
            packet_bytes: source.packet_size,
            rows,
            packets: row_packets,
            row_bytes: source_rows.bytes,
            row_segments: source_rows.segments,
            output_starts,
            output_bytes: outputs.iter().sum(),
            shapes: values.shapes().to_vec(),
            ops: values.ops().to_vec(),
            groups: groups.into_iter().map(|(group, _)| group).collect(),
            field_bytes,
            value_bytes,
            fields: ByteMoves::of(&field_inputs, &input_starts, &[0]),
            output,
        })
    }

    /// Whether the program of `conversion`'s recipe over `packets` source
    /// packets of each of `rows` rows into output segments of `outputs`
    /// bytes ([`compile`](Self::compile)) fits: every position it computes,
    /// an input bit (a source packet's, or a value slot's past them), a
    /// field slot's bit or an output bit, within `u32`.
    pub fn fits(
        conversion: &RepresentationConversion,
        rows: u32,
        packets: u32,
        outputs: &[u32],
    ) -> bool {
        Self::layout(conversion, rows, packets, outputs).is_some()
    }

    /// The slots of the program [`compile`](Self::compile) makes, where it
    /// fits ([`fits`](Self::fits)): one value group per shape, over every
    /// packet, its values' slots as wide as the widest needs.
    fn layout<'a>(
        conversion: &'a RepresentationConversion,
        rows: u32,
        packets: u32,
        outputs: &[u32],
    ) -> Option<SlotLayout<'a>> {
        outputs
            .iter()
            .try_fold(0u32, |bytes, segment| bytes.checked_add(*segment))?
            .checked_mul(8)?;
        let source_rows = SourceRows::of(conversion.source_layout, packets)?;
        let values_at = rows.checked_mul(source_rows.bytes)?.checked_mul(8)?;
        let packets = rows.checked_mul(packets)?;
        let values = PacketValues::of(&conversion.recipe, conversion.destination_layout.packet());
        let computed = values.computed();
        let mut groups = Vec::new();
        let (mut fields, mut value_bytes) = (0u32, 0u32);
        for (index, shape) in values.shapes().iter().enumerate() {
            let of_shape = (0..computed.len())
                .filter(|v| computed[*v].shape == index)
                .collect::<Vec<_>>();
            let count = packets.checked_mul(of_shape.len() as u32)?;
            let bytes = slot(
                of_shape
                    .iter()
                    .map(|v| computed[*v].width)
                    .max()
                    .expect("a shape has values"),
            );
            groups.push((
                ValueGroup {
                    shape: index as u32,
                    count,
                    fields,
                    values: value_bytes,
                    bytes,
                },
                of_shape,
            ));
            fields = fields.checked_add(count.checked_mul(shape.fields)?)?;
            value_bytes = value_bytes.checked_add(count.checked_mul(bytes)?)?;
        }
        // The field slots end at a block: their move writes whole blocks.
        let field_bytes = fields.checked_next_multiple_of(BLOCK as u32)?;
        field_bytes.checked_mul(8)?;
        values_at.checked_add(value_bytes.checked_mul(8)?)?;
        Some(SlotLayout {
            source_rows,
            values,
            groups,
            field_bytes,
            value_bytes,
            values_at,
        })
    }

    /// Bytes of one source packet.
    fn packet_bytes(&self) -> usize {
        self.packet_bytes as usize
    }

    /// Source rows one execution reads.
    fn rows(&self) -> usize {
        self.rows as usize
    }

    /// Source packets of each row one execution reads.
    fn packets(&self) -> usize {
        self.packets as usize
    }

    fn output_bytes(&self) -> usize {
        self.output_bytes as usize
    }

    fn field_bytes(&self) -> usize {
        self.field_bytes as usize
    }

    fn value_bytes(&self) -> usize {
        self.value_bytes as usize
    }

    /// Input bytes of one source row ([`SourceRows`]).
    fn row_bytes(&self) -> usize {
        self.row_bytes as usize
    }

    /// Input segments of one source row: one, or under a grid its codes
    /// and its scales ([`SourceRows`]).
    pub fn row_segments(&self) -> usize {
        self.row_segments.len()
    }

    /// An executor of this program, holding its working memory.
    pub fn executor(&self) -> RepackExecutor<'_> {
        #[cfg(target_arch = "x86_64")]
        let isa = {
            if std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                CpuIsa::Avx512Bw
            } else if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                CpuIsa::Avx2F16c
            } else {
                assert!(
                    std::arch::is_x86_feature_detected!("ssse3"),
                    "the repack executor needs SSSE3"
                );
                CpuIsa::Ssse3
            }
        };
        RepackExecutor {
            program: self,
            #[cfg(target_arch = "x86_64")]
            isa,
            // A move reads a block from any source byte.
            staging: vec![0u8; self.rows() * self.row_bytes() + BLOCK],
            slots: vec![0u8; self.value_bytes() + PADDING],
            fields: vec![0; self.field_bytes() + PADDING],
            output: vec![0u8; self.output_bytes()],
            inputs: vec![std::ptr::null(); self.rows() * self.row_segments() + 1],
            staged_sources: Vec::with_capacity(self.rows() * self.row_segments()),
            staged_outputs: Vec::with_capacity(self.output_starts.len()),
            prepared: self
                .ops
                .iter()
                .map(|op| match op {
                    RepackOp::Lookup { table } => {
                        table.bytes().map_or(Prepared::Nothing, Prepared::Entries)
                    }
                    RepackOp::ScaleF32 { exponent } => Prepared::Factor(2f32.powi(*exponent)),
                    _ => Prepared::Nothing,
                })
                .collect(),
            bytewise: self
                .shapes
                .iter()
                .zip(&self.groups)
                .map(|(shape, group)| {
                    group.bytes == 1
                        && self.ops[shape.ops as usize..][..shape.length as usize]
                            .iter()
                            .all(|op| match op {
                                RepackOp::Field { width, .. } => slot(*width) == 1,
                                RepackOp::Lookup { table } => table.values().len() <= 256,
                                RepackOp::F16ToF32 | RepackOp::ScaleF32 { .. } => false,
                            })
                })
                .collect(),
            words: [[0; LANES]; STACK],
            bytes: [[0; LANES]; STACK],
        }
    }
}

/// A program of one source row of consecutive packets into one output
/// segment: it executes over a stream of source units, one execution after
/// another ([`execute`](Self::execute)). Its source is of one plane, whose
/// packets are a stream.
#[derive(Clone, Debug, PartialEq, Eq)]
struct StreamProgram(RepackProgram);

/// What an execution's output of its units becomes: written whole, or each
/// unit's mapped by `map(output, mapped)` into `per_unit` bytes while it is
/// hot.
#[derive(Clone, Copy)]
enum Delivery<'a> {
    Whole,
    Mapped {
        per_unit: usize,
        map: &'a (dyn Fn(&[u8], &mut [u8]) + Sync),
    },
}

impl StreamProgram {
    /// The program of `conversion`'s recipe over `packets` consecutive
    /// source packets into an output of `output` bytes, whole blocks: bit
    /// `bit` of plane `plane` of the packet form of packet `p` goes to bit
    /// `destination(p, plane, bit)` of the output, or nowhere for `None`;
    /// `None` where it does not fit ([`fits`](Self::fits)).
    fn compile(
        conversion: &RepresentationConversion,
        packets: u32,
        output: u32,
        destination: impl Fn(u32, usize, u32) -> Option<u32>,
    ) -> Option<Self> {
        assert!(
            conversion.source_layout.planes.is_none(),
            "a stream of packets is a source of one plane"
        );
        RepackProgram::compile(conversion, 1, packets, &[output], |_, p, plane, bit| {
            destination(p, plane, bit).map(|at| (0, at))
        })
        .map(Self)
    }

    /// Whether the program of [`compile`](Self::compile) fits
    /// ([`RepackProgram::fits`]).
    fn fits(conversion: &RepresentationConversion, packets: u32, output: u32) -> bool {
        RepackProgram::fits(conversion, 1, packets, &[output])
    }

    /// The output of this program over `source`, whole units of `unit`
    /// bytes (an execution reads a whole number of them, and writes an
    /// equal part of its output for each), one execution after another,
    /// across threads when there are many; each unit's part XORed with
    /// `flip` (as long as it), if any, while it is hot.
    fn execute(&self, source: &[u8], unit: usize, flip: Option<&[u8]>) -> Vec<u8> {
        self.executions(source, unit, flip, Delivery::Whole)
    }

    /// As [`execute`](Self::execute), each unit's output mapped by
    /// `map(output, mapped)` into `per_unit` bytes while it is hot, instead
    /// of written whole.
    fn execute_mapped(
        &self,
        source: &[u8],
        unit: usize,
        flip: Option<&[u8]>,
        per_unit: usize,
        map: impl Fn(&[u8], &mut [u8]) + Sync,
    ) -> Vec<u8> {
        self.executions(
            source,
            unit,
            flip,
            Delivery::Mapped {
                per_unit,
                map: &map,
            },
        )
    }

    /// As [`execute`](Self::execute), writing directly into caller-owned
    /// `output` (`source.len() / unit * per_unit` bytes).
    fn execute_into(&self, source: &[u8], unit: usize, flip: Option<&[u8]>, output: &mut [u8]) {
        self.executions_into(source, unit, flip, Delivery::Whole, output);
    }

    /// As [`execute_mapped`](Self::execute_mapped), writing directly into
    /// caller-owned `output` (`source.len() / unit * per_unit` bytes).
    fn execute_mapped_into(
        &self,
        source: &[u8],
        unit: usize,
        flip: Option<&[u8]>,
        per_unit: usize,
        output: &mut [u8],
        map: impl Fn(&[u8], &mut [u8]) + Sync,
    ) {
        self.executions_into(
            source,
            unit,
            flip,
            Delivery::Mapped {
                per_unit,
                map: &map,
            },
            output,
        );
    }

    fn output_len(&self, source_len: usize, unit: usize, per_unit: Option<usize>) -> usize {
        assert_eq!(source_len % unit, 0, "a repack source is whole units");
        let per_unit = per_unit.unwrap_or_else(|| {
            let units = self.0.row_bytes() / unit;
            self.0.output_bytes() / units
        });
        source_len / unit * per_unit
    }

    fn executions(
        &self,
        source: &[u8],
        unit: usize,
        flip: Option<&[u8]>,
        delivery: Delivery<'_>,
    ) -> Vec<u8> {
        let per_unit = match delivery {
            Delivery::Whole => None,
            Delivery::Mapped { per_unit, .. } => Some(per_unit),
        };
        let mut output = vec![0u8; self.output_len(source.len(), unit, per_unit)];
        self.executions_into(source, unit, flip, delivery, &mut output);
        output
    }

    fn executions_into(
        &self,
        source: &[u8],
        unit: usize,
        flip: Option<&[u8]>,
        delivery: Delivery<'_>,
        output: &mut [u8],
    ) {
        let program = &self.0;
        let execution = program.row_bytes();
        assert_eq!(source.len() % unit, 0, "a repack source is whole units");
        let units = execution / unit;
        let produced = program.output_bytes() / units;
        assert!(
            flip.is_none_or(|flip| flip.len() == produced),
            "a flip is a unit's output"
        );
        let per_unit = match delivery {
            Delivery::Whole => produced,
            Delivery::Mapped { per_unit, .. } => per_unit,
        };
        assert_eq!(
            output.len(),
            source.len() / unit * per_unit,
            "repack output buffer length differs from expected"
        );
        let executions = source.len().div_ceil(execution);
        let threads = threads(source.len());
        let chunk = executions.div_ceil(threads).max(1);
        // Executions `first..` writing `output` from its first: reading the
        // source in place when it holds every byte an execution may read,
        // else staged.
        let run = |first: usize, output: &mut [u8]| {
            let mut executor = program.executor();
            // A mapped unit's flipped output, once a mapped unit is flipped.
            let mut flipped: Option<Vec<u8>> = None;
            for (index, out) in output.chunks_mut(units * per_unit).enumerate() {
                let start = (first + index) * execution;
                let in_place = start + execution + BLOCK <= source.len();
                if !in_place {
                    // Past the units, the staging holds what an earlier
                    // execution left: units convert apart, and the output
                    // past them is not kept.
                    let units = &source[start..(start + execution).min(source.len())];
                    executor.source()[..units.len()].copy_from_slice(units);
                }
                let sources = [source.as_ptr().wrapping_add(start)];
                match delivery {
                    Delivery::Whole if in_place => {
                        // SAFETY: the execution's source and a block past it
                        // lie in `source`, and its output in `out`.
                        unsafe { executor.run_into(&sources, &[out.as_mut_ptr()]) };
                        if let Some(flip) = flip {
                            for out in out.chunks_exact_mut(produced) {
                                for (byte, flip) in out.iter_mut().zip(flip) {
                                    *byte ^= flip;
                                }
                            }
                        }
                    }
                    Delivery::Whole => {
                        let placed = &executor.run()[..out.len()];
                        match flip {
                            Some(flip) => flip_units(out, placed, flip),
                            None => out.copy_from_slice(placed),
                        }
                    }
                    Delivery::Mapped { per_unit, map } => {
                        let placed = if in_place {
                            // SAFETY: as above.
                            unsafe { executor.run_from(&sources) }
                        } else {
                            executor.run()
                        };
                        // The execution's units present: as many as `out`
                        // holds.
                        let units = placed.chunks_exact(produced);
                        for (placed, mapped) in units.zip(out.chunks_exact_mut(per_unit)) {
                            match flip {
                                Some(flip) => {
                                    let flipped =
                                        flipped.get_or_insert_with(|| vec![0; flip.len()]);
                                    flip_units(flipped, placed, flip);
                                    map(flipped, mapped);
                                }
                                None => map(placed, mapped),
                            }
                        }
                    }
                }
            }
        };
        if threads <= 1 {
            run(0, output);
        } else {
            std::thread::scope(|scope| {
                for (index, output) in output.chunks_mut(chunk * units * per_unit).enumerate() {
                    seismic_threads::spawn_scoped(scope, "repack-program", move || run(index * chunk, output))
                        .expect("invariant violated: the host starts a thread");
                }
            });
        }
    }
}

/// `to`, whole units of `flip.len()` bytes: those of `from`, each XORed
/// with `flip`.
fn flip_units(to: &mut [u8], from: &[u8], flip: &[u8]) {
    for (to, from) in to
        .chunks_exact_mut(flip.len())
        .zip(from.chunks_exact(flip.len()))
    {
        for ((to, from), flip) in to.iter_mut().zip(from).zip(flip) {
            *to = from ^ flip;
        }
    }
}

/// A recipe's program writing the packet forms (alignment padding zero) of
/// a source tensor's packets, one after another (rows in turn, a row's
/// packets in turn).
pub struct PacketForms(Forms);

/// The program of a [`PacketForms`].
enum Forms {
    /// A source of one plane's: its packets a stream.
    Stream(StreamProgram),
    /// A source's under a grid: each row's packets, in executions of the
    /// program's packets from its first, where the source holds their codes
    /// and their scales (a row's last execution, of fewer, staged).
    Rows(RepackProgram),
}

impl PacketForms {
    /// The program of `conversion`'s recipe over the packets of one execution:
    /// at least [`EXECUTION_BYTES`] source bytes, and whole blocks of packet
    /// forms, from a scale of its own ([`starts_on_scales`]).
    pub fn compile(conversion: &RepresentationConversion) -> Self {
        let (source, packet) = (conversion.source_layout, conversion.destination_layout.packet());
        let least = EXECUTION_BYTES.div_ceil(source.packet_size as usize) as u32;
        let form = packet.packet_size;
        let packets = (1..)
            .map(|times| times * least)
            .find(|packets| {
                ((packets * form) as usize).is_multiple_of(BLOCK) && starts_on_scales(source, *packets as usize)
            })
            .expect("some multiple of an execution is whole blocks from a scale");
        let place = |p: u32, plane: usize, bit| Some((p * form + packet.planes[plane].offset) * 8 + bit);
        const FITS: &str = "an execution's packets fit a program";
        Self(match source.planes {
            None => Forms::Stream(StreamProgram::compile(conversion, packets, packets * form, place).expect(FITS)),
            Some(_) => Forms::Rows(
                RepackProgram::compile(conversion, 1, packets, &[packets * form], |_, p, plane, bit| {
                    place(p, plane, bit).map(|at| (0, at))
                })
                .expect(FITS),
            ),
        })
    }

    /// Source packets of an execution.
    #[cfg(test)]
    fn packets(&self) -> usize {
        match &self.0 {
            Forms::Stream(program) => program.0.packets(),
            Forms::Rows(program) => program.packets(),
        }
    }

    /// The packet forms of the packets of `source`, the bytes of a source
    /// tensor of `matrices`, across threads when there are many.
    pub fn execute(&self, matrices: &registry::SourceMatrices<'_>, source: &[u8]) -> Vec<u8> {
        assert_eq!(source.len() as u64, matrices.tensor_bytes(), "a source tensor's bytes");
        let program = match &self.0 {
            Forms::Stream(program) => return program.execute(source, program.0.packet_bytes(), None),
            Forms::Rows(program) => program,
        };
        let form = program.output_bytes() / program.packets();
        let (rows, row_packets) = (matrices.tensor_rows() as usize, matrices.row_packets() as usize);
        let mut output = vec![0u8; rows * row_packets * form];
        if output.is_empty() {
            return output;
        }
        let thread_count = threads(source.len());
        let per_thread = rows.div_ceil(thread_count);
        let run_chunk = |index: usize, output: &mut [u8]| {
            let mut executor = program.executor();
            let mut sources = Vec::with_capacity(program.row_segments());
            for (row, out) in output.chunks_mut(row_packets * form).enumerate() {
                let row = (index * per_thread + row) as u64;
                for (first, out) in out.chunks_mut(program.packets() * form).enumerate() {
                    let first = (first * program.packets()) as u64;
                    let spans = matrices.packet_spans(row, first..first + (out.len() / form) as u64);
                    // In place when the execution's packets are all
                    // the program's and each span and a block past
                    // it lie in the source.
                    sources.clear();
                    if out.len() == program.output_bytes()
                        && spans.clone().all(|span| span.end as usize + BLOCK <= source.len())
                    {
                        sources.extend(spans.map(|span| source[span.start as usize..].as_ptr()));
                        // SAFETY: each segment and a block past it lie
                        // in `source`, and the output is `out`.
                        unsafe { executor.run_into(&sources, &[out.as_mut_ptr()]) };
                        continue;
                    }
                    // Past the packets, the staging holds what an
                    // earlier execution left: packets convert apart,
                    // and the output past them is not kept.
                    for (segment, span) in spans.enumerate() {
                        executor.stage(0, segment, &source[span.start as usize..span.end as usize]);
                    }
                    out.copy_from_slice(&executor.run()[..out.len()]);
                }
            }
        };
        if thread_count <= 1 {
            run_chunk(0, &mut output);
        } else {
            std::thread::scope(|scope| {
                for (index, output) in output.chunks_mut(per_thread * row_packets * form).enumerate() {
                    seismic_threads::spawn_scoped(scope, "repack-program", move || run_chunk(index, output))
                        .expect("invariant violated: the host starts a thread");
                }
            });
        }
        output
    }
}

/// Rows of `columns` values through a conversion whose destination's values
/// are integer codes times one stored scale (`DecodeRecipe::scaled_codes`),
/// each row whole source packets: what a [`ScaledCodesPlacement`] places.
/// Only [`ScaledCodeRows::admit`] makes one.
#[derive(Debug)]
pub struct ScaledCodeRows {
    conversion: &'static RepresentationConversion,
    recipe: registry::DecodeRecipe,
    reads: registry::ScaledCodes,
    columns: NonZeroU32,
}

impl ScaledCodeRows {
    /// Rows of `columns` values through `conversion`; `None` when the
    /// destination's values are not scaled codes, the rows not whole source
    /// packets, or the source under a grid (whose rows' scales lie apart
    /// from them: rows of a stream are a source of one plane's).
    pub fn admit(
        conversion: &'static RepresentationConversion,
        columns: NonZeroU32,
    ) -> Option<Self> {
        let destination = registry::representation_info(conversion.destination);
        let recipe = registry::decode_recipe(conversion.destination, destination.decoded)?;
        let reads = recipe.scaled_codes()?;
        // Rows of a stream: a source of one plane's.
        (conversion.source_layout.planes.is_none()
            && columns.get().is_multiple_of(conversion.source_layout.logical_group))
            .then_some(Self {
                conversion,
                recipe,
                reads,
                columns,
            })
    }

    /// Values of each row.
    pub fn columns(&self) -> NonZeroU32 {
        self.columns
    }

    /// The dtype a group's scale is stored in.
    pub fn scale_dtype(&self) -> seismic_lang::types::DType {
        self.reads.scale_dtype
    }

    /// The rows a placement into rows of `row_bytes` bytes places at once:
    /// at least `EXECUTION_BYTES` source bytes, and whole blocks of output.
    /// `None` where their program does not fit ([`StreamProgram::fits`]):
    /// every position the placement computes is a position of its program
    /// (a placed bit of a row is within the program's output).
    fn rows(&self, row_bytes: u32) -> Option<u32> {
        let (source, columns) = (self.conversion.source_layout, self.columns.get());
        let packets = columns / source.logical_group;
        let row = packets.checked_mul(source.packet_size)?;
        let least = EXECUTION_BYTES.div_ceil(row as usize) as u32;
        let rows = (least..least + BLOCK as u32).find(|rows| {
            rows.checked_mul(row_bytes)
                .is_some_and(|bytes| (bytes as usize).is_multiple_of(BLOCK))
        })?;
        StreamProgram::fits(
            self.conversion,
            rows.checked_mul(packets)?,
            rows.checked_mul(row_bytes)?,
        )
        .then_some(rows)
    }

    /// Whether these rows place into rows of `row_bytes` bytes
    /// ([`placement`](Self::placement)).
    pub fn places(&self, row_bytes: u32) -> bool {
        self.rows(row_bytes).is_some()
    }

    /// The placement of these rows into rows of `row_bytes` bytes, which
    /// they place into ([`places`](Self::places)): bit `bit` of the offset
    /// `u = c − least` of the code of column `c` at bit `code(c, bit)` of its
    /// row, and bit `bit` of the stored scale of the row's group `g` at bit
    /// `scale(g, bit)`, nowhere for `None`; every other bit zero.
    pub fn placement(
        &self,
        row_bytes: u32,
        code: impl Fn(u32, u32) -> Option<u32>,
        scale: impl Fn(u32, u32) -> Option<u32>,
    ) -> ScaledCodesPlacement {
        let Self {
            conversion,
            recipe: codes,
            reads,
            columns,
        } = self;
        let (columns, reads) = (columns.get(), *reads);
        let (source, packet) = (
            conversion.source_layout,
            conversion.destination_layout.packet(),
        );
        let packets = columns / source.logical_group;
        let row = (packets * source.packet_size) as usize;
        let rows = self
            .rows(row_bytes)
            .expect("the rows place into rows of `row_bytes` bytes");
        // Where a row's placed bits enter: each within the row (whose bits
        // fit `u32`, as the rows' output does), so none lands in the next.
        let within = |at: u32| {
            assert!(
                at < row_bytes * 8,
                "a placed bit ({at}) lies within its row of {row_bytes} bytes"
            );
            at
        };
        let code = |column, bit| code(column, bit).map(within);
        let scale = |group, bit| scale(group, bit).map(within);
        let program = StreamProgram::compile(
            conversion,
            rows * packets,
            rows * row_bytes,
            |p, plane, bit| {
                let schema = &codes.planes()[plane];
                let entry = bit / schema.entry_bits;
                let local = entry / schema.fields * schema.group;
                let read = registry::PlaneRead {
                    plane: plane as u32,
                    field: entry % schema.fields,
                };
                let (row, bit) = (p / packets, bit % schema.entry_bits);
                let column = p % packets * packet.group + local;
                let at = if local >= packet.group {
                    None
                } else if read == reads.code && bit < reads.bits {
                    code(column, bit)
                } else if read == reads.scale {
                    scale(column / schema.group, bit)
                } else {
                    None
                }?;
                Some(row * row_bytes * 8 + at)
            },
        )
        .expect("the rows place into rows of `row_bytes` bytes");
        let mut flip = vec![0u8; row_bytes as usize];
        for column in 0..columns {
            for bit in (0..reads.bits).filter(|bit| reads.flip >> bit & 1 == 1) {
                if let Some(at) = code(column, bit) {
                    flip[at as usize / 8] |= 1 << (at % 8);
                }
            }
        }
        let flip = Some(flip).filter(|flip| flip.iter().any(|byte| *byte != 0));
        ScaledCodesPlacement { program, row, flip }
    }
}

/// A conversion's program placing, rather than its packet forms, the
/// offset codes and stored scales of rows ([`ScaledCodeRows::placement`]).
#[derive(Debug)]
pub struct ScaledCodesPlacement {
    program: StreamProgram,
    /// Source bytes of a row.
    row: usize,
    /// What a row's placed bits are XORed with: the placed `flip` of every
    /// code, which turns its raw bits into its offset; `None` when that
    /// changes no placed bit (the raw bits are the offset, or no code bit is
    /// placed).
    flip: Option<Vec<u8>>,
}

impl ScaledCodesPlacement {
    /// Output byte length produced for `source_len` bytes of source rows.
    pub fn output_len(&self, source_len: usize, per_row: Option<usize>) -> usize {
        self.program.output_len(source_len, self.row, per_row)
    }

    /// The placed rows of `source`, whole source rows, each mapped by
    /// `map(placed row, mapped row)` into `per_row` bytes while it is hot.
    pub fn execute_mapped(
        &self,
        source: &[u8],
        per_row: usize,
        map: impl Fn(&[u8], &mut [u8]) + Sync,
    ) -> Vec<u8> {
        self.program
            .execute_mapped(source, self.row, self.flip.as_deref(), per_row, map)
    }

    /// As [`Self::execute_mapped`], writing directly into caller-owned `output`.
    pub fn execute_mapped_into(
        &self,
        source: &[u8],
        per_row: usize,
        output: &mut [u8],
        map: impl Fn(&[u8], &mut [u8]) + Sync,
    ) {
        self.program.execute_mapped_into(
            source,
            self.row,
            self.flip.as_deref(),
            per_row,
            output,
            map,
        );
    }

    /// The placed rows of `source`, whole source rows.
    pub fn execute(&self, source: &[u8]) -> Vec<u8> {
        self.program.execute(source, self.row, self.flip.as_deref())
    }

    /// As [`Self::execute`], writing directly into caller-owned `output`.
    pub fn execute_into(&self, source: &[u8], output: &mut [u8]) {
        self.program
            .execute_into(source, self.row, self.flip.as_deref(), output);
    }
}

#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CpuIsa {
    Ssse3,
    Avx2F16c,
    Avx512Bw,
}

/// Executes one [`RepackProgram`].
pub struct RepackExecutor<'a> {
    program: &'a RepackProgram,
    #[cfg(target_arch = "x86_64")]
    isa: CpuIsa,
    /// The source rows of a staged execution (each its segments, one after
    /// another), one after another, then a block; the value slots, then
    /// [`PADDING`] bytes.
    staging: Vec<u8>,
    slots: Vec<u8>,
    /// The field slots, to whole blocks, then [`PADDING`] bytes; a staged
    /// execution's output.
    fields: Vec<u8>,
    output: Vec<u8>,
    /// The bases of the input segments of the execution running (its
    /// source rows' segments, then the value slots'), and of a staged
    /// execution's source segments and output segments: each set afresh for
    /// its execution (the buffers are only their storage).
    inputs: Vec<*const u8>,
    staged_sources: Vec<*const u8>,
    staged_outputs: Vec<*mut u8>,
    /// Per op, what it takes that the executor derives once.
    prepared: Vec<Prepared>,
    /// Per shape, whether its values evaluate in byte lanes: their slots
    /// are bytes, and so is every field, and the low byte of every op's
    /// result depends only on its operands' (no `f32` op, and a lookup's
    /// index, within a table of at most 256 entries, is its low byte).
    bytewise: Vec<bool>,
    /// The postfix stacks of word and of byte lanes.
    words: [[u32; LANES]; STACK],
    bytes: [[u8; LANES]; STACK],
}

/// What an op takes that the executor derives once.
#[derive(Clone, Copy, Debug)]
enum Prepared {
    Nothing,
    /// A lookup's table, looked up by a vector table instruction.
    Entries([u8; BLOCK]),
    /// A scale's factor.
    Factor(f32),
}

impl RepackExecutor<'_> {
    /// The source rows the next [`run`](Self::run) reads, one after another,
    /// each its segments one after another, as the last one left them: the
    /// caller writes them.
    pub fn source(&mut self) -> &mut [u8] {
        let bytes = self.program.rows() * self.program.row_bytes();
        &mut self.staging[..bytes]
    }

    /// Writes `bytes` from the first byte of segment `segment` of source row
    /// `row` the next [`run`](Self::run) reads; panics past the segment.
    pub fn stage(&mut self, row: usize, segment: usize, bytes: &[u8]) {
        let program = self.program;
        let segments = &program.row_segments;
        let start = segments[segment] as usize;
        let end = segments.get(segment + 1).map_or(program.row_bytes(), |end| *end as usize);
        assert!(bytes.len() <= end - start, "staged bytes lie in their segment");
        let start = row * program.row_bytes() + start;
        self.staging[start..start + bytes.len()].copy_from_slice(bytes);
    }

    /// The program's output of the staged source rows, its segments one
    /// after another: every byte no move writes is zero.
    pub fn run(&mut self) -> &[u8] {
        let mut sources = std::mem::take(&mut self.staged_sources);
        // The bases derive from the buffer's own pointer (`Vec::as_ptr`,
        // which makes no reference to its elements), for this run alone: no
        // reference to `staging` is made while the run reads through them.
        let (staging, program) = (self.staging.as_ptr(), self.program);
        sources.clear();
        sources.extend((0..program.rows()).flat_map(|row| {
            program
                .row_segments
                .iter()
                .map(move |start| staging.wrapping_add(row * program.row_bytes() + *start as usize))
        }));
        // SAFETY: `staging` holds the rows and a block past each, and is
        // otherwise unreferenced during the run (above).
        unsafe { self.run_from(&sources) };
        self.staged_sources = sources;
        &self.output
    }

    /// The program's output of the source segments at `sources` (each row's
    /// in turn), its segments one after another.
    ///
    /// # Safety
    /// As [`run_into`](Self::run_into)'s for the sources.
    pub unsafe fn run_from(&mut self, sources: &[*const u8]) -> &[u8] {
        let mut outputs = std::mem::take(&mut self.staged_outputs);
        // The bases derive from the buffer's own pointer (`Vec::as_mut_ptr`),
        // for this run alone, as `run`'s sources do.
        let output = self.output.as_mut_ptr();
        outputs.clear();
        outputs.extend(
            self.program
                .output_starts
                .iter()
                .map(|start| output.wrapping_add(*start as usize)),
        );
        // SAFETY: `output` holds the segments, each apart from the others,
        // and is otherwise unreferenced during the run; as this function's
        // for the sources.
        unsafe { self.run_into(sources, &outputs) };
        self.staged_outputs = outputs;
        &self.output
    }

    /// Runs the program over the source segments at `sources` (each row's
    /// in turn, [`SourceRows`]) into the output segments at `outputs`,
    /// writing every byte of each segment.
    ///
    /// # Safety
    /// Each source segment's bytes and a [`BLOCK`] past them are readable,
    /// and each output segment's bytes writable and no other reference's.
    pub unsafe fn run_into(&mut self, sources: &[*const u8], outputs: &[*mut u8]) {
        assert_eq!(
            sources.len(),
            self.program.rows() * self.program.row_segments(),
            "a source base per row's segment"
        );
        assert_eq!(
            outputs.len(),
            self.program.output_starts.len(),
            "an output base per segment"
        );
        self.inputs[..sources.len()].copy_from_slice(sources);
        #[cfg(target_arch = "aarch64")]
        // SAFETY: every aarch64 target has NEON, and as this function's.
        unsafe {
            self.evaluate::<vector::Neon>(outputs)
        };
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `executor` detected `self.isa`, and as this function's.
        unsafe {
            match self.isa {
                CpuIsa::Avx512Bw => evaluate_avx512(self, outputs),
                CpuIsa::Avx2F16c => evaluate_avx2(self, outputs),
                CpuIsa::Ssse3 => evaluate_ssse3(self, outputs),
            }
        };
    }

    /// # Safety
    /// As [`run_into`](Self::run_into)'s, with `inputs` the bases of the
    /// input segments; the host has the features of `S`.
    #[inline(always)]
    unsafe fn evaluate<S: vector::Simd>(&mut self, outputs: &[*mut u8]) {
        let program = self.program;
        // SAFETY: the fields lie in `fields`; as this function's.
        unsafe {
            program
                .fields
                .execute::<S>(&self.inputs, &[self.fields.as_mut_ptr()])
        };
        for group in &program.groups {
            let count = group.count as usize;
            for start in (0..count).step_by(LANES) {
                let lanes = (count - start).min(LANES);
                if self.bytewise[group.shape as usize] {
                    // SAFETY: the host has the features of `S` (this
                    // function's condition).
                    unsafe { self.evaluate_bytes::<S>(group, start, lanes) };
                } else {
                    // SAFETY: as above.
                    unsafe { self.evaluate_words::<S>(group, start, lanes) };
                }
            }
        }
        // Derive the slots' base pointer only after every `&mut self.slots[..]`
        // write in the group loop finishes, so no mutable reference invalidates it.
        *self.inputs.last_mut().expect("slots base slot") = self.slots.as_ptr();
        // SAFETY: as this function's.
        unsafe { program.output.execute::<S>(&self.inputs, outputs) };
    }

    /// Evaluates values `start..start + lanes` of `group` in byte lanes
    /// into their slots.
    ///
    /// # Safety
    /// The host has the features of `S`.
    #[inline(always)]
    unsafe fn evaluate_bytes<S: vector::Simd>(
        &mut self,
        group: &ValueGroup,
        start: usize,
        lanes: usize,
    ) {
        let count = group.count as usize;
        let mut height = 0;
        for (op, prepared) in shape_ops(self.program, &self.prepared, group) {
            let stack = &mut self.bytes;
            match op {
                RepackOp::Field { prefix, .. } => {
                    let at = group.fields as usize + prefix as usize * count + start;
                    copy_lanes(&mut stack[height], &self.fields[at..], lanes);
                    height += 1;
                }
                RepackOp::Lookup { table } => match prepared {
                    // A block of lanes at a time; a lane past `lanes`
                    // looks up whatever it holds.
                    Prepared::Entries(entries) => {
                        // SAFETY: `entries` and each column hold a block;
                        // the host has the features of `S`.
                        let entries = unsafe { S::load_16(entries.as_ptr()) };
                        for column in stack[height - 1]
                            .chunks_exact_mut(BLOCK)
                            .take(lanes.div_ceil(BLOCK))
                        {
                            unsafe {
                                S::store_16(
                                    column.as_mut_ptr(),
                                    S::pick_16(entries, S::load_16(column.as_ptr())),
                                );
                            }
                        }
                    }
                    _ => {
                        let values = table.values();
                        for value in &mut stack[height - 1][..lanes] {
                            *value = values[usize::from(*value)] as u8;
                        }
                    }
                },
                RepackOp::F16ToF32 | RepackOp::ScaleF32 { .. } => {
                    unreachable!("a bytewise shape has no f32 op")
                }
            }
        }
        let at = group.values as usize + start;
        copy_lanes(&mut self.slots[at..], &self.bytes[0], lanes);
    }

    /// Evaluates values `start..start + lanes` of `group` in word lanes
    /// into their slots.
    ///
    /// # Safety
    /// The host has the features of `S`.
    #[inline(always)]
    unsafe fn evaluate_words<S: vector::Simd>(
        &mut self,
        group: &ValueGroup,
        start: usize,
        lanes: usize,
    ) {
        let count = group.count as usize;
        // Arithmetic takes whole chunks: a lane past `lanes` computes
        // whatever it holds ([`CHUNK`]).
        let chunks = lanes.div_ceil(CHUNK);
        let mut height = 0;
        for (op, prepared) in shape_ops(self.program, &self.prepared, group) {
            // The columns on the stack, and the next one.
            let (low, high) = self.words.split_at_mut(height);
            let top = |low| top_chunks(low, chunks);
            match op {
                RepackOp::Field { prefix, width } => {
                    let bytes = slot(width) as usize;
                    let at = group.fields as usize + prefix as usize * count + bytes * start;
                    load_column(&mut high[0], &self.fields[at..], bytes, lanes);
                    height += 1;
                }
                RepackOp::F16ToF32 => {
                    for chunk in top(low) {
                        unsafe { S::widen_halves_chunk(chunk) };
                    }
                }
                RepackOp::ScaleF32 { .. } => {
                    let Prepared::Factor(factor) = prepared else {
                        unreachable!("a scale's factor is prepared")
                    };
                    for chunk in top(low) {
                        unsafe { S::scale_f32_chunk(chunk, factor) };
                    }
                }
                RepackOp::Lookup { table } => {
                    // Only the lanes present: past them an index is arbitrary.
                    let values = table.values();
                    let column = low.last_mut().expect("a lookup has an index");
                    for value in &mut column[..lanes] {
                        *value = values[*value as usize] as u32;
                    }
                }
            }
        }
        let bytes = group.bytes as usize;
        let at = group.values as usize + bytes * start;
        store_column(&self.words[0], &mut self.slots[at..], bytes, lanes);
    }
}

/// Lanes a column moves at once: past a column's lanes, a chunk's are
/// whatever the buffers hold (each is padded by [`PADDING`] bytes, and a
/// group's slots are followed by those of the groups evaluated after it).
const CHUNK: usize = 16;
/// Bytes past the slots of the field and of the value buffers: a chunk of
/// lanes of 4-byte slots, which a column moves past its lanes, and at least
/// a block, which a move reads from any slot byte.
const PADDING: usize = CHUNK * 4;
const _: () = assert!(PADDING >= BLOCK, "a move reads a block past any slot byte");

/// The first `chunks` chunks of the top column of `stack`.
#[inline(always)]
fn top_chunks(
    stack: &mut [[u32; LANES]],
    chunks: usize,
) -> impl Iterator<Item = &mut [u32; CHUNK]> {
    stack
        .last_mut()
        .expect("an op has an operand")
        .as_chunks_mut::<CHUNK>()
        .0
        .iter_mut()
        .take(chunks)
}

/// Copies the first `lanes` bytes of `from` to `to`, a chunk at a time.
#[inline(always)]
fn copy_lanes(to: &mut [u8], from: &[u8], lanes: usize) {
    for (to, from) in to
        .chunks_exact_mut(CHUNK)
        .zip(from.chunks_exact(CHUNK))
        .take(lanes.div_ceil(CHUNK))
    {
        to.copy_from_slice(from);
    }
}

/// Widens the first `lanes` slots of `slots`, each the `bytes` (1, 2 or
/// 4) little-endian bytes of a value, into `column`, a chunk at a time.
#[inline(always)]
fn load_column(column: &mut [u32; LANES], slots: &[u8], bytes: usize, lanes: usize) {
    #[inline(always)]
    fn chunks<const BYTES: usize>(column: &mut [u32; LANES], slots: &[u8], lanes: usize) {
        let slots = slots.as_chunks::<BYTES>().0;
        for (values, slots) in column
            .as_chunks_mut::<CHUNK>()
            .0
            .iter_mut()
            .zip(slots.as_chunks::<CHUNK>().0)
            .take(lanes.div_ceil(CHUNK))
        {
            *values = std::array::from_fn(|lane| {
                let mut word = [0; 4];
                word[..BYTES].copy_from_slice(&slots[lane]);
                u32::from_le_bytes(word)
            });
        }
    }
    match bytes {
        1 => chunks::<1>(column, slots, lanes),
        2 => chunks::<2>(column, slots, lanes),
        _ => chunks::<4>(column, slots, lanes),
    }
}

/// Narrows the first `lanes` words of `column` into slots of `bytes` (1, 2
/// or 4) little-endian bytes of `slots`, a chunk at a time.
#[inline(always)]
fn store_column(column: &[u32; LANES], slots: &mut [u8], bytes: usize, lanes: usize) {
    #[inline(always)]
    fn chunks<const BYTES: usize>(column: &[u32; LANES], slots: &mut [u8], lanes: usize) {
        let slots = slots.as_chunks_mut::<BYTES>().0;
        for (values, slots) in column
            .as_chunks::<CHUNK>()
            .0
            .iter()
            .zip(slots.as_chunks_mut::<CHUNK>().0)
            .take(lanes.div_ceil(CHUNK))
        {
            *slots =
                std::array::from_fn(|lane| values[lane].to_le_bytes()[..BYTES].try_into().unwrap());
        }
    }
    match bytes {
        1 => chunks::<1>(column, slots, lanes),
        2 => chunks::<2>(column, slots, lanes),
        _ => chunks::<4>(column, slots, lanes),
    }
}

/// The ops of `group`'s shape, each with its prepared form.
fn shape_ops<'a>(
    program: &'a RepackProgram,
    prepared: &'a [Prepared],
    group: &ValueGroup,
) -> impl Iterator<Item = (RepackOp, Prepared)> + 'a {
    let shape = program.shapes[group.shape as usize];
    let ops = shape.ops as usize..(shape.ops + shape.length) as usize;
    program.ops[ops.clone()]
        .iter()
        .copied()
        .zip(prepared[ops].iter().copied())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "ssse3")]
unsafe fn evaluate_ssse3(executor: &mut RepackExecutor<'_>, outputs: &[*mut u8]) {
    unsafe { executor.evaluate::<vector::Ssse3>(outputs) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn evaluate_avx2(executor: &mut RepackExecutor<'_>, outputs: &[*mut u8]) {
    unsafe { executor.evaluate::<vector::Avx2>(outputs) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512bw,avx512vl,avx2,f16c")]
unsafe fn evaluate_avx512(executor: &mut RepackExecutor<'_>, outputs: &[*mut u8]) {
    unsafe { executor.evaluate::<vector::Avx512>(outputs) }
}

#[cfg(test)]
mod tests {
    use magnitude_ggml::Encoding;
    use seismic_lang::registry::{self, RepresentationConversion};
    use std::num::NonZeroU32;

    /// The executable form of `conversion` repacks `source` (a tensor of
    /// `extents`) exactly as the reference interpreter does.
    fn assert_matches_the_interpreter(
        conversion: &RepresentationConversion,
        extents: &[u64],
        source: &[u8],
        what: &str,
    ) {
        let shape = extents
            .iter()
            .map(|extent| *extent as usize)
            .collect::<Vec<_>>();
        let expected =
            seismic_lang::interp::repack(conversion.id, &shape, source).expect("reference repack");
        let actual = super::super::convert(conversion, extents, source).expect("executable repack");
        assert_eq!(actual.len(), expected.len());
        if let Some(at) = actual.iter().zip(&expected).position(|(a, b)| a != b) {
            panic!(
                "{} -> {} ({what}, {extents:?}): byte {at} is {:#04x}, the interpreter's {:#04x}",
                registry::representation_info(conversion.source).name,
                registry::representation_info(conversion.destination).name,
                actual[at],
                expected[at],
            );
        }
    }

    /// Every registered conversion's program writes the interpreter's bytes
    /// for random source packets in the conversion's domain, in every
    /// layout, on rows whose last packet is partial, over more packets than
    /// an execution's, and of stacked matrices (under a grid, each its
    /// codes then its grid).
    #[test]
    fn programs_repack_random_packets_as_the_interpreter() {
        for conversion in registry::representation_conversions() {
            let layout = conversion.source_layout;
            let group = u64::from(layout.logical_group);
            let execution = super::PacketForms::compile(conversion).packets() as u64 * group;
            for extents in [
                &[3, group][..],
                &[5, 2 * group + group.div_ceil(3)][..],
                &[3, 2 * execution + group.div_ceil(3)][..],
                // Matrices of several of a grid's tile rows, a partial last.
                &[2, 128 + 5, 2 * group][..],
            ] {
                let mut source = registry::pseudo_random_bytes(
                    conversion.id.position() as u64 ^ extents[extents.len() - 1],
                    layout.matrices(extents).unwrap().tensor_bytes() as usize,
                );
                conversion.admit_source(extents, &mut source);
                assert_matches_the_interpreter(conversion, extents, &source, "random");
            }
        }
    }

    /// On x86-64, every supported SIMD backend (SSSE3, AVX2+F16C, AVX-512BW)
    /// produces byte-identical output to the reference interpreter across every
    /// registered conversion, including uniform-shift, mixed-shift, and tail
    /// repetitions (`1..16`).
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_simd_backends_match_ssse3_and_interpreter_byte_for_byte() {
        let mut isas = vec![super::CpuIsa::Ssse3];
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            isas.push(super::CpuIsa::Avx2F16c);
        }
        if std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("f16c")
        {
            isas.push(super::CpuIsa::Avx512Bw);
        }
        for conversion in registry::representation_conversions() {
            let forms = super::PacketForms::compile(conversion);
            let packets = forms.packets();
            let row_bytes = conversion
                .source_layout
                .matrix_bytes(1, packets as u64 * u64::from(conversion.source_layout.logical_group))
                .expect("row bytes") as usize;
            let mut source = registry::pseudo_random_bytes(
                conversion.id.position() as u64 ^ 0x51a7_beef,
                row_bytes,
            );
            conversion.admit_source(
                &[1, packets as u64 * u64::from(conversion.source_layout.logical_group)],
                &mut source,
            );
            let prog = match &forms.0 {
                super::Forms::Stream(super::StreamProgram(p)) | super::Forms::Rows(p) => p,
            };
            let mut baseline: Option<Vec<u8>> = None;
            for &isa in &isas {
                let mut exec = prog.executor();
                exec.isa = isa;
                exec.source()[..row_bytes].copy_from_slice(&source);
                let out = exec.run().to_vec();
                match &baseline {
                    None => baseline = Some(out),
                    Some(expected) => {
                        assert_eq!(
                            out,
                            *expected,
                            "{} -> {} mismatch between {:?} and SSSE3",
                            registry::representation_info(conversion.source).name,
                            registry::representation_info(conversion.destination).name,
                            isa,
                        );
                    }
                }
            }
        }
        // Single-core throughput comparison on IQ2_XXS / IQ1_M packet repacks.
        for name in ["iq2_xxs", "iq1_m"] {
            let Some(conversion) = registry::representation_conversions().iter().find(|c| {
                registry::representation_info(c.source).name == name
            }) else {
                continue;
            };
            let forms = super::PacketForms::compile(conversion);
            let prog = match &forms.0 {
                super::Forms::Stream(super::StreamProgram(p)) | super::Forms::Rows(p) => p,
            };
            let packets = forms.packets();
            let row_bytes = conversion
                .source_layout
                .matrix_bytes(1, packets as u64 * u64::from(conversion.source_layout.logical_group))
                .expect("row bytes") as usize;
            let mut source = registry::pseudo_random_bytes(0xfeed_face, row_bytes);
            conversion.admit_source(
                &[1, packets as u64 * u64::from(conversion.source_layout.logical_group)],
                &mut source,
            );
            let iters = (8 * 1024 * 1024 / row_bytes.max(1)).max(16);
            for &isa in &isas {
                let mut exec = prog.executor();
                exec.isa = isa;
                exec.source()[..row_bytes].copy_from_slice(&source);
                let _ = exec.run();
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    std::hint::black_box(exec.run());
                }
                let secs = t0.elapsed().as_secs_f64();
                let gb_s = (row_bytes * iters) as f64 / secs / 1e9;
                eprintln!(
                    "repack_simd_bench: {} -> {} isa={:?} {:.2} GB/s ({:.3} ms per 8.63 MB)",
                    registry::representation_info(conversion.source).name,
                    registry::representation_info(conversion.destination).name,
                    isa,
                    gb_s,
                    8.63 / gb_s,
                );
            }
        }
    }

    /// A placement is refused where its program's positions would leave
    /// `u32`, though its output fits: Q8_0 rows of 2^26 + 32 columns placed
    /// as their scales alone (two bytes a group) take 8 rows at once (whole
    /// blocks of output), whose value slots would start at bit
    /// 8 (2^21 + 1) · 34 · 8, past 2^32; rows of 2^20 columns place.
    #[test]
    fn placements_whose_programs_leave_u32_are_refused() {
        let conversion = registry::representation_conversions()
            .iter()
            .find(|conversion| {
                registry::representation_info(conversion.source).name == "gguf_q8_0"
                    && super::ScaledCodeRows::admit(conversion, NonZeroU32::new(32).unwrap())
                        .is_some()
            })
            .expect("a Q8_0 conversion into scaled codes is registered");
        let scales = |columns: u32| {
            let rows = super::ScaledCodeRows::admit(conversion, NonZeroU32::new(columns).unwrap())
                .unwrap();
            rows.places(columns / 32 * 2)
        };
        assert!(!scales((1 << 26) + 32));
        assert!(scales(1 << 20));
    }

    /// Every conversion into scaled codes places, row by row, the offsets
    /// of the reference decode's codes from the least and the bits of its
    /// stored scales, here a byte per code and then the scales, over
    /// executions of several rows with a partial last one, and of one row
    /// of more source bytes than an execution reads at least.
    #[test]
    fn scaled_codes_place_the_decoded_codes_and_scales() {
        use registry::QuantizedComponent;
        let mut placed = Vec::new();
        for conversion in registry::representation_conversions() {
            let destination = registry::representation_info(conversion.destination);
            let Some(recipe) = registry::decode_recipe(destination.id, destination.decoded) else {
                continue;
            };
            let Some(reads) = recipe.scaled_codes() else {
                continue;
            };
            let layout = conversion.source_layout;
            if layout.planes.is_some() {
                // Rows under a grid are no stream's.
                assert!(super::ScaledCodeRows::admit(conversion, NonZeroU32::new(1024).unwrap()).is_none());
                continue;
            }
            let scale_plane = &recipe.planes()[reads.scale.plane as usize];
            let (scale_bits, scale_group) = (scale_plane.entry_bits, scale_plane.group);
            for columns in [1024, 6144] {
                let groups = columns / scale_group;
                let row_bytes = columns + groups * scale_bits / 8;
                let placement =
                    super::ScaledCodeRows::admit(conversion, NonZeroU32::new(columns).unwrap())
                        .unwrap()
                        .placement(
                            row_bytes,
                            |column, bit| Some(column * 8 + bit),
                            |group, bit| Some(columns * 8 + group * scale_bits + bit),
                        );
                let rows = 5u64;
                let extents = [rows, u64::from(columns)];
                let mut source = registry::pseudo_random_bytes(
                    conversion.id.position() as u64,
                    layout.matrices(&extents).unwrap().tensor_bytes() as usize,
                );
                conversion.admit_source(&extents, &mut source);
                let actual = placement.execute(&source);
                let mapped =
                    placement.execute_mapped(&source, row_bytes as usize, |placed, mapped| {
                        mapped.copy_from_slice(placed)
                    });
                assert!(
                    mapped == actual,
                    "{} maps its placed rows",
                    destination.name
                );
                let resident = seismic_lang::interp::TensorData::encoded(
                    destination.id,
                    vec![rows as usize, columns as usize],
                    super::super::convert(conversion, &extents, &source).unwrap(),
                )
                .unwrap();
                let codes = resident.components(QuantizedComponent::Code).unwrap();
                let scales = resident.components(QuantizedComponent::Scale).unwrap();
                let Some(registry::DecodeComponent::Constant(least)) =
                    recipe.component(QuantizedComponent::CodeMin)
                else {
                    unreachable!("integer codes have a least")
                };
                let least = least.to_f64();
                let scale_bytes = (scale_bits / 8) as usize;
                for (row, placed) in actual.chunks_exact(row_bytes as usize).enumerate() {
                    let first = row * columns as usize;
                    for column in 0..columns as usize {
                        assert_eq!(
                            f64::from(placed[column]),
                            codes[first + column] - least,
                            "{} row {row} column {column}",
                            destination.name
                        );
                    }
                    for (group, stored) in placed[columns as usize..]
                        .chunks_exact(scale_bytes)
                        .enumerate()
                    {
                        let mut bits = [0u8; 8];
                        bits[..scale_bytes].copy_from_slice(stored);
                        let stored = seismic_lang::reference_math::ReferenceScalar::from_bits(
                            reads.scale_dtype,
                            u64::from_le_bytes(bits),
                        )
                        .to_f64();
                        let expected = scales[first + group * scale_group as usize];
                        assert!(
                            stored == expected || stored.is_nan() && expected.is_nan(),
                            "{} row {row} scale {group}: {stored} against {expected}",
                            destination.name
                        );
                    }
                }
            }
            placed.push(destination.name);
        }
        for name in ["q4g32s", "q8g32s"] {
            assert!(placed.contains(&name), "{name} places as scaled codes");
        }
    }

    /// The vector widening of binary16 is `registry::f16_to_f32` for every
    /// binary16, NaN payloads included.
    #[test]
    fn vector_widening_is_the_registry_widening() {
        let halves = (0..=u16::MAX).map(u32::from).collect::<Vec<_>>();
        for words in halves.chunks_exact(4) {
            let mut widened = words.try_into().unwrap();
            super::vector::widen_halves(&mut widened);
            for (word, widened) in words.iter().zip(widened) {
                assert_eq!(
                    widened,
                    registry::f16_to_f32(*word as u16).to_bits(),
                    "{word:#06x}"
                );
            }
        }
    }

    /// Every registered conversion's program writes the interpreter's bytes
    /// for the reference blocks of its GGUF type
    /// (`engine/kernels/tests/support/gguf_vectors`), and for an arbitrary
    /// matrix of a GGUF type under a companion scale grid (its codes, then
    /// its grid), which no ggml type's vectors hold.
    #[test]
    fn programs_repack_reference_blocks_as_the_interpreter() {
        use registry::GgufScales;
        let vectors = std::path::Path::new(
            &std::env::var_os("CARGO_MANIFEST_DIR").expect("cargo sets CARGO_MANIFEST_DIR"),
        )
        .join("../../engine/kernels/tests/support/gguf_vectors");
        for conversion in registry::representation_conversions() {
            let layout = conversion.source_layout;
            let group = u64::from(layout.logical_group);
            let source = |scales| {
                Encoding::ALL
                    .into_iter()
                    .find(|encoding| registry::gguf_source(*encoding, scales, group) == Some(conversion.source))
            };
            let Some(encoding) = source(GgufScales::Own) else {
                assert!(
                    GgufScales::ALL.into_iter().any(|scales| source(scales).is_some()),
                    "a conversion's source is a GGUF type's"
                );
                let extents = [64, group];
                let planes = registry::pseudo_random_bytes(
                    conversion.id.position() as u64,
                    layout.matrices(&extents).unwrap().tensor_bytes() as usize,
                );
                assert_matches_the_interpreter(conversion, &extents, &planes, "planar");
                continue;
            };
            let path = vectors.join(format!("{}.bin", encoding.ggml_name()));
            let file =
                std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            let blocks = u64::from(u32::from_le_bytes(file[..4].try_into().unwrap()));
            let packets = blocks * encoding.block_elements() / group;
            let source = &file[4..][..(packets * u64::from(layout.packet_size)) as usize];
            assert_matches_the_interpreter(conversion, &[packets, group], source, "reference");
        }
    }
}
