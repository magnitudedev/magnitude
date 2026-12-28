//! What a plan prices its bank's holdings with: the generic prior
//! assessment estimates with, from the model's headers and the machine's
//! standing figures alone, never live data or recorded data of a model. A
//! bank slot is worth the decode seconds it saves (the step `C` of the form
//! its slots decode in with the misses its slots leave,
//! [`StreamedLayers::step_seconds`]) times decode steps a second; a prompt
//! pass size the routed prefill seconds its fewer passes save
//! ([`routed_prompt_seconds`]) times requests a second; both rates the
//! workload prior's ([`WorkloadRates::prior`]).

use crate::census::RoutedKind;
use crate::compute::ExpertPass;
use crate::lines::ReadLine;
use crate::streamed::{FormSeconds, HeldSlots, StreamedLayers};
use seismic_measure::pricing::expert_union;
use std::fmt;

/// The load's serving rates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WorkloadRates {
    /// Decode steps a second of serving.
    pub decode_steps_per_s: f64,
    /// The prefill's speed while it runs: tokens a second of prefill.
    pub prefill_tokens_per_s: f64,
    /// Requests a second of serving: each prefills its prompt once, in
    /// whole or from a resumed prefix, so the prompts prefilled a second
    /// too.
    pub requests_per_s: f64,
    /// Requests a second whose input the vision projector encodes.
    pub vision_uses_per_s: f64,
}

impl WorkloadRates {
    /// The rates before the load serves, with no request history to read:
    /// one stream that prefills `prefill_tokens` (the planned context) in
    /// `prefill_seconds`, then decodes `decode_steps` steps of
    /// `step_seconds`, then repeats.
    ///
    /// # Panics
    /// Where a figure is not positive and finite: a load that cannot
    /// prefill or step has no rates.
    pub fn prior(step_seconds: f64, decode_steps: f64, prefill_tokens: f64, prefill_seconds: f64) -> Self {
        for figure in [step_seconds, decode_steps, prefill_tokens, prefill_seconds] {
            assert!(figure.is_finite() && figure > 0.0, "a workload prior needs positive figures, not {figure}");
        }
        let span = prefill_seconds + decode_steps * step_seconds;
        Self {
            decode_steps_per_s: decode_steps / span,
            prefill_tokens_per_s: prefill_tokens / prefill_seconds,
            requests_per_s: 1.0 / span,
            vision_uses_per_s: 0.0,
        }
    }
}

/// A prior's figure past what a launch's coordinates hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PriorOverflow;

impl fmt::Display for PriorOverflow {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a prior's figure exceeds u32")
    }
}

impl std::error::Error for PriorOverflow {}

/// The workload prior before a load serves, with no request history to
/// read: one stream that prefills half the planned context, then decodes
/// the other half, a row at a time. The plan prices its holdings with it,
/// and serving starts every load's meter from it, banked or not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Prior {
    prefill_tokens: u64,
    decode_steps: u64,
    /// The depth a decode step is priced at: the middle of the decode.
    pub decode_depth: u32,
    /// The prefill's launches of `launch_rows` rows each, priced at the
    /// middle of the prompt.
    launch_rows: u32,
    prefill_launches: u64,
    prefill_depth: u32,
    /// The rows of one launch's region of a prompt pass: the widest row
    /// class of a launch.
    pub region_rows: u64,
}

impl Prior {
    /// The prior of a load planning `context` rows of context in launches
    /// of at most `launch_rows` rows, the widest row class of which is
    /// `region_rows`.
    ///
    /// # Panics
    /// Where `launch_rows` or `region_rows` is zero.
    pub fn of(context: u64, launch_rows: u64, region_rows: u64) -> Result<Self, PriorOverflow> {
        assert!(launch_rows > 0, "invariant violated: a prior's launch has at least one row");
        assert!(region_rows > 0, "invariant violated: a prior's region has at least one row");
        let narrow = |figure: u64| u32::try_from(figure).map_err(|_| PriorOverflow);
        let context = context.max(2);
        let prefill_tokens = context / 2;
        let decode_steps = context - prefill_tokens;
        Ok(Self {
            prefill_tokens,
            decode_steps,
            decode_depth: narrow(prefill_tokens + decode_steps / 2)?,
            launch_rows: narrow(launch_rows)?,
            prefill_launches: prefill_tokens.div_ceil(launch_rows),
            prefill_depth: narrow(prefill_tokens / 2)?,
            region_rows,
        })
    }

    /// Expected prefill tokens per prompt in this workload prior.
    pub fn prefill_tokens(&self) -> u64 {
        self.prefill_tokens
    }

    /// Expected decode steps per prompt in this workload prior.
    pub fn decode_steps(&self) -> u64 {
        self.decode_steps
    }

    /// The prior's rates, its decode steps `step_seconds` each and its
    /// prefill's launches priced on the resident step `resident(rows,
    /// depth)`.
    pub fn rates<E>(&self, step_seconds: f64, resident: impl Fn(u32, u32) -> Result<f64, E>) -> Result<WorkloadRates, E> {
        let launch = resident(self.launch_rows, self.prefill_depth)?;
        let prefill_seconds = self.prefill_launches as f64 * launch;
        Ok(WorkloadRates::prior(step_seconds, self.decode_steps as f64, self.prefill_tokens as f64, prefill_seconds))
    }
}

/// Consecutive or not, the streamed layers of one routed kind: their kind
/// ([`ExpertPass::kind`]), its experts, the experts a row selects, how
/// many layers are of it, and the bytes of one merged expert output row
/// (`[H] A` in `merged.experts`, `0` when unspecified).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassLayers {
    pub kind: RoutedKind,
    pub experts: u64,
    pub selected: u64,
    pub layers: u64,
    pub merged_row_bytes: u64,
}

impl PassLayers {
    /// The streamed layers of `passes` grouped by their routed kind, each
    /// layer's `experts` in decoder order, `selected` a row, in order of
    /// first appearance (with `merged_row_bytes = 0`).
    ///
    /// # Panics
    /// Where two layers of one kind have other experts.
    pub fn of(passes: &ExpertPass, experts: impl IntoIterator<Item = u64>, selected: u64) -> Vec<Self> {
        Self::of_with_rows(passes, experts.into_iter().map(|e| (e, 0)), selected)
    }

    /// The streamed layers of `passes` grouped by their routed kind, each
    /// layer's `(experts, merged_row_bytes)` in decoder order, `selected` a
    /// row, in order of first appearance.
    ///
    /// # Panics
    /// Where two layers of one kind disagree on `experts` or `merged_row_bytes`.
    pub fn of_with_rows(
        passes: &ExpertPass,
        layers: impl IntoIterator<Item = (u64, u64)>,
        selected: u64,
    ) -> Vec<Self> {
        let mut kinds = Vec::<Self>::new();
        for (layer, (experts, merged_row_bytes)) in layers.into_iter().enumerate() {
            let kind = passes.kind(layer);
            match kinds.iter_mut().find(|known| known.kind == kind) {
                Some(known) => {
                    assert_eq!(known.experts, experts, "invariant violated: layers of {kind:?} have other experts");
                    assert_eq!(
                        known.merged_row_bytes, merged_row_bytes,
                        "invariant violated: layers of {kind:?} have other merged row bytes"
                    );
                    known.layers += 1;
                }
                None => kinds.push(Self {
                    kind,
                    experts,
                    selected,
                    layers: 1,
                    merged_row_bytes,
                }),
            }
        }
        kinds
    }
}

/// How a prompt pass executes its grouped expert projection:
/// - `chunk_div`: number of sequential block chunks (`pass_chunk_div >= 1`)
///   that `routed_experts` splits its grouped blocks into to bound
///   intermediate VRAM scratch.
/// - `experts_shared`: whether `merged.experts` (`[B, T, H] A`) is placed in
///   host-mapped shared memory (`Store::Shared`, written and read across the
///   host link) instead of device memory (`Store::Device`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PassForm {
    pub chunk_div: u64,
    pub experts_shared: bool,
}

impl PassForm {
    /// Unchunked, device-resident grouped expert pass (`chunk_div = 1`,
    /// `experts_shared = false`).
    pub const DEVICE: Self = Self { chunk_div: 1, experts_shared: false };
}

/// Minimum sequential kernel launches per extra chunk in `routed_experts`
/// (`grids`, `expand`, `down`).
const CHUNK_LAUNCHES: u64 = 3;

/// Per-expert block height (`TILE_ROWS`) that grouped prefill pads each active
/// expert's token list to.
pub const ROUTED_TILE_ROWS: u64 = 32;

/// Expected GEMM rows executed for `choices` routed token-expert assignments
/// across `experts` active experts when each active expert pads to a multiple
/// of [`ROUTED_TILE_ROWS`]: at least one full tile per active expert, and half
/// a tile of trailing zero-padding on average.
pub(crate) fn routed_padded_choices(experts: f64, choices: f64) -> f64 {
    let tile = ROUTED_TILE_ROWS as f64;
    if experts > 0.0 {
        (choices + experts * ((tile - 1.0) / 2.0)).max(experts * tile)
    } else {
        0.0
    }
}

/// The routed seconds a prompt of `prompt_rows` rows takes in passes over
/// `launches` launches of `region_rows` rows each, on the executor's costs
/// (`passes`): each pass reads, at every routed layer, the union its rows
/// choose of the layer's experts ([`expert_union`]), and computes their
/// choices (padded to [`ROUTED_TILE_ROWS`] per active expert), each routed kind
/// once at its layers' count; and it reads from storage the misses of that
/// union a partial bank does not hold (`reads`, a pass's seconds by its rows;
/// none where the bank holds every expert). Fewer, longer passes read each
/// expert fewer times, from the device's memory and from storage alike, and
/// pay per-expert tile padding fewer times.
///
/// # Panics
/// Where `region_rows` or `launches` is zero, or their product overflows `u64`.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn routed_prompt_seconds(
    passes: &ExpertPass,
    routed: &[PassLayers],
    windows: u64,
    region_rows: u64,
    prompt_rows: u64,
    launches: u64,
    reads: &dyn Fn(u64) -> f64,
) -> f64 {
    routed_prompt_seconds_for(passes, routed, windows, region_rows, prompt_rows, launches, PassForm::DEVICE, None, reads)
}

/// [`routed_prompt_seconds`] for a specific grouped-pass execution form
/// ([`PassForm`]):
/// - When `form.chunk_div > 1`, each extra chunk (`chunk_div - 1`) in
///   `routed_experts` adds [`CHUNK_LAUNCHES`] sequential kernel launches per
///   layer per window per pass plus boundary expert weight re-reads across
///   adjacent chunks.
/// - When `form.experts_shared` is true, `merged.experts` (`[B, T, H] A`) lies
///   in host-mapped shared memory (`Store::Shared`) instead of device memory
///   (`Store::Device`), so every live routed choice (`rows * selected`) pays
///   one write (`routed_experts` down epilogue) and one read (`routed_combine`
///   / `routed_scatter`) across the host link at the net link-vs-VRAM penalty
///   ([`ExpertPass::shared_activation_penalty_s_per_byte`]).
///
/// # Panics
/// Where `region_rows` or `launches` is zero, or their product overflows `u64`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn routed_prompt_seconds_for(
    passes: &ExpertPass,
    routed: &[PassLayers],
    windows: u64,
    region_rows: u64,
    prompt_rows: u64,
    launches: u64,
    form: PassForm,
    shared_s_per_byte: Option<f64>,
    reads: &dyn Fn(u64) -> f64,
) -> f64 {
    assert!(region_rows > 0, "invariant violated: a prompt pass's region has at least one row");
    assert!(launches > 0, "invariant violated: a prompt pass runs at least one launch");
    let pass_rows = region_rows.checked_mul(launches).expect("invariant violated: a prompt pass's rows overflow u64");
    let windows = windows.max(1) as f64;
    let extra_chunks = form.chunk_div.max(1) - 1;
    let launch_s = passes.launch_seconds();
    let shared_penalty_spb = if form.experts_shared {
        passes.shared_activation_penalty_s_per_byte(shared_s_per_byte)
    } else {
        0.0
    };
    let one = |rows: u64| -> f64 {
        routed
            .iter()
            .map(|kind| {
                let union = expert_union(kind.experts, kind.selected, rows);
                let experts = union / windows;
                let choices = (rows * kind.selected) as f64 / windows;
                let compute_and_weights = passes.kind_seconds(
                    kind.kind,
                    experts,
                    routed_padded_choices(experts, choices),
                );
                let chunk_overhead = if extra_chunks > 0 {
                    let boundary_experts = (extra_chunks as f64).min(experts);
                    (extra_chunks * CHUNK_LAUNCHES) as f64 * launch_s
                        + passes.kind_weight_seconds(kind.kind, boundary_experts)
                } else {
                    0.0
                };
                // Each live choice writes `[H] A` to `merged.experts` (down
                // epilogue) and reads `[H] A` back (combine/scatter).
                let shared_overhead = if shared_penalty_spb > 0.0 && kind.merged_row_bytes > 0 {
                    let live_bytes = (rows * kind.selected) as f64 * kind.merged_row_bytes as f64;
                    2.0 * live_bytes * shared_penalty_spb
                } else {
                    0.0
                };
                kind.layers as f64 * (windows * (compute_and_weights + chunk_overhead) + shared_overhead)
            })
            .sum::<f64>()
            + reads(rows)
    };
    let (whole, rest) = (prompt_rows / pass_rows, prompt_rows % pass_rows);
    whole as f64 * one(pass_rows) + if rest > 0 { one(rest) } else { 0.0 }
}

/// The prices of one bank's holdings under the workload prior: its layers
/// and their passes, its routed kinds, its windows, the model store's read
/// line, `C` the step at the prior's row and depth in each form, the
/// prior's rates, and the rows of a pass's region and of a prompt.
pub struct BankPrices {
    layers: StreamedLayers,
    pass: ExpertPass,
    routed: Vec<PassLayers>,
    windows: u64,
    read: ReadLine,
    compute: FormSeconds,
    rates: WorkloadRates,
    region_rows: u64,
    prompt_rows: u64,
    decode_rows: u64,
    shared_s_per_byte: Option<f64>,
    tier_dma: Option<ReadLine>,
}

impl BankPrices {
    /// The prices of a bank of `layers`, its passes `pass` over `routed`, in
    /// `windows` windows, its file reads along `read`, its step `compute`
    /// in each form, under `rates`, its passes' regions `region_rows` rows,
    /// its prompts `prompt_rows`, and decode/verify passes of up to
    /// `decode_rows` rows.
    ///
    /// # Panics
    /// Where `region_rows` or `decode_rows` is zero.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        layers: StreamedLayers,
        pass: ExpertPass,
        routed: Vec<PassLayers>,
        windows: u64,
        read: ReadLine,
        compute: FormSeconds,
        rates: WorkloadRates,
        region_rows: u64,
        prompt_rows: u64,
        decode_rows: u64,
    ) -> Self {
        assert!(region_rows > 0, "invariant violated: a bank's prompt region has at least one row");
        assert!(decode_rows > 0, "invariant violated: a bank's decode row budget is at least one row");
        Self {
            layers,
            pass,
            routed,
            windows,
            read,
            compute,
            rates,
            region_rows,
            prompt_rows,
            decode_rows,
            shared_s_per_byte: None,
            tier_dma: None,
        }
    }

    /// Attach a measured host-mapped SM-pull / zero-copy rate (`seconds / byte`)
    /// for pricing host-shared `merged.experts` passes (`PassForm::experts_shared`).
    pub fn with_shared_s_per_byte(mut self, shared_s_per_byte: Option<f64>) -> Self {
        self.shared_s_per_byte = shared_s_per_byte.filter(|spb| spb.is_finite() && *spb > 0.0);
        self
    }

    /// Attach the measured CE H2D DMA line for pricing asynchronous host-tier
    /// prefill fills (`tier_copy_dma`) in [`Self::prompt_seconds_for`].
    pub fn with_tier_dma(mut self, tier_dma: Option<ReadLine>) -> Self {
        self.tier_dma = tier_dma;
        self
    }

    /// A decode step's seconds holding `held` of each layer's experts.
    pub fn step_seconds(&self, held: &HeldSlots) -> f64 {
        self.layers.step_seconds(None, self.read, held, 1.0, self.compute).total_seconds
    }

    /// A whole-context prompt's routed seconds in unchunked, device-resident
    /// passes of `launches` launches holding `held` ([`Self::prompt_seconds_for`]
    /// at [`PassForm::DEVICE`]).
    pub fn prompt_seconds(&self, launches: u64, held: &HeldSlots) -> f64 {
        self.prompt_seconds_for(launches, held, PassForm::DEVICE)
    }

    /// A whole-context prompt's routed seconds in passes of `launches`
    /// launches holding `held` under `form`: each pass's compute, the reads of
    /// its misses ([`StreamedLayers::pass_reads`]), chunked-pass overhead
    /// (`form.chunk_div > 1`), and host-link traffic for `merged.experts` when
    /// `form.experts_shared` is set.
    pub fn prompt_seconds_for(&self, launches: u64, held: &HeldSlots, form: PassForm) -> f64 {
        let reads = |rows: u64| self.layers.pass_reads(self.read, self.tier_dma, held, rows as f64);
        routed_prompt_seconds_for(
            &self.pass,
            &self.routed,
            self.windows,
            self.region_rows,
            self.prompt_rows,
            launches,
            form,
            self.shared_s_per_byte,
            &reads,
        )
    }

    /// A whole-context prompt's resident routed seconds in the unwindowed
    /// resident form (`windows = 1`, `launches = 1` of `region_rows`, zero
    /// storage misses): the routed component inside
    /// [`WorkloadRates::prefill_tokens_per_s`].
    pub fn resident_routed_prompt_seconds(&self) -> f64 {
        routed_prompt_seconds(&self.pass, &self.routed, 1, self.region_rows, self.prompt_rows, 1, &|_| 0.0)
    }

    /// The prior's rates.
    pub fn rates(&self) -> WorkloadRates {
        self.rates
    }

    /// The model store's read line.
    pub fn read(&self) -> ReadLine {
        self.read
    }

    /// Seconds to reload `evicted_bytes` of resident bank slots displaced by a
    /// prompt pass's working set: along the measured host-tier DMA line when
    /// `from_host_tier` is true, else along the model store's read line.
    pub fn refill_seconds(&self, evicted_bytes: u64, from_host_tier: bool) -> f64 {
        if evicted_bytes == 0 {
            return 0.0;
        }
        let line = if from_host_tier {
            self.tier_dma.unwrap_or(self.read)
        } else {
            self.read
        };
        line.seconds(evicted_bytes)
    }

    /// The free records the model store's path needs for moves of `bytes`
    /// stored bytes, the bank holding `held` ([`PathRecords::of`]), with
    /// lookahead hints spanning `hint_leads` layers ahead
    /// (`designs/streamed-decode.md` §5, §6.4): each read ahead holds its
    /// staging record across its own read `λ + b·D⁻¹` plus queueing behind
    /// the `hint_leads` layers of demand reads (`hint_leads · reads / L`),
    /// and each move's victim is released after the mean deadline-ordered
    /// wait ([`PathRecords::release`]) of a decode step at `held` and its
    /// reads; none where the line has no bandwidth term.
    ///
    /// Plan-time pricing: the size that minimises the step weighs a record
    /// more of reserve, a slot less (its misses' rise on the placement
    /// shadows' miss curve, times their read), against the reads it unblocks
    /// (the path's rate times the chance a move finds no free record).
    /// Neither marginal is priced before the load runs, so the plan holds
    /// the mean release's records and leaves that trade to the running
    /// load.
    pub fn paths(&self, bytes: u64, held: &HeldSlots, saturation_bytes: u64) -> Option<PathRecords> {
        let layers: u64 = self.routed.iter().map(|kind| kind.layers).sum();
        self.layers.path_records(self.read, self.compute, bytes, held, layers, self.decode_rows, saturation_bytes)
    }
}

/// The free records a path needs so that no move it starts is ever blocked
/// by a missing one: the records its moves hold from issue to landing at
/// the rate it reads them (`ahead`, staging records), and those beside them
/// whose victims the device still reads (`reserve`, the tier records kept
/// free). Each is the path's rate times a measured time: a move's read
/// plus its demand queue wait across the hint window, and its read with
/// its victim's release after it (`designs/streamed-decode.md` §5, §6.4).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PathRecords {
    pub ahead: u64,
    pub reserve: u64,
}

impl PathRecords {
    /// No records: a bank that reads nothing ahead.
    pub const NONE: Self = Self { ahead: 0, reserve: 0 };

    /// The records of a path reading moves of `bytes` stored bytes along
    /// `line`, each read ahead queued `queue` seconds behind demand reads
    /// across the hint window (`hint_leads · reads / L`) and each move's
    /// victim released `release` seconds after the move lands
    /// (`designs/streamed-decode.md` §5, §6.4). By Little's Law at the path's
    /// rate `1 / (b·D⁻¹)`: a read ahead holds its staging record for
    /// `read + queue` (`ahead = ⌈(λ + b·D⁻¹ + queue)/(b·D⁻¹)⌉`), and its
    /// victim is held `release` beyond the read
    /// (`reserve = max(ahead, ⌈(λ + b·D⁻¹ + release)/(b·D⁻¹)⌉)`).
    /// None where a move costs no transfer time (a line without a bandwidth
    /// term, as memory's): its rate is no line's to give.
    pub fn of(line: ReadLine, bytes: u64, queue: f64, release: f64) -> Option<Self> {
        let transfer = line.transfer_seconds(bytes as f64);
        if transfer <= 0. {
            return None;
        }
        assert!(queue >= 0., "invariant violated: a move queued {queue} s behind demand");
        assert!(release >= 0., "invariant violated: a victim released {release} s after its move");
        let read = line.seconds(bytes);
        let records = |seconds: f64| (seconds / transfer).ceil() as u64;
        let ahead = records(read + queue);
        let reserve = records(read + release).max(ahead);
        Some(Self { ahead, reserve })
    }

    /// The mean time from a move's issue to its victim's release, for moves
    /// a decode step of `step` seconds issues earliest deadline first while
    /// its reads take `reads` of them. A move for layer fraction `x` of the
    /// next step evicts a victim of layer `x` of this one, free once the
    /// device passes `x`, at `x·step`; issued in layer order at the path's
    /// pace, it starts at `x·reads`. So it waits `x·(step − reads)`, whose
    /// mean over the layers is `(step − reads)/2`. A step its reads fill
    /// releases each victim as its move is issued.
    pub fn release(step: f64, reads: f64) -> f64 {
        (step - reads).max(0.) / 2.
    }

    /// Effective transfer-seconds of peak simultaneous unreleased victims
    /// across a decode step of `step` seconds whose reads take `reads` seconds.
    ///
    /// Issuing `N = reads / transfer` moves at the path's full rate during
    /// `[0, reads]` while victims release at `x·step` reaches its peak at
    /// `t = reads`, when all `N` moves are issued and `reads / step` of layers
    /// have already passed: `V_max = N · (1 − reads / step)`. Multiplied by
    /// `transfer` for [`Self::of`], this is `reads · (step − reads).max(0) / step`:
    /// zero when `reads == 0` (no moves, no victims) or `reads >= step`
    /// (drive-bound), equal to `release(step, reads)` at `reads == step / 2`,
    /// and strictly bounded by `reads` so high hit rates never inflate
    /// `reserve` past the step's actual miss count.
    pub fn release_load(step: f64, reads: f64) -> f64 {
        if step <= 0. || reads <= 0. {
            return 0.;
        }
        reads * (step - reads).max(0.) / step
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compute::HostReads;
    use seismic_measure::pricing::{Format, Rates};

    fn empty_pass() -> ExpertPass {
        let rates = Rates {
            activation: Format("bf16"),
            weights: Vec::new(),
            flops: Vec::new(),
            history: Vec::new(),
            launch: 0.,
            decode: None,
        };
        ExpertPass::new(rates, Vec::new(), HostReads::Read)
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn prior_rejects_zero_launch_rows() {
        let _ = Prior::of(1024, 0, 16);
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn prior_rejects_zero_region_rows() {
        let _ = Prior::of(1024, 16, 0);
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn routed_prompt_seconds_rejects_zero_region_rows() {
        let pass = empty_pass();
        let _ = routed_prompt_seconds(&pass, &[], 1, 0, 128, 1, &|_| 0.);
    }

    #[test]
    #[should_panic(expected = "invariant violated")]
    fn routed_prompt_seconds_rejects_zero_launches() {
        let pass = empty_pass();
        let _ = routed_prompt_seconds(&pass, &[], 1, 16, 128, 0, &|_| 0.);
    }
}
