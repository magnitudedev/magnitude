//! Time for streamed decode's rates: the token clock, each tier's turnover,
//! the window every rate is measured over, and the holds of choices paid once
//! a change (`designs/streamed-decode-ranking.md` §3.1, §3.2, §3.6).
//!
//! Every lead, window, τ, stay and hold is a difference on one clock, and
//! every rate rolls on one turnover's epochs, so no reader keeps time of its
//! own.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard};

use super::watcher::Step;

/// A position or duration on the token axis: tokens emitted before a step.
///
/// Stored as an exact integer part (`whole`) plus a normalized fractional part
/// (`0.0 <= frac < 1.0`) so advancing the clock across powers of two never
/// loses precision to IEEE-754 rounding when differences are taken later.
#[derive(Clone, Copy, Debug, Default, PartialEq, PartialOrd)]
pub(crate) struct Tokens {
    whole: u64,
    frac: f64,
}

/// Monotonic identifier of the physical tier/residency regime under which
/// decode pass prices and miss deltas are measured.
///
/// Advances whenever any physical residency/tier input changes: tier capacity
/// resize (compute or host tier), host-tier completion (`tier_complete`),
/// per-layer `(POLICY_WHOLE, POLICY_RESOLVED)` residency policy, async DMA
/// link staging activation (`LinkMover` `MAP_STAGE`), or cover-read activity.
/// Learned prices keyed by `RegimeEpoch` become inapplicable by construction
/// the instant the physical regime changes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RegimeEpoch(u64);

impl RegimeEpoch {
    pub(crate) const ZERO: Self = Self(0);

    pub(crate) const fn new(epoch: u64) -> Self {
        Self(epoch)
    }

    pub(crate) const fn get(self) -> u64 {
        self.0
    }

    pub(crate) const fn next(self) -> Self {
        Self(self.0 + 1)
    }
}

/// The physical residency/tier state that governs decode pass cost and miss
/// service paths. Any change to these fields advances [`Times::regime_epoch`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct ResidencyState {
    /// Whether the host tier (or single store) keeps every expert (no file misses).
    pub(crate) tier_complete: bool,
    /// FNV-1a fingerprint of per-layer `(whole, resolved)` policy flags.
    pub(crate) policy_hash: u64,
    /// Whether async DMA link staging (`LinkMover` `MAP_STAGE`) is active.
    pub(crate) link_staging: bool,
    /// Whether background cover reads are competing on the drive.
    pub(crate) covering: bool,
}

/// Stable 64-bit FNV-1a fingerprint of per-layer `(whole, resolved)` residency
/// policy flags.
pub(crate) fn policy_fingerprint(flags: impl IntoIterator<Item = (bool, bool)>) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    let mut hash = OFFSET_BASIS;
    for (whole, resolved) in flags {
        let byte = (u8::from(whole) << 1) | u8::from(resolved);
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}

impl Tokens {
    pub(crate) const ZERO: Self = Self { whole: 0, frac: 0.0 };
    pub(crate) const ONE: Self = Self { whole: 1, frac: 0.0 };

    /// Panics where `tokens` is not finite and at least zero: no position
    /// on the clock is either.
    pub(crate) fn new(tokens: f64) -> Self {
        assert!(tokens.is_finite() && tokens >= 0.0, "{tokens} tokens is no position on the clock");
        let floor = tokens.floor();
        assert!(floor < (u64::MAX as f64), "{tokens} tokens exceeds clock range");
        let whole = floor as u64;
        let frac = tokens - floor;
        if frac >= 1.0 {
            Self { whole: whole.checked_add(1).expect("token clock overflow"), frac: 0.0 }
        } else if frac == 0.0 {
            Self { whole, frac: 0.0 }
        } else {
            Self { whole, frac }
        }
    }

    /// Exact whole-plus-rational token advance: `whole + numerator / denominator`.
    pub(crate) fn from_ratio(whole: u64, numerator: u64, denominator: u32) -> Self {
        assert!(denominator > 0, "token ratio denominator must be positive");
        let denom = u64::from(denominator);
        let mut total_whole = whole.checked_add(numerator / denom).expect("token clock overflow");
        let rem = numerator % denom;
        let mut frac = rem as f64 / denom as f64;
        if frac >= 1.0 {
            total_whole = total_whole.checked_add(1).expect("token clock overflow");
            frac = 0.0;
        }
        Self { whole: total_whole, frac }
    }

    pub(crate) const fn whole(self) -> u64 {
        self.whole
    }

    pub(crate) fn get(self) -> f64 {
        self.whole as f64 + self.frac
    }

    /// Exact sum of two token positions/durations, carrying fractional overflow
    /// into `whole` without losing whole tokens to IEEE-754 power-of-two shifts.
    pub(crate) fn add(self, rhs: Self) -> Self {
        let mut whole = self.whole.checked_add(rhs.whole).expect("token clock overflow");
        let sum = self.frac + rhs.frac;
        let frac = if sum >= 1.0 {
            whole = whole.checked_add(1).expect("token clock overflow");
            let carry = sum - 1.0;
            if carry == 0.0 { 0.0 } else { carry }
        } else if sum == 0.0 {
            0.0
        } else {
            sum
        };
        Self { whole, frac }
    }

    /// The tokens from `earlier` to `self`. Panics where `earlier` is
    /// later: the clock never runs back.
    pub(crate) fn since(self, earlier: Self) -> Self {
        assert!(earlier <= self, "{earlier:?} is after {self:?}");
        if self.frac >= earlier.frac {
            let frac = self.frac - earlier.frac;
            Self { whole: self.whole - earlier.whole, frac: if frac == 0.0 { 0.0 } else { frac } }
        } else {
            let whole = self.whole - earlier.whole - 1;
            let frac = 1.0 - (earlier.frac - self.frac);
            if frac >= 1.0 {
                Self { whole: whole + 1, frac: 0.0 }
            } else {
                Self { whole, frac }
            }
        }
    }
}

/// What a decode step's requests emitted: one token for a front or plain
/// pass, one plus its accepted rows for a verify pass, the mean over
/// requests.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Advance {
    /// Known at registration: a front or plain pass's exact rows.
    Known(Tokens),
    /// A verify step of `requests` passes before every verdict: at least
    /// its exact row, 1. Final once each request is decided
    /// ([`Times::decided`]).
    Pending { requests: u32 },
}

/// A registered step's advance as the clock holds it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Emitted {
    Known(Tokens),
    /// `decided` of `requests` verdicts in, `accepted` rows among them.
    Pending { requests: u32, decided: u32, accepted: u64 },
}

/// The token clock (§3.1). Written by the step's registration before its
/// launch is queued and by a verify verdict, both through [`Times`] so
/// that every turnover counts the step it registers; a verify pass is not
/// pipelined behind its own verdict, so every step's position is final
/// before its launch.
pub(crate) struct Clock {
    /// The latest `behind` registered steps, oldest first: the steps a
    /// reader may still ask for. Each is (step, position, advance).
    ring: VecDeque<(Step, Tokens, Emitted)>,
    behind: usize,
    /// The position after the newest step whose advance is known.
    total: Tokens,
}

impl Clock {
    /// A clock keeping the latest `behind` registered steps: its owner sizes
    /// it to the steps in flight plus the farthest a reader looks back.
    /// Panics where `behind` is 0: the latest step is always readable.
    pub(crate) fn new(behind: usize) -> Self {
        assert!(behind > 0, "a clock keeps at least the latest step");
        Self { ring: VecDeque::with_capacity(behind), behind, total: Tokens::ZERO }
    }

    /// Registers decode step `step` with what it emits; a prompt chunk is
    /// not registered and advances nothing. Panics where `step` is not after
    /// the latest registered, or its predecessor's advance is still pending,
    /// or the advance is below a step's minimum, one token from one request.
    fn register(&mut self, step: Step, advance: Advance) {
        if let Some(&(latest, _, emitted)) = self.ring.back() {
            assert!(step > latest, "step {step} registered after step {latest}");
            assert!(
                matches!(emitted, Emitted::Known(_)),
                "step {step} registered before step {latest}'s verdicts"
            );
        }
        let emitted = match advance {
            Advance::Known(tokens) => {
                assert!(tokens.whole() >= 1, "step {step} emits {tokens:?}, below one token");
                Emitted::Known(tokens)
            }
            Advance::Pending { requests } => {
                assert!(requests > 0, "verify step {step} has no requests");
                Emitted::Pending { requests, decided: 0, accepted: 0 }
            }
        };
        if self.ring.len() == self.behind {
            self.ring.pop_front();
        }
        self.ring.push_back((step, self.total, emitted));
        if let Emitted::Known(tokens) = emitted {
            self.total = self.total.add(tokens);
        }
    }

    /// One request's verdict of verify step `step`: `accepted` of its rows
    /// stood. A discarded or closed request's pass is decided with 0 (its
    /// exact row), so the step's advance stays at least 1. The step's
    /// advance is the mean over its requests once all are decided. Panics
    /// where `step` is not pending, or has more verdicts than requests.
    fn decided(&mut self, step: Step, accepted: u32) {
        // Only the latest step can be pending: its successor registers
        // after its verdicts.
        let Some((latest, _, Emitted::Pending { requests, decided, accepted: rows })) = self.ring.back_mut() else {
            panic!("step {step} decided while no step is pending");
        };
        assert_eq!(*latest, step, "step {step} decided while step {latest} is pending");
        *decided += 1;
        *rows += u64::from(accepted);
        if *decided == *requests {
            let advance = Tokens::from_ratio(1, *rows, *requests);
            self.ring.back_mut().expect("the pending step").2 = Emitted::Known(advance);
            self.total = self.total.add(advance);
        }
    }

    /// `step`'s position. Panics where `step` has left the ring or was never
    /// registered: a reader past the ring is an invariant violation.
    pub(crate) fn at(&self, step: Step) -> Tokens {
        let found = self.ring.binary_search_by_key(&step, |&(registered, ..)| registered);
        let Ok(index) = found else {
            panic!("step {step} is not on the clock's ring of {:?}", self.ring.iter().map(|entry| entry.0).collect::<Vec<_>>());
        };
        self.ring[index].1
    }

    /// Tokens through the latest begun step, counted at its advance if known,
    /// else at its minimum, 1. Zero before any decode step. Every τ and ā
    /// reads this T.
    pub(crate) fn through_latest(&self) -> Tokens {
        match self.ring.back() {
            Some(&(_, position, Emitted::Pending { .. })) => position.add(Tokens::ONE),
            _ => self.total,
        }
    }

    /// The latest begun step's sequence; `None` before any decode step.
    pub(crate) fn latest(&self) -> Option<Step> {
        self.ring.back().map(|&(step, _, _)| step)
    }

    /// The latest begun step's position; `None` before any decode step.
    fn latest_position(&self) -> Option<Tokens> {
        self.ring.back().map(|&(_, position, _)| position)
    }
}

/// A tier of a group's records (§3.2): tier `0` (`COMPUTE`), what the GPU
/// computes from (the bank beside a host tier, the one store on unified
/// memory), tier `1` (`HOST`), the host tier beside a bank, and any deeper
/// tier `TierId(n)` in an N-tier hierarchy.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct TierId(pub(crate) u8);

impl TierId {
    /// Tier 0: the memory the GPU computes from.
    pub(crate) const COMPUTE: Self = Self(0);
    /// Tier 1: host RAM beside a discrete GPU.
    pub(crate) const HOST: Self = Self(1);

    pub(crate) const fn index(self) -> usize {
        self.0 as usize
    }
}

/// Alias for [`TierId`] within the experts subsystem.
pub(crate) type Tier = TierId;

/// Which consumer of τ is asking (§3.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Reader {
    /// Prices a move it may make: admission, promotion, a seed's
    /// displacement, a write-back, a shadow's simulated landing. The move is
    /// counted in.
    Move,
    /// Makes no move: a shrink's eviction order, telemetry.
    Observe,
}

/// A turnover as one reader sees it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Horizon {
    /// τ tokens, finite and positive.
    Tokens(Tokens),
    /// An observer before the first move: rank by the τ → ∞ limit order.
    Unbounded,
}

/// The counts of one complete epoch of a turnover.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Span {
    pub(crate) tokens: Tokens,
    pub(crate) steps: u64,
    pub(crate) moves: u64,
}

/// The running epoch's counts; its tokens are the clock's since its start.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Counts {
    steps: u64,
    moves: u64,
}

/// One tier's turnover (§3.2): per (group, tier), plus one bank-wide over
/// every tier-0 record for global rates. A move is a landing that fills or
/// replaces a record; seeds, shrink evictions and lends are not moves.
///
/// Its counts start at the latest begun step, that step counted in (at the
/// load, before any step, nothing is): so once any decode step has begun,
/// every window holds a step and T ≥ 1, a resize's included.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Turnover {
    /// Fewer than K moves since the load or the last resize: the window is
    /// all of it.
    Unturned { epoch: u64, since: Tokens, running: Counts },
    /// The last complete epoch and the running one.
    Turned { epoch: u64, previous: Span, since: Tokens, running: Counts },
}

impl Turnover {
    /// A turnover at `clock`'s latest begun step, nothing else counted.
    pub(crate) fn new(clock: &Clock) -> Self {
        Self::started(0, clock)
    }

    /// Epoch `epoch` restarted `Unturned` at `clock`'s latest begun step.
    fn started(epoch: u64, clock: &Clock) -> Self {
        match clock.latest_position() {
            Some(since) => Self::Unturned { epoch, since, running: Counts { steps: 1, moves: 0 } },
            None => Self::Unturned { epoch, since: Tokens::ZERO, running: Counts::default() },
        }
    }

    /// A move at `clock`'s T; closes the epoch where it brings the running
    /// moves to `records` on a non-empty running span (`running.steps > 0`).
    /// Further moves before the next decode step belong to the step that just
    /// closed `previous`, so they count into `previous.moves` rather than
    /// closing a zero-step epoch. Returns the epoch now running. Panics where
    /// `records` is 0: a move fills a record.
    pub(crate) fn moved(&mut self, clock: &Clock, records: u64) -> u64 {
        assert!(records > 0, "a move into a tier of no records");
        let now = clock.through_latest();
        match self {
            Self::Turned { previous, running, .. } if running.steps == 0 => {
                previous.moves += 1;
            }
            Self::Unturned { epoch, since, running } | Self::Turned { epoch, since, running, .. } => {
                running.moves += 1;
                if running.moves >= records && running.steps > 0 {
                    let previous = Span { tokens: now.since(*since), steps: running.steps, moves: running.moves };
                    *self = Self::Turned { epoch: *epoch + 1, previous, since: now, running: Counts::default() };
                }
            }
        }
        self.epoch()
    }

    /// A decode step begun, counted in S.
    pub(crate) fn stepped(&mut self) {
        match self {
            Self::Unturned { running, .. } | Self::Turned { running, .. } => running.steps += 1,
        }
    }

    /// A resize: closes the running epoch and restarts the counts
    /// `Unturned` at `clock`'s latest begun step, so no epoch measured at
    /// the old capacity is read as a turnover at the new one. Returns the
    /// epoch now running.
    pub(crate) fn resized(&mut self, clock: &Clock) -> u64 {
        *self = Self::started(self.epoch() + 1, clock);
        self.epoch()
    }

    /// τ for `reader` with `records` records, T from `clock`. `None` only
    /// before the first decode step, when no reader asks; a caller there is
    /// an invariant violation and unwraps. Panics where `records` is 0: no
    /// reader ranks in a tier of no records.
    pub(crate) fn horizon(&self, reader: Reader, records: u64, clock: &Clock) -> Option<Horizon> {
        assert!(records > 0, "a horizon asked of a tier of no records");
        let window = self.window(clock)?;
        let capacity = records as f64 * window.tokens.get();
        Some(match (reader, window.moves) {
            (Reader::Observe, 0) => Horizon::Unbounded,
            (Reader::Observe, moves) => Horizon::Tokens(Tokens::new(capacity / moves as f64)),
            (Reader::Move, moves) => Horizon::Tokens(Tokens::new(capacity / (moves + 1) as f64)),
        })
    }

    /// ā: tokens per decode step over the window, T/S. Exactly 1 at the
    /// first step; `None` before it.
    pub(crate) fn tokens_per_step(&self, clock: &Clock) -> Option<f64> {
        self.window(clock).map(|window| window.tokens.get() / window.steps as f64)
    }

    /// The epoch now running; it only grows.
    pub(crate) fn epoch(&self) -> u64 {
        match self {
            Self::Unturned { epoch, .. } | Self::Turned { epoch, .. } => *epoch,
        }
    }

    /// The window: the last complete epoch, if any, and the running one,
    /// through `clock`'s latest begun step; `None` while it holds no step.
    fn window(&self, clock: &Clock) -> Option<Span> {
        let (previous, since, running) = match self {
            Self::Unturned { since, running, .. } => (Span::default(), since, running),
            Self::Turned { previous, since, running, .. } => (*previous, since, running),
        };
        let window = Span {
            tokens: previous.tokens.add(clock.through_latest().since(*since)),
            steps: previous.steps + running.steps,
            moves: previous.moves + running.moves,
        };
        if window.steps == 0 {
            return None;
        }
        assert!(window.tokens.whole() >= window.steps, "{window:?}: a step emits at least one token");
        Some(window)
    }
}

/// What a window counts: a tally that adds and is empty by default.
pub(crate) trait Tally: Default + Clone {
    fn is_empty(&self) -> bool;
}

/// A rate measured over the last epoch with an outcome and the running one
/// (§3.2): two tallies, rolled lazily on the epoch its owner names.
#[derive(Clone, Debug)]
pub(crate) struct Window<T: Tally> {
    epoch: u64,
    previous: T,
    current: T,
}

impl<T: Tally> Window<T> {
    pub(crate) fn new(epoch: u64) -> Self {
        Self { epoch, previous: T::default(), current: T::default() }
    }

    /// The tally to count into at `epoch`, after rolling. Panics where
    /// `epoch` regresses.
    pub(crate) fn count(&mut self, epoch: u64) -> &mut T {
        self.roll(epoch);
        &mut self.current
    }

    /// The window's two tallies, (previous, current), at `epoch`, after
    /// rolling; `None` until the first count with an outcome, never again
    /// after it. Panics where `epoch` regresses.
    pub(crate) fn read(&mut self, epoch: u64) -> Option<(&T, &T)> {
        self.roll(epoch);
        (!self.previous.is_empty() || !self.current.is_empty()).then_some((&self.previous, &self.current))
    }

    /// The window's non-empty tallies as of `epoch` without rolling in place:
    /// `(previous, current)` at `self.epoch`, or the surviving latest epoch
    /// once `epoch` has advanced past it. Panics where `epoch` regresses.
    pub(crate) fn snapshot(&self, epoch: u64) -> Option<(&T, Option<&T>)> {
        assert!(epoch >= self.epoch, "a window at epoch {} read at epoch {epoch}", self.epoch);
        if epoch > self.epoch {
            if !self.current.is_empty() {
                Some((&self.current, None))
            } else if !self.previous.is_empty() {
                Some((&self.previous, None))
            } else {
                None
            }
        } else if !self.previous.is_empty() || !self.current.is_empty() {
            Some((&self.previous, Some(&self.current)))
        } else {
            None
        }
    }

    /// Rolls to `epoch`: the current tally becomes the previous where it
    /// holds an outcome, else the previous stays the latest measurement.
    fn roll(&mut self, epoch: u64) {
        assert!(epoch >= self.epoch, "a window at epoch {} read at epoch {epoch}", self.epoch);
        if epoch > self.epoch {
            let current = std::mem::take(&mut self.current);
            if !current.is_empty() {
                self.previous = current;
            }
            self.epoch = epoch;
        }
    }
}

/// A window whose source may stop running (Δ_j, a hint lead's exclusive
/// catch, §3.5, §3.7): its rate holds its last measurement while the source
/// does not run, with its age, the tokens since it last counted.
#[derive(Clone, Debug)]
pub(crate) struct Aged<T: Tally> {
    window: Window<T>,
    counted: Option<Tokens>,
}

impl<T: Tally> Aged<T> {
    pub(crate) fn new(epoch: u64) -> Self {
        Self { window: Window::new(epoch), counted: None }
    }

    /// [`Window::count`], at clock `now`. Panics where `now` is before the
    /// last count.
    pub(crate) fn count(&mut self, epoch: u64, now: Tokens) -> &mut T {
        assert!(self.counted.is_none_or(|counted| counted <= now), "counted at {now:?} after {:?}", self.counted);
        self.counted = Some(now);
        self.window.count(epoch)
    }

    /// [`Window::read`], with the window's age at `now`: none until the
    /// first count, never again after it. Panics where `now` is before the
    /// last count.
    pub(crate) fn read(&mut self, epoch: u64, now: Tokens) -> Option<((&T, &T), Tokens)> {
        let counted = self.counted?;
        self.window.read(epoch).map(|tallies| (tallies, now.since(counted)))
    }
}

/// A [`Window`] keyed to the [`RegimeEpoch`] it was measured in.
///
/// Any read at a newer `RegimeEpoch` returns `None` by construction, and any
/// count at a newer `RegimeEpoch` starts a fresh window at that regime.
/// Stale measurements from a previous tier/residency regime can never leak
/// through `Window::previous`.
#[derive(Clone, Debug)]
pub(crate) struct RegimeWindow<T: Tally> {
    regime: RegimeEpoch,
    window: Window<T>,
}

impl<T: Tally> RegimeWindow<T> {
    pub(crate) fn new(regime: RegimeEpoch, epoch: u64) -> Self {
        Self { regime, window: Window::new(epoch) }
    }

    /// Count into the tally for `(regime, epoch)`. Resets the window if
    /// `regime` has advanced. Panics where `regime` regresses.
    pub(crate) fn count(&mut self, regime: RegimeEpoch, epoch: u64) -> &mut T {
        assert!(regime >= self.regime, "a regime window at {:?} counted at {regime:?}", self.regime);
        if regime > self.regime {
            self.regime = regime;
            self.window = Window::new(epoch);
        }
        self.window.count(epoch)
    }

    /// Read `(previous, current)` at `(regime, epoch)`. Returns `None` if
    /// `regime` has advanced past the regime this window was measured in.
    /// Panics where `regime` regresses.
    pub(crate) fn read(&mut self, regime: RegimeEpoch, epoch: u64) -> Option<(&T, &T)> {
        assert!(regime >= self.regime, "a regime window at {:?} read at {regime:?}", self.regime);
        if regime > self.regime {
            return None;
        }
        self.window.read(epoch)
    }

    /// Non-mutating snapshot at `(regime, epoch)`. Returns `None` if `regime`
    /// has advanced past the regime this window was measured in. Panics where
    /// `regime` regresses.
    pub(crate) fn snapshot(&self, regime: RegimeEpoch, epoch: u64) -> Option<(&T, Option<&T>)> {
        assert!(regime >= self.regime, "a regime window at {:?} snapshotted at {regime:?}", self.regime);
        if regime > self.regime {
            return None;
        }
        self.window.snapshot(epoch)
    }
}

/// An [`Aged`] window keyed to the [`RegimeEpoch`] it was measured in.
///
/// Any read at a newer `RegimeEpoch` returns `None` by construction, and any
/// count at a newer `RegimeEpoch` starts a fresh aged window at that regime.
#[derive(Clone, Debug)]
pub(crate) struct RegimeAged<T: Tally> {
    regime: RegimeEpoch,
    aged: Aged<T>,
}

impl<T: Tally> RegimeAged<T> {
    pub(crate) fn new(regime: RegimeEpoch, epoch: u64) -> Self {
        Self { regime, aged: Aged::new(epoch) }
    }

    /// The regime this aged window's current contents belong to.
    pub(crate) fn regime(&self) -> RegimeEpoch {
        self.regime
    }

    /// Reset to empty at `(regime, epoch)` (for within-regime staleness
    /// re-entry expiry).
    pub(crate) fn reset(&mut self, regime: RegimeEpoch, epoch: u64) {
        assert!(regime >= self.regime, "a regime aged window at {:?} reset at {regime:?}", self.regime);
        self.regime = regime;
        self.aged = Aged::new(epoch);
    }

    /// Count at `(regime, epoch, now)`. Resets the window if `regime` has
    /// advanced. Panics where `regime` regresses.
    pub(crate) fn count(&mut self, regime: RegimeEpoch, epoch: u64, now: Tokens) -> &mut T {
        assert!(regime >= self.regime, "a regime aged window at {:?} counted at {regime:?}", self.regime);
        if regime > self.regime {
            self.regime = regime;
            self.aged = Aged::new(epoch);
        }
        self.aged.count(epoch, now)
    }

    /// Read `((previous, current), age)` at `(regime, epoch, now)`. Returns
    /// `None` if `regime` has advanced past the regime this window was
    /// measured in. Panics where `regime` regresses.
    pub(crate) fn read(&mut self, regime: RegimeEpoch, epoch: u64, now: Tokens) -> Option<((&T, &T), Tokens)> {
        assert!(regime >= self.regime, "a regime aged window at {:?} read at {regime:?}", self.regime);
        if regime > self.regime {
            return None;
        }
        self.aged.read(epoch, now)
    }
}

/// How long a choice is expected to stay (§3.6): time on test over finished
/// holds, the open one in the time.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Hold {
    finished_tokens: Tokens,
    finished: u64,
    latest: Tokens,
}

/// A hold's expectation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Held {
    /// No change yet: any positive gain pays.
    Unbounded,
    Tokens(Tokens),
}

impl Hold {
    /// A choice first made at `now`: its first hold opens.
    pub(crate) fn started(now: Tokens) -> Self {
        Self { finished_tokens: Tokens::ZERO, finished: 0, latest: now }
    }

    /// The choice changed at `now`: the open hold finishes and another
    /// opens. Panics where `now` is before the latest change.
    pub(crate) fn changed(&mut self, now: Tokens) {
        self.finished_tokens = self.finished_tokens.add(now.since(self.latest));
        self.finished += 1;
        self.latest = now;
    }

    /// H = (Σ finished holds + the open one to `now`) / finished holds:
    /// `Unbounded` before the first change. Panics where `now` is before
    /// the latest change.
    pub(crate) fn expected(&self, now: Tokens) -> Held {
        let total = self.finished_tokens.add(now.since(self.latest)).get();
        match self.finished {
            0 => Held::Unbounded,
            finished => Held::Tokens(Tokens::new(total / finished as f64)),
        }
    }

    /// Whether a change gaining `gain` a token repays `cost` tokens over the
    /// hold: any positive gain while `Unbounded`.
    pub(crate) fn pays(&self, now: Tokens, gain: f64, cost: f64) -> bool {
        gain > 0.0
            && match self.expected(now) {
                Held::Unbounded => true,
                Held::Tokens(hold) => gain * hold.get() >= cost,
            }
    }
}

/// The load's time, one lock shared by its writers and readers on every
/// thread (§3.1, §3.2): the clock, each (group, tier)'s turnover with its
/// records, and the bank-wide turnover over every tier-0 record. Writers:
/// the step's registration and verdicts ([`Times::register`],
/// [`Times::decided`]), the transitions that move (`HostRecords::landed`,
/// a promotion's completion, `Directory::written_back`), resizes. Readers:
/// the ranking and its shadows, the ledger, the gate, the directory, the
/// holds. Every operation is O(1) but a step's registration, O(groups).
#[derive(Clone)]
pub(crate) struct Time(Arc<Mutex<Times>>);

/// Canonical Zipf harmonic sum `H(x)` for `x >= 0` (`α = 1`, matching
/// `magnitude_cost_model::MissModel::LOCALITY_EXPONENT`), linearly interpolated
/// on `[0, 1]` and asymptotic `ln(x + 0.5) + γ` for `x >= 1`.
fn zipf_harmonic(x: f64) -> f64 {
    // Euler-Mascheroni constant γ.
    const EULER_GAMMA: f64 = 0.577_215_664_901_532_9;
    if x <= 0.0 {
        0.0
    } else if x < 1.0 {
        x
    } else {
        (x + 0.5).ln() + EULER_GAMMA
    }
}

/// Canonical Zipf miss fraction `m(r, E) = 1 - H(r) / H(E)` for `r` held slots
/// per layer out of `E` experts per layer (`MissModel::LOCALITY_EXPONENT = 1`).
fn zipf_miss_fraction(slots_per_layer: f64, experts_per_layer: f64) -> f64 {
    if experts_per_layer <= 0.0 || slots_per_layer >= experts_per_layer {
        return 0.0;
    }
    if slots_per_layer <= 0.0 {
        return 1.0;
    }
    let h_e = zipf_harmonic(experts_per_layer);
    if h_e <= 0.0 {
        return 0.0;
    }
    (1.0 - zipf_harmonic(slots_per_layer) / h_e).clamp(0.0, 1.0)
}

/// Whether growing a tier from `anchor` to `records` (across `layers` member
/// layers of `experts_per_layer` experts each) produces a statistically
/// distinguishable drop in Zipf miss fraction:
/// `Δm = m(r_anchor, E) - m(r_now, E) >= 2 * sqrt(m_anchor * (1 - m_anchor) / E)`
/// (2-sigma binomial standard error over the layer's expert space `E`).
///
/// At low residency every added slot slashes misses so even small grows
/// advance `regime_epoch` immediately; near saturation the Zipf tail is flat
/// so tiny grows preserve the epoch until `crossed_whole` triggers.
fn material_miss_delta(anchor: u64, records: u64, layers: u64, experts_per_layer: u64) -> bool {
    if records <= anchor {
        return false;
    }
    if anchor == 0 {
        return true;
    }
    let layers = layers.max(1) as f64;
    let e = experts_per_layer as f64;
    if e <= 0.0 {
        return false;
    }
    let m_anchor = zipf_miss_fraction(anchor as f64 / layers, e);
    let m_now = zipf_miss_fraction(records as f64 / layers, e);
    let delta_m = (m_anchor - m_now).max(0.0);
    let two_sigma = 2.0 * (m_anchor * (1.0 - m_anchor) / e).sqrt();
    delta_m > 0.0 && delta_m >= two_sigma
}

/// [`Time`]'s state.
pub(crate) struct Times {
    /// Read here; written only through [`Times::register`] and
    /// [`Times::decided`], so every turnover counts each step it registers.
    pub(crate) clock: Clock,
    /// Per group, per tier present (one on unified memory, two beside a
    /// host tier): the turnover, the tier's records now (its K), the tier's
    /// records at the last `regime_epoch` advance (its regime anchor), and
    /// whether the tier currently holds every expert (`whole`).
    tiers: Vec<Vec<(Turnover, u64, u64, bool)>>,
    /// Per group `(layers, experts_per_layer)` geometry used to evaluate the
    /// Zipf marginal-miss delta on elastic tier growth (`(1, 0)` when unset).
    geometry: Vec<(u64, u64)>,
    /// Every tier-0 record of the load, every tier-0 move: global rates
    /// (σ, Δ_j, the regime's and gate's terms) roll on its epochs. Its K
    /// is the sum of the groups' tier-0 records.
    bank: (Turnover, u64),
    /// Physical tier/residency regime epoch: advances on any tier shrink,
    /// material tier growth (2-sigma Zipf miss-rate drop from the last regime
    /// anchor), or [`ResidencyState`] / partial <-> whole change.
    regime: RegimeEpoch,
    /// Structural service-path epoch: advances ONLY on discontinuous physical
    /// regime transitions ([`ResidencyState`] changes such as link staging,
    /// tier/policy switches, or partial <-> whole transitions), never on
    /// continuous partial-residency slot growth/shrink.
    structural_regime: u64,
    /// External host-tier warmup epoch: advances ONLY when a separate
    /// `Placer::Tier` host tier finishes covering every expert
    /// (`tier_complete: false -> true`) or async DMA link staging activates
    /// (`link_staging: false -> true`). Never advances when the device bank
    /// itself grows `partial -> whole` after a drafter yield.
    host_tier_regime: u64,
    /// Latest physical residency/tier state.
    residency: ResidencyState,
}

impl Time {
    /// Nothing counted: groups of `records[group]` records per tier present
    /// (`[tier 0]` or `[tier 0, tier 1]`), the clock keeping the latest
    /// `behind` steps ([`Clock::new`]).
    pub(crate) fn new(records: &[Vec<u64>], behind: usize) -> Self {
        let clock = Clock::new(behind);
        let tiers: Vec<Vec<(Turnover, u64, u64, bool)>> = records
            .iter()
            .map(|tiers| {
                assert!(!tiers.is_empty() && tiers.len() <= usize::from(u8::MAX), "a group has 1..=255 tiers: {tiers:?}");
                tiers
                    .iter()
                    .map(|&records| (Turnover::new(&clock), records, records, false))
                    .collect()
            })
            .collect();
        let geometry = vec![(1, 0); records.len()];
        let bank = (Turnover::new(&clock), records.iter().map(|tiers| tiers[0]).sum());
        Self(Arc::new(Mutex::new(Times {
            clock,
            tiers,
            geometry,
            bank,
            regime: RegimeEpoch::ZERO,
            structural_regime: 0,
            host_tier_regime: 0,
            residency: ResidencyState::default(),
        })))
    }

    /// The state, held for one read or write.
    pub(crate) fn lock(&self) -> MutexGuard<'_, Times> {
        self.0.lock().expect("the load's time")
    }
}

impl Times {
    /// Decode step `step` begun ([`Clock::register`]'s contract), before its
    /// launch is queued: placed on the clock and counted in every turnover's
    /// S.
    pub(crate) fn register(&mut self, step: Step, advance: Advance) {
        self.clock.register(step, advance);
        for (turnover, _, _, _) in self.tiers.iter_mut().flatten() {
            turnover.stepped();
        }
        self.bank.0.stepped();
    }

    /// One request's verdict of verify step `step` ([`Clock::decided`]'s
    /// contract).
    pub(crate) fn decided(&mut self, step: Step, accepted: u32) {
        self.clock.decided(step, accepted);
    }

    /// A move into `group`'s `tier` (§3.2: a landing that fills or replaces
    /// a record; never a seed, a shrink's eviction or a lend), at the clock's
    /// T. A tier-0 move is also a bank-wide move.
    pub(crate) fn moved(&mut self, group: usize, tier: TierId) {
        let Self { clock, tiers, bank, .. } = self;
        let (turnover, records, _, _) = Self::tier(tiers, group, tier);
        turnover.moved(clock, *records);
        if tier == TierId::COMPUTE {
            bank.0.moved(clock, bank.1);
        }
    }

    /// Set group `group`'s `(layers, experts_per_layer)` geometry so elastic
    /// growth evaluates the Zipf miss-rate impact against the group's actual
    /// expert space.
    pub(crate) fn set_group_geometry(&mut self, group: usize, layers: u64, experts_per_layer: u64) {
        self.geometry[group] = (layers.max(1), experts_per_layer);
    }

    /// `group`'s `tier` resized to `records`: its turnover closes its epoch
    /// and restarts `Unturned`; a tier-0 resize does so for the bank-wide
    /// turnover too, at the bank's new sum.
    ///
    /// Any shrink (`records < before`) or partial <-> whole residency
    /// transition advances [`Self::regime_epoch`] immediately. Elastic growth
    /// within partial residency advances [`Self::regime_epoch`] once the
    /// cumulative Zipf miss-fraction drop from the last regime anchor exceeds
    /// 2-sigma binomial noise (`material_miss_delta`), so small grows at low
    /// residency advance immediately while tiny grows near saturation do not
    /// trigger gratuitous `M = 1` probe storms.
    pub(crate) fn resized(&mut self, group: usize, tier: TierId, records: u64) {
        let whole = self.tiers[group][Self::index(&self.tiers[group], group, tier)].3;
        self.resized_with_whole(group, tier, records, whole);
    }

    /// [`Self::resized`] with the tier's updated `whole` residency status:
    /// crossing the partial <-> whole boundary always advances
    /// [`Self::regime_epoch`] even when the marginal miss delta is tiny (e.g.
    /// `509 -> 512`).
    pub(crate) fn resized_with_whole(&mut self, group: usize, tier: TierId, records: u64, whole: bool) {
        let max_tier_records = self.tiers[group].iter().map(|(_, held, _, _)| *held).max().unwrap_or(0);
        let (geom_layers, geom_experts) = self.geometry[group];
        let Self { clock, tiers, bank, regime, .. } = self;
        let (turnover, held, anchor, was_whole) = Self::tier(tiers, group, tier);
        let before = std::mem::replace(held, records);
        let crossed_whole = std::mem::replace(was_whole, whole) != whole;
        turnover.resized(clock);
        if tier == TierId::COMPUTE {
            bank.1 = bank.1 - before + records;
            bank.0.resized(clock);
        }
        if before != records || crossed_whole {
            let shrunk = records < before;
            let (layers, experts_per_layer) = if geom_experts > 0 {
                (geom_layers, geom_experts)
            } else {
                // Fallback when geometry was not explicitly set: use the group's
                // largest tier capacity (e.g. host tier covering E experts) or
                // the uninformative midpoint bound `2 * anchor`.
                (1, max_tier_records.max(anchor.saturating_mul(2)).max(records))
            };
            let material_growth = records > before
                && material_miss_delta(*anchor, records, layers, experts_per_layer);
            if shrunk || material_growth || crossed_whole {
                *anchor = records;
                *regime = regime.next();
                if crossed_whole {
                    self.structural_regime = self.structural_regime.wrapping_add(1);
                }
            }
        }
    }

    /// Update the physical residency/tier state. If any field changed,
    /// advances [`Self::regime_epoch`] and [`Self::structural_regime_epoch`]
    /// and returns `true`.
    pub(crate) fn update_residency(&mut self, update: impl FnOnce(&mut ResidencyState)) -> bool {
        let mut next = self.residency;
        update(&mut next);
        if next != self.residency {
            let tiered = self.tiers.iter().any(|g| g.len() > 1);
            let host_tier_warmed = (tiered && !self.residency.tier_complete && next.tier_complete)
                || (!self.residency.link_staging && next.link_staging);
            self.residency = next;
            self.regime = self.regime.next();
            self.structural_regime = self.structural_regime.wrapping_add(1);
            if host_tier_warmed {
                self.host_tier_regime = self.host_tier_regime.wrapping_add(1);
            }
            for (_, held, anchor, _) in self.tiers.iter_mut().flatten() {
                *anchor = *held;
            }
            true
        } else {
            false
        }
    }

    /// The current physical tier/residency regime epoch.
    pub(crate) fn regime_epoch(&self) -> RegimeEpoch {
        self.regime
    }

    /// The current structural service-path regime epoch (only advances on
    /// discontinuous [`ResidencyState`] or partial <-> whole transitions).
    pub(crate) fn structural_regime_epoch(&self) -> u64 {
        self.structural_regime
    }

    /// The current external host-tier warmup epoch (advances only when a
    /// separate `Placer::Tier` host tier becomes complete or async link
    /// staging activates).
    pub(crate) fn host_tier_regime_epoch(&self) -> u64 {
        self.host_tier_regime
    }

    /// τ of `group`'s `tier` for `reader` ([`Turnover::horizon`]).
    pub(crate) fn horizon(&self, group: usize, tier: TierId, reader: Reader) -> Option<Horizon> {
        let (turnover, records, _, _) = &self.tiers[group][Self::index(&self.tiers[group], group, tier)];
        turnover.horizon(reader, *records, &self.clock)
    }

    /// ā of `group`'s tier-0 turnover ([`Turnover::tokens_per_step`]): the
    /// spacing of a group's future decode steps.
    pub(crate) fn tokens_per_step(&self, group: usize) -> Option<f64> {
        self.tiers[group][0].0.tokens_per_step(&self.clock)
    }

    /// The epoch a group's rates roll on: its tier-0 turnover's (A4).
    pub(crate) fn group_epoch(&self, group: usize) -> u64 {
        self.tiers[group][0].0.epoch()
    }

    /// The epoch global rates roll on: the bank-wide turnover's.
    pub(crate) fn bank_epoch(&self) -> u64 {
        self.bank.0.epoch()
    }

    fn tier(tiers: &mut [Vec<(Turnover, u64, u64, bool)>], group: usize, tier: TierId) -> &mut (Turnover, u64, u64, bool) {
        let index = Self::index(&tiers[group], group, tier);
        &mut tiers[group][index]
    }

    /// `tier`'s index in `group`'s tiers. Panics where the group has no
    /// such tier.
    fn index(tiers: &[(Turnover, u64, u64, bool)], group: usize, tier: TierId) -> usize {
        let index = tier.index();
        assert!(index < tiers.len(), "group {group} has no {tier:?} tier");
        index
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A count of outcomes.
    #[derive(Clone, Debug, Default, PartialEq)]
    struct Count(u64);

    impl Tally for Count {
        fn is_empty(&self) -> bool {
            self.0 == 0
        }
    }

    fn tokens(tokens: f64) -> Tokens {
        Tokens::new(tokens)
    }

    fn front() -> Advance {
        Advance::Known(tokens(1.0))
    }

    fn tau(times: &Times, group: usize, tier: Tier, reader: Reader) -> Horizon {
        times.horizon(group, tier, reader).expect("a decode step has begun")
    }

    #[test]
    fn a_front_step_advances_one_token_and_a_verify_step_its_accepted() {
        let time = Time::new(&[vec![4]], 8);
        let mut times = time.lock();
        assert_eq!(times.clock.through_latest(), Tokens::ZERO, "no decode step yet");
        times.register(1, front());
        assert_eq!((times.clock.at(1), times.clock.through_latest()), (tokens(0.0), tokens(1.0)));
        // A verify step counts at its minimum, 1, until decided.
        times.register(2, Advance::Pending { requests: 1 });
        assert_eq!((times.clock.at(2), times.clock.through_latest()), (tokens(1.0), tokens(2.0)));
        times.decided(2, 0);
        assert_eq!(times.clock.through_latest(), tokens(2.0), "nothing accepted: its exact row");
        times.register(3, Advance::Pending { requests: 1 });
        times.decided(3, 3);
        assert_eq!((times.clock.at(3), times.clock.through_latest()), (tokens(2.0), tokens(6.0)));
        // Step 4 is a prompt chunk: never registered, it advances nothing.
        times.register(5, Advance::Pending { requests: 2 });
        assert_eq!(times.clock.at(5), tokens(6.0));
        times.decided(5, 1);
        assert_eq!(times.clock.through_latest(), tokens(7.0), "pending until every request is decided");
        times.decided(5, 2);
        assert_eq!(times.clock.through_latest(), tokens(8.5), "the mean over requests: 1 + 3/2");
        times.register(6, Advance::Known(tokens(1.0)));
        assert_eq!(times.clock.at(6), tokens(8.5));
    }

    #[test]
    #[should_panic(expected = "not on the clock's ring")]
    fn a_step_past_the_ring_is_unreadable() {
        let mut clock = Clock::new(2);
        for step in 1..=3 {
            clock.register(step, front());
        }
        clock.at(1);
    }

    #[test]
    #[should_panic(expected = "before step 1's verdicts")]
    fn a_step_registers_only_after_its_predecessors_verdicts() {
        let mut clock = Clock::new(4);
        clock.register(1, Advance::Pending { requests: 1 });
        clock.register(2, front());
    }

    #[test]
    #[should_panic(expected = "no position on the clock")]
    fn a_non_finite_position_panics() {
        Tokens::new(f64::INFINITY);
    }

    #[test]
    fn tau_is_capacity_over_moves_with_the_move_priced() {
        const K: u64 = 3;
        let time = Time::new(&[vec![K]], 8);
        let mut times = time.lock();
        assert_eq!(times.horizon(0, Tier::COMPUTE, Reader::Move), None, "before any decode step, no τ");
        assert_eq!(times.tokens_per_step(0), None);
        times.register(1, front());
        assert_eq!(times.tokens_per_step(0), Some(1.0), "ā is exactly 1 at the first step");
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Move), Horizon::Tokens(tokens(3.0)), "K·1/(0 + 1)");
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Observe), Horizon::Unbounded, "an observer before a move");
        times.register(2, Advance::Pending { requests: 1 });
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Move), Horizon::Tokens(tokens(6.0)), "T counts step 2 at 1");
        times.decided(2, 2);
        times.moved(0, Tier::COMPUTE);
        // T = 4 over S = 2, M = 1.
        assert_eq!(times.tokens_per_step(0), Some(2.0));
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Move), Horizon::Tokens(tokens(6.0)), "3·4/(1 + 1)");
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Observe), Horizon::Tokens(tokens(12.0)), "3·4/1");
        times.moved(0, Tier::COMPUTE);
        assert_eq!(times.group_epoch(0), 0, "unturned below K moves");
        times.moved(0, Tier::COMPUTE);
        assert_eq!(times.group_epoch(0), 1, "the K-th move turns it");
        assert!(matches!(times.tiers[0][0].0, Turnover::Turned { .. }));
        // The window is the closed epoch: T = 4, M = 3.
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Move), Horizon::Tokens(tokens(3.0)), "3·4/(3 + 1)");
        times.register(3, front());
        times.moved(0, Tier::COMPUTE);
        // Previous (4 tokens, 2 steps, 3 moves) plus running (1, 1, 1).
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Observe), Horizon::Tokens(tokens(3.0 * 5.0 / 4.0)));
        assert_eq!(times.tokens_per_step(0), Some(5.0 / 3.0));
    }

    #[test]
    fn a_window_keeps_the_last_two_epochs_with_outcomes() {
        let mut window = Window::<Count>::new(0);
        assert!(window.read(0).is_none(), "never counted");
        window.count(0).0 += 2;
        assert_eq!(window.read(0), Some((&Count(0), &Count(2))));
        window.count(1).0 += 3;
        assert_eq!(window.read(1), Some((&Count(2), &Count(3))), "a roll moves current to previous");
        assert_eq!(window.read(2), Some((&Count(3), &Count(0))));
        assert_eq!(window.read(5), Some((&Count(3), &Count(0))), "an empty epoch keeps previous");
        window.count(6).0 += 1;
        window.count(7);
        assert_eq!(window.read(9), Some((&Count(1), &Count(0))), "a counted rate never reads None again");
        assert_eq!(std::mem::size_of::<Window<Count>>(), 3 * std::mem::size_of::<u64>(), "two tallies and an epoch");
    }

    #[test]
    #[should_panic(expected = "read at epoch 1")]
    fn a_window_never_rolls_back() {
        let mut window = Window::<Count>::new(2);
        window.count(1);
    }

    #[test]
    fn an_aged_window_holds_its_measurement_with_its_age() {
        let mut aged = Aged::<Count>::new(0);
        assert!(aged.read(0, tokens(4.0)).is_none());
        aged.count(0, tokens(5.0)).0 += 1;
        let ((previous, current), age) = aged.read(3, tokens(12.0)).expect("counted");
        assert_eq!((previous, current, age), (&Count(1), &Count(0), tokens(7.0)));
    }

    #[test]
    fn a_resize_closes_the_epoch_and_restarts_the_turnover() {
        let time = Time::new(&[vec![2, 4]], 8);
        let mut times = time.lock();
        let mut rate = Window::<Count>::new(times.group_epoch(0));
        times.register(1, front());
        times.register(2, front());
        times.moved(0, Tier::COMPUTE);
        times.moved(0, Tier::COMPUTE);
        times.register(3, front());
        times.moved(0, Tier::COMPUTE);
        assert_eq!(times.group_epoch(0), 1);
        rate.count(times.group_epoch(0)).0 += 1;
        // A grow: the epoch closes, and the counts restart at step 3.
        times.resized(0, Tier::COMPUTE, 6);
        assert_eq!(times.group_epoch(0), 2);
        assert!(matches!(times.tiers[0][0].0, Turnover::Unturned { .. }), "restarted unturned");
        assert_eq!(rate.read(times.group_epoch(0)), Some((&Count(1), &Count(0))), "the window rolls once, keeping its tally");
        assert_eq!(times.tokens_per_step(0), Some(1.0), "S and T restart at the latest begun step");
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Move), Horizon::Tokens(tokens(6.0)), "K_new·1/(0 + 1)");
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Observe), Horizon::Unbounded, "no old move is read at the new K");
        times.register(4, front());
        times.moved(0, Tier::COMPUTE);
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Move), Horizon::Tokens(tokens(6.0)), "6·2/(1 + 1)");
        // A shrink of the host tier closes its own epoch, and not tier 0's.
        let host = times.tiers[0][1].0.epoch();
        times.resized(0, Tier::HOST, 1);
        assert_eq!((times.tiers[0][1].0.epoch(), times.group_epoch(0)), (host + 1, 2));
        assert_eq!(tau(&times, 0, Tier::HOST, Reader::Move), Horizon::Tokens(tokens(1.0)));
    }

    #[test]
    fn global_rates_roll_on_the_bank_wide_turnover() {
        // The bank's K is every tier-0 record: 2 + 3.
        let time = Time::new(&[vec![2], vec![3, 8]], 8);
        let mut times = time.lock();
        for step in 1..=5 {
            times.register(step, front());
            times.moved(0, Tier::COMPUTE);
        }
        times.moved(1, Tier::HOST);
        assert_eq!(times.bank_epoch(), 1, "group 1 never moving in tier 0 does not hold the bank back");
        assert_eq!(times.group_epoch(0), 2);
        assert_eq!(times.group_epoch(1), 0, "no move, no aging");
        assert_eq!(tau(&times, 1, Tier::COMPUTE, Reader::Observe), Horizon::Unbounded);
        assert_eq!(tau(&times, 1, Tier::COMPUTE, Reader::Move), Horizon::Tokens(tokens(15.0)), "3·5/(0 + 1): every step since the load");
        assert_eq!(times.tokens_per_step(1), Some(1.0));
        // A tier-0 resize resizes the bank: 2 + 1 records, restarted at step 5.
        times.resized(1, Tier::COMPUTE, 1);
        assert_eq!(times.bank_epoch(), 2);
        assert_eq!(times.bank.1, 3);
        assert_eq!(times.bank.0.horizon(Reader::Move, times.bank.1, &times.clock), Some(Horizon::Tokens(tokens(3.0))));
    }

    #[test]
    fn a_hold_is_time_on_test_over_changes() {
        let mut hold = Hold::started(tokens(5.0));
        assert_eq!(hold.expected(tokens(100.0)), Held::Unbounded, "no change yet");
        assert!(hold.pays(tokens(100.0), 1e-9, 1e9), "any positive gain pays while unbounded");
        assert!(!hold.pays(tokens(100.0), 0.0, 0.0), "no gain never pays");
        hold.changed(tokens(15.0));
        assert_eq!(hold.expected(tokens(15.0)), Held::Tokens(tokens(10.0)), "one finished hold of 10");
        hold.changed(tokens(45.0));
        assert_eq!(hold.expected(tokens(45.0)), Held::Tokens(tokens(20.0)), "(10 + 30)/2");
        assert_eq!(hold.expected(tokens(105.0)), Held::Tokens(tokens(50.0)), "the open hold lengthens it: (40 + 60)/2");
        assert!(hold.pays(tokens(105.0), 0.5, 25.0), "0.5 a token over 50 repays 25");
        assert!(!hold.pays(tokens(105.0), 0.5, 26.0));
    }

    #[test]
    fn many_moves_in_one_step_never_clear_window_or_close_zero_step_epoch() {
        const K: u64 = 2;
        let time = Time::new(&[vec![K]], 8);
        let mut times = time.lock();
        // Moves before any decode step never close an epoch or produce a window.
        for _ in 0..5 {
            times.moved(0, Tier::COMPUTE);
        }
        assert_eq!(times.group_epoch(0), 0);
        assert_eq!(times.tokens_per_step(0), None);
        assert_eq!(times.horizon(0, Tier::COMPUTE, Reader::Move), None);

        // Step 1 with > 2K moves after a resize: turns once, keeps ā = 1.0,
        // and attributes all moves of the step to its closed span.
        times.register(1, front());
        times.resized(0, Tier::COMPUTE, K);
        let after_resize = times.group_epoch(0);
        for _ in 0..7 {
            times.moved(0, Tier::COMPUTE);
        }
        assert_eq!(times.group_epoch(0), after_resize + 1, "at most one epoch closes per step");
        assert_eq!(times.tokens_per_step(0), Some(1.0));
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Observe), Horizon::Tokens(tokens(2.0 / 7.0)));
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Move), Horizon::Tokens(tokens(2.0 / 8.0)));

        // Step 2 with another 7 moves: turns once more with the exact 7 moves/token rate.
        times.register(2, front());
        for _ in 0..7 {
            times.moved(0, Tier::COMPUTE);
        }
        assert_eq!(times.group_epoch(0), after_resize + 2);
        assert_eq!(times.tokens_per_step(0), Some(1.0));
        assert_eq!(tau(&times, 0, Tier::COMPUTE, Reader::Observe), Horizon::Tokens(tokens(2.0 / 7.0)));
    }

    /// Regression test for F-049: crossing powers of two (1024, 2048, 4096)
    /// after fractional multi-request verify steps must preserve the exact
    /// whole-token invariant on `Tokens::since`, `Clock::register`, and
    /// `Turnover::window` without losing 1 ULP to `0.9999999999998863`.
    #[test]
    fn fractional_clock_crossing_powers_of_two_preserves_one_token_invariant() {
        // Confirm raw f64 reproduces the exact 1-ULP subtraction errors across
        // both 1024 (2/3 -> 1 - 2^-43) and 2048 (1/3 -> 1 - 2^-42).
        let raw_1023 = 1023.0_f64 + 2.0 / 3.0;
        assert_eq!((raw_1023 + 1.0) - raw_1023, 0.9999999999998863_f64);
        let raw_2047 = 2047.0_f64 + 1.0 / 3.0;
        assert!((raw_2047 + 1.0) - raw_2047 < 1.0);

        let time = Time::new(&[vec![4]], 8);
        let mut times = time.lock();
        let mut prev_clock = Tokens::ZERO;
        for step in 1..=2500u64 {
            if step == 1 || step == 1024 || step == 2048 {
                // Inject 1 + 2/3 tokens so the clock holds fractional 2/3 across 1024 and 2048.
                times.register(step, Advance::Pending { requests: 3 });
                times.decided(step, 2);
                times.decided(step, 0);
                times.decided(step, 0);
            } else {
                times.register(step, front());
            }
            let at = times.clock.at(step);
            if step > 1 {
                let emitted = at.since(prev_clock);
                assert!(emitted.whole() >= 1, "step {step} emitted {emitted:?}");
                assert!(emitted.get() >= 1.0, "step {step} emitted {emitted:?}");
            }
            prev_clock = at;
            if step % 4 == 0 {
                times.moved(0, Tier::COMPUTE);
            }
            let tps = times.tokens_per_step(0).expect("decode step registered");
            assert!(tps >= 1.0, "step {step} tokens_per_step {tps} < 1.0");
            let _ = tau(&times, 0, Tier::COMPUTE, Reader::Move);
        }
        assert!(times.clock.through_latest().whole() > 2500);
    }

    #[test]
    #[should_panic(expected = "below one token")]
    fn sub_one_token_advance_still_panics() {
        let mut clock = Clock::new(4);
        clock.register(1, Advance::Known(Tokens::new(0.9999999999998863)));
    }

    /// Reproduces `471c62` (`rtx3090-64g-gen4`): small elastic bank grows
    /// (`297 -> 325 -> 331`, +11.4% cumulative) must not bump `regime_epoch`,
    /// whereas material growth (>= 20%) or any shrink advances `regime_epoch`
    /// immediately.
    #[test]
    fn small_elastic_bank_growth_preserves_regime_epoch_while_shrink_or_large_growth_advances_it() {
        let time = Time::new(&[vec![297, 512]], 8);
        let mut times = time.lock();
        let initial = times.regime_epoch();
        // +9.4% and +1.8% elastic grows (cumulative +11.4% < 20%): regime_epoch stays fixed.
        times.resized(0, Tier::COMPUTE, 325);
        assert_eq!(times.regime_epoch(), initial, "297 -> 325 (+9.4%) must not bump regime_epoch");
        times.resized(0, Tier::COMPUTE, 331);
        assert_eq!(times.regime_epoch(), initial, "325 -> 331 (+11.4% cumulative) must not bump regime_epoch");
        // Reaching >= 20% cumulative growth (297 + 59 = 356) advances regime_epoch and re-anchors.
        times.resized(0, Tier::COMPUTE, 356);
        let after_large_grow = times.regime_epoch();
        assert_eq!(after_large_grow, initial.next(), "297 -> 356 (+20%) must advance regime_epoch");
        // Any shrink immediately advances regime_epoch.
        times.resized(0, Tier::COMPUTE, 355);
        assert_eq!(times.regime_epoch(), after_large_grow.next(), "any shrink must advance regime_epoch");
    }

    /// Crossing the partial <-> whole residency boundary must advance
    /// `regime_epoch` immediately even when the slot growth is `< 20%`
    /// (e.g. `509 -> 512`), so stale partial-bank pricing is never retained
    /// once whole residency is reached.
    #[test]
    fn partial_to_whole_residency_crossing_advances_regime_epoch_under_20_percent() {
        let time = Time::new(&[vec![509]], 8);
        let mut times = time.lock();
        let initial = times.regime_epoch();
        // +0.2% partial growth (509 -> 510, still partial): stays on same epoch.
        times.resized_with_whole(0, Tier::COMPUTE, 510, false);
        assert_eq!(times.regime_epoch(), initial, "509 -> 510 partial growth must not bump regime_epoch");
        // +0.4% growth crossing into whole (510 -> 512, whole=true): must bump regime_epoch.
        times.resized_with_whole(0, Tier::COMPUTE, 512, true);
        let at_whole = times.regime_epoch();
        assert_eq!(at_whole, initial.next(), "crossing into whole residency must advance regime_epoch");
        // Shrinking back to partial (512 -> 509, whole=false): must bump regime_epoch.
        times.resized_with_whole(0, Tier::COMPUTE, 509, false);
        assert_eq!(times.regime_epoch(), at_whole.next(), "leaving whole residency must advance regime_epoch");
    }

    /// `host_tier_regime_epoch` must NOT advance on single-tier (`Placer::Bank`)
    /// `partial -> whole` / `tier_complete` / `policy_hash` transitions or on
    /// a tiered bank's own device-tier `partial -> whole` growth, and MUST
    /// advance when a separate `Placer::Tier` host tier finishes warming
    /// (`tier_complete: false -> true`) or async link staging activates
    /// (`link_staging: false -> true`).
    #[test]
    fn host_tier_regime_epoch_ignores_device_bank_whole_and_tracks_only_tiered_host_warmup() {
        // Single-tier UMA (`Placer::Bank`): reaching whole residency bumps
        // `structural_regime_epoch` but must NOT bump `host_tier_regime_epoch`.
        let uma = Time::new(&[vec![483]], 8);
        {
            let mut times = uma.lock();
            assert_eq!(times.host_tier_regime_epoch(), 0);
            times.resized_with_whole(0, Tier::COMPUTE, 511, true);
            assert!(times.update_residency(|s| {
                s.tier_complete = true;
                s.policy_hash = 42;
            }));
            assert!(times.structural_regime_epoch() >= 2);
            assert_eq!(
                times.host_tier_regime_epoch(),
                0,
                "UMA single-tier bank becoming whole must not bump host_tier_regime_epoch"
            );
        }

        // Two-tier discrete GPU (`Placer::Tier`): device-tier `partial -> whole`
        // does NOT bump `host_tier_regime_epoch`, while host tier finishing cover
        // or link staging activating DOES.
        let tiered = Time::new(&[vec![128, 512]], 8);
        {
            let mut times = tiered.lock();
            assert_eq!(times.host_tier_regime_epoch(), 0);
            times.resized_with_whole(0, Tier::COMPUTE, 512, true);
            assert!(times.update_residency(|s| s.policy_hash = 7));
            assert_eq!(
                times.host_tier_regime_epoch(),
                0,
                "device-tier whole/policy transition must not bump host_tier_regime_epoch"
            );

            assert!(times.update_residency(|s| s.tier_complete = true));
            assert_eq!(
                times.host_tier_regime_epoch(),
                1,
                "tiered host-tier tier_complete false -> true must bump host_tier_regime_epoch"
            );
            // Re-setting or dropping tier_complete back to false must not re-bump.
            assert!(times.update_residency(|s| s.tier_complete = false));
            assert_eq!(times.host_tier_regime_epoch(), 1);

            assert!(times.update_residency(|s| s.link_staging = true));
            assert_eq!(
                times.host_tier_regime_epoch(),
                2,
                "link_staging false -> true must bump host_tier_regime_epoch"
            );
        }
    }

    /// With explicit group geometry (`E = 512`), small slot grows at low
    /// residency (where every added slot slashes Zipf misses) advance
    /// `regime_epoch` immediately, whereas larger slot grows near saturation
    /// (flat Zipf tail) preserve `regime_epoch` until `crossed_whole`.
    #[test]
    fn low_residency_small_growth_advances_regime_epoch_while_near_saturation_suppresses_it() {
        let time = Time::new(&[vec![10]], 8);
        let mut times = time.lock();
        times.set_group_geometry(0, 1, 512);
        let initial = times.regime_epoch();

        // Low residency: +4 slots out of 512 (+0.78% of E) cuts Zipf misses by
        // > 2-sigma -> advances regime_epoch immediately.
        times.resized_with_whole(0, Tier::COMPUTE, 14, false);
        let after_low = times.regime_epoch();
        assert_eq!(after_low, initial.next(), "low-residency 10 -> 14 must advance regime_epoch");

        // Jump to near saturation (480 / 512 = 93.75%).
        times.resized_with_whole(0, Tier::COMPUTE, 480, false);
        let at_480 = times.regime_epoch();
        assert_eq!(at_480, after_low.next());

        // Near saturation: +25 slots (480 -> 505, still partial) has a tiny
        // Zipf miss delta (< 2-sigma) -> preserves regime_epoch (no probe storm).
        times.resized_with_whole(0, Tier::COMPUTE, 505, false);
        assert_eq!(times.regime_epoch(), at_480, "near-saturation 480 -> 505 partial growth must preserve regime_epoch");

        // Crossing whole (505 -> 512, whole=true) advances immediately.
        times.resized_with_whole(0, Tier::COMPUTE, 512, true);
        assert_eq!(times.regime_epoch(), at_480.next(), "crossing whole must advance regime_epoch");
    }
}
