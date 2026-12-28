//! One allocator spends a first-load tuning budget on the units' optional
//! work by value.
//!
//! The budget governs what is started, never what is running. Every unit
//! enters holding a legal published choice, and its choice is legal and
//! published after every piece of its work. What a unit's work adds to its
//! record besides its choice, its measurements, is published once, when
//! the allocator stops: a unit whose record changed since it was published
//! owes that publication ([`Unit::owed`]), priced like any work, and a
//! piece is started only when its whole price and everything owed once it
//! has run fit what remains of the budget ([`seismic::Quote::fits`]). The
//! allocator stops when no unit has such work left and settles what is
//! owed ([`Unit::settle`]) inside the budget. The budget is used in full,
//! to the smallest piece that still fits: a unit runs out of work only
//! when its domain is exhausted.
//! A piece runs to its end or to its cutoff: the instant past which what
//! is owed after it would no longer fit the budget ([`Unit::perform`]). A
//! forecast that was wrong leaves less for what follows; time past the
//! budget is reported with the work that ran into it, its forecast and
//! what it took, and fails nothing.
//!
//! # The ending is work
//!
//! What ends the optional work is owed like any piece of it, and every
//! start holds it back ([`Ending`]). Nothing of it starts unadmitted:
//!
//! - A unit that will be given no more work has its final choice, and what
//!   it owes is settled then, not at the stop: a publication that has run
//!   needs no forecast, and only the units still working at the stop are
//!   held back for by one.
//! - The allocator's own time is of classes it observes as it runs: a pass
//!   that decides what starts, a unit narrowing its piece, a unit giving
//!   up its inputs. A piece is started only if, after it, the pass that
//!   finds nothing more to start and the inputs then given up also fit,
//!   each at its class's price. A class the allocator has not yet run is
//!   held at what bounds it from what the load has observed ([`Own`]): a
//!   pass at the longest operation completed, a narrowing at a pass, and a
//!   unit giving up its inputs at the bytes it frees at the machine's
//!   rate of freeing memory ([`Own::releases`]). Inputs are given up after everything owed is
//!   settled, so a release that outruns its price delays no publication.
//! - Narrowing ([`Unit::narrow`]) is work of the allocator's: a unit's
//!   piece is narrowed only while the narrowing and everything owed still
//!   fit, the piece worth the most first. Units keep their inputs while
//!   pieces are narrowed to what is left.
//!
//! Baseline discovery precedes candidate search: every unit of the
//! objective must contribute actual measurements before their relative
//! service costs are known. Discovery is shared by elapsed effort, with
//! preparation order breaking ties; it never assigns an invented latency to
//! an unknown unit.
//!
//! A discovery piece is admitted at the price it is ranked at
//! ([`Unpriced::admitted`]): what the unit's own earlier points took, and
//! for what that leaves unpriced, what discovery has taken in this load. Its
//! unpriced operations are held to the longest operation the load completed
//! only until discovery has run one. That bound made every pending
//! discovery piece 2 to 3 times one unit's input build: a DeepSeek V4.1
//! load on Metal held 18 demanded units to 22.6 to 33.9 s each after
//! routed_gate_up's 11.29 s build, against the 0.1 to 0.9 s their
//! discovery took, and they left the objective unsearched.
//!
//! A unit that can never start again leaves the work and holds nothing of
//! it back. When nothing can start and nothing is in flight, what remains
//! only shrinks: a unit whose next piece was refused for its bytes, with
//! nothing left that another unit could give up for it, and a unit of the
//! objective still undiscovered then leave ([`Refused`]). An undiscovered
//! unit leaves the objective too: the others' shares are fractions of what
//! was measured, and its unmeasured points are no zero-cost service. Its
//! prerequisites' dependants and the others' search then go on, and the
//! allocator stops only when no unit left has work that starts.
//!
//! Search effort is divided by measured remaining service. A unit's next
//! piece has virtual finish `(effort + price) / (share * opportunity)`:
//! effort is the time already spent on its search, share is its measured
//! fraction of the workload, and opportunity is remaining measured cost
//! (or a measured lead awaiting conversion). The smallest virtual finish
//! runs first. This is an allocation policy, not a prediction that the next
//! candidate wins. Resolved promotions precede further exploration; forms
//! precede refinements within each unit only.
//!
//! Prices come from this load's observed operations ([`Unpriced`]); a
//! candidate's admission still holds what its unit has not observed to the
//! longest operation completed, and reserves what is owed. Compilation
//! effort is charged as well as device work, even when they overlap.
//!
//! A unit composed of other units' choices reads them as they stand when
//! its own work starts; from then they are sealed and receive no more work.
//!
//! # Compiles overlap the device
//!
//! The budget is wall time, and a piece's compile ([`Work::forming`]) needs
//! no device: it runs on a worker ([`Workers`]) while the device measures
//! other work, and its piece measures when its programs are held. The piece
//! is still the unit of admission. It is admitted whole, on its whole
//! price, when its compile starts, and from then it is in flight: its
//! measurement runs when its compile has ended, before anything new is
//! admitted.
//!
//! A compile cannot be interrupted, and one that outruns its price must
//! not take the time held back for the ending, nor run past the budget.
//! A piece that compiles is started only if its compile ends within the
//! budget at the most a compile has taken as far as the load has seen:
//! the longest that has ended. A compile runs only where no stored
//! artifact serves the program: every artifact is the whole program, so
//! every compile a load observes is one that compiled and a load from the
//! store compiles nothing. The ending begins at the
//! cutoff of the pieces in flight, whatever their compiles are doing: the
//! allocator waits for a compile no later than that, and from it nothing
//! more is admitted or measured. A piece whose measurement has not run by
//! then is abandoned ([`Abandoned`]), its unit's choice and record as they
//! were. A compile selects nothing, and every unit holds a legal published
//! choice, so what the units owe is settled while the abandoned compiles
//! still run; they are waited for only once it is, and what they formed is
//! dropped.
//!
//! Three resources are contended, and each is counted as itself.
//!
//! *The device* measures one piece at a time, and takes the admitted
//! pieces in the order they are ready for it: a piece in flight when its
//! own compile is forecast to end ([`Flight::forming_ends`]), a piece that
//! compiles nothing now. The forecast of when the admitted work ends is
//! that queue run forward ([`device_ends`]): the device, free now, takes
//! each piece when it is ready and the pieces ready before it are done. A
//! new piece is admitted when the whole queue with it in its place, and
//! what the units then owe, end within the budget: the one admission rule
//! ([`seismic::Quote::fits`]), which with nothing in flight is that rule
//! unchanged. A compile that is forecast to end long after a new piece
//! would have measured is behind it in the queue and holds nothing of it
//! back; only its own device time must still fit after.
//!
//! *Worker threads* run the compiles, and a compile needs as many as it
//! forms at once ([`Workers::needs`]). There are as many as the host runs
//! in parallel ([`Workers::free`]), and a compile starts only when the
//! threads it needs are free: a compile started on threads it shares runs
//! longer than it was priced. Nothing else limits how many compiles run at
//! once.
//!
//! *Memory*: a piece in flight holds its footprint from the moment its
//! compile starts (below), so compiles overlap only as far as their
//! pieces' bytes fit under the ceiling together.
//!
//! A compile is started so that its piece is ready when the device is done
//! with the pieces ready before it, and no sooner: at the forecast end of
//! that work less the compile's own forecast, or now if that is past.
//! Started later, the device would wait for it. Started earlier, it would
//! commit the device to a piece that the evidence of the pieces ahead of
//! it might outrank, and gain nothing: its piece would wait its turn. With
//! compiles of one second and measurements of a fifth, five compiles are
//! in flight at once, each started a fifth of a second after the last.
//! Until a compile is due the allocator waits, for that moment, for a
//! compile to end or for the ending, whichever is first
//! ([`Workers::wait`]).
//!
//! Time past the budget is at most what work in flight when the budget
//! ended took: a piece performed across the budget's end because its
//! runtime could not stop it sooner, or an abandoned compile that ran past
//! the settling. Nothing is admitted after it.
//!
//! # Bytes are admitted like seconds
//!
//! The load's tuning has a ceiling on what it holds ([`Unit::free`] is what
//! is left under it). A piece is priced in bytes as it is in seconds
//! ([`seismic::Footprint`]): what it adds, at its most, to what is held when
//! it starts. It is started only if that fits what is free, less the bytes
//! of the pieces in flight; a piece that does not fit is not started, and
//! nothing raises the ceiling for it.
//!
//! Where the device has memory of its own, host RAM is a second domain with
//! its own ceiling ([`Unit::host_free`]) and its own price
//! ([`Unit::host_footprint`]). The two do not substitute: a piece starts
//! only if it fits both, and one that the host refuses is made room for as
//! one the device refuses is, by what the load returns and what other units
//! give up.
//!
//! A unit's built inputs are owned by its work. They stay between two of
//! its pieces while both hold: the unit still offers work that fits what
//! remains of the budget, and no piece chosen ahead of it needs the bytes.
//! Keeping them costs nothing while they fit, and building them again
//! costs seconds of the budget, so nothing is given up without need. A
//! unit with no work left that can start gives its inputs up at once: one
//! whose work no longer fits the budget, and one refused for its bytes for
//! the load, whose piece with its own inputs needs more than the optional
//! work may ever hold ([`Unit::capacity`]). A unit refused for bytes that
//! others still hold keeps its inputs while other work may free them, and
//! gives them up when it leaves the work (above). When
//! the chosen piece does not fit, the units not in flight give theirs up
//! one at a time, the one whose own next work is worth least first, until
//! it fits; a unit that gave its inputs up offers its next piece with
//! their rebuilding priced in, so it competes at what it now costs.
//!
//! What giving inputs up returns is one account ([`Unit::returned`]): the
//! bytes of what the givers' inputs bind and no other unit's inputs bind.
//! Units' inputs share what several of them read, such as one weight, and
//! that returns only when the last unit binding it gives it up, the
//! refused piece's own unit among them. Nothing is given up for a piece
//! that would not fit with everything the account says giving up returns,
//! and a unit whose giving up returns nothing while others keep their
//! share waits behind one whose giving up returns some: one DeepSeek load
//! gave up two units' 26.5 GB of expert weights for a piece the unit
//! binding them refused, and the device's charges did not fall.
//!
//! The programs a unit formed are held the same way ([`Unit::programs`]):
//! they stay for as long as they fit, so nothing is compiled twice, and
//! are given up by need alone, never by what they were formed for. When
//! the chosen piece does not fit, a unit gives up its programs before its
//! inputs ([`Unit::give_up`]), the unit whose next work is worth least
//! first, and its next piece is priced with forming what it runs again.
//! Everything a unit still holds leaves with it when the optional work
//! ends.

use seismic::{Quote, Stage, Work};
use std::collections::BTreeMap;
use std::time::Duration;

/// What is free of host RAM where it is a memory domain of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum HostRoom {
    /// The host is not a domain apart, or has no ceiling.
    Unbounded,
    /// The bytes left under the host's ceiling.
    Free(u64),
    /// The load's tuning holds more on the host than its ceiling: nothing
    /// starts, whatever it is priced, until what is held for nothing has
    /// been returned or given up. Most of what a compile takes it frees
    /// again, and freed memory counts until it is returned
    /// ([`Unit::reclaim`]), so this is also what returns it in time.
    Exceeded,
}

impl HostRoom {
    /// Whether a piece taken to add `bytes` may start beside pieces in
    /// flight taken to add `flying`, once `returned` host bytes are freed.
    fn admits_with(self, bytes: u64, flying: u64, returned: u64) -> bool {
        match self {
            Self::Unbounded => true,
            Self::Free(free) => bytes <= free.saturating_add(returned).saturating_sub(flying),
            Self::Exceeded => returned > 0,
        }
    }

    /// Whether a piece taken to add `bytes` may start beside pieces in
    /// flight taken to add `flying`.
    fn admits(self, bytes: u64, flying: u64) -> bool {
        self.admits_with(bytes, flying, 0)
    }
}

/// Time since the tuning began.
pub(crate) trait Clock {
    fn now(&self) -> Duration;
}

/// What `host` bytes of host work no piece prices take of the device's room:
/// all of them where the ceiling is `shares`d, nothing where host RAM is a
/// domain apart. The one rule, whoever asks: [`Unit::shared_host`] for a
/// charge, the tuner's compile waves for the room they may fill.
pub(super) fn shared_host(shares: bool, host: u64) -> u64 {
    if shares {
        host
    } else {
        0
    }
}

/// One tuning unit's optional work. The unit holds a legal published choice
/// before, between and after every piece of it.
pub(crate) trait Unit {
    type Context;
    type Failure;
    /// The compile of a piece of work, to run off the device, and what it
    /// formed.
    type Forming;
    type Formed;
    /// Recompute the shared served-work objective from current evidence over
    /// active units (`members`): discovered units contribute measured baseline
    /// times while undiscovered units contribute calibrated estimates. Refresh
    /// performs no device work.
    fn refresh(
        _units: &mut [Self],
        _members: &[bool],
        _context: &mut Self::Context,
    ) -> Result<(), Self::Failure>
    where
        Self: Sized,
    {
        Ok(())
    }
    /// Whether the unit's defaults are measured at every baseline point:
    /// what comparing candidates across the objective needs of it.
    fn discovered(&self) -> bool;

    /// The units whose current choices this unit's work reads.
    fn prerequisites(&self) -> Vec<usize> {
        Vec::new()
    }
    /// The unit's share of expected step time at its defaults: seeded from
    /// physics-based estimates at t=0 and updated as units complete baseline
    /// discovery.
    fn share(&self) -> f64;
    /// The kind of unit: units of one kind check the same untimed points
    /// in their conversions ([`Unpriced`]).
    fn kind(&self) -> &'static str {
        ""
    }
    /// The unit's next piece of work, priced in full; none when it has
    /// none left.
    fn next(&self) -> Option<Work>;
    /// The compile of the unit's next piece of work ([`Work::forming`]);
    /// none when the piece compiles nothing ahead of its measurement.
    fn forming(&self) -> Option<Self::Forming>;
    /// Hold what the next piece's compile formed, which took `took`.
    fn formed(
        &mut self,
        formed: Self::Formed,
        took: Duration,
        context: &mut Self::Context,
    ) -> Result<(), Self::Failure>;
    /// Run the unit's next piece of work to its end, or until `before`, the
    /// piece's cutoff, whichever is first: what the piece has completed by
    /// then is kept, and nothing incomplete becomes evidence. Returns the
    /// longest single operation the unit has completed.
    fn perform(
        &mut self,
        context: &mut Self::Context,
        before: Duration,
    ) -> Result<Duration, Self::Failure>;
    /// The bytes of the inputs the unit holds, built for its work: every
    /// allocation they bind, those other units' inputs bind too among them;
    /// zero when it holds none. What holding them takes of the ceiling,
    /// not what giving them up returns ([`Unit::returned`]).
    fn holding(&self) -> u64 {
        0
    }
    /// What `givers` giving their inputs up together returns: the bytes of
    /// the allocations their inputs bind that no other unit's inputs bind.
    /// What only one unit's inputs bind returns when it gives them up; what
    /// several units' inputs bind, a weight their cases all read, returns
    /// only when every one of them does. The one account the allocator
    /// gives up from.
    fn returned(units: &[Self], givers: &[usize]) -> u64
    where
        Self: Sized,
    {
        givers.iter().map(|giver| units[*giver].holding()).sum()
    }
    /// What building the inputs the unit holds took, priced: what giving
    /// them up is held to before the load has observed inputs given up,
    /// where no rate of freeing memory is known ([`Unit::release_rate`]).
    fn built(&self) -> Quote {
        Quote::default()
    }
    /// Give up the inputs the unit holds. Its next piece builds them again
    /// and is priced with that, in seconds and in bytes.
    fn release(&mut self, _context: &mut Self::Context) {}
    /// The bytes of the formed programs the unit holds for work to come;
    /// zero when it holds none.
    fn programs(&self) -> u64 {
        0
    }
    /// Give up the formed programs the unit holds. Its next piece forms
    /// what it runs again and is priced with that.
    fn give_up(&mut self, _context: &mut Self::Context) {}
    /// The most a single piece of the unit's work has added to the bytes
    /// held beyond the inputs it kept resident: what an unpriced footprint
    /// is held to. Inputs a piece built stay resident and are counted in
    /// what is held from then on, so they are not counted again. A piece
    /// measured to add 0 bytes prices them at 0, like any measure. None
    /// while no piece of the unit has been measured: an unpriced footprint
    /// then has no bound, and its piece runs with no other such piece in
    /// flight.
    fn largest_footprint(&self) -> Option<u64> {
        None
    }
    /// The bytes the load's tuning may still take under its ceiling; none
    /// when no ceiling is known, and nothing is then bounded.
    fn free(_context: &Self::Context) -> Option<u64>
    where
        Self: Sized,
    {
        None
    }
    /// Offer the unit's next piece with one challenger fewer; false when it
    /// has no fewer to offer. Asked when the piece's seconds do not fit
    /// what remains of the budget and nothing else can start: the last
    /// pieces of a load are sized to what is left, so no second of the
    /// budget stays unused while a smaller piece would fit it.
    fn narrow(&mut self, _context: &mut Self::Context) -> bool {
        false
    }
    /// The unit's next piece was refused for its bytes for good
    /// ([`Refusal::Bytes`]): the unit left the work with nothing in flight,
    /// what is held for nothing returned, and nothing another unit could
    /// give up for it, or the ending began with it waiting for room. Told
    /// before what the unit owes is settled, so the record it then
    /// publishes states what stopped its search.
    fn refused_for_bytes(&mut self, _context: &mut Self::Context) {}
    /// Give back what the load holds for nothing: memory it has freed that
    /// still counts against its ceiling. Asked when a chosen piece's bytes
    /// do not fit, before any unit gives its inputs up for it.
    fn reclaim(_context: &mut Self::Context)
    where
        Self: Sized,
    {
    }
    /// What the load holds beside the units' inputs that it builds again
    /// when next needed: the host bytes dropping it returns. Where host RAM
    /// is a domain apart ([`Unit::host_free`]), it relieves that host domain;
    /// otherwise it relieves [`Unit::free`]. Dropped only when what the
    /// units' give-ups return falls short of the room a piece needs and it
    /// makes up the rest, so a load that never needs it never builds it again.
    fn spare(_context: &Self::Context) -> u64
    where
        Self: Sized,
    {
        0
    }
    /// Drop what [`Unit::spare`] counts.
    fn drop_spare(_context: &mut Self::Context)
    where
        Self: Sized,
    {
    }
    /// The host bytes releasing this unit's resident inputs is taken to
    /// return, where host RAM is a domain apart ([`Unit::host_free`]):
    /// zero when the unit holds no inputs or its inputs hold no host RAM.
    fn host_holding(&self, _context: &Self::Context) -> u64 {
        0
    }
    /// What the unit owes when the allocator stops, priced: publishing its
    /// record, when its optional work changed the record since it was last
    /// published. `worked`: what it owes once one more piece of its work
    /// has run.
    fn owed(&self, _worked: bool) -> Quote {
        Quote::default()
    }
    /// Settle what the unit owes ([`Unit::owed`]): the allocator stopped.
    fn settle(&mut self, _context: &mut Self::Context) -> Result<(), Self::Failure> {
        Ok(())
    }
    /// The bytes free under the ceiling when the units' optional work holds
    /// nothing: the most any piece can ever be given. None without a
    /// ceiling.
    fn capacity(_context: &Self::Context) -> Option<u64>
    where
        Self: Sized,
    {
        None
    }
    /// The host bytes the load's tuning may still take, where host RAM is
    /// a memory domain apart from the one [`Unit::free`] counts (a device
    /// whose driver holds its allocations); none where it is not, or
    /// without a ceiling. The two domains do not substitute: a piece is
    /// started only if it fits both.
    fn host_free(_context: &Self::Context) -> HostRoom
    where
        Self: Sized,
    {
        HostRoom::Unbounded
    }
    /// Whether the device's room and host RAM share one ceiling, which
    /// [`Unit::free`] then holds all of: host RAM is no domain apart
    /// ([`Unit::host_free`] is unbounded), a piece's footprint prices
    /// everything it adds under the ceiling, its host bytes among them, and
    /// the host bytes of work no piece prices take of [`Unit::free`]
    /// beside the pieces ([`Unit::shared_host`]).
    fn shares_host(_context: &Self::Context) -> bool
    where
        Self: Sized,
    {
        false
    }
    /// The one rule by which host work outside the pieces shares the
    /// device's room: what `host` bytes added to the process's footprint
    /// by work no piece's footprint prices (compiles, a spare) take of
    /// [`Unit::free`]. Where the ceiling is shared ([`Unit::shares_host`])
    /// all of `host` takes of it; elsewhere host RAM is a domain apart
    /// ([`Unit::host_free`]) and host work takes nothing of the device's
    /// room. A piece's own host bytes are never among `host`: its
    /// footprint already counts them.
    fn shared_host(context: &Self::Context, host: u64) -> u64
    where
        Self: Sized,
    {
        shared_host(Self::shares_host(context), host)
    }
    /// The bytes a second the machine frees memory at, a generic figure of
    /// the machine: what giving inputs up is priced by before the load has
    /// observed a give-up, the bytes it frees at this rate. None where no
    /// rate is known.
    fn release_rate(_context: &Self::Context) -> Option<f64>
    where
        Self: Sized,
    {
        None
    }
    /// What a piece of the unit's work is taken to add to that host domain:
    /// the most one has added. None before a piece of the unit has run:
    /// its price is then not known, and a piece without a price runs with
    /// no other such piece in flight.
    fn host_footprint(&self, _context: &Self::Context) -> Option<u64> {
        Some(0)
    }
    /// The host bytes one thread of a compile holds while it runs, as this
    /// load observed its compiles; nothing where the host is not a domain
    /// apart.
    fn compile_host(_context: &Self::Context) -> u64
    where
        Self: Sized,
    {
        0
    }
}

/// Where units' compiles run while the device does other work.
pub(crate) trait Workers<U: Unit> {
    /// The threads `forming` runs on at once.
    fn needs(&self, forming: &U::Forming) -> usize;
    /// The threads no compile in flight runs on.
    fn free(&self) -> usize;
    /// The host bytes one thread of a compile holds while it runs, as the
    /// compiles run here so far showed; nothing before one has.
    fn compile_host(&self) -> u64 {
        0
    }
    /// Start `unit`'s compile. It runs to its end.
    fn start(&mut self, unit: usize, forming: U::Forming);
    /// The compiles that have ended, without waiting: each unit, what its
    /// compile formed and what it took.
    fn ended(&mut self) -> Vec<(usize, U::Formed, Duration)>;
    /// Wait for the next compile to end, no longer than `within` when one
    /// is given: none when none ended in that time.
    fn wait(&mut self, within: Option<Duration>) -> Option<(usize, U::Formed, Duration)>;
}

/// A piece of work the allocator started, and what it took.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Admitted {
    pub unit: usize,
    pub stage: Stage,
    /// Its price when it was started.
    pub quote: Quote,
    /// When it was started.
    pub began: Duration,
    /// What its compile took on a worker, when it ran ahead.
    pub formed: Option<Duration>,
    /// When its work on the device began and what that took.
    pub performed: Duration,
    pub actual: Duration,
}

/// A piece of work admitted whose compile runs, or has ended and awaits
/// the device.
struct Flight {
    unit: usize,
    work: Work,
    began: Duration,
    /// When its compile is forecast to end.
    forming_ends: Duration,
    /// The forecast of its work on the device.
    device: Duration,
    /// What its compile took, once it ended.
    formed: Option<Duration>,
    /// The host bytes its compile is taken to hold while it runs
    /// ([`Unit::compile_host`], on each of its threads).
    compile_host: u64,
    /// It was admitted with bytes of a price not yet observed: until it
    /// has run, no other such piece starts.
    unpriced: bool,
}

/// A piece of work admitted whose measurement never ran: the allocator's
/// ending began before it could.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Abandoned {
    pub unit: usize,
    pub stage: Stage,
    /// Its price when it was started.
    pub quote: Quote,
    /// When it was started.
    pub began: Duration,
    /// What its compile took on a worker.
    pub formed: Duration,
}

/// What a piece of work that was not started did not fit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Refusal {
    /// Its seconds did not fit what remained of the budget.
    Seconds,
    /// Its bytes did not fit under the ceiling, with every other unit's
    /// inputs given up.
    Bytes,
}

/// A piece of work not started because its price did not fit what remained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Refused {
    pub unit: usize,
    pub stage: Stage,
    pub quote: Quote,
    pub footprint: seismic::Footprint,
    pub refusal: Refusal,
    /// What its footprint's unpriced operations were each held to
    /// ([`Unit::largest_footprint`]).
    pub largest: Option<u64>,
    /// What the room was when its bytes last found nothing to give up for
    /// them; none when they never did.
    pub starved: Option<Starved>,
}

/// A piece whose bytes did not fit with everything other units could give
/// up for it: what was free, and what giving all of that up would have
/// returned ([`Unit::returned`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Starved {
    pub free: Option<u64>,
    pub given_up: u64,
}

/// A unit that gave its inputs up: when, what the account said giving them
/// up returns ([`Unit::returned`]), and what was free before and after.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Released {
    pub unit: usize,
    pub began: Duration,
    pub claimed: u64,
    pub free: Option<(u64, u64)>,
}

/// What the allocator did with the budget: for the trace, whatever the
/// load's outcome.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct Report {
    pub budget: Duration,
    /// Every piece of work started, in order.
    pub admitted: Vec<Admitted>,
    /// The work refused for good, in order: each unit's that left the work
    /// with a piece still offered, then the work still offered when the
    /// allocator stopped. None of it fit.
    pub refused: Vec<Refused>,
    /// The pieces in flight when the ending began, never measured.
    pub abandoned: Vec<Abandoned>,
    /// Every unit that gave its inputs up, in order.
    pub released: Vec<Released>,
    /// What settling the units' owed publications took, those settled
    /// when their units ran out of work with those settled at the stop.
    pub settling: Duration,
    /// When the allocator stopped, everything owed settled.
    pub ended: Duration,
    /// The allocator's own ending.
    pub ending: Ending,
}

/// The allocator's own work from the end of the last piece it performed to
/// its stop, beside the publications it settles: what it took, and what
/// was held back for it when that piece was started.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Ending {
    /// When the last piece performed ended; when the allocator began, with
    /// none.
    pub began: Duration,
    /// What the start of that piece held back for the allocator's own
    /// ending: a pass, and each unit's inputs given up.
    pub held: Duration,
    /// The passes since, and what deciding in them took.
    pub passes: usize,
    pub deciding: Duration,
    /// The pieces narrowed since, and what narrowing them took.
    pub narrowed: usize,
    pub narrowing: Duration,
    /// The units that gave their inputs up since, and what that took.
    pub released: usize,
    pub releasing: Duration,
    /// Waiting, once everything owed was settled, for the compiles of
    /// abandoned pieces to end.
    pub draining: Duration,
}

/// The allocator's own operations by class, each priced by what it has
/// taken in this load ([`seismic::Observed`]).
#[derive(Default)]
struct Own {
    /// A pass: deciding what starts, apart from what the pass then runs.
    deciding: seismic::Observed,
    /// One unit narrowing its piece and pricing the narrower one.
    narrowing: seismic::Observed,
    /// One unit giving up its inputs.
    releasing: seismic::Observed,
}

impl Own {
    /// A class's price, once it was observed.
    fn observed(class: &seismic::Observed) -> Option<Duration> {
        class.price().map(Duration::from_secs_f64)
    }

    /// What a pass is held to: its class's price, and before the first
    /// pass has ended the longest operation the load has completed, as any
    /// operation not yet observed ([`seismic::Quote::fits`]).
    fn pass(&self, longest: Duration) -> Duration {
        Self::observed(&self.deciding).unwrap_or(longest)
    }

    /// What one unit's narrowing is held to: its class's price, and before
    /// a piece was narrowed a pass's. Pricing the narrower piece is what a
    /// pass does for the unit whose piece just ran, and a pass does that
    /// and more.
    fn narrow(&self, longest: Duration) -> Duration {
        Self::observed(&self.narrowing).unwrap_or_else(|| self.pass(longest))
    }

    /// What `holders` giving their inputs up is held to: the class's price
    /// for each, once a give-up was observed. Before, freeing them is
    /// priced by the bytes it frees, what their inputs bind together by the
    /// one account ([`Unit::returned`]), at the rate the machine frees
    /// memory at ([`Unit::release_rate`]); without a rate, at what building
    /// them took ([`Unit::built`]): they free what that allocated and write
    /// nothing, so building bounds them. That bound held a DeepSeek V4.1
    /// load on GB10 to 33 s of builds for give-ups that take milliseconds,
    /// and it stopped with 15.5 s of its 60 unused.
    fn releases<U: Unit>(
        &self,
        units: &[U],
        holders: &[usize],
        rate: Option<f64>,
        longest: Duration,
    ) -> Duration {
        match (Self::observed(&self.releasing), rate) {
            (Some(price), _) => price.saturating_mul(holders.len() as u32),
            (None, Some(rate)) => {
                Duration::from_secs_f64(U::returned(units, holders) as f64 / rate)
            }
            (None, None) => holders.iter().fold(Duration::ZERO, |sum, holder| {
                sum.saturating_add(forecast(&units[*holder].built(), longest))
            }),
        }
    }
}

/// What the operations the units' quotes leave unpriced have taken in this
/// load, by the stage of the work they were part of. A quote's unpriced
/// operation is one the unit has not observed. A candidate's is admitted
/// at the longest operation the load has completed ([`forecast`]): a
/// bound, which ranks nothing; discovery's at what it is ranked at
/// ([`Unpriced::admitted`]). A unit's first point and its forms are wholly
/// unpriced (every point's and form's classes are first observed by that
/// very work) while challengers are mostly priced, so
/// work is ranked at what its stage's unpriced operations have taken in
/// this load, and at the bound until its stage has run one.
///
/// A conversion's unpriced operation is its coverage of the untimed points
/// it has not checked before ([`Stage::Promote`]): what it takes follows
/// the points, which the units of one kind ([`Unit::kind`]) share and units
/// of other kinds do not. A unit's conversions are ranked at what those of
/// its kind have taken, and at the bound until one of its kind has run: a
/// conversion of decode attention whose coverage builds histories of many
/// requests took 7.6 s ranked at the 0.05 s the projections' had taken.
#[derive(Default)]
struct Unpriced {
    classes: BTreeMap<(usize, &'static str), seismic::Observed>,
    /// Per-op duration of wholly unpriced `Stage::Discovery` pieces
    /// (`quote.priced == 0`, e.g. a unit's first discovery point), kept
    /// separate from partially priced tail discovery points whose residuals
    /// drop to 0 when weights are already resident.
    discovery_unpriced: seismic::Observed,
    /// Empirical actual-vs-priced totals for purely priced `Stage::Discovery`
    /// pieces (`quote.unpriced == 0 && !quote.priced.is_zero()`), calibrating
    /// subsequent discovery points when small-point quotes (e.g. M=1 decode)
    /// under-price heavier points (e.g. M=4096 prefill) by an order of magnitude.
    discovery_priced_actual: f64,
    discovery_priced_quoted: f64,
    /// Observed wall/charged duration of completed `Stage::Form` and
    /// `Stage::Measure` pieces: what an undiscovered unit must pay after
    /// discovery before it can yield step-time savings.
    search_piece: seismic::Observed,
}

impl Unpriced {
    fn class(stage: Stage, kind: &'static str) -> (usize, &'static str) {
        match stage {
            Stage::Discovery => (0, ""),
            Stage::Form => (1, ""),
            Stage::Measure => (2, ""),
            Stage::Promote => (3, kind),
            Stage::Confirm => (4, kind),
        }
    }

    /// What non-compile work of `stage` of a unit of `kind` quoted `quote` is
    /// expected to take.
    fn expected(
        &self,
        stage: Stage,
        kind: &'static str,
        quote: &Quote,
        longest: Duration,
    ) -> Duration {
        if stage == Stage::Discovery {
            if quote.priced.is_zero() {
                return match self
                    .discovery_unpriced
                    .price()
                    .or_else(|| {
                        self.classes
                            .get(&Self::class(stage, kind))
                            .and_then(seismic::Observed::price)
                    }) {
                    Some(price) => Duration::from_secs_f64(price * quote.unpriced as f64),
                    None => forecast(quote, longest),
                };
            }
            if quote.unpriced == 0 {
                let scale = if self.discovery_priced_quoted > 0. {
                    (self.discovery_priced_actual / self.discovery_priced_quoted).max(1.0)
                } else {
                    1.0
                };
                return Duration::try_from_secs_f64(quote.priced.as_secs_f64() * scale)
                    .unwrap_or(Duration::MAX);
            }
            return match self
                .classes
                .get(&Self::class(stage, kind))
                .and_then(seismic::Observed::price)
                .or_else(|| self.discovery_unpriced.price())
            {
                Some(price) => quote
                    .priced
                    .saturating_add(Duration::from_secs_f64(price * quote.unpriced as f64)),
                None => forecast(quote, longest),
            };
        }
        match self
            .classes
            .get(&Self::class(stage, kind))
            .and_then(seismic::Observed::price)
        {
            Some(price) => quote
                .priced
                .saturating_add(Duration::from_secs_f64(price * quote.unpriced as f64)),
            None => forecast(quote, longest),
        }
    }

    /// Observed mean duration of a search piece (`Stage::Form` / `Stage::Measure`),
    /// if one has completed in this load.
    fn search_piece_price(&self) -> Option<Duration> {
        self.search_piece.price().map(Duration::from_secs_f64)
    }

    /// Split `work`'s quote into its compile part (`work.forming`) and its
    /// non-compile (device) part so non-compile unpriced operations (witness,
    /// planning, coverage) are bounded by `longest` rather than `compiled`.
    fn split_work(work: &Work) -> (Quote, Quote) {
        let non_compile = Quote {
            priced: work.quote.priced.saturating_sub(work.forming.priced),
            unpriced: work.quote.unpriced.saturating_sub(work.forming.unpriced),
        };
        (work.forming, non_compile)
    }

    /// What `work` of a unit of `kind` is expected to take when ranked.
    fn expected_work(
        &self,
        work: &Work,
        kind: &'static str,
        longest: Duration,
        compiled: Duration,
    ) -> Duration {
        let (forming, device) = Self::split_work(work);
        let compile = forecast(&forming, longest.max(compiled));
        let rest = self.expected(work.stage, kind, &device, longest);
        compile.saturating_add(rest)
    }

    /// What `work` of a unit of `kind` is admitted at ([`seismic::Quote::fits`]):
    /// returns `(compile, device)`. Compile unpriced operations are bounded by
    /// `longest.max(compiled)`, while non-compile unpriced operations are
    /// bounded by `longest` (and discovery's at what discovery has taken in
    /// this load).
    fn admitted_work(
        &self,
        work: &Work,
        kind: &'static str,
        longest: Duration,
        compiled: Duration,
    ) -> (Duration, Duration) {
        let (forming, device) = Self::split_work(work);
        let compile = forecast(&forming, longest.max(compiled));
        let rest = match work.stage {
            Stage::Discovery => self.expected(work.stage, kind, &device, longest),
            Stage::Form | Stage::Measure | Stage::Promote | Stage::Confirm => {
                forecast(&device, longest)
            }
        };
        (compile, rest)
    }

    /// Total admitted duration of `work` (`compile + device`).
    fn admitted(
        &self,
        work: &Work,
        kind: &'static str,
        longest: Duration,
        compiled: Duration,
    ) -> Duration {
        let (compile, device) = self.admitted_work(work, kind, longest, compiled);
        compile.saturating_add(device)
    }

    /// Work of `stage` of a unit of `kind` quoted `quote` took `took`, its
    /// compile included: what it took past its priced part is its unpriced
    /// operations'.
    fn observe(&mut self, stage: Stage, kind: &'static str, quote: &Quote, took: Duration) {
        if stage == Stage::Discovery {
            if quote.unpriced > 0 {
                let per_op = took.saturating_sub(quote.priced).as_secs_f64()
                    / quote.unpriced as f64;
                if quote.priced.is_zero() {
                    self.discovery_unpriced.observe(per_op);
                } else {
                    self.classes
                        .entry(Self::class(stage, kind))
                        .or_default()
                        .observe(per_op);
                }
            } else if !quote.priced.is_zero() {
                self.discovery_priced_actual += took.as_secs_f64();
                self.discovery_priced_quoted += quote.priced.as_secs_f64();
            }
            return;
        }
        if matches!(stage, Stage::Form | Stage::Measure) {
            self.search_piece.observe(took.as_secs_f64());
        }
        if quote.unpriced > 0 {
            self.classes
                .entry(Self::class(stage, kind))
                .or_default()
                .observe(took.saturating_sub(quote.priced).as_secs_f64() / quote.unpriced as f64);
        }
    }
}

/// `unit` gives up its inputs: an operation of the allocator's own, timed
/// in its class, and reported with what the account said it returns and
/// what was free before and after. Returns what it took.
fn give_up_inputs<U: Unit>(
    units: &mut [U],
    unit: usize,
    context: &mut U::Context,
    clock: &impl Clock,
    own: &mut Own,
    report: &mut Report,
) -> Duration {
    let claimed = U::returned(units, &[unit]);
    let before = U::free(context);
    let began = clock.now();
    units[unit].release(context);
    let took = clock.now().saturating_sub(began);
    report.released.push(Released {
        unit,
        began,
        claimed,
        free: before.zip(U::free(context)),
    });
    own.releasing.observe(took.as_secs_f64());
    report.ending.released += 1;
    report.ending.releasing += took;
    took
}

impl Report {
    /// Budget left when the allocator stopped.
    pub fn unused(&self) -> Duration {
        self.budget.saturating_sub(self.ended)
    }

    /// Time past the budget when the allocator stopped: at most what the
    /// work in flight when the budget ended took.
    pub fn overrun(&self) -> Duration {
        self.ended.saturating_sub(self.budget)
    }
}

/// What work is taken to last: its price, with each unpriced operation at
/// the longest operation completed, as in a candidate's admission.
fn forecast(quote: &Quote, longest: Duration) -> Duration {
    u32::try_from(quote.unpriced)
        .ok()
        .and_then(|unpriced| longest.checked_mul(unpriced))
        .map_or(Duration::MAX, |unpriced| {
            quote.priced.saturating_add(unpriced)
        })
}

/// When the device, free at `now`, is done with `jobs`, each ready for it
/// at its first time and taking its second: it takes them in the order
/// they are ready, the first given among equals, each when it is ready and
/// the ones before it are done.
fn device_ends(now: Duration, mut jobs: Vec<(Duration, Duration)>) -> Duration {
    jobs.sort_by_key(|(ready, _)| *ready);
    jobs.iter().fold(now, |free, (ready, device)| {
        free.max(*ready).saturating_add(*device)
    })
}

/// What is owed when the allocator stops, once each unit `working` has run
/// one more piece: its own ending, and what every unit owes, where units
/// with work in flight will have worked too.
fn compute_owed<U: Unit>(
    units: &[U],
    ending: &[Duration],
    flying: impl Fn(usize) -> bool,
    longest: Duration,
) -> Vec<Duration> {
    let base_unit_owed = (0..units.len())
        .map(|unit| forecast(&units[unit].owed(flying(unit)), longest))
        .collect::<Vec<_>>();
    let base_owed = base_unit_owed
        .iter()
        .copied()
        .fold(Duration::ZERO, Duration::saturating_add);
    (0..units.len())
        .map(|working| {
            let sum = if flying(working) {
                base_owed
            } else {
                let worked = forecast(&units[working].owed(true), longest);
                let base = base_unit_owed[working];
                if base_owed < Duration::MAX {
                    base_owed.saturating_sub(base).saturating_add(worked)
                } else if worked >= base {
                    Duration::MAX
                } else {
                    base_unit_owed
                        .iter()
                        .enumerate()
                        .filter(|(unit, _)| *unit != working)
                        .fold(worked, |acc, (_, &value)| acc.saturating_add(value))
                }
            };
            ending[working].saturating_add(sum)
        })
        .collect()
}

/// Spend `total` on the units' work, starting only work whose price fits
/// what remains. `longest` is the longest single non-compile operation the
/// load completed before the allocator began; `compiled` is the longest
/// single compile completed before it began (e.g. mandatory `census`), which
/// bounds compile stages without seeding non-compile operations (`own.pass`,
/// `Stage::Discovery`). The report is complete whether or not a unit's work
/// fails.
pub(crate) fn allocate<U: Unit>(
    units: &mut [U],
    context: &mut U::Context,
    clock: &impl Clock,
    workers: &mut impl Workers<U>,
    total: Duration,
    mut longest: Duration,
    mut compiled: Duration,
) -> (Report, Result<(), U::Failure>) {
    let mut report = Report {
        budget: total,
        ..Report::default()
    };
    let mut sealed = vec![false; units.len()];
    // Units that left the work: none of their work can ever start again.
    let mut departed = vec![false; units.len()];
    // Units whose next piece does not fit the bytes free with every other
    // unit's inputs given up, and the room then: nothing changes that until
    // a piece runs.
    let mut starved = vec![None::<Starved>; units.len()];
    // Units whose next piece's compile needs more threads than are free:
    // nothing changes that until a compile ends.
    let mut crowded = vec![false; units.len()];
    // Units whose next piece holds bytes of a price not yet observed while
    // another such piece is in flight: nothing changes that until a piece
    // runs or a compile ends.
    let mut alone = vec![false; units.len()];
    // In the order admitted.
    let mut flights = Vec::<Flight>::new();
    // The allocator's own operations, priced as they are observed.
    let mut own = Own::default();
    // What an operation the units' quotes leave unpriced has taken, by
    // stage: what such work is expected to take when it is ranked.
    let mut expected = Unpriced::default();
    let mut effort = vec![Duration::ZERO; units.len()];
    let mut discovery_effort = vec![Duration::ZERO; units.len()];
    // Units settled since their last piece of work.
    let mut published = vec![false; units.len()];
    // When the pass before this one began, and what of the time since was
    // not its deciding: work performed, waits, and operations of the
    // allocator's other classes.
    let mut opened = None::<Duration>;
    let mut apart = Duration::ZERO;
    // Worst observed ratio `actual / priced` for priced compiles >= 250 ms,
    // and worst additive excess `actual - priced` for sub-250 ms cache hits.
    // Separating the two prevents OS scheduling jitter on a 10 ms cache hit
    // (e.g. 170 ms / 10 ms = 17x) from inflating multi-second compiles, while
    // still bounding true compile overruns proportionally to their forecast.
    let mut compile_overrun = 1.0_f64;
    let mut compile_excess = Duration::ZERO;
    // Track optional compiles observed during this search separately from any
    // initial prior so once optional compiles land, `compiled` reflects actual
    // optional search compiles rather than staying pinned at a prior outlier.
    let mut observed_compiled = None::<Duration>;
    let began = clock.now();
    report.ending.began = began;
    // Full optional search budget used to compute each unit's soft
    // proportional allowance under its unified workload share.
    let optional_budget = total.saturating_sub(began);
    // Refresh the workload objective at t=0 (seeding shares from physics-based
    // estimates) and whenever a unit finishes discovery or departs.
    let mut needs_refresh = true;
    let outcome = loop {
        let opening = clock.now();
        if let Some(opened) = opened {
            let deciding = opening.saturating_sub(opened).saturating_sub(apart);
            own.deciding.observe(deciding.as_secs_f64());
            report.ending.passes += 1;
            report.ending.deciding += deciding;
        }
        opened = Some(opening);
        apart = Duration::ZERO;
        let ended = workers.ended();
        if !ended.is_empty() {
            crowded.fill(false);
            alone.fill(false);
        }
        let landed = ended.into_iter().try_for_each(|ended| {
            let max_observed = observed_compiled.map_or(ended.2, |prev| prev.max(ended.2));
            observed_compiled = Some(max_observed);
            compiled = max_observed;
            land(
                units,
                context,
                &mut flights,
                &mut compile_overrun,
                &mut compile_excess,
                ended,
            )
        });
        if let Err(failure) = landed {
            break Err(failure);
        }
        let flying = |unit: usize| flights.iter().any(|flight| flight.unit == unit);
        // The objective includes every active unit plus any unit that left
        // after completing discovery: discovered units contribute measured
        // times and undiscovered units contribute calibrated estimates.
        if needs_refresh {
            let active = (0..units.len())
                .map(|unit| !departed[unit] || units[unit].discovered())
                .collect::<Vec<_>>();
            if let Err(failure) = U::refresh(units, &active, context) {
                break Err(failure);
            }
            needs_refresh = false;
        }
        let offers = units
            .iter()
            .enumerate()
            .filter(|(unit, _)| !sealed[*unit] && !departed[*unit] && !flying(*unit))
            .filter_map(|(unit, offered)| offered.next().map(|work| (unit, work)))
            .collect::<Vec<_>>();
        // A unit that will be given no more work, sealed or with none left,
        // has its final choice: what it owes is settled once every active peer
        // has finished discovery so later objective refreshes cannot strand
        // an already-settled unit on pre-discovery weights.
        let all_discovered = units
            .iter()
            .enumerate()
            .all(|(u, unit)| departed[u] || unit.discovered());
        let mut failed = None;
        if all_discovered {
            for unit in 0..units.len() {
                if published[unit]
                    || flying(unit)
                    || offers.iter().any(|(offering, _)| *offering == unit)
                {
                    continue;
                }
                published[unit] = true;
                if units[unit].owed(false) == Quote::default() {
                    continue;
                }
                let settling = clock.now();
                let outcome = units[unit].settle(context);
                let took = clock.now().saturating_sub(settling);
                report.settling += took;
                apart += took;
                if let Err(failure) = outcome {
                    failed = Some(failure);
                    break;
                }
            }
        }
        if let Some(failure) = failed {
            break Err(failure);
        }
        let now = clock.now();
        let remaining = total.saturating_sub(now);
        // The allocator's own ending once `working` has run one more
        // piece: the pass that finds nothing more to start, and every unit
        // that then holds inputs giving them up, `working` among them.
        // A unit that holds none now is held to the class's price alone:
        // what its piece builds is in the piece's own price.
        let holders = (0..units.len())
            .filter(|unit| units[*unit].holding() > 0)
            .collect::<Vec<_>>();
        let releases = own.releases(units, &holders, U::release_rate(context), longest);
        let ending = (0..units.len())
            .map(|working| {
                let joining = if units[working].holding() == 0 {
                    Own::observed(&own.releasing).unwrap_or_default()
                } else {
                    Duration::ZERO
                };
                own.pass(longest)
                    .saturating_add(releases)
                    .saturating_add(joining)
            })
            .collect::<Vec<_>>();
        // What is owed when the allocator stops, once `working` has run
        // one more piece: its own ending, and what the units owe, where
        // the units with work in flight will have worked too.
        let owed = compute_owed(units, &ending, &flying, longest);
        // The ending begins at the earliest cutoff of the pieces in flight
        // ([`Unit::perform`]): from then what they would measure and what
        // is owed after it no longer fit, whatever their compiles do.
        let concluding = flights
            .iter()
            .map(|flight| total.saturating_sub(owed[flight.unit]))
            .min();
        // A piece that needs more bytes than the load's optional work may
        // ever hold, its own unit's inputs with what it adds to them, is
        // refused for the load: nothing another unit gives up changes it.
        let capacity = U::capacity(context);
        let barred = (0..units.len())
            .map(|unit| {
                offers.iter().any(|(offering, work)| {
                    *offering == unit
                        && capacity.is_some_and(|capacity| {
                            units[unit].holding().saturating_add(
                                work.footprint.forecast(units[unit].largest_footprint()),
                            ) > capacity
                        })
                })
            })
            .collect::<Vec<_>>();
        // A unit with no work that can still start holds no inputs while
        // other work can: what remains only shrinks, so work that does not
        // fit it alone never will, and work refused for the load for its
        // bytes never starts. When no unit's work can start and none is in
        // flight, the allocator is at its stop: the pieces offered are
        // narrowed to what is left with their inputs as they are, and what
        // is held leaves when everything owed is settled.
        let startable = (0..units.len())
            .map(|unit| {
                !barred[unit]
                    && offers.iter().any(|(offering, work)| {
                        *offering == unit
                            && expected.admitted(
                                work,
                                units[unit].kind(),
                                longest,
                                compiled,
                            ) <= remaining.saturating_sub(owed[unit])
                    })
            })
            .collect::<Vec<_>>();
        if !flights.is_empty() || startable.iter().any(|startable| *startable) {
            for unit in 0..units.len() {
                if !flying(unit) && !startable[unit] && units[unit].holding() > 0 {
                    apart +=
                        give_up_inputs(units, unit, context, clock, &mut own, &mut report);
                }
            }
        }
        // An operation whose bytes a unit has not observed is held to the
        // most a piece of that unit has added: what another unit builds
        // says nothing of it.
        //
        // This is where compiles are bounded by memory: a piece's bytes
        // count from when its compile starts, and its footprint is priced
        // from what its unit's pieces were observed to add to everything
        // the load holds, the process's host bytes with the device's
        // charges, so what a compile holds and leaves held is in it.
        let flying_bytes = flights.iter().fold(0u64, |sum, flight| {
            sum.saturating_add(
                flight
                    .work
                    .footprint
                    .forecast(units[flight.unit].largest_footprint()),
            )
        });
        // What the compiles in flight hold on the host, which no piece's
        // footprint prices: a compile that has ended holds nothing more.
        let flying_compiles = flights
            .iter()
            .filter(|flight| flight.formed.is_none())
            .fold(0u64, |sum, flight| sum.saturating_add(flight.compile_host));
        // A dependant's discovery reads nothing of its prerequisites. Its
        // other work reads their choices, once their defaults are measured,
        // no lead of theirs awaits conversion and no work of theirs is in
        // flight.
        let settled = |unit: usize| {
            units[unit].prerequisites().iter().all(|prerequisite| {
                sealed[*prerequisite]
                    || !(flying(*prerequisite)
                        || offers.iter().any(|(offering, work)| {
                            offering == prerequisite
                                && matches!(work.stage, Stage::Discovery | Stage::Promote)
                        }))
            })
        };
        // The device's queue: each piece in flight, when it is ready for
        // the device (now, once its compile has ended) and the device time
        // admitted with it.
        let queue = flights
            .iter()
            .map(|flight| {
                let ready = match flight.formed {
                    Some(_) => now,
                    None => flight.forming_ends.max(now),
                };
                (ready, flight.device)
            })
            .collect::<Vec<_>>();
        let ahead = |work: &Work| work.forming != Quote::default();
        // When a new piece would be ready for the device were it started
        // now, and the device time it takes.
        let job = |unit: usize, work: &Work| {
            let (compile, device) =
                expected.admitted_work(work, units[unit].kind(), longest, compiled);
            if ahead(work) {
                (now.saturating_add(compile), device)
            } else {
                (now, compile.saturating_add(device))
            }
        };
        // A compile cannot be interrupted, and abandoned at the ending it is
        // waited for. Priced compiles are bounded proportionally by the worst
        // observed compile overrun ratio (`compile_overrun`); unpriced compiles
        // are bounded by the longest compile observed (`compiled`).
        let compile_bound = |work: &Work| {
            if work.forming.unpriced > 0 {
                forecast(&work.forming, longest.max(compiled)).max(compiled)
            } else {
                let scaled = Duration::try_from_secs_f64(
                    work.forming.priced.as_secs_f64() * compile_overrun,
                )
                .unwrap_or(Duration::MAX);
                scaled.max(work.forming.priced.saturating_add(compile_excess))
            }
        };
        // The one admission rule over the whole queue: everything admitted,
        // the new piece in its place among it, and what is owed after end
        // within the budget; and a piece's compile ends within it.
        let fits = |unit: usize, work: &Work| {
            let mut jobs = queue.clone();
            jobs.push(job(unit, work));
            device_ends(now, jobs).saturating_add(owed[unit]) <= total
                && (!ahead(work) || now.saturating_add(compile_bound(work)) <= total)
        };
        let (fitting, refused): (Vec<_>, Vec<_>) = offers
            .iter()
            .copied()
            .filter(|(unit, work)| work.stage == Stage::Discovery || settled(*unit))
            .partition(|(unit, work)| {
                starved[*unit].is_none() && !barred[*unit] && fits(*unit, work)
            });
        // At the ending nothing more is admitted or measured: what is in
        // flight is abandoned, and every offer still standing is refused.
        if concluding.is_some_and(|concluding| now >= concluding) {
            let standing = fitting.into_iter().chain(refused).collect();
            report.refused.extend(refuse(units, context, standing, &starved, &barred));
            break Ok(());
        }
        // When a piece's compile is due to start: so that the piece is
        // ready when the device is done with the pieces ready before it.
        let due = |unit: usize, work: &Work| {
            let (ready, _) = job(unit, work);
            let before = queue
                .iter()
                .copied()
                .filter(|(queued, _)| *queued <= ready)
                .collect();
            device_ends(now, before).saturating_sub(ready.saturating_sub(now))
        };
        // A compile not yet due waits, as does one whose threads are taken:
        // the device meanwhile takes other work. Candidate work waits for
        // the objective.
        let earliest = fitting
            .iter()
            .filter(|(unit, work)| ahead(work) && !crowded[*unit])
            .map(|(unit, work)| due(*unit, work))
            .filter(|due| *due > now)
            .min();
        let fitting = fitting
            .into_iter()
            .filter(|(unit, work)| !ahead(work) || (!crowded[*unit] && due(*unit, work) <= now))
            .filter(|(unit, _)| !alone[*unit])
            .collect::<Vec<_>>();
        // Expected cost of a unit's first search piece (`Stage::Form` /
        // `Stage::Measure`): discovery by itself yields zero step-time savings
        // until the unit also pays for at least one candidate evaluation, so
        // ranking discovery without this floor makes tiny-share units'
        // discovery appear 100x cheaper than top-share units' `Stage::Form` /
        // `Stage::Measure` and starves promotions on large cold-cache models.
        // Prefer the minimum `expected_work` of search pieces currently
        // competing in `fitting` / `flights` over the historical `search_piece`
        // mean so one fast zero-compile `Stage::Form` (e.g. 14 ms) cannot
        // collapse `search_floor` while real compiling `Stage::Form` /
        // `Stage::Measure` offers remain priced at seconds.
        let search_floor = fitting
            .iter()
            .filter(|(_, work)| matches!(work.stage, Stage::Form | Stage::Measure))
            .map(|(unit, work)| {
                expected.expected_work(work, units[*unit].kind(), longest, compiled)
            })
            .chain(
                flights
                    .iter()
                    .filter(|flight| matches!(flight.work.stage, Stage::Form | Stage::Measure))
                    .map(|flight| {
                        flight
                            .forming_ends
                            .saturating_sub(flight.began)
                            .saturating_add(flight.device)
                    }),
            )
            .min()
            .or_else(|| expected.search_piece_price())
            .unwrap_or(Duration::ZERO);
        const DISCOVERY_OPPORTUNITY: f64 = 1.0;
        let priority = |(unit, work): &(usize, Work)| {
            let price = expected.expected_work(
                work,
                units[*unit].kind(),
                longest,
                compiled,
            );
            let share = units[*unit].share();
            if work.stage == Stage::Discovery {
                let opportunity = share * DISCOVERY_OPPORTUNITY;
                return if opportunity > 0. {
                    discovery_effort[*unit]
                        .saturating_add(price)
                        .saturating_add(search_floor)
                        .max(Duration::from_nanos(1))
                        .as_secs_f64()
                        / opportunity
                } else {
                    f64::INFINITY
                };
            }
            let opportunity = share * work.opportunity;
            if opportunity > 0. {
                // Conversions (`Promote` / `Confirm`) cash in an already-measured
                // lead; rank them by marginal seconds to full publication per
                // unit of realizable exposed service gain rather than penalizing
                // them for sunk exploration effort. Exploration pieces include
                // `discovery_effort` alongside `effort` so discovered and
                // undiscovered peers of equal share are compared on the same
                // total-effort-to-value scale (discovery + search).
                let numerator = if matches!(work.stage, Stage::Promote | Stage::Confirm) {
                    price
                } else {
                    discovery_effort[*unit]
                        .saturating_add(effort[*unit])
                        .saturating_add(price)
                };
                numerator.max(Duration::from_nanos(1)).as_secs_f64() / opportunity
            } else {
                f64::INFINITY
            }
        };
        let active_share: f64 = (0..units.len())
            .filter(|unit| !departed[*unit])
            .map(|unit| units[unit].share().max(0.))
            .sum();
        // Soft proportional per-unit budget cap over the full optional budget:
        // once a unit has run at least one piece in its stage and its next
        // piece would push it past its unified proportional share of the
        // budget, it yields to any peer still within allowance. A unit's first
        // discovery or first search piece is admitted within 2x its
        // proportional allowance (including `search_floor` for starting
        // discovery) so tiny-share tail units whose discovery + search vastly
        // exceeds their share cannot lock out high-share units via a free
        // first-piece exemption. Once all remaining peers are over allowance,
        // over-allowance units resume normally so zero budget goes unused.
        // Conversions (`Promote` / `Confirm`) are never gated by allowance so
        // an already-measured winner is never discarded at budget expiry.
        let over_allowance = |&(unit, ref work): &(usize, Work)| {
            if matches!(work.stage, Stage::Promote | Stage::Confirm) {
                return false;
            }
            let share = units[unit].share();
            if share <= 0. {
                return true;
            }
            if active_share <= 0. {
                return false;
            }
            let total_spent = discovery_effort[unit].saturating_add(effort[unit]);
            let price = expected.expected_work(
                work,
                units[unit].kind(),
                longest,
                compiled,
            );
            let allowance = Duration::try_from_secs_f64(
                optional_budget.as_secs_f64() * (share / active_share),
            )
            .unwrap_or(Duration::MAX);
            if work.stage == Stage::Discovery {
                if discovery_effort[unit].is_zero() {
                    return total_spent
                        .saturating_add(price)
                        .saturating_add(search_floor)
                        > allowance.saturating_mul(2);
                }
                return total_spent.saturating_add(price) > allowance;
            }
            if effort[unit].is_zero() {
                return total_spent.saturating_add(price) > allowance.saturating_mul(2);
            }
            total_spent.saturating_add(price) > allowance
        };
        let value = |offer: &(usize, Work)| -priority(offer);
        let converting = fitting.iter().any(|offer| {
            matches!(offer.1.stage, Stage::Promote | Stage::Confirm)
                && priority(offer).is_finite()
        });
        let eligible = fitting
            .iter()
            .filter(|offer| priority(offer).is_finite())
            .filter(|(_, work)| {
                !converting || matches!(work.stage, Stage::Promote | Stage::Confirm)
            });
        let any_within_allowance = eligible.clone().any(|offer| !over_allowance(offer));
        let choice = eligible
            .filter(|offer| !any_within_allowance || !over_allowance(offer))
            .fold(None, |best: Option<&(usize, Work)>, offer| match best {
                Some(best) => {
                    let bp = priority(best);
                    let op = priority(offer);
                    if bp < op
                        || (bp == op
                            && !(best.1.stage != Stage::Discovery
                                && offer.1.stage == Stage::Discovery))
                    {
                        Some(best)
                    } else {
                        Some(offer)
                    }
                }
                None => Some(offer),
            })
            .copied();
        // The chosen piece starts only if its bytes fit what is free. When
        // they do not, the unit whose own next work is worth least gives
        // its inputs up; with none left to give, the piece is not started.
        // Bytes of a price not yet observed: in the device's domain a
        // footprint with an unpriced part whose unit has run no piece, in
        // the host's a unit that has run no piece, or a compile before any
        // compile's bytes were seen. Nothing says what such a piece adds,
        // so no room can be divided by it: it runs with no other such
        // piece in flight, on the room as measured, and what it added is
        // then its kind's price.
        let unpriced = choice.is_some_and(|(unit, work)| {
            let device = U::free(context).is_some()
                && work.footprint.unpriced > 0
                && units[unit].largest_footprint().is_none();
            let host_apart = U::host_free(context) != HostRoom::Unbounded;
            let host = host_apart && units[unit].host_footprint(context).is_none();
            let compile = (host_apart || U::shares_host(context))
                && ahead(&work)
                && U::compile_host(context).max(workers.compile_host()) == 0;
            device || host || compile
        });
        if let Some((unit, _)) = choice {
            if unpriced && flights.iter().any(|flight| flight.unpriced) {
                alone[unit] = true;
                continue;
            }
        }
        if let Some((unit, work)) = choice {
            let largest = units[unit].largest_footprint();
            // Where host RAM is a domain of its own, the piece's host
            // bytes fit what is free of it beside the pieces in flight:
            // what is held now, as measured, with the whole price of every
            // piece in flight, which is no less than what each has yet to
            // add.
            let host = units[unit].host_footprint(context).unwrap_or(0);
            let flying_host = flights.iter().fold(flying_compiles, |sum, flight| {
                sum.saturating_add(units[flight.unit].host_footprint(context).unwrap_or(0))
            });
            // What is free for the piece once `returned` more is: the pieces
            // in flight and, where the ceiling is shared, the compiles' host
            // bytes are taken from what is free with it.
            let extra = U::shared_host(context, flying_compiles);
            let free = |context: &U::Context, returned: u64| {
                U::free(context).map(|free| {
                    free.saturating_add(returned).saturating_sub(flying_bytes).saturating_sub(extra)
                })
            };
            let device_fits = |context: &U::Context, returned: u64| {
                work.footprint.fits(free(context, returned), largest)
            };
            let host_fits = |context: &U::Context, returned: u64| {
                U::host_free(context).admits_with(host, flying_host, returned)
            };
            // Before any unit gives up inputs it would build again, the
            // load gives back what it holds for nothing.
            if !device_fits(context, 0) || !host_fits(context, 0) {
                U::reclaim(context);
            }
            let need_device = !device_fits(context, 0);
            let need_host = !host_fits(context, 0);
            if need_device || need_host {
                let worth = |holder: usize| {
                    offers
                        .iter()
                        .find(|(offering, _)| *offering == holder)
                        .map_or(f64::NEG_INFINITY, value)
                };
                // What a unit not in flight holds for work to come: the
                // programs it formed and its inputs.
                let holders = (0..units.len())
                    .filter(|holder| {
                        *holder != unit
                            && !flying(*holder)
                            && (units[*holder].programs() > 0 || units[*holder].holding() > 0)
                    })
                    .collect::<Vec<_>>();
                // Nothing is given up for a piece that would not fit even
                // with everything given up: what that returns, by the one
                // account. Inputs the piece's own unit binds beside them
                // stay, and return nothing. What the load holds spare is
                // dropped only when the units' give-ups fall short and it
                // makes up the rest.
                let given_up = holders
                    .iter()
                    .fold(U::returned(units, &holders), |sum, holder| {
                        sum.saturating_add(units[*holder].programs())
                    });
                let given_up_host = holders.iter().fold(0u64, |sum, holder| {
                    sum.saturating_add(units[*holder].host_holding(context))
                });
                let spare = U::spare(context);
                let host_apart = U::host_free(context) != HostRoom::Unbounded;
                let (device_spare, host_spare) = if host_apart { (0, spare) } else { (spare, 0) };
                let holders_fit =
                    device_fits(context, given_up) && host_fits(context, given_up_host);
                let spare_fits = device_fits(context, given_up.saturating_add(device_spare))
                    && host_fits(context, given_up_host.saturating_add(host_spare));
                // Only evict holders that relieve a domain currently short:
                // when VRAM already fits and only host RAM is short, GPU-only
                // programs and inputs free zero host RAM and stay untouched.
                let victim = if !holders_fit {
                    None
                } else if need_device {
                    // A holder whose giving up returns nothing while the others
                    // keep theirs waits behind one whose giving up returns some:
                    // what several bind returns when the last of them gives up.
                    let returning = holders
                        .iter()
                        .copied()
                        .filter(|holder| {
                            units[*holder].programs() > 0 || U::returned(units, &[*holder]) > 0
                        })
                        .collect::<Vec<_>>();
                    (if returning.is_empty() { holders } else { returning })
                        .into_iter()
                        .min_by(|left, right| worth(*left).total_cmp(&worth(*right)))
                } else {
                    holders
                        .into_iter()
                        .filter(|holder| units[*holder].host_holding(context) > 0)
                        .min_by(|left, right| worth(*left).total_cmp(&worth(*right)))
                };
                // The unit whose own next work is worth least gives up
                // first: under device pressure its programs, and when it
                // holds none, its inputs; under host-only pressure its
                // inputs (GPU programs hold no host RAM).
                match victim {
                    Some(victim) if need_device && units[victim].programs() > 0 => {
                        units[victim].give_up(context);
                    }
                    Some(victim) => {
                        apart +=
                            give_up_inputs(units, victim, context, clock, &mut own, &mut report);
                    }
                    None if spare > 0 && spare_fits => {
                        U::drop_spare(context);
                    }
                    None => {
                        starved[unit] = Some(Starved {
                            free: free(context, 0),
                            given_up: given_up.saturating_add(device_spare),
                        })
                    }
                }
                continue;
            }
        }
        // A piece started seals what its unit reads.
        let mut start = |units: &[U], unit: usize, work: &Work| {
            if work.stage != Stage::Discovery {
                for prerequisite in units[unit].prerequisites() {
                    sealed[prerequisite] = true;
                }
            }
        };
        // The chosen piece's compile starts; the device then takes the
        // admitted work that is ready for it before anything new.
        let forming = choice
            .filter(|(_, work)| ahead(work))
            .and_then(|(unit, work)| Some((unit, work, units[unit].forming()?)));
        let ready = flights.iter().position(|flight| flight.formed.is_some());
        // A compile whose threads are taken is not started on them: the
        // unit waits for a compile to end, and the next choice is made
        // without it.
        if let Some((unit, _, forming)) = &forming {
            if workers.needs(forming) > workers.free() {
                crowded[*unit] = true;
                continue;
            }
        }
        // A compile holds host memory of its own on every thread it runs
        // on, while it runs. Where host RAM is a domain of its own, a
        // compile starts only if that fits beside the compiles in flight:
        // this, not the threads the host has, is then what bounds how many
        // run at once. One that does not fit waits for a compile to end;
        // with none in flight, the load first returns what it holds for
        // nothing, and the piece is refused if that is not enough.
        // A thread's compile is priced at the most one was seen to hold:
        // by the load before its optional work, or by a burst of it.
        let compile_host = forming.as_ref().map_or(0, |(_, _, forming)| {
            U::compile_host(context)
                .max(workers.compile_host())
                .saturating_mul(workers.needs(forming) as u64)
        });
        if let Some((unit, work, _)) = &forming {
            let piece = units[*unit]
                .host_footprint(context)
                .unwrap_or(0)
                .saturating_add(compile_host);
            let flying = flights.iter().fold(flying_compiles, |sum, flight| {
                sum.saturating_add(units[flight.unit].host_footprint(context).unwrap_or(0))
            });
            let fits = |context: &U::Context, device_returned: u64, host_returned: u64| {
                let device = work
                    .footprint
                    .forecast(units[*unit].largest_footprint())
                    .saturating_add(flying_bytes);
                let extra = U::shared_host(context, compile_host.saturating_add(flying_compiles));
                U::host_free(context).admits_with(piece, flying, host_returned)
                    && U::free(context).is_none_or(|free| {
                        device.saturating_add(extra) <= free.saturating_add(device_returned)
                    })
            };
            if !fits(context, 0, 0) {
                if !flights.is_empty() {
                    crowded[*unit] = true;
                    continue;
                }
                U::reclaim(context);
                if !fits(context, 0, 0) {
                    let spare = U::spare(context);
                    let host_apart = U::host_free(context) != HostRoom::Unbounded;
                    let (device_spare, host_spare) = if host_apart { (0, spare) } else { (spare, 0) };
                    if spare > 0 && fits(context, device_spare, host_spare) {
                        U::drop_spare(context);
                        continue;
                    }
                    // Its compile's host bytes: nothing was given up for them.
                    starved[*unit] = Some(Starved {
                        free: U::free(context),
                        given_up: 0,
                    });
                    continue;
                }
            }
        }
        let (unit, work, began, formed) = match (forming, ready, choice) {
            (Some((unit, work, forming)), _, _) => {
                start(units, unit, &work);
                workers.start(unit, forming);
                let (compile, device) = expected.admitted_work(
                    &work,
                    units[unit].kind(),
                    longest,
                    compiled,
                );
                flights.push(Flight {
                    unit,
                    work,
                    began: now,
                    forming_ends: now.saturating_add(compile),
                    device,
                    formed: None,
                    compile_host,
                    unpriced,
                });
                continue;
            }
            (None, Some(ready), _) => {
                let flight = flights.remove(ready);
                (flight.unit, flight.work, flight.began, flight.formed)
            }
            (None, None, Some((unit, work))) => {
                start(units, unit, &work);
                (unit, work, now, None)
            }
            (None, None, None) if flights.is_empty() => {
                // Nothing starts as offered. A piece refused for its
                // seconds is offered again with a challenger fewer, until
                // it fits what is left or has one challenger: the piece
                // worth the most first, and each only while its narrowing
                // and everything owed after it fit what is left.
                let mut narrowing = refused
                    .iter()
                    .filter(|(unit, _)| starved[*unit].is_none() && !barred[*unit])
                    .map(|offer| (offer.0, value(offer)))
                    .collect::<Vec<_>>();
                narrowing.sort_by(|left, right| right.1.total_cmp(&left.1));
                let mut narrowed = false;
                for (unit, _) in narrowing {
                    let began = clock.now();
                    if began
                        .saturating_add(own.narrow(longest))
                        .saturating_add(owed[unit])
                        > total
                    {
                        continue;
                    }
                    if !units[unit].narrow(context) {
                        continue;
                    }
                    // The narrower piece is priced here, in its class.
                    let _ = units[unit].next();
                    let took = clock.now().saturating_sub(began);
                    own.narrowing.observe(took.as_secs_f64());
                    report.ending.narrowed += 1;
                    report.ending.narrowing += took;
                    apart += took;
                    narrowed = true;
                }
                if narrowed {
                    continue;
                }
                // What remains only shrinks: a unit whose piece was refused
                // for its bytes, with nothing left to give up for it, and a
                // unit of the objective still undiscovered can never start
                // again. They leave the work, and the others go on.
                let bytes = |unit: usize| starved[unit].is_some() || barred[unit];
                let leaving = (0..units.len())
                    .filter(|unit| {
                        !departed[*unit]
                            && (!units[*unit].discovered()
                                || offers
                                    .iter()
                                    .any(|(offering, _)| offering == unit && bytes(*unit)))
                    })
                    .collect::<Vec<_>>();
                if !leaving.is_empty() {
                    let standing = offers
                        .iter()
                        .copied()
                        .filter(|(unit, _)| leaving.contains(unit))
                        .collect();
                    report.refused.extend(refuse(units, context, standing, &starved, &barred));
                    for unit in leaving {
                        departed[unit] = true;
                    }
                    needs_refresh = true;
                    continue;
                }
                report.refused.extend(refuse(units, context, refused, &starved, &barred));
                break Ok(());
            }
            // Work is in flight and nothing can start now: wait for a
            // compile to end, for the first compile that waits to be due,
            // or for the ending.
            (None, None, None) => {
                let waiting = clock.now();
                let until = earliest.into_iter().chain(concluding).min();
                let ended = workers.wait(until.map(|until| until.saturating_sub(now)));
                apart += clock.now().saturating_sub(waiting);
                let Some(ended) = ended else {
                    continue;
                };
                crowded.fill(false);
                alone.fill(false);
                let max_observed = observed_compiled.map_or(ended.2, |prev| prev.max(ended.2));
                observed_compiled = Some(max_observed);
                compiled = max_observed;
                match land(
                    units,
                    context,
                    &mut flights,
                    &mut compile_overrun,
                    &mut compile_excess,
                    ended,
                ) {
                    Ok(()) => continue,
                    Err(failure) => break Err(failure),
                }
            }
        };
        let held = ending[unit];
        let performing = clock.now();
        let discovered_before = units[unit].discovered();
        // Preserve the original cutoff and terminal obligations even when
        // admitted work waits behind an underestimated piece.
        let performed = units[unit].perform(context, total.saturating_sub(owed[unit]));
        if !discovered_before && units[unit].discovered() {
            needs_refresh = true;
        }
        starved.fill(None);
        alone.fill(false);
        published[unit] = false;
        let ended = clock.now();
        apart += ended.saturating_sub(performing);
        report.admitted.push(Admitted {
            unit,
            stage: work.stage,
            quote: work.quote,
            began,
            formed,
            performed: now,
            actual: ended.saturating_sub(now),
        });
        // The allocator's ending is what follows the last piece performed.
        report.ending = Ending {
            began: ended,
            held,
            ..Ending::default()
        };
        let charged = ended
            .saturating_sub(now)
            .saturating_add(formed.unwrap_or_default());
        if work.stage == Stage::Discovery {
            discovery_effort[unit] += charged;
        } else {
            effort[unit] += charged;
        }
        expected.observe(
            work.stage,
            units[unit].kind(),
            &work.quote,
            ended
                .saturating_sub(now)
                .saturating_add(formed.unwrap_or_default()),
        );
        match performed {
            Ok(observed) => longest = longest.max(observed),
            Err(failure) => break Err(failure),
        }
    };
    if let Some(opened) = opened {
        report.ending.passes += 1;
        report.ending.deciding += clock.now().saturating_sub(opened).saturating_sub(apart);
    }
    // Every unit's record is published as it stands when the work completes
    // normally, while the compiles of the pieces abandoned in flight run.
    // When the work aborted with a failure, skip settling so unsearched units
    // are never persisted into the cache as permanent defaults.
    let settled = if outcome.is_ok() {
        let settling = clock.now();
        let settled = units.iter_mut().try_for_each(|unit| unit.settle(context));
        report.settling += clock.now().saturating_sub(settling);
        settled
    } else {
        Ok(())
    };
    // Everything owed is settled: what the units still hold of their
    // inputs leaves with the optional work.
    for unit in 0..units.len() {
        if units[unit].holding() > 0 {
            give_up_inputs(units, unit, context, clock, &mut own, &mut report);
        }
    }
    // A compile runs to its end: those still running are waited for, and
    // what they formed is dropped.
    let draining = clock.now();
    while flights.iter().any(|flight| flight.formed.is_none()) {
        let (unit, _, took) = workers.wait(None).expect("a compile in flight ends");
        flights
            .iter_mut()
            .find(|flight| flight.unit == unit)
            .expect("a compile that ended was started")
            .formed = Some(took);
    }
    report.ending.draining = clock.now().saturating_sub(draining);
    report.abandoned = flights
        .into_iter()
        .map(|flight| Abandoned {
            unit: flight.unit,
            stage: flight.work.stage,
            quote: flight.work.quote,
            began: flight.began,
            formed: flight.formed.expect("every compile in flight has ended"),
        })
        .collect();
    report.ended = clock.now();
    (report, outcome.and(settled))
}

/// Nothing more of theirs starts: every offer still `standing` is refused
/// for good, for its bytes where it was `starved` or `barred` and otherwise
/// for its seconds. A unit refused for its bytes is told before what it owes is
/// settled: its record states what stopped it.
fn refuse<U: Unit>(
    units: &mut [U],
    context: &mut U::Context,
    standing: Vec<(usize, Work)>,
    starved: &[Option<Starved>],
    barred: &[bool],
) -> Vec<Refused> {
    let refused = standing
        .into_iter()
        .map(|(unit, work)| Refused {
            unit,
            stage: work.stage,
            quote: work.quote,
            footprint: work.footprint,
            refusal: if starved[unit].is_some() || barred[unit] {
                Refusal::Bytes
            } else {
                Refusal::Seconds
            },
            largest: units[unit].largest_footprint(),
            starved: starved[unit],
        })
        .collect::<Vec<_>>();
    for refused in &refused {
        if refused.refusal == Refusal::Bytes {
            units[refused.unit].refused_for_bytes(context);
        }
    }
    refused
}

/// `unit`'s compile ended: the unit holds what it formed, and its piece
/// awaits the device.
/// Minimum priced compile duration that updates the multiplicative
/// `compile_overrun` ratio; shorter priced durations (e.g. 10 ms artifact
/// cache hits) update the additive `compile_excess` instead so OS jitter on a
/// cache hit does not inflate multi-second compiles.
const COMPILE_RATIO_FLOOR: Duration = Duration::from_millis(250);

fn land<U: Unit>(
    units: &mut [U],
    context: &mut U::Context,
    flights: &mut [Flight],
    compile_overrun: &mut f64,
    compile_excess: &mut Duration,
    (unit, formed, took): (usize, U::Formed, Duration),
) -> Result<(), U::Failure> {
    // The compile ended whether or not its unit can hold what it formed.
    let flight = flights
        .iter_mut()
        .find(|flight| flight.unit == unit)
        .expect("a compile that ended was started");
    flight.formed = Some(took);
    if flight.work.forming.unpriced == 0 {
        let priced = flight.work.forming.priced;
        if priced >= COMPILE_RATIO_FLOOR {
            *compile_overrun = compile_overrun.max(took.as_secs_f64() / priced.as_secs_f64());
        } else {
            *compile_excess = (*compile_excess).max(took.saturating_sub(priced));
        }
    }
    units[unit].formed(formed, took, context)
}

/// The load's worker threads ([`seismic::Workers`]): each compile runs on
/// them to its end, with the threads it forms on at once counted against
/// the set's width. No compile has a thread of its own: the set's threads
/// are reused from the first compile of the load to the last.
pub(crate) struct Threads<U: Unit> {
    workers: std::sync::Arc<seismic::Workers>,
    run: fn(U::Forming) -> U::Formed,
    needs: fn(&U::Forming) -> usize,
    /// The threads of each compile in flight, by its unit.
    taken: Vec<(usize, usize)>,
    sender: std::sync::mpsc::Sender<(usize, Result<U::Formed, seismic::threads::Panic>, Duration)>,
    receiver: std::sync::mpsc::Receiver<(usize, Result<U::Formed, seismic::threads::Panic>, Duration)>,
    /// The burst of compiles in flight, from the first started with none
    /// running to the last to end.
    burst: Option<Burst>,
    /// The most the host's room fell in a burst, for each thread it
    /// compiled on at once ([`super::compile_wave_price`],
    /// [`Workers::compile_host`]), and no less than what the load had seen
    /// a thread's compile hold before these workers began.
    compile_host: u64,
    /// Each burst that showed a thread's compile to hold more than it was
    /// priced at: the price it was admitted on and what it held.
    mispriced: Vec<(u64, u64)>,
}

/// A burst of compiles: the host's room when it began
/// ([`super::host_room`]), its least as any of the burst's compiles ended,
/// and the most threads the burst compiled on at once.
struct Burst {
    room: u64,
    lowest: Option<u64>,
    threads: usize,
}

impl<U: Unit> Threads<U> {
    /// Workers that `run` each compile, which forms on `needs` threads at
    /// once, on the threads of `workers`. `compile_host`: what the load
    /// has seen one thread's compile hold so far, nothing if it has seen
    /// none.
    pub fn new(
        workers: std::sync::Arc<seismic::Workers>,
        run: fn(U::Forming) -> U::Formed,
        needs: fn(&U::Forming) -> usize,
        compile_host: u64,
    ) -> Self {
        let (sender, receiver) = std::sync::mpsc::channel();
        Self {
            workers,
            run,
            needs,
            taken: Vec::new(),
            sender,
            receiver,
            burst: None,
            compile_host,
            mispriced: Vec::new(),
        }
    }

    /// The bursts that held more for each thread than a compile was priced
    /// at when they ran: that price, and what a thread held.
    pub fn mispriced(&self) -> &[(u64, u64)] {
        &self.mispriced
    }

    /// A compile ended: its threads are free. A compile that panicked
    /// panics the load here, where its end is read.
    fn joined(
        &mut self,
        (unit, formed, took): (usize, Result<U::Formed, seismic::threads::Panic>, Duration),
    ) -> (usize, U::Formed, Duration) {
        self.taken.retain(|(compiling, _)| *compiling != unit);
        // Each compile's end reads the host's room: the burst's least is
        // what that many threads of compiles held at their most, in this
        // process or a compiler's own (with whatever else took room
        // meanwhile, which only prices a compile higher).
        if let Some(burst) = &mut self.burst {
            let room = super::host_room();
            burst.lowest = Some(burst.lowest.map_or(room, |lowest| lowest.min(room)));
        }
        // The burst is over when its last compile ends. A burst that held
        // more than its compiles were priced at raises the price to what it
        // held, and is kept as a mispricing.
        if self.taken.is_empty() {
            if let Some(burst) = self.burst.take() {
                if let Some(held) = super::compile_wave_price(burst.room, burst.lowest, burst.threads) {
                    if held > self.compile_host {
                        if self.compile_host > 0 {
                            self.mispriced.push((self.compile_host, held));
                        }
                        self.compile_host = held;
                    }
                }
            }
        }
        match formed {
            Ok(formed) => (unit, formed, took),
            Err(panic) => panic.resume(),
        }
    }
}

impl<U: Unit> Workers<U> for Threads<U>
where
    U::Forming: Send + 'static,
    U::Formed: Send + 'static,
{
    fn needs(&self, forming: &U::Forming) -> usize {
        (self.needs)(forming)
    }

    fn free(&self) -> usize {
        self.workers
            .width()
            .saturating_sub(self.taken.iter().map(|(_, threads)| threads).sum())
    }

    fn compile_host(&self) -> u64 {
        self.compile_host
    }

    fn start(&mut self, unit: usize, forming: U::Forming) {
        if self.taken.is_empty() {
            self.burst = Some(Burst {
                room: super::host_room(),
                lowest: None,
                threads: 0,
            });
        }
        self.taken.push((unit, (self.needs)(&forming)));
        if let Some(burst) = &mut self.burst {
            burst.threads = burst
                .threads
                .max(self.taken.iter().map(|(_, threads)| threads).sum());
        }
        let (run, sender) = (self.run, self.sender.clone());
        // A compile's panic ends as one on the allocator would: the
        // allocator resumes it ([`Self::joined`]), so no time is read of it.
        self.workers.spawn(
            move || {
                let began = std::time::Instant::now();
                let formed = run(forming);
                (formed, began.elapsed())
            },
            // The allocator reads every compile it started before it ends.
            move |ended| {
                let (formed, took) = match ended {
                    Ok((formed, took)) => (Ok(formed), took),
                    Err(panic) => (Err(panic), Duration::ZERO),
                };
                let _ = sender.send((unit, formed, took));
            },
        );
    }

    fn ended(&mut self) -> Vec<(usize, U::Formed, Duration)> {
        let ended = self.receiver.try_iter().collect::<Vec<_>>();
        ended.into_iter().map(|ended| self.joined(ended)).collect()
    }

    fn wait(&mut self, within: Option<Duration>) -> Option<(usize, U::Formed, Duration)> {
        use std::sync::mpsc::RecvTimeoutError;
        let ended = match within {
            Some(within) => match self.receiver.recv_timeout(within) {
                Ok(ended) => ended,
                Err(RecvTimeoutError::Timeout) => return None,
                Err(RecvTimeoutError::Disconnected) => {
                    unreachable!("the allocator holds a sender of its own")
                }
            },
            None => self
                .receiver
                .recv()
                .expect("the allocator holds a sender of its own"),
        };
        Some(self.joined(ended))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::{Cell, RefCell};
    use std::rc::Rc;

    #[derive(Clone, Default)]
    struct Fake(Rc<Cell<Duration>>);

    impl Fake {
        fn pass(&self, time: Duration) {
            self.0.set(self.0.get() + time);
        }
    }

    impl Clock for Fake {
        fn now(&self) -> Duration {
            self.0.get()
        }
    }

    const SECOND: Duration = Duration::from_secs(1);

    type Log = RefCell<Vec<(usize, Stage, Duration)>>;

    /// A unit that discovers `points` points, then measures `challengers`,
    /// each the cost it will measure relative to the defaults, converting
    /// each lead before it measures on. Every piece takes `slow` times its
    /// quote. The unit serves `served` at every instant: its defaults at
    /// cost 1 until a challenger is promoted.
    struct Synthetic {
        name: usize,
        clock: Fake,
        share: f64,
        refreshed: usize,
        points: usize,
        discovery: Duration,
        discovery_slow: f64,
        measurement: Duration,
        /// What each challenger's compile takes, ahead of its measurement,
        /// and how many times that its compile takes besides `slow`.
        compile: Duration,
        compile_slow: f64,
        /// The next challenger's compile has run.
        compiled: bool,
        promotion: Duration,
        /// How many operations of classes never observed each discovery
        /// piece has: none, and it is priced at `discovery`.
        unpriced_discovery: usize,
        slow: f64,
        interruptible: bool,
        stopped: bool,
        challengers: Vec<f64>,
        /// A lead whose coverage check fails is not promoted.
        covers: bool,
        prerequisites: Vec<usize>,
        discovered: usize,
        /// Every challenger measured, in order: its record.
        measured: Vec<f64>,
        lead: Option<f64>,
        served: f64,
        /// The longest piece completed.
        longest: Duration,
        /// The bytes the unit's inputs hold while they are resident, and
        /// whether they are; every piece of the unit needs them.
        inputs: u64,
        resident: bool,
        /// How often the unit's inputs were built.
        built: usize,
        /// The most a piece's operations added beyond the unit's inputs:
        /// what its discovery keeps, and what a challenger's compile holds
        /// and leaves held; none until a piece has run.
        largest: Option<u64>,
        /// The unit was told its next piece was refused for its bytes for
        /// good: its record would say so.
        refused: bool,
        /// After discovery, the unit's pieces hold bytes of a class it has
        /// not observed: one unpriced operation each.
        unobserved: bool,
        /// How many of the unit's first challengers are other forms'
        /// representatives; the rest refine a form.
        forms: usize,
        /// Bytes the unit's discovery leaves held that are not inputs:
        /// giving its inputs up does not give them back.
        kept: u64,
        /// What publishing the unit's record takes, whether a piece changed
        /// the record since it was published, and how often it was.
        publication: Duration,
        changed: bool,
        published: usize,
        /// How many challengers a piece measures after its one compile, and
        /// how many the next piece is offered with ([`Unit::narrow`]).
        batch: usize,
        size: usize,
        /// Bytes each challenger's compile leaves in the process for good:
        /// nothing the load does gives them back.
        residue: u64,
        /// Bytes each challenger's compile holds and frees, which count
        /// until the load returns its freed memory ([`Unit::reclaim`]).
        garbage: u64,
        /// Bytes each challenger's formed program holds from its piece on,
        /// until the unit gives its programs up ([`Unit::give_up`]); what
        /// the unit's programs hold now, and how often it gave them up.
        program: u64,
        programs_held: u64,
        given_up: usize,
        /// Host bytes the unit's inputs hold beside their bytes on the
        /// device: a domain of their own, or where host RAM's ceiling is
        /// shared ([`Memory::shared_host`]), in the piece's footprint that
        /// builds them, as Seismic prices what a piece adds to what is held.
        host: u64,
        /// The inputs other units bind too that the unit's inputs bind
        /// ([`SHARED`]): held once while any unit binding them is
        /// resident, and given back when the last of them gives them up.
        shared: Vec<usize>,
        /// The bytes each discovered point after the first adds to the
        /// unit's own inputs.
        later: u64,
        /// What building the unit's inputs took, as its built quote
        /// states it while they are resident ([`Unit::built`]).
        rebuild: Duration,
        /// Optional failure returned by `perform` to test aborted allocation.
        fail_perform: Option<String>,
    }

    /// The bytes the synthetic units hold, the most they held, the ceiling
    /// on them (none unless a test sets one), and how many of the bytes
    /// held are freed and not yet returned.
    #[derive(Clone, Copy, Default)]
    struct Memory {
        held: u64,
        peak: u64,
        ceiling: Option<u64>,
        freed: u64,
        /// Where host RAM is a domain of its own: the host bytes the units'
        /// inputs hold, the most they held, and the ceiling on them.
        host: u64,
        host_peak: u64,
        host_ceiling: Option<u64>,
        shared_host: bool,
        /// Of the bytes held, what the load holds spare, and how often it
        /// was dropped.
        spare: u64,
        dropped: usize,
        /// The bytes a second the machine frees memory at, when known.
        release_rate: Option<f64>,
    }

    thread_local! {
        /// Inputs several units bind, by name: their bytes, and how many
        /// resident units bind them.
        static SHARED: std::cell::RefCell<BTreeMap<usize, (u64, usize)>> =
            const { std::cell::RefCell::new(BTreeMap::new()) };
        static MEMORY: Cell<Memory> = const {
            Cell::new(Memory {
                held: 0,
                peak: 0,
                ceiling: None,
                freed: 0,
                host: 0,
                host_peak: 0,
                host_ceiling: None,
                shared_host: false,
                spare: 0,
                dropped: 0,
                release_rate: None,
            })
        };
    }

    impl Synthetic {
        /// The compile the next challenger still needs.
        fn uncompiled(&self) -> Duration {
            if self.compiled {
                Duration::ZERO
            } else {
                self.compile
            }
        }

        fn new(name: usize, clock: &Fake, share: f64, challengers: &[f64]) -> Self {
            Self {
                compile: Duration::ZERO,
                compile_slow: 1.,
                compiled: false,
                name,
                clock: clock.clone(),
                share,
                refreshed: 0,
                points: 1,
                discovery: SECOND,
                discovery_slow: 1.,
                measurement: SECOND,
                promotion: SECOND * 2,
                unpriced_discovery: 0,
                slow: 1.,
                interruptible: false,
                stopped: false,
                challengers: challengers.to_vec(),
                covers: true,
                prerequisites: Vec::new(),
                discovered: 0,
                measured: Vec::new(),
                lead: None,
                served: 1.,
                longest: Duration::ZERO,
                inputs: 0,
                resident: false,
                built: 0,
                largest: None,
                refused: false,
                unobserved: false,
                forms: 0,
                kept: 0,
                publication: Duration::ZERO,
                changed: false,
                published: 0,
                batch: 1,
                size: 1,
                residue: 0,
                garbage: 0,
                program: 0,
                programs_held: 0,
                given_up: 0,
                host: 0,
                shared: Vec::new(),
                later: 0,
                rebuild: Duration::ZERO,
                fail_perform: None,
            }
        }

        /// The challengers the next piece measures.
        fn challenging(&self) -> usize {
            self.size.min(self.challengers.len() - self.measured.len())
        }

        /// What measuring the next challenger adds to the bytes held: the
        /// unit's inputs when they are not resident, and what its compile
        /// holds and leaves held.
        fn measuring(&self) -> seismic::Footprint {
            let mut footprint = self.footprint();
            footprint.priced +=
                self.residue + self.garbage + self.program * self.challenging() as u64;
            footprint
        }

        /// What the next piece adds to the bytes held: the unit's inputs,
        /// when they are not resident, with what no resident unit binds of
        /// those it shares and, where host RAM's ceiling is shared, their
        /// host bytes; and a later point's own inputs when it discovers one.
        fn footprint(&self) -> seismic::Footprint {
            let building = if self.resident {
                0
            } else {
                let host = if MEMORY.with(Cell::get).shared_host {
                    self.host
                } else {
                    0
                };
                self.own() + self.unbound() + host
            };
            let point = if (1..self.points).contains(&self.discovered) {
                self.later
            } else {
                0
            };
            seismic::Footprint {
                priced: building + point,
                unpriced: usize::from(self.unobserved && self.discovered >= self.points),
            }
        }

        /// The bytes of the unit's own inputs, at the points discovered.
        fn own(&self) -> u64 {
            self.inputs + self.later * self.discovered.saturating_sub(1) as u64
        }

        /// The bytes of the shared inputs it binds that no resident unit
        /// binds.
        fn unbound(&self) -> u64 {
            SHARED.with(|shared| {
                let shared = shared.borrow();
                self.shared
                    .iter()
                    .map(|name| shared[name])
                    .filter(|(_, binders)| *binders == 0)
                    .map(|(bytes, _)| bytes)
                    .sum()
            })
        }

        /// Bind or unbind the shared inputs as the unit's inputs become
        /// resident or are given up: what the first to bind adds and the
        /// last to unbind returns.
        fn bind(&self, binding: bool) -> u64 {
            SHARED.with(|shared| {
                let mut shared = shared.borrow_mut();
                self.shared
                    .iter()
                    .map(|name| {
                        let (bytes, binders) = shared.get_mut(name).expect("a named shared input");
                        if binding {
                            *binders += 1;
                        } else {
                            *binders -= 1;
                        }
                        if *binders == usize::from(binding) {
                            *bytes
                        } else {
                            0
                        }
                    })
                    .sum()
            })
        }
    }

    fn priced(price: Duration) -> Quote {
        Quote {
            priced: price,
            unpriced: 0,
        }
    }

    impl Unit for Synthetic {
        type Context = Log;
        type Failure = String;
        type Forming = Duration;
        type Formed = ();

        fn refresh(units: &mut [Self], members: &[bool], _: &mut Log) -> Result<(), String> {
            for (unit, member) in units.iter_mut().zip(members) {
                if *member {
                    unit.refreshed += 1;
                }
            }
            Ok(())
        }

        fn prerequisites(&self) -> Vec<usize> {
            self.prerequisites.clone()
        }

        fn discovered(&self) -> bool {
            self.discovered >= self.points
        }

        fn share(&self) -> f64 {
            self.share
        }

        fn refused_for_bytes(&mut self, _: &mut Log) {
            self.refused = true;
        }

        fn next(&self) -> Option<Work> {
            if self.stopped {
                return None;
            }
            if self.discovered < self.points {
                return Some(Work {
                    stage: Stage::Discovery,
                    quote: if self.unpriced_discovery > 0 {
                        Quote {
                            priced: Duration::ZERO,
                            unpriced: self.unpriced_discovery,
                        }
                    } else {
                        priced(self.discovery)
                    },
                    forming: Quote::default(),
                    // Discovery shares time by elapsed effort, before value is known.
                    opportunity: 0.,
                    footprint: self.footprint(),
                });
            }
            if let Some(lead) = self.lead {
                return Some(Work {
                    stage: Stage::Promote,
                    quote: priced(self.promotion),
                    forming: Quote::default(),
                    opportunity: self.served - lead,
                    footprint: self.footprint(),
                });
            }
            (self.measured.len() < self.challengers.len()).then(|| Work {
                stage: if self.measured.len() < self.forms {
                    Stage::Form
                } else {
                    Stage::Measure
                },
                quote: priced(self.measurement * self.challenging() as u32 + self.uncompiled()),
                forming: priced(self.uncompiled()),
                opportunity: self.served,
                footprint: self.measuring(),
            })
        }

        fn narrow(&mut self, _: &mut Log) -> bool {
            let challenging = self.challenging();
            if self.lead.is_some() || challenging <= 1 {
                return false;
            }
            self.size = challenging - 1;
            true
        }

        fn reclaim(_: &mut Log) {
            MEMORY.with(|memory| {
                let mut now = memory.get();
                now.held -= std::mem::take(&mut now.freed);
                memory.set(now);
            });
        }

        fn spare(_: &Log) -> u64 {
            MEMORY.with(Cell::get).spare
        }

        fn drop_spare(_: &mut Log) {
            MEMORY.with(|memory| {
                let mut now = memory.get();
                let spare = std::mem::take(&mut now.spare);
                if now.host_ceiling.is_some() && !now.shared_host {
                    now.host = now.host.saturating_sub(spare);
                } else {
                    now.held = now.held.saturating_sub(spare);
                }
                now.dropped += 1;
                memory.set(now);
            });
        }

        fn host_holding(&self, _: &Log) -> u64 {
            if self.resident { self.host } else { 0 }
        }

        fn built(&self) -> Quote {
            priced(if self.resident {
                self.rebuild
            } else {
                Duration::ZERO
            })
        }

        fn holding(&self) -> u64 {
            if !self.resident {
                return 0;
            }
            let shared = SHARED.with(|shared| {
                let shared = shared.borrow();
                self.shared.iter().map(|name| shared[name].0).sum::<u64>()
            });
            self.own() + shared
        }

        fn returned(units: &[Self], givers: &[usize]) -> u64 {
            let resident = |unit: &&Synthetic| unit.resident;
            let giving = givers.iter().map(|giver| &units[*giver]).filter(resident);
            let own = giving.clone().map(Synthetic::own).sum::<u64>();
            let keeping = (0..units.len())
                .filter(|unit| !givers.contains(unit))
                .map(|unit| &units[unit])
                .filter(resident)
                .flat_map(|unit| unit.shared.iter().copied())
                .collect::<std::collections::BTreeSet<_>>();
            let shared = giving
                .flat_map(|unit| unit.shared.iter().copied())
                .filter(|name| !keeping.contains(name))
                .collect::<std::collections::BTreeSet<_>>();
            own + SHARED.with(|bytes| {
                let bytes = bytes.borrow();
                shared.iter().map(|name| bytes[name].0).sum::<u64>()
            })
        }

        fn release(&mut self, _: &mut Log) {
            if std::mem::take(&mut self.resident) {
                let returned = self.own() + self.bind(false);
                MEMORY.with(|memory| {
                    let mut now = memory.get();
                    now.held -= returned;
                    now.host -= self.host;
                    memory.set(now);
                });
            }
        }

        fn host_free(_: &Log) -> HostRoom {
            let memory = MEMORY.with(Cell::get);
            match memory.host_ceiling.filter(|_| !memory.shared_host) {
                None => HostRoom::Unbounded,
                Some(ceiling) => ceiling
                    .checked_sub(memory.host)
                    .map_or(HostRoom::Exceeded, HostRoom::Free),
            }
        }

        fn host_footprint(&self, _: &Log) -> Option<u64> {
            Some(if self.resident { 0 } else { self.host })
        }

        fn shares_host(_: &Log) -> bool {
            MEMORY.with(Cell::get).shared_host
        }

        fn release_rate(_: &Log) -> Option<f64> {
            MEMORY.with(Cell::get).release_rate
        }

        fn programs(&self) -> u64 {
            self.programs_held
        }

        fn give_up(&mut self, _: &mut Log) {
            let given_up = std::mem::take(&mut self.programs_held);
            self.given_up += 1;
            MEMORY.with(|memory| {
                let mut now = memory.get();
                now.held -= given_up;
                memory.set(now);
            });
        }

        fn largest_footprint(&self) -> Option<u64> {
            self.largest
        }

        fn free(_: &Log) -> Option<u64> {
            let memory = MEMORY.with(Cell::get);
            memory.ceiling.map(|ceiling| {
                ceiling
                    .saturating_sub(memory.held)
                    .saturating_sub(if memory.shared_host { memory.host } else { 0 })
            })
        }

        fn capacity(_: &Log) -> Option<u64> {
            MEMORY.with(Cell::get).ceiling
        }

        fn owed(&self, worked: bool) -> Quote {
            let mut owed = Duration::ZERO;
            if self.changed || worked {
                owed += self.publication;
            }
            priced(owed)
        }

        fn settle(&mut self, _: &mut Log) -> Result<(), String> {
            if std::mem::take(&mut self.changed) {
                self.clock.pass(self.publication);
                self.published += 1;
            }
            Ok(())
        }

        fn forming(&self) -> Option<Duration> {
            let work = self.next()?;
            (work.forming != Quote::default())
                .then(|| self.uncompiled().mul_f64(self.slow * self.compile_slow))
        }

        fn formed(&mut self, (): (), took: Duration, _: &mut Log) -> Result<(), String> {
            self.compiled = true;
            self.longest = self.longest.max(took);
            Ok(())
        }

        fn perform(&mut self, log: &mut Log, before: Duration) -> Result<Duration, String> {
            if let Some(error) = self.fail_perform.clone() {
                return Err(error);
            }
            let work = self.next().expect("a unit performs the work it named");
            log.borrow_mut()
                .push((self.name, work.stage, self.clock.now()));
            // Every piece holds the unit's inputs, built when they are not
            // resident.
            if !std::mem::replace(&mut self.resident, true) {
                self.built += 1;
                let built = self.own() + self.bind(true);
                MEMORY.with(|memory| {
                    let mut now = memory.get();
                    now.held += built;
                    now.peak = now.peak.max(now.held);
                    now.host += self.host;
                    now.host_peak = now.host_peak.max(now.host);
                    memory.set(now);
                });
            }
            let quoted = match work.stage {
                Stage::Discovery => self.discovery,
                // A compile that did not run ahead runs with its piece.
                Stage::Form | Stage::Measure => {
                    self.measurement * self.challenging() as u32 + self.uncompiled()
                }
                Stage::Promote | Stage::Confirm => self.promotion,
            };
            let actual = match work.stage {
                Stage::Discovery => quoted.mul_f64(self.slow * self.discovery_slow),
                _ => quoted.mul_f64(self.slow),
            };
            let remaining = before.saturating_sub(self.clock.now());
            if self.interruptible && actual > remaining {
                self.clock.pass(remaining);
                self.stopped = true;
                self.changed = true;
                return Ok(self.longest);
            }
            // Work begun runs to its end, whatever the clock reads.
            self.clock.pass(actual);
            self.longest = self.longest.max(actual);
            self.changed = true;
            match work.stage {
                Stage::Discovery => {
                    // A later point builds its own inputs.
                    let point = if self.discovered > 0 { self.later } else { 0 };
                    self.discovered += 1;
                    self.largest = Some(self.largest.unwrap_or(0).max(self.kept));
                    MEMORY.with(|memory| {
                        let mut now = memory.get();
                        now.held += self.kept + point;
                        now.peak = now.peak.max(now.held);
                        memory.set(now);
                    });
                }
                Stage::Form | Stage::Measure => {
                    let programs = self.program * self.challenging() as u64;
                    self.programs_held += programs;
                    self.largest = Some(
                        self.largest
                            .unwrap_or(0)
                            .max(programs + self.residue + self.garbage),
                    );
                    MEMORY.with(|memory| {
                        let mut now = memory.get();
                        now.held += programs + self.residue + self.garbage;
                        now.freed += self.garbage;
                        now.peak = now.peak.max(now.held);
                        memory.set(now);
                    });
                    for _ in 0..self.challenging() {
                        let cost = self.challengers[self.measured.len()];
                        self.measured.push(cost);
                        if cost < self.served {
                            self.lead = Some(cost);
                        }
                    }
                    self.compiled = false;
                    self.size = self.batch;
                }
                Stage::Promote | Stage::Confirm => {
                    let lead = self.lead.take().expect("a promotion converts a lead");
                    if self.covers {
                        self.served = lead;
                    }
                }
            }
            Ok(self.longest)
        }
    }

    /// Workers on the fake clock: a compile ends when the clock has passed
    /// what it takes, whatever the device did meanwhile. Each compile runs
    /// on one of `threads` threads.
    struct Overlapping {
        clock: Fake,
        threads: usize,
        /// Each compile in flight: its unit, when it ends, what it takes.
        compiling: Vec<(usize, Duration, Duration)>,
        /// The most compiles in flight at once.
        most: usize,
    }

    impl Overlapping {
        fn new(clock: &Fake, threads: usize) -> Self {
            Self {
                clock: clock.clone(),
                threads,
                compiling: Vec::new(),
                most: 0,
            }
        }
    }

    impl Workers<Synthetic> for Overlapping {
        fn needs(&self, _: &Duration) -> usize {
            1
        }

        fn free(&self) -> usize {
            self.threads - self.compiling.len()
        }

        fn start(&mut self, unit: usize, takes: Duration) {
            self.compiling.push((unit, self.clock.now() + takes, takes));
            self.most = self.most.max(self.compiling.len());
        }

        fn ended(&mut self) -> Vec<(usize, (), Duration)> {
            let now = self.clock.now();
            let (ended, compiling) = std::mem::take(&mut self.compiling)
                .into_iter()
                .partition(|(_, ends, _)| *ends <= now);
            self.compiling = compiling;
            ended
                .into_iter()
                .map(|(unit, _, took)| (unit, (), took))
                .collect()
        }

        fn wait(&mut self, within: Option<Duration>) -> Option<(usize, (), Duration)> {
            let first = (0..self.compiling.len())
                .min_by_key(|index| self.compiling[*index].1)
                .expect("a compile is in flight");
            let left = self.compiling[first].1.saturating_sub(self.clock.now());
            if let Some(within) = within.filter(|within| *within < left) {
                self.clock.pass(within);
                return None;
            }
            let (unit, _, took) = self.compiling.remove(first);
            self.clock.pass(left);
            Some((unit, (), took))
        }
    }

    /// No workers: a compile runs where it is started, the device waiting.
    struct Serial(Fake, Vec<(usize, Duration)>);

    impl Workers<Synthetic> for Serial {
        fn needs(&self, _: &Duration) -> usize {
            1
        }

        fn free(&self) -> usize {
            1
        }

        fn start(&mut self, unit: usize, takes: Duration) {
            self.0.pass(takes);
            self.1.push((unit, takes));
        }

        fn ended(&mut self) -> Vec<(usize, (), Duration)> {
            self.1
                .drain(..)
                .map(|(unit, took)| (unit, (), took))
                .collect()
        }

        fn wait(&mut self, _: Option<Duration>) -> Option<(usize, (), Duration)> {
            unreachable!("a serial compile has ended when it is started")
        }
    }

    fn run(
        units: &mut [Synthetic],
        clock: &Fake,
        total: u64,
    ) -> (Vec<(usize, Stage, Duration)>, Report) {
        run_after(units, clock, total, Duration::ZERO)
    }

    /// [`run`], the load having completed an operation of `longest` before.
    fn run_after(
        units: &mut [Synthetic],
        clock: &Fake,
        total: u64,
        longest: Duration,
    ) -> (Vec<(usize, Stage, Duration)>, Report) {
        let mut log = Log::default();
        let (report, outcome) = allocate(
            units,
            &mut log,
            clock,
            &mut Overlapping::new(clock, usize::MAX),
            SECOND * total as u32,
            longest,
            Duration::ZERO,
        );
        outcome.expect("no synthetic work fails");
        (log.into_inner(), report)
    }

    /// Units whose every challenger compiles for 3 s and measures for 1 s.
    fn compiling(clock: &Fake, units: usize, challengers: usize, slow: f64) -> Vec<Synthetic> {
        (0..units)
            .map(|name| Synthetic {
                compile: SECOND * 3,
                slow,
                ..Synthetic::new(name, clock, 1. / units as f64, &vec![1.; challengers])
            })
            .collect()
    }

    /// Compiles run while the device measures: the same work ends sooner
    /// than with the device waiting on each compile, every compile and
    /// every measurement takes what it was quoted, and the device goes
    /// from one measurement to the next.
    #[test]
    fn compiles_overlap_the_device_and_the_same_work_ends_sooner() {
        let clock = Fake::default();
        let mut serial = compiling(&clock, 4, 3, 1.);
        let (report, outcome) = allocate(
            &mut serial,
            &mut Log::default(),
            &clock,
            &mut Serial(clock.clone(), Vec::new()),
            SECOND * 600,
            Duration::ZERO,
            Duration::ZERO,
        );
        outcome.unwrap();
        // 4 discoveries, then 12 challengers at 3 s + 1 s.
        assert_eq!(report.ended, SECOND * 52);
        let clock = Fake::default();
        let mut units = compiling(&clock, 4, 3, 1.);
        let (log, report) = run(&mut units, &clock, 600);
        assert!(units.iter().all(|unit| unit.measured.len() == 3));
        // 4 discoveries, one wait of 3 s for the first compiles, then the
        // device measures without a gap: every later compile ended behind
        // the measurements admitted before it.
        assert_eq!(report.ended, SECOND * 19);
        let measured = log
            .iter()
            .filter(|(_, stage, _)| *stage == Stage::Measure)
            .map(|(_, _, began)| *began)
            .collect::<Vec<_>>();
        assert_eq!(
            measured,
            (7..19).map(|second| SECOND * second).collect::<Vec<_>>()
        );
        for admitted in &report.admitted {
            if admitted.stage == Stage::Measure {
                assert_eq!(admitted.formed, Some(SECOND * 3));
                assert_eq!(admitted.actual, SECOND);
                assert_eq!(admitted.quote.forecast(), Some(SECOND * 4));
                // Admitted on its whole price: it ended no sooner than that.
                assert!(admitted.performed + admitted.actual >= admitted.began + SECOND * 4);
            }
        }
    }

    /// Forecasts stay honest under overlap: with accurate prices, work in
    /// flight is counted against what remains, so nothing is admitted that
    /// would end past the budget, and what does not fit behind the work
    /// in flight is not started.
    #[test]
    fn work_in_flight_is_counted_against_what_remains() {
        let clock = Fake::default();
        let mut units = compiling(&clock, 4, 3, 1.);
        let (_, report) = run(&mut units, &clock, 12);
        // The four first challengers' compiles start a second apart from
        // 4 s, each so that its piece is ready as the device ends the one
        // before, and their measurements end at 11 s. The first unit's
        // second challenger compiles from 8 s, while the device measures
        // the others, and measures from 11 s: it ends with the budget, and
        // nothing more does.
        assert_eq!(report.ended, SECOND * 12);
        assert_eq!(
            (report.unused(), report.overrun()),
            (Duration::ZERO, Duration::ZERO)
        );
        let compiles = report
            .admitted
            .iter()
            .filter(|admitted| admitted.stage == Stage::Measure)
            .map(|admitted| admitted.began)
            .collect::<Vec<_>>();
        assert_eq!(compiles, [4, 5, 6, 7, 8].map(|second| SECOND * second));
        assert_eq!(
            units
                .iter()
                .map(|unit| unit.measured.len())
                .collect::<Vec<_>>(),
            [2, 1, 1, 1]
        );
        assert_eq!(report.refused.len(), 4);
        // One second less and the fourth does not fit behind the other
        // three: it is not started.
        let clock = Fake::default();
        let mut units = compiling(&clock, 4, 3, 1.);
        let (_, report) = run(&mut units, &clock, 10);
        assert_eq!(report.ended, SECOND * 10);
        assert_eq!(report.overrun(), Duration::ZERO);
        assert_eq!(
            units.iter().map(|unit| unit.measured.len()).sum::<usize>(),
            3
        );
    }

    /// Run `units` on workers of `threads` threads: the log, the report, and
    /// the most compiles that were in flight at once.
    fn threaded(
        units: &mut [Synthetic],
        clock: &Fake,
        total: Duration,
        threads: usize,
    ) -> (Vec<(usize, Stage, Duration)>, Report, usize) {
        let mut log = Log::default();
        let mut workers = Overlapping::new(clock, threads);
        let (report, outcome) = allocate(
            units,
            &mut log,
            clock,
            &mut workers,
            total,
            Duration::ZERO,
            Duration::ZERO,
        );
        outcome.expect("no synthetic work fails");
        (log.into_inner(), report, workers.most)
    }

    /// One unit's challenger compiles for 10 s beside three units whose
    /// challengers compile for 1 s and measure for a fifth of one. The long
    /// compile holds back nothing but its own device time: the short
    /// compiles overlap it and each other, each started as the device nears
    /// the end of the pieces before it, their pieces are measured while it
    /// runs, and a budget that ends with the long piece's measurement
    /// admits every one of them. Counted together with the long compile,
    /// as they were, the short pieces were forecast to end behind it: none
    /// of them fit this budget.
    #[test]
    fn a_short_compile_is_not_forecast_behind_an_unrelated_long_one() {
        let clock = Fake::default();
        let short = |name: usize| Synthetic {
            compile: SECOND,
            measurement: SECOND / 5,
            ..Synthetic::new(name, &clock, 0.1, &[1.; 3])
        };
        let mut units = vec![
            Synthetic {
                compile: SECOND * 10,
                ..Synthetic::new(0, &clock, 0.7, &[1.])
            },
            short(1),
            short(2),
            short(3),
        ];
        // Unit 0 (share 0.7) discovers in 1 s and starts its 10 s compile at
        // 1 s, overlapping units 1..3's discoveries (1..4 s) and all nine short
        // pieces (4..11 s); the long piece measures from 11 s to 12 s.
        let (log, report, most) = threaded(&mut units, &clock, SECOND * 12, usize::MAX);
        assert_eq!(
            units
                .iter()
                .map(|unit| unit.measured.len())
                .collect::<Vec<_>>(),
            [1, 3, 3, 3]
        );
        assert_eq!(
            (report.ended, report.overrun()),
            (SECOND * 12, Duration::ZERO)
        );
        let long = report
            .admitted
            .iter()
            .find(|admitted| admitted.unit == 0 && admitted.stage == Stage::Measure)
            .unwrap();
        assert_eq!((long.began, long.performed), (SECOND, SECOND * 11));
        // Every short piece ran, start to end, inside the long compile.
        for admitted in &report.admitted {
            if admitted.unit != 0 && admitted.stage == Stage::Measure {
                assert!(admitted.began >= long.began, "{admitted:?}");
                assert!(
                    admitted.performed + admitted.actual <= long.performed,
                    "{admitted:?}"
                );
                assert_eq!(admitted.formed, Some(SECOND));
            }
        }
        // The long compile and the three units' short ones at once.
        assert_eq!(most, 4);
        // The device went from one short piece to the next: after the
        // first, none waited for a compile that could have started sooner.
        let measured = log
            .iter()
            .filter(|(unit, stage, _)| *unit != 0 && *stage == Stage::Measure)
            .map(|(_, _, began)| *began)
            .collect::<Vec<_>>();
        assert_eq!(measured[0], SECOND * 5);
        assert_eq!(
            measured[..3],
            [50, 52, 54].map(|tenths| SECOND * tenths / 10)
        );
    }

    /// Compiles overlap as far as the worker threads there are, and no
    /// further: each compile runs on a thread of its own.
    #[test]
    fn compiles_overlap_up_to_the_worker_threads() {
        let most = |threads: usize| {
            let clock = Fake::default();
            let mut units = compiling(&clock, 6, 2, 1.);
            let (_, report, most) = threaded(&mut units, &clock, SECOND * 600, threads);
            assert!(units.iter().all(|unit| unit.measured.len() == 2));
            (most, report.ended)
        };
        // Compiles of 3 s and measurements of 1 s keep three compiles in
        // flight when nothing limits them.
        let (unlimited, sooner) = most(usize::MAX);
        assert_eq!(unlimited, 3);
        let (two, later) = most(2);
        assert_eq!(two, 2);
        let (one, latest) = most(1);
        assert_eq!(one, 1);
        assert!(
            sooner < later && later < latest,
            "{sooner:?} {later:?} {latest:?}"
        );
    }

    /// Compiles overlap as far as their pieces' bytes fit under the ceiling
    /// together: a piece in flight holds its footprint from the moment its
    /// compile starts.
    #[test]
    fn compiles_overlap_up_to_the_bytes_their_pieces_hold() {
        let most = |ceiling: Option<u64>| {
            let clock = Fake::default();
            let mut units = compiling(&clock, 6, 2, 1.);
            for unit in &mut units {
                unit.inputs = 100;
            }
            MEMORY.with(|memory| {
                memory.set(Memory {
                    ceiling,
                    ..Memory::default()
                })
            });
            let (_, _, most) = threaded(&mut units, &clock, SECOND * 600, usize::MAX);
            let memory = MEMORY.with(Cell::take);
            assert!(units.iter().all(|unit| unit.measured.len() == 2));
            (most, memory.peak)
        };
        assert_eq!(most(None).0, 3);
        // Two units' inputs fit under the ceiling: two pieces fly at once.
        let (two, peak) = most(Some(250));
        assert_eq!(two, 2);
        assert!(peak <= 250, "{peak}");
    }

    /// Every compile and measurement takes ten times its quote: nothing is
    /// admitted once the budget has ended, and the time past the budget is
    /// at most what the work in flight when it ended took: pieces performed
    /// across it, and compiles abandoned at the ending.
    #[test]
    fn overlapping_work_overruns_by_at_most_the_pieces_in_flight() {
        let clock = Fake::default();
        let mut units = compiling(&clock, 4, 3, 10.);
        let budget = SECOND * 100;
        let (log, report) = run(&mut units, &clock, 100);
        assert_eq!(log.len(), report.admitted.len());
        assert!(
            report
                .admitted
                .iter()
                .all(|admitted| admitted.began < budget)
        );
        assert!(
            report
                .abandoned
                .iter()
                .all(|abandoned| abandoned.began < budget)
        );
        let performed = report
            .admitted
            .iter()
            .filter(|admitted| admitted.performed + admitted.actual > budget)
            .map(|admitted| admitted.formed.unwrap_or_default() + admitted.actual)
            .sum::<Duration>();
        let abandoned = report
            .abandoned
            .iter()
            .map(|abandoned| abandoned.formed)
            .sum::<Duration>();
        assert!(report.overrun() <= performed + abandoned, "{report:?}");
        // Each piece measured was admitted, and no abandoned piece was
        // measured.
        assert_eq!(
            report
                .admitted
                .iter()
                .filter(|admitted| admitted.stage == Stage::Measure)
                .count(),
            units.iter().map(|unit| unit.measured.len()).sum::<usize>()
        );
    }

    /// A compile priced at 1 s takes 5.5 s. Its piece was admitted at 14 s,
    /// forecast to end at 16 s with 2 s of publication after, but its
    /// compile ends at 19.5 s. Waiting for it and then measuring would take
    /// the time held back for the publication and end at 22.5 s. Instead
    /// the ending begins at the piece's cutoff, 18 s: the piece is
    /// abandoned unmeasured, and the publication runs while its compile
    /// still does. The budget ends with the publication, the compile
    /// having ended inside it.
    #[test]
    fn an_underpriced_compile_does_not_take_the_time_held_for_the_ending() {
        let clock = Fake::default();
        let mut units = [Synthetic {
            compile: SECOND,
            compile_slow: 5.5,
            publication: SECOND * 2,
            ..Synthetic::new(0, &clock, 1., &[1.; 100])
        }];
        let (log, report) = run(&mut units, &clock, 20);
        // Discovery, then two pieces of 5.5 s compiles and 1 s measurements.
        assert_eq!(log.len(), 3);
        assert_eq!(units[0].measured.len(), 2);
        assert_eq!(
            report.abandoned,
            [Abandoned {
                unit: 0,
                stage: Stage::Measure,
                quote: priced(SECOND * 2),
                began: SECOND * 14,
                formed: SECOND * 11 / 2,
            }]
        );
        assert_eq!(units[0].published, 1);
        assert_eq!(report.settling, SECOND * 2);
        assert_eq!(report.ended, SECOND * 20);
        assert_eq!(report.overrun(), Duration::ZERO);
        // The unit was in flight: it offered nothing to refuse.
        assert!(report.refused.is_empty());
    }

    /// A compile priced at 1 s takes 12 s. Once it has ended, no compile
    /// starts that would run past the budget were it to take as long: the
    /// next piece, forecast to fit at 14 s, is not started, where started
    /// it would have compiled to 26 s.
    #[test]
    fn a_compile_starts_only_if_the_longest_seen_ends_within_the_budget() {
        let clock = Fake::default();
        let mut units = [Synthetic {
            compile: SECOND,
            compile_slow: 12.,
            publication: SECOND * 2,
            ..Synthetic::new(0, &clock, 1., &[1.; 100])
        }];
        let (log, report) = run(&mut units, &clock, 20);
        // Discovery to 1 s, then a piece whose compile runs from 1 s to
        // 13 s and measures to 14 s; its publication is settled then.
        assert_eq!(log.len(), 2);
        assert!(report.abandoned.is_empty());
        assert_eq!(report.ended, SECOND * 16);
        assert_eq!(report.overrun(), Duration::ZERO);
        assert_eq!(report.refused.len(), 1);
    }

    fn stages(log: &[(usize, Stage, Duration)]) -> Vec<(usize, Stage)> {
        log.iter().map(|(unit, stage, _)| (*unit, *stage)).collect()
    }

    /// Accurate quotes: the allocator stops at or before the budget with no
    /// overrun, every piece it started took what it was quoted, and it
    /// stops early, the remaining budget unused, when nothing that is left
    /// fits.
    #[test]
    fn accurate_quotes_end_within_the_budget_and_stop_early_when_nothing_fits() {
        let clock = Fake::default();
        let mut units = [
            Synthetic::new(0, &clock, 0.6, &[1.; 100]),
            Synthetic::new(1, &clock, 0.4, &[1.; 100]),
        ];
        // No challenger leads: only discovery and measurement run.
        let (_, report) = run(&mut units, &clock, 20);
        assert_eq!(report.ended, SECOND * 20);
        assert_eq!(
            (report.unused(), report.overrun()),
            (Duration::ZERO, Duration::ZERO)
        );
        assert!(
            report
                .admitted
                .iter()
                .all(|admitted| admitted.quote.forecast() == Some(admitted.actual))
        );
        // Pieces that do not fit what is left are never started: 2.5 s of
        // work does not fit the last 2 s, and the budget is left unused.
        let clock = Fake::default();
        let mut units = [Synthetic {
            measurement: SECOND * 5 / 2,
            ..Synthetic::new(0, &clock, 1., &[1.; 100])
        }];
        let (log, report) = run(&mut units, &clock, 8);
        // 1 s of discovery, two measurements, and 2 s left.
        assert_eq!(report.ended, SECOND * 6);
        assert_eq!(report.unused(), SECOND * 2);
        assert_eq!(report.overrun(), Duration::ZERO);
        assert_eq!(log.len(), 3);
        assert_eq!(
            report.refused,
            [Refused {
                unit: 0,
                stage: Stage::Measure,
                quote: priced(SECOND * 5 / 2),
                footprint: seismic::Footprint::default(),
                refusal: Refusal::Seconds,
                largest: Some(0),
                starved: None,
            }]
        );
        // With budget for everything, the allocator stops when the work
        // ends, not when the budget does.
        let clock = Fake::default();
        let mut units = [Synthetic::new(0, &clock, 1., &[1., 1.])];
        let (_, report) = run(&mut units, &clock, 600);
        assert_eq!(report.ended, SECOND * 3);
        assert!(report.refused.is_empty());
        assert_eq!(units[0].measured.len(), 2);
    }

    /// Every piece takes ten times its quote: every unit still serves a
    /// legal choice, nothing fails and nothing begun is abandoned, and the
    /// time past the budget is at most what the last piece started took
    /// beyond its forecast, reported with that forecast and what it took.
    #[test]
    fn work_ten_times_its_quote_overruns_by_at_most_the_piece_in_flight() {
        let clock = Fake::default();
        let mut units = [0.5, 0.3, 0.2]
            .into_iter()
            .enumerate()
            .map(|(name, share)| Synthetic {
                slow: 10.,
                ..Synthetic::new(name, &clock, share, &[0.9, 0.8, 0.7, 0.6])
            })
            .collect::<Vec<_>>();
        let (log, report) = run(&mut units, &clock, 55);
        // Each piece started ran to its end and changed its unit's state.
        assert_eq!(log.len(), report.admitted.len());
        let last = report.admitted.last().unwrap();
        assert!(last.began < SECOND * 55, "nothing starts past the budget");
        assert!(last.began + last.quote.priced <= SECOND * 55);
        assert_eq!(report.ended, last.began + last.actual);
        assert!(report.overrun() > Duration::ZERO);
        assert!(report.overrun() <= last.actual - last.quote.priced);
        assert_eq!(last.actual, last.quote.forecast().unwrap() * 10);
        for unit in &units {
            // A legal choice at every instant: the defaults, or a
            // challenger measured faster and promoted.
            assert!(unit.served == 1. || unit.measured.contains(&unit.served));
            assert!(unit.served <= 1.);
        }
    }

    #[test]
    fn interrupted_work_keeps_the_original_cutoff_and_publication_reserve() {
        let clock = Fake::default();
        let mut units = [Synthetic {
            slow: 10.,
            interruptible: true,
            publication: SECOND,
            ..Synthetic::new(0, &clock, 1., &[1.; 100])
        }];
        let (_, report) = run(&mut units, &clock, 55);
        assert!(
            units[0].stopped,
            "the underestimated piece reached its cutoff"
        );
        assert_eq!(report.overrun(), Duration::ZERO);
        assert_eq!(
            report.ended,
            SECOND * 55,
            "publication stays inside the allowance"
        );
        assert_eq!(
            units[0].served, 1.,
            "the incomplete challenger cannot replace the choice"
        );
        assert!(units[0].published > 0);
        assert!(units[0].measured.len() < 100);
    }

    /// A measured lead is converted before its unit measures any new
    /// challenger, and the challenger that measured faster and passed its
    /// conversion is the unit's served choice. Other units' work competes
    /// with the conversion by value.
    #[test]
    fn a_lead_is_converted_before_new_measurement_and_the_promoted_challenger_serves() {
        let clock = Fake::default();
        let mut units = [
            Synthetic::new(0, &clock, 0.1, &[0.5, 1., 1.]),
            Synthetic::new(1, &clock, 0.9, &[1.; 20]),
        ];
        let (log, report) = run(&mut units, &clock, 30);
        let log = stages(&log);
        let lead = log
            .iter()
            .position(|step| *step == (0, Stage::Measure))
            .unwrap();
        assert_eq!(
            log[lead + 1..].iter().find(|(unit, _)| *unit == 0),
            Some(&(0, Stage::Promote)),
            "the unit's next piece converts its lead: {log:?}"
        );
        assert_eq!(units[0].served, 0.5, "the promoted challenger is served");
        assert_eq!(units[1].served, 1.);
        assert_eq!(report.overrun(), Duration::ZERO);
        // A lead that fails its coverage is not served, and the next
        // challenger is measured against the choice that stands.
        let clock = Fake::default();
        let mut units = [Synthetic {
            covers: false,
            ..Synthetic::new(0, &clock, 1., &[0.5, 0.4])
        }];
        let (log, _) = run(&mut units, &clock, 30);
        assert_eq!(
            stages(&log)[1..],
            [
                (0, Stage::Measure),
                (0, Stage::Promote),
                (0, Stage::Measure),
                (0, Stage::Promote)
            ]
        );
        assert_eq!(units[0].served, 1.);
        assert_eq!(units[0].measured, [0.5, 0.4]);
    }

    /// A conversion whose whole price does not fit what remains is never
    /// started: its challenger stays recorded as a measurement and does not
    /// serve, and the unit measures nothing more it could not convert.
    #[test]
    fn a_conversion_that_does_not_fit_is_not_started_and_its_measurement_stays_recorded() {
        let clock = Fake::default();
        let mut units = [Synthetic {
            promotion: SECOND * 5,
            ..Synthetic::new(0, &clock, 1., &[0.5, 0.4, 0.3])
        }];
        // Discovery and one measurement leave 4 s: less than the 5 s
        // conversion.
        let (log, report) = run(&mut units, &clock, 6);
        assert_eq!(stages(&log), [(0, Stage::Discovery), (0, Stage::Measure)]);
        assert_eq!(report.ended, SECOND * 2);
        assert_eq!(
            report.refused,
            [Refused {
                unit: 0,
                stage: Stage::Promote,
                quote: priced(SECOND * 5),
                footprint: seismic::Footprint::default(),
                refusal: Refusal::Seconds,
                largest: Some(0),
                starved: None,
            }]
        );
        assert_eq!(units[0].measured, [0.5], "the measurement is recorded");
        assert_eq!(units[0].lead, Some(0.5));
        assert_eq!(units[0].served, 1., "an unconverted lead does not serve");
        assert_eq!(report.overrun(), Duration::ZERO);
    }


    /// Unified seeded-objective scheduling: high-share units discover and
    /// advance directly to candidate search without waiting behind low-share
    /// units, while every unit still completes its own discovery before any
    /// of its candidates run.
    #[test]
    fn discovery_completes_before_candidates_are_ranked() {
        let clock = Fake::default();
        let mut units = [0.05, 0.5, 0.15, 0.3]
            .into_iter()
            .enumerate()
            .map(|(name, share)| Synthetic {
                points: 2,
                ..Synthetic::new(name, &clock, share, &[1.; 50])
            })
            .collect::<Vec<_>>();
        let (log, _) = run(&mut units, &clock, 60);
        let log = stages(&log);
        // Highest-share unit (1, share=0.5) discovers first, followed by unit 3
        // (share=0.3); each unit's own discovery precedes its first measure.
        assert_eq!(log[0], (1, Stage::Discovery));
        assert_eq!(log[1], (3, Stage::Discovery));
        for unit in 0..units.len() {
            let last_disc = log
                .iter()
                .rposition(|&(u, s)| u == unit && s == Stage::Discovery);
            let first_meas = log
                .iter()
                .position(|&(u, s)| u == unit && s == Stage::Measure);
            if let (Some(d), Some(m)) = (last_disc, first_meas) {
                assert!(d < m, "unit {unit} measured before finishing discovery: {log:?}");
            }
        }
        // High-share unit 1 starts measuring before tiny unit 0 (share=0.05)
        // even starts discovery.
        let unit1_first_measure = log
            .iter()
            .position(|&(u, s)| u == 1 && s == Stage::Measure)
            .expect("unit 1 measured");
        let unit0_first_discovery = log
            .iter()
            .position(|&(u, s)| u == 0 && s == Stage::Discovery)
            .expect("unit 0 discovered");
        assert!(
            unit1_first_measure < unit0_first_discovery,
            "high-share unit 1 should tune before tiny unit 0 discovers: {log:?}"
        );
    }

    /// Challengers go where a second of their price recovers most: by
    /// share, and less to a unit the more it has measured, so the time
    /// follows the shares instead of one unit taking it all.
    #[test]
    fn measurement_follows_share_and_expected_gain_per_second() {
        let clock = Fake::default();
        let mut units = [0.5, 0.3, 0.2]
            .into_iter()
            .enumerate()
            .map(|(name, share)| Synthetic::new(name, &clock, share, &[1.; 1000]))
            .collect::<Vec<_>>();
        let (log, _) = run(&mut units, &clock, 103);
        // The largest share measures first.
        assert_eq!(
            stages(&log)
                .into_iter()
                .find(|(_, stage)| *stage == Stage::Measure),
            Some((0, Stage::Measure))
        );
        let measured = units
            .iter()
            .map(|unit| unit.measured.len())
            .collect::<Vec<_>>();
        assert_eq!(measured.iter().sum::<usize>(), 100);
        for (unit, share) in [0.5, 0.3, 0.2].into_iter().enumerate() {
            assert!(
                (measured[unit] as f64 - 100. * share).abs() <= 2.,
                "{measured:?}"
            );
        }
        // Equal shares: the unit whose challengers cost four times as much
        // measures a quarter as many, for the same time.
        let clock = Fake::default();
        let mut units = [
            Synthetic {
                measurement: SECOND * 4,
                ..Synthetic::new(0, &clock, 0.5, &[1.; 1000])
            },
            Synthetic::new(1, &clock, 0.5, &[1.; 1000]),
        ];
        run(&mut units, &clock, 202);
        let (slow, fast) = (
            units[0].measured.len() as f64,
            units[1].measured.len() as f64,
        );
        assert!((fast / slow - 4.).abs() < 0.5, "{slow} {fast}");
    }

    /// A unit composed of another's choice reads it as it stands when its
    /// own work starts: the prerequisite is sealed from then on and
    /// receives no more work, and nothing is paid to seal it.
    #[test]
    fn a_dependants_work_seals_its_prerequisites_at_no_cost() {
        let clock = Fake::default();
        let mut units = [
            Synthetic::new(0, &clock, 0.5, &[0.5, 1., 1., 1.]),
            Synthetic {
                prerequisites: vec![0],
                ..Synthetic::new(1, &clock, 0.5, &[1.])
            },
        ];
        let (log, report) = run(&mut units, &clock, 60);
        let log = stages(&log);
        let dependant = log
            .iter()
            .position(|step| *step == (1, Stage::Measure))
            .unwrap();
        // The prerequisite's lead was converted before it was read.
        assert!(log[..dependant].contains(&(0, Stage::Promote)));
        assert!(
            log[dependant..].iter().all(|(unit, _)| *unit != 0),
            "a sealed prerequisite receives no more work: {log:?}"
        );
        assert_eq!(units[0].served, 0.5);
        // Sealing took no time: the clock is the sum of the pieces.
        assert_eq!(
            report.ended,
            report.admitted.iter().map(|admitted| admitted.actual).sum()
        );
    }

    /// Work of a class never observed has no price. It is ranked and
    /// admitted at the longest operation completed until its stage has run
    /// such work, and is started while that fits what remains, not after.
    #[test]
    fn unpriced_work_is_not_started_late() {
        let unit = |clock: &Fake, name, challengers: &[f64]| Synthetic {
            unpriced_discovery: usize::from(name == 1),
            discovery: if name == 1 { SECOND } else { SECOND * 3 },
            ..Synthetic::new(name, clock, 0.5, challengers)
        };
        // With equal discovery weight, virtual finish ranks the lower-priced
        // unpriced discovery ahead of the 3 s priced discovery.
        let clock = Fake::default();
        let mut units = [unit(&clock, 0, &[]), unit(&clock, 1, &[])];
        let (log, _) = run(&mut units, &clock, 10);
        assert_eq!(stages(&log), [(1, Stage::Discovery), (0, Stage::Discovery)]);
        // The load has completed a 1 s operation: the unpriced discovery is
        // ranked at 1 s, behind the 3 s discovery of a unit worth nine
        // times as much. That makes 3 s the longest operation completed:
        // with 2 s left the unpriced discovery is late.
        let clock = Fake::default();
        let mut units = [
            Synthetic {
                share: 0.9,
                ..unit(&clock, 0, &[])
            },
            Synthetic {
                share: 0.1,
                ..unit(&clock, 1, &[])
            },
        ];
        let (log, report) = run_after(&mut units, &clock, 5, SECOND);
        assert_eq!(stages(&log), [(0, Stage::Discovery)]);
        assert_eq!(report.ended, SECOND * 3);
        assert_eq!(report.refused.len(), 1);
        assert_eq!(report.refused[0].quote.forecast(), None);
        assert_eq!(units[1].served, 1., "the unit keeps its published defaults");
    }

    /// One unit's long input build does not hold the others' discovery to
    /// it: discovery is admitted at what discovery has taken in this load.
    /// A first point's discovery is three unpriced operations (its build,
    /// the defaults' measurement, and the planning after the last point).
    /// The mandatory phase took 25 s of the 60 s budget. routed_gate_up's
    /// discovery takes 11 s, leaving 24 s; held to that 11 s operation,
    /// every other unit's 0.2 s discovery would need 33 s, and each would
    /// leave the objective.
    #[test]
    fn a_long_build_does_not_shut_the_others_out_of_discovery() {
        let clock = Fake::default();
        clock.pass(SECOND * 25);
        let mut units = (0..21)
            .map(|name| Synthetic {
                unpriced_discovery: 3,
                discovery: if name == 0 {
                    SECOND * 11
                } else {
                    SECOND / 5
                },
                ..Synthetic::new(name, &clock, 1. / 21., &[])
            })
            .collect::<Vec<_>>();
        let (log, report) = run_after(&mut units, &clock, 60, SECOND);
        assert_eq!(log.len(), 21, "{:?}", report.refused);
        assert!(
            units.iter().all(|unit| unit.discovered == unit.points),
            "{:?}",
            report.refused
        );
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        assert_eq!(report.overrun(), Duration::ZERO);
    }


    /// A slow NVRTC/canonical compile from mandatory `census` (`compiled`)
    /// does not seed non-compile operations (`own.pass`, `Stage::Discovery`)
    /// on pass 0: discovery still starts with only 10 s of budget even when
    /// `compiled` is 6 s (which would otherwise demand 24 s = 3 * 6 s + 6 s).
    /// Compiles (`ahead` / `Stage::Form`) remain bounded by `compiled`.
    #[test]
    fn a_slow_census_compile_does_not_starve_discovery_or_pass_zero() {
        let clock = Fake::default();
        let mut units = vec![Synthetic {
            unpriced_discovery: 3,
            discovery: SECOND / 5,
            compile: SECOND * 6,
            ..Synthetic::new(0, &clock, 1., &[0.5])
        }];
        let mut log = Log::default();
        let (report, outcome) = allocate(
            &mut units,
            &mut log,
            &clock,
            &mut Overlapping::new(&clock, usize::MAX),
            SECOND * 5,
            Duration::ZERO,
            SECOND * 6,
        );
        outcome.expect("no synthetic work fails");
        let log = log.into_inner();
        assert_eq!(stages(&log), [(0, Stage::Discovery)]);
        assert_eq!(units[0].discovered, units[0].points);
        assert_eq!(
            report.refused.len(),
            1,
            "the 6 s compile is still refused within the 5 s budget"
        );
        assert_eq!(report.overrun(), Duration::ZERO);
    }


    /// Unpriced operations are ranked at the bound until their stage has
    /// run one, then at what that stage's took past their priced part.
    #[test]
    fn unpriced_work_is_ranked_at_what_its_stage_has_taken() {
        let mut expected = Unpriced::default();
        let quote = Quote {
            priced: SECOND / 2,
            unpriced: 2,
        };
        assert_eq!(
            expected.expected(Stage::Discovery, "a", &quote, SECOND * 10),
            SECOND / 2 + SECOND * 20
        );
        let one = Quote {
            priced: SECOND / 2,
            unpriced: 1,
        };
        expected.observe(Stage::Discovery, "a", &one, SECOND * 3 / 2);
        // Discovery of any kind of unit is priced alike.
        assert_eq!(
            expected.expected(Stage::Discovery, "b", &quote, SECOND * 10),
            SECOND / 2 + SECOND * 2
        );
        // Another stage is still at the bound.
        assert_eq!(
            expected.expected(Stage::Form, "a", &quote, SECOND * 10),
            SECOND / 2 + SECOND * 20
        );
        // A conversion is priced by those of its kind alone.
        expected.observe(Stage::Promote, "a", &one, SECOND * 3 / 2);
        assert_eq!(
            expected.expected(Stage::Promote, "a", &quote, SECOND * 10),
            SECOND / 2 + SECOND * 2
        );
        assert_eq!(
            expected.expected(Stage::Promote, "b", &quote, SECOND * 10),
            SECOND / 2 + SECOND * 20
        );
    }

    /// Non-compile unpriced operations in `Stage::Form` (witnessing, planning)
    /// are bounded by `longest`, not by `compiled`, when `work.forming` is
    /// already priced. Only unpriced operations inside `work.forming` use
    /// `compiled`.
    #[test]
    fn form_non_compile_unpriced_ops_are_bounded_by_longest_not_compiled() {
        let expected = Unpriced::default();
        let priced_compile = Work {
            stage: Stage::Form,
            quote: Quote {
                priced: SECOND,
                unpriced: 2,
            },
            forming: Quote {
                priced: SECOND,
                unpriced: 0,
            },
            opportunity: 1.0,
            footprint: seismic::Footprint::default(),
        };
        assert_eq!(
            expected.admitted_work(&priced_compile, "a", SECOND / 2, SECOND * 12),
            (SECOND, SECOND),
            "2 non-compile unpriced ops must use longest (0.5 s), not compiled (12 s)"
        );
        let unpriced_compile = Work {
            stage: Stage::Form,
            quote: Quote {
                priced: Duration::ZERO,
                unpriced: 3,
            },
            forming: Quote {
                priced: Duration::ZERO,
                unpriced: 1,
            },
            opportunity: 1.0,
            footprint: seismic::Footprint::default(),
        };
        assert_eq!(
            expected.admitted_work(&unpriced_compile, "a", SECOND / 2, SECOND * 12),
            (SECOND * 12, SECOND),
            "1 compile unpriced op uses compiled (12 s) while 2 non-compile ops use longest (0.5 s)"
        );
    }

    /// A slow unrelated `census` compile (`compiled = 12 s`) does not lock out
    /// a unit whose own compile is priced at `1 s` when `5 s` remain in the
    /// budget; only an observed compile overrun scales priced compiles.
    #[test]
    fn slow_census_compile_does_not_lock_out_short_priced_compiles() {
        let clock = Fake::default();
        let mut units = vec![Synthetic {
            discovery: SECOND / 5,
            compile: SECOND,
            measurement: SECOND / 2,
            ..Synthetic::new(0, &clock, 1., &[0.5])
        }];
        let mut log = Log::default();
        let (report, outcome) = allocate(
            &mut units,
            &mut log,
            &clock,
            &mut Overlapping::new(&clock, usize::MAX),
            SECOND * 5,
            Duration::ZERO,
            SECOND * 12,
        );
        outcome.expect("no synthetic work fails");
        let log = log.into_inner();
        assert_eq!(
            stages(&log),
            [
                (0, Stage::Discovery),
                (0, Stage::Measure),
                (0, Stage::Promote),
            ],
            "a 1 s priced compile must still start and promote within a 5 s budget despite a 12 s census compile"
        );
        assert_eq!(report.overrun(), Duration::ZERO);
    }

    /// Jitter on a sub-250 ms artifact cache hit (e.g. 10 ms priced taking
    /// 170 ms) updates additive `compile_excess` rather than multiplicative
    /// `compile_overrun`, so subsequent multi-second compiles are not locked
    /// out by a 17x inflation factor.
    #[test]
    fn short_cache_hit_jitter_does_not_inflate_long_compiles() {
        let clock = Fake::default();
        let mut units = vec![
            Synthetic {
                discovery: Duration::from_millis(100),
                compile: Duration::from_millis(10),
                compile_slow: 17.0, // 170 ms actual on a 10 ms cache hit
                measurement: Duration::from_millis(100),
                ..Synthetic::new(0, &clock, 0.6, &[1.0])
            },
            Synthetic {
                discovery: Duration::from_millis(100),
                compile: SECOND * 2,
                measurement: Duration::from_millis(100),
                ..Synthetic::new(1, &clock, 0.4, &[0.5])
            },
        ];
        let (log, report) = run(&mut units, &clock, 6);
        assert!(
            log.iter()
                .any(|(unit, stage, _)| *unit == 1 && *stage == Stage::Measure),
            "unit 1's 2 s compile must still fit in the remaining ~5.5 s budget after unit 0's 10 ms->170 ms cache-hit jitter: {log:?}"
        );
        assert_eq!(report.overrun(), Duration::ZERO);
    }


    /// Run `units` under `ceiling` bytes and return what they held at most.
    fn bounded(
        units: &mut [Synthetic],
        clock: &Fake,
        total: u64,
        ceiling: u64,
    ) -> (Memory, Report) {
        MEMORY.with(|memory| {
            memory.set(Memory {
                ceiling: Some(ceiling),
                ..Memory::default()
            })
        });
        let (_, report) = run(units, clock, total);
        (MEMORY.with(Cell::take), report)
    }

    /// Many units whose inputs together are several times the ceiling: what
    /// they hold never exceeds it at any instant, every unit still gets its
    /// work, and inputs are given up only when a chosen piece needs their
    /// bytes. This fails if any piece is started that does not fit.
    #[test]
    fn what_the_units_hold_never_exceeds_the_ceiling() {
        let clock = Fake::default();
        let mut units = (0..12)
            .map(|name| Synthetic {
                inputs: 100 + 10 * name as u64,
                ..Synthetic::new(name, &clock, 1. / 12., &[1.; 6])
            })
            .collect::<Vec<_>>();
        let whole = units.iter().map(|unit| unit.inputs).sum::<u64>();
        let ceiling = 400;
        assert!(whole > 4 * ceiling);
        let (memory, report) = bounded(&mut units, &clock, 600, ceiling);
        assert!(memory.peak <= ceiling, "{} bytes held", memory.peak);
        assert!(memory.peak > ceiling / 2, "the bytes free were used");
        // Every unit was discovered and measured to its end.
        assert!(units.iter().all(|unit| unit.measured.len() == 6));
        assert!(report.refused.is_empty());
        // Nothing is held when no unit has work left.
        assert_eq!(memory.held, 0);
        assert!(units.iter().all(|unit| !unit.resident));
        // With bytes for everything, nothing is built twice: inputs are
        // kept between a unit's pieces while they fit.
        let clock = Fake::default();
        let mut units = (0..12)
            .map(|name| Synthetic {
                inputs: 100,
                ..Synthetic::new(name, &clock, 1. / 12., &[1.; 6])
            })
            .collect::<Vec<_>>();
        let (memory, _) = bounded(&mut units, &clock, 600, 1200);
        assert_eq!(memory.peak, 1200);
        assert!(units.iter().all(|unit| unit.built == 1));
    }

    /// The whole budget is used, whatever it is. A toolchain whose compile
    /// call costs 3 s whatever it forms, with a second of measurement a
    /// challenger: pieces of eight challengers share one call, and the
    /// last piece of a budget is offered with as many challengers as what
    /// is left fits, so the time unused is less than the smallest piece
    /// (one call and one challenger). Nothing is refused for its seconds
    /// while a smaller piece would fit. A domain smaller than the budget
    /// measures is measured whole, and the load then ends early with
    /// nothing refused.
    #[test]
    fn the_budget_is_used_to_the_smallest_piece_whatever_a_compile_call_costs() {
        let (call, challenger, batch) = (SECOND * 3, SECOND, 8);
        let unit = |clock: &Fake, challengers: usize| Synthetic {
            compile: call,
            measurement: challenger,
            batch,
            size: batch,
            ..Synthetic::new(0, clock, 1., &vec![1.; challengers])
        };
        let mut measured = Vec::new();
        for budget in [5u64, 20, 60, 120] {
            let clock = Fake::default();
            let mut units = [unit(&clock, 1000)];
            let (log, report) = run(&mut units, &clock, budget);
            let unused = report.unused();
            assert!(unused < call + challenger, "{budget} s: {unused:?} unused");
            assert_eq!(report.overrun(), Duration::ZERO);
            // What is refused when nothing more starts is a piece of one
            // challenger, and it does not fit.
            assert_eq!(report.refused.len(), 1);
            assert_eq!(units[0].challenging(), 1);
            assert!(report.refused[0].quote.priced > unused);
            // As many configurations a compile call as a piece holds, but
            // for the last piece: a call for each challenger would measure
            // one for every four seconds.
            let calls = log
                .iter()
                .filter(|(_, stage, _)| *stage == Stage::Measure)
                .count();
            let formed = units[0].measured.len();
            assert!(formed > batch * (calls - 1), "{formed} in {calls} calls");
            if budget >= 20 {
                let each_alone = (budget - 1) / (call + challenger).as_secs();
                assert!(
                    formed as u64 >= 2 * each_alone,
                    "{formed} against {each_alone}"
                );
            }
            measured.push(formed);
        }
        assert!(
            measured.windows(2).all(|pair| pair[0] < pair[1]),
            "{measured:?}"
        );
        // A domain the budget exhausts: everything is measured, nothing is
        // refused, and the time left is the domain's doing.
        let clock = Fake::default();
        let mut units = [unit(&clock, 5)];
        let (_, report) = run(&mut units, &clock, 120);
        assert_eq!(units[0].measured.len(), 5);
        assert!(report.refused.is_empty());
        assert!(report.unused() > SECOND * 100);
    }

    /// Formed programs are held by need, not by role. While everything
    /// fits, nothing a unit formed is given up, whatever it forms after.
    /// When a chosen piece does not fit, another unit gives up its programs
    /// before any unit gives up its inputs, and only as often as the bytes
    /// are needed: every challenger is still measured, no inputs are built
    /// twice, and the ceiling holds at every instant.
    #[test]
    fn formed_programs_stay_held_while_they_fit_and_go_before_inputs() {
        let (inputs, program, challengers) = (100, 30, 5);
        let pair = |clock: &Fake| {
            [0, 1].map(|name| Synthetic {
                inputs,
                program,
                ..Synthetic::new(name, clock, 0.5, &vec![1.; challengers])
            })
        };
        let everything = 2 * (inputs + program * challengers as u64);
        // Room for everything: nothing is given up.
        let clock = Fake::default();
        let mut units = pair(&clock);
        let (memory, report) = bounded(&mut units, &clock, 600, everything);
        assert!(report.refused.is_empty());
        assert!(units.iter().all(|unit| unit.given_up == 0));
        assert!(units.iter().all(|unit| unit.measured.len() == challengers));
        assert_eq!(
            memory.held,
            units.iter().map(|unit| unit.programs_held).sum::<u64>()
        );
        // Room for less: programs go, by need, and inputs stay.
        let ceiling = 400;
        assert!(ceiling < everything);
        let clock = Fake::default();
        let mut units = pair(&clock);
        let (memory, report) = bounded(&mut units, &clock, 600, ceiling);
        assert!(memory.peak <= ceiling, "{} bytes held", memory.peak);
        assert!(report.refused.is_empty());
        assert!(units.iter().all(|unit| unit.measured.len() == challengers));
        assert!(units.iter().any(|unit| unit.given_up > 0));
        assert!(units.iter().all(|unit| unit.built == 1));
        // No more was given up than the bytes that did not fit: one
        // unit's programs, at most twice.
        assert!(units.iter().map(|unit| unit.given_up).sum::<usize>() <= 2);
    }

    /// Compiles hold bytes too. What a challenger's compile frees counts
    /// until the load returns it, which it does before any unit gives its
    /// inputs up; what a compile leaves for good is given back by nothing,
    /// so the unit stops forming challengers before the next would cross
    /// the ceiling, with budget left, and is refused for its bytes. The
    /// ceiling is never exceeded, what compiles left for good included.
    #[test]
    fn compiles_are_bounded_by_the_bytes_they_hold_and_leave_held() {
        let (inputs, residue, garbage, ceiling) = (100, 30, 50, 400);
        let challengers = 20;
        let unit = |clock: &Fake, residue, garbage| Synthetic {
            inputs,
            residue,
            garbage,
            ..Synthetic::new(0, clock, 1., &vec![1.; challengers])
        };
        let clock = Fake::default();
        let mut units = [unit(&clock, residue, garbage)];
        let (memory, report) = bounded(&mut units, &clock, 600, ceiling);
        assert!(memory.peak <= ceiling, "{} bytes held", memory.peak);
        // The inputs and one compile's freed bytes fit beside what the
        // compiles left for good until the tenth: 100 + 50 + 30 n <= 400.
        let formed = units[0].measured.len() as u64;
        assert_eq!(formed, (ceiling - inputs - garbage) / residue);
        assert!(formed < challengers as u64);
        assert_eq!(
            report
                .refused
                .iter()
                .map(|refused| (refused.unit, refused.refusal))
                .collect::<Vec<_>>(),
            [(0, Refusal::Bytes)]
        );
        assert!(
            clock.now() < SECOND * 600,
            "the budget was not what ended it"
        );
        // What the compiles left for good is still held when the unit has
        // given everything else up.
        assert_eq!(memory.held - memory.freed, formed * residue);
        // Compiles that leave nothing for good are bounded by nothing: what
        // they free is returned whenever a piece needs the bytes.
        let clock = Fake::default();
        let mut units = [unit(&clock, 0, garbage)];
        let (memory, report) = bounded(&mut units, &clock, 600, ceiling);
        assert!(memory.peak <= ceiling, "{} bytes held", memory.peak);
        assert_eq!(units[0].measured.len(), challengers);
        assert!(report.refused.is_empty());
    }

    /// A piece whose bytes do not fit under the ceiling, whatever every
    /// other unit gives up, is not started: its unit keeps its published
    /// defaults, holds nothing, and the others' work goes on.
    #[test]
    fn a_piece_whose_bytes_do_not_fit_is_not_started() {
        let clock = Fake::default();
        let mut units = [
            Synthetic {
                inputs: 500,
                ..Synthetic::new(0, &clock, 0.9, &[0.5])
            },
            Synthetic {
                inputs: 100,
                ..Synthetic::new(1, &clock, 0.1, &[0.5])
            },
        ];
        let (memory, report) = bounded(&mut units, &clock, 60, 300);
        assert!(memory.peak <= 300);
        assert_eq!(
            units[0].discovered, 0,
            "the piece that does not fit never ran"
        );
        assert_eq!(units[0].built, 0);
        assert_eq!(units[0].served, 1.);
        assert_eq!(units[1].served, 0.5, "the unit that fits was tuned");
        assert_eq!(
            report.refused,
            [Refused {
                unit: 0,
                stage: Stage::Discovery,
                quote: priced(SECOND),
                footprint: seismic::Footprint {
                    priced: 500,
                    unpriced: 0,
                },
                refusal: Refusal::Bytes,
                largest: None,
                starved: None,
            }]
        );
    }

    /// Host RAM and a device with memory of its own are two domains, and
    /// room in one admits nothing in the other: with a device that could
    /// hold every unit's inputs many times over, what the units hold on the
    /// host still never passes the host's ceiling. Two units whose host
    /// bytes do not fit together are tuned one after the other, and a unit
    /// whose host bytes alone pass the ceiling is never started.
    #[test]
    fn host_bytes_are_admitted_against_the_hosts_own_ceiling() {
        let clock = Fake::default();
        let mut units = [
            Synthetic {
                inputs: 100,
                host: 200,
                ..Synthetic::new(0, &clock, 0.5, &[0.5])
            },
            Synthetic {
                inputs: 100,
                host: 200,
                ..Synthetic::new(1, &clock, 0.3, &[0.5])
            },
            Synthetic {
                inputs: 100,
                host: 500,
                ..Synthetic::new(2, &clock, 0.2, &[0.5])
            },
        ];
        MEMORY.with(|memory| {
            memory.set(Memory {
                ceiling: Some(1_000_000),
                host_ceiling: Some(300),
                ..Memory::default()
            })
        });
        let (_, report) = run(&mut units, &clock, 600);
        let memory = MEMORY.with(Cell::take);
        assert!(memory.peak <= 300, "the device was never near its ceiling");
        assert!(
            memory.host_peak <= 300,
            "{} host bytes held",
            memory.host_peak
        );
        assert_eq!(memory.host_peak, 200, "one unit's inputs at a time");
        assert_eq!((units[0].served, units[1].served), (0.5, 0.5));
        assert_eq!(units[2].built, 0, "the unit the host cannot hold never ran");
        assert_eq!(
            report
                .refused
                .iter()
                .map(|refused| (refused.unit, refused.refusal))
                .collect::<Vec<_>>(),
            [(2, Refusal::Bytes)]
        );
    }

    /// On a discrete GPU (`shared_host == false`), VRAM fitting while host RAM
    /// does not must not evict GPU-only programs or inputs that free zero host
    /// RAM; instead, host spare memory (such as `tuner.noise`) is reclaimed
    /// under host pressure, and an un-fittable piece starves without touching
    /// GPU-only victims.
    #[test]
    fn discrete_gpu_host_pressure_does_not_evict_gpu_only_victims_and_reclaims_spare() {
        let clock = Fake::default();
        // Unit 0 holds GPU-only inputs and formed programs (0 host bytes).
        // Unit 1 needs 200 host bytes, fitting once the 200-byte host spare is
        // dropped. Unit 2 needs 500 host bytes, never fitting under the 300
        // host ceiling.
        let mut units = [
            Synthetic {
                inputs: 100,
                programs_held: 100,
                host: 0,
                ..Synthetic::new(0, &clock, 0.5, &[0.5])
            },
            Synthetic {
                inputs: 100,
                host: 200,
                ..Synthetic::new(1, &clock, 0.3, &[0.5])
            },
            Synthetic {
                inputs: 100,
                host: 500,
                ..Synthetic::new(2, &clock, 0.2, &[0.5])
            },
        ];
        MEMORY.with(|memory| {
            memory.set(Memory {
                ceiling: Some(1_000_000),
                host_ceiling: Some(300),
                host: 200,
                spare: 200,
                ..Memory::default()
            })
        });
        let (_, report) = run(&mut units, &clock, 600);
        let memory = MEMORY.with(Cell::take);
        assert_eq!((memory.dropped, memory.spare), (1, 0), "host spare reclaimed under host pressure");
        assert_eq!(units[0].given_up, 0, "GPU-only programs must not be evicted for host RAM");
        assert_eq!(units[0].built, 1, "GPU-only inputs must not be evicted for host RAM");
        assert_eq!((units[0].served, units[1].served), (0.5, 0.5));
        assert_eq!(units[2].built, 0, "unit exceeding host ceiling never ran");
        assert_eq!(
            report
                .refused
                .iter()
                .map(|refused| (refused.unit, refused.refusal))
                .collect::<Vec<_>>(),
            [(2, Refusal::Bytes)]
        );
    }

    /// Under the host's ceiling a piece starts when its bytes fit beside
    /// those in flight; past the ceiling nothing starts, a piece priced at
    /// nothing included, so what is held for nothing is returned first.
    #[test]
    fn nothing_starts_while_the_host_holds_more_than_its_ceiling() {
        assert!(HostRoom::Unbounded.admits(u64::MAX, u64::MAX));
        assert!(HostRoom::Free(300).admits(200, 100));
        assert!(!HostRoom::Free(300).admits(200, 101));
        assert!(HostRoom::Free(0).admits(0, 0));
        assert!(!HostRoom::Exceeded.admits(0, 0));
    }

    #[test]
    fn shared_store_rejects_a_piece_whose_separate_prices_each_fit() {
        let clock = Fake::default();
        let mut units = [Synthetic {
            inputs: 200,
            host: 200,
            ..Synthetic::new(0, &clock, 0.5, &[0.5])
        }];
        MEMORY.with(|memory| {
            memory.set(Memory {
                ceiling: Some(300),
                host_ceiling: Some(300),
                shared_host: true,
                ..Memory::default()
            })
        });
        let (_, report) = run(&mut units, &clock, 600);
        let memory = MEMORY.with(Cell::take);
        assert_eq!(units[0].built, 0);
        assert_eq!(memory.peak, 0);
        assert_eq!(report.refused[0].refusal, Refusal::Bytes);
    }

    /// A piece whose bytes have no observed price is admitted on nothing
    /// but the room as it is, so two such pieces are never in flight
    /// together: units of one piece each, none of whose pieces has been
    /// measured, compile one at a time, and all their work still runs. A piece measured to add 0 bytes prices them at 0, like any
    /// measure: once the units' discoveries are measured adding nothing
    /// beyond their inputs, their compiles overlap as priced ones do.
    #[test]
    fn a_piece_without_a_price_runs_with_no_other_such_piece_in_flight() {
        let clock = Fake::default();
        let overlap = |unobserved: bool, points: usize, challengers: usize| {
            let mut units = compiling(&clock, 3, challengers, 1.);
            for unit in &mut units {
                unit.unobserved = unobserved;
                unit.points = points;
            }
            // The setup: no piece of any unit measured, and without a
            // discovery each unit's first piece is its unobserved one.
            assert!(units.iter().all(|unit| unit.largest.is_none()));
            if points == 0 {
                assert!(units.iter().all(|unit| {
                    let work = unit.next().expect("a unit offers its challenger");
                    work.stage != Stage::Discovery
                        && work.footprint.unpriced == usize::from(unobserved)
                }));
            }
            MEMORY.with(|memory| {
                memory.set(Memory {
                    ceiling: Some(1_000_000),
                    ..Memory::default()
                })
            });
            let mut workers = Overlapping::new(&clock, usize::MAX);
            let (_, outcome) = allocate(
                &mut units,
                &mut Log::default(),
                &clock,
                &mut workers,
                clock.now() + SECOND * 600,
                Duration::ZERO,
                Duration::ZERO,
            );
            MEMORY.with(Cell::take);
            outcome.expect("no synthetic work fails");
            assert!(units.iter().all(|unit| unit.measured.len() == challengers));
            // What the units' pieces were measured to add: nothing.
            assert!(units.iter().all(|unit| unit.largest == Some(0)));
            workers.most
        };
        assert!(overlap(false, 1, 2) > 1, "priced pieces' compiles overlap");
        // No piece of the units measured: one compile at a time.
        assert_eq!(overlap(true, 0, 1), 1);
        // Their discoveries measured adding 0 bytes: a price, not none.
        assert!(overlap(true, 1, 2) > 1, "a measured 0 is a price");
    }

    /// A unit's other forms are measured before it refines any of them;
    /// across units only value decides: a refinement of a unit worth six
    /// times as much comes before a lesser unit's forms.
    #[test]
    fn a_units_forms_precede_its_refinements_and_value_orders_units() {
        let clock = Fake::default();
        let mut units = [0.1, 0.6, 0.3]
            .into_iter()
            .enumerate()
            .map(|(name, share)| Synthetic {
                forms: 2,
                ..Synthetic::new(name, &clock, share, &[1.; 6])
            })
            .collect::<Vec<_>>();
        let (log, _) = run(&mut units, &clock, 600);
        let log = stages(&log);
        let measured = log
            .iter()
            .filter(|(_, stage)| matches!(stage, Stage::Form | Stage::Measure))
            .copied()
            .collect::<Vec<_>>();
        for unit in 0..3 {
            let own = measured
                .iter()
                .filter(|(owner, _)| *owner == unit)
                .map(|(_, stage)| *stage)
                .collect::<Vec<_>>();
            assert_eq!(own[..2], [Stage::Form, Stage::Form], "{measured:?}");
            assert!(own[2..].iter().all(|stage| *stage == Stage::Measure));
        }
        let first =
            |wanted: (usize, Stage)| measured.iter().position(|step| *step == wanted).unwrap();
        assert!(
            first((1, Stage::Measure)) < first((0, Stage::Form)),
            "{measured:?}"
        );
    }

    /// A mix of units as a load has them: four whose launches are formed
    /// separately, one short compile a piece, and holding nearly all of
    /// step time; and one of a few percent whose programs are formed whole,
    /// a compile eight times its measurement for every piece (on CUDA two
    /// such units once spent most of a budget compiling on the device's
    /// thread while most units stopped at their defaults). Its compiles run
    /// ahead on a worker like any other, so they take none of the device's
    /// time; every unit's own forms are measured before it refines one, the
    /// units worth more first; and the device is given to the lesser unit
    /// for its measurements alone.
    #[test]
    fn a_low_share_units_long_compiles_do_not_crowd_out_other_units_forms() {
        let clock = Fake::default();
        let whole = Synthetic {
            compile: SECOND * 8,
            forms: 2,
            ..Synthetic::new(0, &clock, 0.03, &[1.; 8])
        };
        let mut units = std::iter::once(whole)
            .chain((1..=4).map(|name| Synthetic {
                compile: SECOND,
                forms: 2,
                ..Synthetic::new(name, &clock, 0.2425, &[1.; 4])
            }))
            .collect::<Vec<_>>();
        let budget = 40;
        let (log, report) = run(&mut units, &clock, budget);
        assert_eq!(report.overrun(), Duration::ZERO);
        // Every unit's other forms were measured, and every unit worth
        // more refined its forms too: none stopped at its defaults.
        assert!(units.iter().all(|unit| unit.measured.len() >= unit.forms));
        assert!(units[1..].iter().all(|unit| unit.measured.len() == 4));
        // No unit's refinement was admitted before its own forms were.
        for unit in 0..units.len() {
            let began = |stage: Stage| {
                report
                    .admitted
                    .iter()
                    .filter(move |admitted| admitted.unit == unit && admitted.stage == stage)
                    .map(|admitted| admitted.began)
            };
            assert!(began(Stage::Form).max() <= began(Stage::Measure).min());
        }
        // Of the forms, the units worth more were measured first.
        let pieces = stages(&log)
            .into_iter()
            .filter(|(_, stage)| matches!(stage, Stage::Form | Stage::Measure))
            .collect::<Vec<_>>();
        let first_of_whole = pieces
            .iter()
            .position(|(unit, _)| *unit == 0)
            .expect("the lesser unit's form was measured");
        assert!(
            (1..=4).all(|unit| pieces[..first_of_whole]
                .iter()
                .any(|(earlier, _)| *earlier == unit)),
            "{pieces:?}"
        );
        // Every piece of the lesser unit compiled ahead for the eight
        // seconds it was quoted and held the device for its one second of
        // measurement: its compiles cost the device nothing.
        let lesser = report
            .admitted
            .iter()
            .filter(|admitted| admitted.unit == 0 && admitted.stage != Stage::Discovery)
            .collect::<Vec<_>>();
        assert!(lesser.len() >= 2);
        for admitted in &lesser {
            assert_eq!(admitted.formed, Some(SECOND * 8));
            assert_eq!(admitted.actual, SECOND);
        }
        // What the device did is every piece's own time, compiles
        // excluded: the 5 discoveries, 16 measurements of the units worth
        // more, and the lesser unit's.
        let device = report
            .admitted
            .iter()
            .fold(Duration::ZERO, |sum, admitted| sum + admitted.actual);
        assert_eq!(device, SECOND * (5 + 16 + lesser.len() as u32));
    }

    /// What a build holds says nothing of an operation's bytes: a unit
    /// whose first challengers' bytes are not yet observed starts them
    /// beside a unit that made a large build, where holding each of its
    /// unobserved operations to that build would refuse it for the load.
    /// Nor is a unit's own unobserved operation held to its own build: its
    /// inputs stay resident and are counted in what is held, and the
    /// operation is held to what the unit's operations added beyond them.
    #[test]
    fn an_unobserved_piece_is_held_to_its_units_operations_not_to_a_build() {
        let clock = Fake::default();
        let mut units = [
            // A large build, whose discovery's operations keep 100 beyond
            // it: 600 more on its 700 would never fit 1000.
            Synthetic {
                inputs: 600,
                kept: 100,
                unobserved: true,
                ..Synthetic::new(0, &clock, 0.1, &[1.; 3])
            },
            Synthetic {
                inputs: 50,
                unobserved: true,
                ..Synthetic::new(1, &clock, 0.9, &[0.5, 1., 1.])
            },
        ];
        let (memory, report) = bounded(&mut units, &clock, 60, 1000);
        assert!(memory.peak <= 1000);
        assert_eq!(units[1].measured.len(), 3, "{:?}", report.refused);
        assert_eq!(units[1].served, 0.5);
        // Nothing was given up for it: both units' inputs were built once.
        assert_eq!((units[0].built, units[1].built), (1, 1));
        // The large unit's unobserved pieces are held to its discovery's
        // 100 beyond its 600 of inputs, which fit the 250 free beside both
        // units' work: it is measured whole, and nothing is refused.
        assert_eq!(units[0].measured.len(), 3, "{:?}", report.refused);
        assert!(report.refused.is_empty(), "{:?}", report.refused);
    }

    /// Each unit whose work changed its record owes one publication when
    /// the allocator stops. The publications are priced and work is
    /// admitted only so that they fit: the allocator stops with them
    /// settled inside the budget, where pieces admitted on their own price
    /// alone would leave them to run past it.
    #[test]
    fn publications_owed_at_the_stop_fit_the_budget_by_planning() {
        let clock = Fake::default();
        let unit = |name: usize, clock: &Fake, challengers: usize| Synthetic {
            publication: SECOND * 2,
            ..Synthetic::new(name, clock, 0.5, &vec![1.; challengers])
        };
        let mut units = [
            unit(0, &clock, 100),
            unit(1, &clock, 100),
            unit(2, &clock, 0),
        ];
        // The third unit has no points to discover and no work at all.
        units[2].points = 0;
        let (log, report) = run(&mut units, &clock, 20);
        // Two discoveries, each leaving 2 s owed; then pieces of 1 s while
        // 4 s stay for the two publications: 16 s of work, 4 s of settling.
        assert_eq!(log.len(), 16);
        assert_eq!(report.settling, SECOND * 4);
        assert_eq!(report.ended, SECOND * 20);
        assert_eq!(
            (report.unused(), report.overrun()),
            (Duration::ZERO, Duration::ZERO)
        );
        // Each unit that worked was published once; the one that did not
        // owed nothing.
        assert_eq!(units.each_ref().map(|unit| unit.published), [1, 1, 0]);
        assert!(units.iter().all(|unit| !unit.changed));
        // A budget that holds one unit's discovery and its publication but
        // not the other's too starts one unit only.
        let clock = Fake::default();
        let mut units = [unit(0, &clock, 0), unit(1, &clock, 0)];
        let (log, report) = run(&mut units, &clock, 5);
        assert_eq!(stages(&log), [(0, Stage::Discovery)]);
        assert_eq!(
            (report.ended, report.overrun()),
            (SECOND * 3, Duration::ZERO)
        );
        assert_eq!(report.refused.len(), 1);
    }

    /// A unit whose next piece, with its own inputs, needs more than the
    /// ceiling is refused for the load: it gives its inputs up at once, so
    /// the next unit's inputs are never resident beside them.
    #[test]
    fn a_unit_refused_for_bytes_for_the_load_holds_nothing() {
        let clock = Fake::default();
        let mut units = [
            // Its challenger's compile leaves 600 held: on top of its 600
            // of inputs that never fits 1000.
            Synthetic {
                inputs: 600,
                residue: 600,
                ..Synthetic::new(0, &clock, 0.5, &[1.; 3])
            },
            Synthetic {
                inputs: 50,
                ..Synthetic::new(1, &clock, 0.4, &[1.; 3])
            },
            Synthetic {
                inputs: 300,
                ..Synthetic::new(2, &clock, 0.1, &[1.; 3])
            },
        ];
        let (memory, report) = bounded(&mut units, &clock, 60, 1000);
        assert!(units[0].measured.is_empty());
        assert_eq!(units[0].built, 1);
        assert_eq!(
            report
                .refused
                .iter()
                .map(|refused| (refused.unit, refused.refusal))
                .collect::<Vec<_>>(),
            [(0, Refusal::Bytes)]
        );
        // Its refusal is known when its discovery ends: no other unit's
        // inputs were ever held beside its 600.
        assert_eq!(memory.peak, 600);
        assert_eq!(memory.held, 0);
        assert!(units.iter().skip(1).all(|unit| unit.measured.len() == 3));
        // It was told, so its record states the room stopped it; the units
        // that ran out of work were not.
        assert_eq!(units.each_ref().map(|unit| unit.refused), [true, false, false]);
    }

    /// A unit refused for bytes that another unit's kept work holds keeps
    /// its inputs while that could change, and holds none when the
    /// allocator stops.
    #[test]
    fn a_unit_refused_for_bytes_holds_nothing_when_the_allocator_stops() {
        let clock = Fake::default();
        let mut units = [
            Synthetic {
                kept: 300,
                ..Synthetic::new(0, &clock, 0.5, &[])
            },
            // 400 of inputs and the 400 its challenger's compile leaves
            // fit the ceiling, but not beside the other unit's 300.
            Synthetic {
                inputs: 400,
                residue: 400,
                ..Synthetic::new(1, &clock, 0.5, &[1.; 3])
            },
        ];
        let (memory, report) = bounded(&mut units, &clock, 60, 1000);
        assert!(units[1].measured.is_empty());
        assert_eq!(
            report
                .refused
                .iter()
                .map(|refused| (refused.unit, refused.refusal))
                .collect::<Vec<_>>(),
            [(1, Refusal::Bytes)]
        );
        assert!(!units[1].resident);
        assert_eq!(memory.held, 300, "only what is not inputs stays held");
    }

    /// A unit whose remaining work no longer fits the budget gives its
    /// inputs up at once, not when the load's tuning ends.
    #[test]
    fn a_unit_with_no_work_that_can_start_holds_no_inputs() {
        let clock = Fake::default();
        let mut units = [
            // Its challengers take longer than what is left after its
            // discovery.
            Synthetic {
                inputs: 100,
                measurement: SECOND * 30,
                ..Synthetic::new(0, &clock, 0.5, &[1.; 4])
            },
            Synthetic {
                inputs: 100,
                ..Synthetic::new(1, &clock, 0.5, &[1.; 4])
            },
        ];
        let (memory, _) = bounded(&mut units, &clock, 20, 1000);
        assert!(units[0].measured.is_empty());
        assert_eq!(units[0].built, 1);
        // The two were never resident together past the first's discovery:
        // it gave its inputs up before the second unit's work held more.
        assert_eq!(memory.peak, 100);
        assert_eq!(units[1].measured.len(), 4);
    }

    /// A DeepSeek load on Metal (be06f1), in tens of megabytes: under a
    /// ceiling of 35.12 GB, routed_gate_up's discovery builds 19.25 GB of
    /// inputs and its operations add 2.41 GB beyond them, while down,
    /// readout_head and attention_prefill keep 7.27, 1.32 and 0.61 GB.
    /// routed_experts' discovery then needs 24.40 GB: 0.89 GB more than the
    /// 23.51 GB free with gate_up's inputs given up. It can never start, so
    /// it leaves the work and the objective, told it was refused for its
    /// bytes, and the others' search goes on. gate_up's first challengers,
    /// whose bytes it has not observed, are held to the 2.41 GB its
    /// operations added beyond its resident inputs, not to its 19.25 GB
    /// build again.
    #[test]
    fn a_unit_discovery_cannot_fit_leaves_and_the_others_search_on() {
        let clock = Fake::default();
        let unit = |name, share| Synthetic::new(name, &clock, share, &[1.; 3]);
        let mut units = [
            Synthetic {
                inputs: 1925,
                kept: 241,
                unobserved: true,
                ..unit(0, 0.4)
            },
            Synthetic {
                kept: 727,
                ..unit(1, 0.2)
            },
            Synthetic {
                kept: 132,
                ..unit(2, 0.1)
            },
            Synthetic {
                kept: 61,
                ..unit(3, 0.1)
            },
            Synthetic {
                inputs: 2440,
                ..unit(4, 0.05)
            },
        ];
        let (memory, report) = bounded(&mut units, &clock, 600, 3512);
        assert!(memory.peak <= 3512, "{} held over 3512", memory.peak);
        assert_eq!(
            units[0].measured.len(),
            3,
            "gate_up's unpriced first piece is held to the 241 its operations \
             added beyond its 1925 of resident inputs, which fit the 426 \
             free; held to its build again, 1925 + 1925 = 3850 passes 3512: \
             {:?}",
            report.refused
        );
        assert!(
            units[1..4].iter().all(|unit| unit.measured.len() == 3),
            "down, readout_head and attention_prefill search on once \
             routed_experts' 2440 leaves, lacking 89 of the 2351 free with \
             gate_up's 1925 given up: {:?}",
            report.refused
        );
        assert_eq!(
            (units[4].discovered, units[4].built),
            (0, 0),
            "routed_experts' 2440 never fits the 3512 beside the 1161 the \
             others keep"
        );
        assert_eq!(
            report
                .refused
                .iter()
                .map(|refused| (refused.unit, refused.stage, refused.refusal))
                .collect::<Vec<_>>(),
            [(4, Stage::Discovery, Refusal::Bytes)]
        );
        assert_eq!(
            units.each_ref().map(|unit| unit.refused),
            [false, false, false, false, true],
            "routed_experts alone was stopped by the room, and was told"
        );
    }

    /// What the load holds spare (the tuner's pool of activation noise,
    /// built again when next needed) is one more entry in the account: it
    /// stays while the freed memory reclaimed or the units' give-ups make
    /// the room a piece needs, and is dropped only when they fall short and
    /// it makes up the rest, the piece then running where it was refused.
    #[test]
    fn what_the_load_holds_spare_is_dropped_only_when_nothing_else_makes_room() {
        let clock = Fake::default();
        // Two units of 300 of inputs each under a ceiling of `ceiling`,
        // beside 200 held spare.
        let load = |ceiling: u64| {
            let mut units = [
                Synthetic {
                    inputs: 300,
                    ..Synthetic::new(0, &clock, 0.5, &[1.; 2])
                },
                Synthetic {
                    inputs: 300,
                    ..Synthetic::new(1, &clock, 0.5, &[1.; 2])
                },
            ];
            MEMORY.with(|memory| {
                memory.set(Memory {
                    ceiling: Some(ceiling),
                    held: 200,
                    spare: 200,
                    ..Memory::default()
                })
            });
            // The setup: each unit's discovery builds its 300 of inputs.
            assert!(units.iter().all(|unit| {
                let work = unit.next().expect("a unit offers its discovery");
                work.stage == Stage::Discovery
                    && work.footprint == seismic::Footprint { priced: 300, unpriced: 0 }
            }));
            let (_, report) = run(&mut units, &clock, 60);
            let memory = MEMORY.with(Cell::take);
            (units, memory, report)
        };
        // Both units fit beside it: it stays.
        let (units, memory, report) = load(800);
        assert!(units.iter().all(|unit| unit.measured.len() == 2));
        assert_eq!((memory.dropped, memory.spare), (0, 200));
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        assert!(
            units.iter().all(|unit| unit.built == 1),
            "nothing was given up for room"
        );
        // One unit fits beside it at a time: the other's give-ups make the
        // room, and it stays.
        let (units, memory, report) = load(500);
        assert!(units.iter().all(|unit| unit.measured.len() == 2));
        assert!(
            units.iter().any(|unit| unit.built > 1),
            "the units' give-ups made the room"
        );
        assert_eq!((memory.dropped, memory.spare), (0, 200));
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        assert!(memory.peak <= 500, "{} held over 500", memory.peak);
        // No unit fits beside it: it is dropped once, and both are tuned.
        let (units, memory, report) = load(400);
        assert!(
            units.iter().all(|unit| unit.measured.len() == 2),
            "{:?}",
            report.refused
        );
        assert_eq!((memory.dropped, memory.spare), (1, 0));
        assert!(memory.peak <= 400, "{} held over 400", memory.peak);
    }

    /// What giving up returns is one account: be06f1 on Metal, in tens of
    /// megabytes. routed_gate_up's and routed_down's inputs are the expert
    /// weights, 19.25 and 7.27 GB, which routed_experts' resident first
    /// point binds too; readout_head_rows binds the 1.32 GB head weight
    /// readout_selected_rows binds beside its own 0.09 GB, and
    /// attention_prefill holds 0.61 GB of its own. routed_experts' second
    /// point needs 4.83 GB with 3.94 free under 35.12. Given up, gate_up
    /// and down return nothing while routed_experts binds their weights;
    /// holding each to what building it added, the allocator gave them up
    /// first and the device's charges did not fall. It gives up the
    /// readouts instead, each returning what it was said to, and the point
    /// fits.
    #[test]
    fn giving_inputs_up_returns_what_the_account_says() {
        let clock = Fake::default();
        SHARED.with(|shared| {
            *shared.borrow_mut() = BTreeMap::from([(0, (1925, 0)), (1, (727, 0)), (2, (132, 0))]);
        });
        let unit = |name, share, shared: &[usize]| Synthetic {
            shared: shared.to_vec(),
            ..Synthetic::new(name, &clock, share, &[1.; 50])
        };
        let mut units = [
            unit(0, 0.3, &[0]),
            unit(1, 0.2, &[1]),
            unit(2, 0.1, &[2]),
            Synthetic {
                inputs: 9,
                ..unit(3, 0.1, &[2])
            },
            Synthetic {
                inputs: 61,
                ..unit(4, 0.1, &[])
            },
            Synthetic {
                inputs: 264,
                later: 483,
                points: 2,
                ..unit(5, 0.05, &[0, 1])
            },
        ];
        let (memory, report) = bounded(&mut units, &clock, 600, 3512);
        SHARED.with(|shared| shared.borrow_mut().clear());
        assert!(memory.peak <= 3512, "{} held over 3512", memory.peak);
        assert_eq!(units[5].discovered, 2, "{:?}", report.refused);
        let second = report
            .admitted
            .iter()
            .filter(|admitted| admitted.unit == 5 && admitted.stage == Stage::Discovery)
            .nth(1)
            .expect("routed_experts' second point was discovered")
            .began;
        let released = report
            .released
            .iter()
            .filter(|released| released.began <= second)
            .map(|released| {
                (
                    released.unit,
                    released.claimed,
                    released.free.map(|(before, after)| after - before),
                )
            })
            .collect::<Vec<_>>();
        assert_eq!(
            released,
            [(3, 9, Some(9)), (2, 132, Some(132))],
            "with 394 free of the 483 the point needs: readout_selected's own \
             9, then the 132 head weight readout_head then binds alone; \
             gate_up's 1925 and down's 727 return nothing while \
             routed_experts binds them, and are kept"
        );
    }

    /// A load capped to the room its tuning needs still tunes in full:
    /// under a ceiling host RAM shares with the device, every unit's
    /// discovery is admitted, each unit's inputs are built once and none is
    /// given up. routed_experts binds the expert weights routed_gate_up and
    /// routed_down built, and its pieces' host bytes are priced once, in
    /// their footprint: a DeepSeek V4.1 load on Metal priced its second
    /// discovery point's 4.2 MB with its first point's 4.9 GB of host
    /// growth again, refused it under 3.8 GB free, and every other unit
    /// gave its inputs up for it, the expert weights among them.
    #[test]
    fn a_capped_load_admits_every_discovery_with_host_bytes_counted_once() {
        let clock = Fake::default();
        SHARED.with(|shared| {
            *shared.borrow_mut() = BTreeMap::from([(0, (1925, 0)), (1, (727, 0))]);
        });
        let unit = |name, share, shared: &[usize]| Synthetic {
            shared: shared.to_vec(),
            ..Synthetic::new(name, &clock, share, &[1.])
        };
        let mut units = [
            Synthetic {
                host: 40,
                ..unit(0, 0.3, &[0])
            },
            Synthetic {
                host: 20,
                ..unit(1, 0.2, &[1])
            },
            Synthetic {
                inputs: 61,
                host: 30,
                ..unit(2, 0.1, &[])
            },
            Synthetic {
                inputs: 250,
                host: 240,
                later: 4,
                points: 6,
                ..unit(3, 0.4, &[0, 1])
            },
        ];
        // The cap: what every unit's inputs and host bytes take together,
        // the expert weights once, and nothing more.
        let ceiling = 1925 + 727 + 61 + 250 + 5 * 4 + 40 + 20 + 30 + 240;
        MEMORY.with(|memory| {
            memory.set(Memory {
                ceiling: Some(ceiling),
                shared_host: true,
                ..Memory::default()
            })
        });
        let (_, report) = run(&mut units, &clock, 600);
        let memory = MEMORY.with(Cell::take);
        SHARED.with(|shared| shared.borrow_mut().clear());
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        assert_eq!(units[3].discovered, 6, "routed_experts discovered every point");
        assert!(
            units.iter().all(|unit| unit.measured.len() == 1),
            "every unit was tuned"
        );
        assert!(
            units.iter().all(|unit| unit.built == 1 && unit.given_up == 0),
            "each unit built its inputs once and gave nothing up for another's piece"
        );
        assert!(
            memory.peak + memory.host_peak <= ceiling,
            "{} and {} held over {ceiling}",
            memory.peak,
            memory.host_peak
        );
    }

    /// Before a give-up is observed, the ending holds giving inputs up
    /// at the bytes it frees, at the machine's rate of freeing memory: a
    /// DeepSeek V4.1 load on GB10 held 33 s of builds back for give-ups
    /// that take milliseconds and stopped with 15.5 s of 60 unused. Three
    /// units whose inputs took 10 s each to build: with their builds as the
    /// bound, 30 s stand against the 17 s left once they are discovered and
    /// nothing more starts; priced by the 3 kB they free at 1 MB/s, every
    /// unit is tuned, and no unit gives up inputs to learn what that costs.
    #[test]
    fn an_unobserved_give_up_is_priced_by_the_bytes_it_frees() {
        let tune = |release_rate: Option<f64>| {
            let clock = Fake::default();
            let mut units = (0..3)
                .map(|name| Synthetic {
                    inputs: 1000,
                    rebuild: SECOND * 19,
                    ..Synthetic::new(name, &clock, 0.3, &[0.5])
                })
                .collect::<Vec<_>>();
            MEMORY.with(|memory| {
                memory.set(Memory {
                    release_rate,
                    ..Memory::default()
                })
            });
            let (_, report) = run(&mut units, &clock, 20);
            MEMORY.with(Cell::take);
            (units, report)
        };
        let (units, report) = tune(None);
        assert!(!report.refused.is_empty(), "the builds as the bound leave nothing to start");
        assert!(units.iter().all(|unit| unit.served == 1.));
        let (units, report) = tune(Some(1e6));
        assert!(report.refused.is_empty(), "{:?}", report.refused);
        assert!(units.iter().all(|unit| unit.served == 0.5), "every unit was tuned");
        assert!(units.iter().all(|unit| unit.built == 1), "no inputs given up to learn a price");
        assert!(report.ended <= SECOND * 20);
    }

    /// A unit stopped by the room, not by the budget, is told so, and what
    /// it can never do holds nothing of the others back: a prerequisite
    /// whose lead's conversion needs 300 beyond the 800 its work holds
    /// under a ceiling of 1000, with nothing another unit could give up,
    /// leaves the work told it was refused for its bytes. Its dependant,
    /// whose own work fits, no longer waits on that conversion until the
    /// allocator stops: it is tuned, and is not told.
    #[test]
    fn a_unit_stopped_by_the_room_says_so_and_its_dependants_go_on() {
        let clock = Fake::default();
        let mut units = [
            // 500 of inputs, and its challenger's compile leaves 300 held:
            // its conversion is held to those 300, with 200 free.
            Synthetic {
                inputs: 500,
                residue: 300,
                unobserved: true,
                ..Synthetic::new(0, &clock, 0.9, &[0.5])
            },
            Synthetic {
                prerequisites: vec![0],
                ..Synthetic::new(1, &clock, 0.1, &[0.5])
            },
        ];
        let (memory, report) = bounded(&mut units, &clock, 60, 1000);
        assert!(memory.peak <= 1000, "{} held over 1000", memory.peak);
        assert_eq!(
            (units[0].measured.as_slice(), units[0].served),
            ([0.5].as_slice(), 1.),
            "the prerequisite's lead was measured and never converted"
        );
        assert_eq!(
            report
                .refused
                .iter()
                .map(|refused| (refused.unit, refused.stage, refused.refusal))
                .collect::<Vec<_>>(),
            [(0, Stage::Promote, Refusal::Bytes)]
        );
        assert_eq!(
            units[1].served, 0.5,
            "the dependant was tuned once the prerequisite left: {:?}",
            report.refused
        );
        assert_eq!(
            units.each_ref().map(|unit| unit.refused),
            [true, false],
            "the unit the room stopped was told, the one tuned was not"
        );
    }

    /// Units with higher unified `share` complete baseline discovery ahead
    /// of lower-share units, matching virtual finish time.
    #[test]
    fn higher_share_units_discover_first() {
        let clock = Fake::default();
        let mut units = [
            Synthetic {
                points: 2,
                ..Synthetic::new(0, &clock, 0.05, &[0.8])
            },
            Synthetic {
                points: 2,
                ..Synthetic::new(1, &clock, 0.70, &[0.8])
            },
            Synthetic {
                points: 2,
                ..Synthetic::new(2, &clock, 0.25, &[0.8])
            },
        ];
        let (log, _) = run(&mut units, &clock, 60);
        let discoveries = stages(&log)
            .into_iter()
            .filter(|(_, stage)| *stage == Stage::Discovery)
            .map(|(unit, _)| unit)
            .collect::<Vec<_>>();
        // Unit 1 (share 0.70) finishes both points first, then unit 2 (0.25),
        // then unit 0 (0.05).
        assert_eq!(discoveries, [1, 1, 2, 2, 0, 0]);
    }

    /// Without an irreversible discovery cutoff, high-share units discover and
    /// advance directly to tuning (`Stage::Form` / `Stage::Measure` /
    /// `Stage::Promote`), while lower-share units are never prematurely
    /// departed at 1/3 budget and still discover with remaining budget once
    /// higher-share units complete.
    #[test]
    fn unified_allocator_tunes_high_share_without_departing_low_share_at_cutoff() {
        let clock = Fake::default();
        // 15 units each taking 2 s to discover. Units 0..5 have high share
        // (0.18 each) and 2 challengers; units 5..15 have low share (0.01 each).
        // Under the unified allocator, units 0..5 discover, form, measure, and
        // promote first, and remaining budget still discovers low-share units
        // instead of murdering them at t = 1/3 budget.
        let mut units = (0..15)
            .map(|name| Synthetic {
                discovery: SECOND * 2,
                forms: 1,
                ..Synthetic::new(name, &clock, if name < 5 { 0.18 } else { 0.01 }, &[0.5, 0.4])
            })
            .collect::<Vec<_>>();
        let (log, report) = run(&mut units, &clock, 45);
        let log = stages(&log);
        for unit in 0..5 {
            assert_eq!(units[unit].discovered, 1, "high-share unit {unit} discovered");
            assert!(
                units[unit].refreshed > 0,
                "high-share unit {unit} received U::refresh"
            );
            assert!(
                units[unit].served < 1.0,
                "high-share unit {unit} promoted a faster challenger"
            );
        }
        assert!(
            log.iter().any(|(_, stage)| *stage == Stage::Form),
            "discovered units advanced to Stage::Form: {log:?}"
        );
        assert!(
            log.iter().any(|(_, stage)| *stage == Stage::Measure),
            "discovered units advanced to Stage::Measure: {log:?}"
        );
        assert!(
            log.iter().any(|(_, stage)| *stage == Stage::Promote),
            "discovered units advanced to Stage::Promote: {log:?}"
        );
        // Low-share units were NOT murdered at 1/3 budget: some discovered
        // with the remaining budget after high-share units finished.
        let low_discovered = (5..15).filter(|&u| units[u].discovered == 1).count();
        assert!(
            low_discovered > 0,
            "low-share units must not be departed at 1/3 budget while budget remains: {log:?}"
        );
        assert!(
            report.unused() <= SECOND * 2,
            "budget should be used instead of leaving unused gap: unused={:?}",
            report.unused()
        );
    }

    /// O(N) `compute_owed` matches the original O(N^2) sum across flying,
    /// non-flying, and saturating cases.
    #[test]
    fn owed_linear_matches_quadratic_formula() {
        let clock = Fake::default();
        let units = [
            Synthetic {
                publication: Duration::from_millis(100),
                changed: true,
                ..Synthetic::new(0, &clock, 0.4, &[])
            },
            Synthetic {
                publication: Duration::from_millis(250),
                changed: false,
                ..Synthetic::new(1, &clock, 0.3, &[])
            },
            Synthetic {
                publication: Duration::from_millis(400),
                changed: false,
                ..Synthetic::new(2, &clock, 0.2, &[])
            },
            Synthetic {
                publication: Duration::MAX,
                changed: true,
                ..Synthetic::new(3, &clock, 0.1, &[])
            },
        ];
        let ending = [
            Duration::from_millis(10),
            Duration::from_millis(20),
            Duration::from_millis(30),
            Duration::from_millis(40),
        ];
        let longest = SECOND;
        for flying_mask in 0..(1usize << units.len()) {
            let flying = |u: usize| (flying_mask & (1 << u)) != 0;
            // Test both non-saturating (units[0..3]) and saturating (units[0..4]).
            for len in [3usize, 4usize] {
                let slice = &units[..len];
                let end = &ending[..len];
                let expected: Vec<Duration> = (0..len)
                    .map(|working| {
                        slice
                            .iter()
                            .enumerate()
                            .fold(end[working], |sum, (unit, offered)| {
                                sum.saturating_add(forecast(
                                    &offered.owed(unit == working || flying(unit)),
                                    longest,
                                ))
                            })
                    })
                    .collect();
                let actual = compute_owed(slice, end, flying, longest);
                assert_eq!(
                    actual, expected,
                    "mismatch for len={len}, flying_mask={flying_mask:#b}"
                );
            }
        }
    }

    /// Decode units (3x objective share from workload.rs) complete discovery
    /// and enter Stage::Measure ahead of heavy prefill units.
    #[test]
    fn decode_units_schedule_ahead_of_heavy_prefill_units() {
        let clock = Fake::default();
        let mut units = [
            // Unit 0: heavy prefill unit (lower share).
            Synthetic {
                points: 3,
                ..Synthetic::new(0, &clock, 0.25, &[0.8])
            },
            // Units 1, 2: decode-hot units (higher objective share).
            Synthetic {
                points: 2,
                ..Synthetic::new(1, &clock, 0.375, &[0.8])
            },
            Synthetic {
                points: 2,
                ..Synthetic::new(2, &clock, 0.375, &[0.8])
            },
        ];
        let (log, _) = run(&mut units, &clock, 30);
        let stage_log = stages(&log);
        // Decode units (1, 2) start discovery first, complete discovery before
        // heavy prefill unit (0) completes discovery, and enter Stage::Measure
        // before heavy prefill.
        assert_eq!(
            &stage_log[..2],
            &[(1, Stage::Discovery), (2, Stage::Discovery)],
            "decode units (1, 2) must start discovery ahead of heavy prefill unit (0): {stage_log:?}"
        );
        let prefill_done = stage_log
            .iter()
            .rposition(|&(u, s)| u == 0 && s == Stage::Discovery)
            .expect("prefill completed discovery");
        for decode in [1, 2] {
            let decode_done = stage_log
                .iter()
                .rposition(|&(u, s)| u == decode && s == Stage::Discovery)
                .expect("decode completed discovery");
            assert!(
                decode_done < prefill_done,
                "decode unit {decode} must complete discovery before heavy prefill unit 0: {stage_log:?}"
            );
        }
        let first_measure = stage_log
            .iter()
            .find(|(_, stage)| *stage == Stage::Measure)
            .map(|(unit, _)| *unit);
        assert!(
            matches!(first_measure, Some(1 | 2)),
            "a decode unit must enter Stage::Measure before heavy prefill: {stage_log:?}"
        );
    }

    /// When a piece fails during `perform`, `allocate` aborts without calling
    /// `settle` on unsearched units (so aborted loads never poison the cache
    /// with permanent defaults), while still releasing any resident inputs.
    #[test]
    fn aborted_allocation_does_not_settle_unsearched_units() {
        let clock = Fake::default();
        let mut units = [
            Synthetic {
                changed: true,
                inputs: 1024,
                fail_perform: Some("capacity refused".into()),
                ..Synthetic::new(0, &clock, 0.5, &[0.8])
            },
            Synthetic {
                changed: true,
                inputs: 1024,
                resident: true,
                ..Synthetic::new(1, &clock, 0.5, &[0.8])
            },
        ];
        MEMORY.with(|memory| {
            let mut now = memory.get();
            now.held = 1024;
            memory.set(now);
        });
        let mut log = Log::default();
        let mut workers = Overlapping::new(&clock, 1);
        let (_, outcome) = allocate(
            &mut units,
            &mut log,
            &clock,
            &mut workers,
            SECOND * 30,
            Duration::ZERO,
            Duration::ZERO,
        );
        assert_eq!(outcome, Err("capacity refused".to_string()));
        assert_eq!(units[0].published, 0, "failing unit must not settle on abort");
        assert_eq!(units[1].published, 0, "unsearched peer must not settle on abort");
        assert!(!units[1].resident, "resident inputs are still released on abort");
    }

    /// Heavy units whose pieces exceed their proportional share of the search
    /// budget yield to under-budget decode peers instead of burning 35%+ of
    /// the budget while peers sit on canonical defaults; once peers finish,
    /// over-allowance units still consume the remaining budget.
    #[test]
    fn proportional_search_allowance_prevents_heavy_units_starving_decode_peers() {
        let clock = Fake::default();
        // 2 heavy units (share 0.20 each, 4s pieces -> virtual finish 20, 40,
        // 60) beside 10 decode units (share 0.06 each, 4s pieces -> virtual
        // finish 66.7) in a 60s budget.
        // Discovery takes 12s -> search_budget = 48s.
        // Without proportional allowance, each heavy unit would run 3 pieces
        // (12s each, 24s total) before any decode unit gets its first piece
        // (60 < 66.7). With allowance = 0.20 * 48 = 9.6s, each heavy unit
        // yields after 2 pieces (8s; 3rd piece 12s > 9.6s) so decode peers
        // run ahead of any 3rd heavy piece.
        let mut units = Vec::new();
        for name in 0..2 {
            units.push(Synthetic {
                discovery: SECOND,
                measurement: SECOND * 4,
                ..Synthetic::new(name, &clock, 0.20, &[1.; 6])
            });
        }
        for name in 2..12 {
            units.push(Synthetic {
                discovery: SECOND,
                measurement: SECOND * 4,
                ..Synthetic::new(name, &clock, 0.06, &[1.; 2])
            });
        }
        let (_, report) = run(&mut units, &clock, 60);
        let measures: Vec<usize> = report
            .admitted
            .iter()
            .filter(|a| a.stage == Stage::Measure)
            .map(|a| a.unit)
            .collect();
        // Neither heavy unit ran a 3rd piece before decode peers started.
        let first_decode = measures
            .iter()
            .position(|&unit| unit >= 2)
            .expect("decode peers must be measured");
        assert!(
            first_decode <= 4,
            "heavy units must yield after hitting proportional allowance (2 pieces each), got first decode at index {first_decode}: {measures:?}"
        );
        // Most decode peers got measured instead of starved behind heavy units.
        let decode_measured = units[2..].iter().filter(|u| !u.measured.is_empty()).count();
        assert!(
            decode_measured >= 8,
            "decode peers must not be starved by heavy units: {decode_measured}/10 measured, {measures:?}"
        );
    }

    /// A slow multi-point unit in `Stage::Discovery` yields once past its
    /// proportional allowance so fast decode units complete discovery and tune.
    #[test]
    fn proportional_discovery_allowance_prevents_slow_unit_starving_discovery() {
        let clock = Fake::default();
        // 60s budget.
        // Unit 0: slow 6-point unit (4s/point = 24s total) with share 0.25
        // (allowance 15s). Units 1..6: fast 1-point decode units (1s/point)
        // with share 0.15 each (allowance 9s).
        let mut units = vec![Synthetic {
            discovery: SECOND * 4,
            points: 6,
            ..Synthetic::new(0, &clock, 0.25, &[0.9])
        }];
        for name in 1..6 {
            units.push(Synthetic {
                discovery: SECOND,
                points: 1,
                ..Synthetic::new(name, &clock, 0.15, &[0.7])
            });
        }
        let (_, _) = run(&mut units, &clock, 60);
        for unit in 1..6 {
            assert_eq!(
                units[unit].discovered, 1,
                "decode unit {unit} must finish discovery"
            );
            assert!(
                !units[unit].measured.is_empty(),
                "decode unit {unit} must be tuned after discovery"
            );
        }
    }

    /// Deterministic replay of DGX Spark `25a162` (cold cache, 60s budget):
    /// slow-compile decode `project_segments` + `routed_gate_up`, high-value
    /// prefill `routed_experts M=1025..` & `project_segments M=65..`, and tiny
    /// `0.11%`-share `project_rows N=32` units, tested across multiple
    /// registration orders (including tiny units first and prefill last).
    #[test]
    fn dgx_spark_25a162_replay_tunes_prefill_and_decode_regardless_of_order() {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        enum Kind {
            DecodeSegments,
            DecodeRouted,
            PrefillExperts,
            PrefillSegments,
            TinyN32,
        }
        struct Spec {
            kind: Kind,
            share: f64,
            discovery_ms: u64,
            compile_ms: u64,
            measure_ms: u64,
            promotion_ms: u64,
        }
        let base_specs = [
            // 2 decode project_segments M=1..9 (slow compile)
            Spec { kind: Kind::DecodeSegments, share: 0.14, discovery_ms: 1000, compile_ms: 4000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::DecodeSegments, share: 0.14, discovery_ms: 1000, compile_ms: 4000, measure_ms: 800, promotion_ms: 500 },
            // 2 decode routed_gate_up M=2..17
            Spec { kind: Kind::DecodeRouted, share: 0.14, discovery_ms: 1000, compile_ms: 2000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::DecodeRouted, share: 0.14, discovery_ms: 1000, compile_ms: 2000, measure_ms: 800, promotion_ms: 500 },
            // 2 high-value prefill routed_experts M=1025..
            Spec { kind: Kind::PrefillExperts, share: 0.16, discovery_ms: 1500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::PrefillExperts, share: 0.16, discovery_ms: 1500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            // 2 high-value prefill project_segments M=65..
            Spec { kind: Kind::PrefillSegments, share: 0.055, discovery_ms: 1200, compile_ms: 2500, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::PrefillSegments, share: 0.055, discovery_ms: 1200, compile_ms: 2500, measure_ms: 800, promotion_ms: 500 },
            // 10 tiny 0.11%-share project_rows N=32 units
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
            Spec { kind: Kind::TinyN32, share: 0.0011, discovery_ms: 500, compile_ms: 3000, measure_ms: 800, promotion_ms: 500 },
        ];
        // Test 3 registration orders: canonical, reversed (tiny first, prefill
        // middle, decode last), and interleaved/shuffled.
        let orders: [Vec<usize>; 3] = [
            (0..base_specs.len()).collect(),
            (0..base_specs.len()).rev().collect(),
            vec![8, 9, 10, 4, 11, 0, 12, 6, 13, 2, 14, 5, 15, 1, 16, 7, 17, 3],
        ];
        for (order_idx, order) in orders.iter().enumerate() {
            let clock = Fake::default();
            let mut units: Vec<Synthetic> = order
                .iter()
                .enumerate()
                .map(|(slot, &spec_idx)| {
                    let s = &base_specs[spec_idx];
                    Synthetic {
                        discovery: Duration::from_millis(s.discovery_ms),
                        compile: Duration::from_millis(s.compile_ms),
                        measurement: Duration::from_millis(s.measure_ms),
                        promotion: Duration::from_millis(s.promotion_ms),
                        forms: 1,
                        ..Synthetic::new(slot, &clock, s.share, &[0.7, 0.65])
                    }
                })
                .collect();
            let mut log = Log::default();
            let mut workers = Overlapping::new(&clock, 4);
            let (report, outcome) = allocate(
                &mut units,
                &mut log,
                &clock,
                &mut workers,
                SECOND * 60,
                Duration::ZERO,
                Duration::ZERO,
            );
            assert!(outcome.is_ok(), "order {order_idx}: allocation failed: {outcome:?}");
            // 1. Every high-value decode AND prefill unit discovers and qualifies
            //    (measures & promotes a faster candidate) under 60s.
            let mut high_value_slots = Vec::new();
            let mut tiny_slots = Vec::new();
            for (slot, &spec_idx) in order.iter().enumerate() {
                let kind = base_specs[spec_idx].kind;
                if kind == Kind::TinyN32 {
                    tiny_slots.push(slot);
                } else {
                    high_value_slots.push((slot, kind));
                    assert_eq!(
                        units[slot].discovered, 1,
                        "order {order_idx}: high-value {kind:?} (slot {slot}) must discover"
                    );
                    assert!(
                        units[slot].served < 1.0,
                        "order {order_idx}: high-value {kind:?} (slot {slot}) must qualify/promote (served={})",
                        units[slot].served
                    );
                }
            }
            // 2. Tiny 0.11%-share N=32 units never starve high-value units:
            //    all 8 high-value units discover before any tiny N=32 unit discovers.
            let stage_log = stages(&log.borrow());
            let last_high_discovery = high_value_slots
                .iter()
                .map(|&(slot, _)| {
                    stage_log
                        .iter()
                        .position(|&(u, s)| u == slot && s == Stage::Discovery)
                        .expect("high-value unit discovered")
                })
                .max()
                .unwrap();
            if let Some(first_tiny_discovery) = stage_log
                .iter()
                .position(|&(u, s)| tiny_slots.contains(&u) && s == Stage::Discovery)
            {
                assert!(
                    last_high_discovery < first_tiny_discovery,
                    "order {order_idx}: tiny N=32 discovered at {first_tiny_discovery} before all high-value units finished discovery at {last_high_discovery}"
                );
            }
            // 3. No high-value unit was refused for seconds while budget remained,
            //    and budget is well utilized (not 14.8s unused).
            assert!(
                report.unused() <= SECOND * 5,
                "order {order_idx}: excessive unused budget: {:?}",
                report.unused()
            );
        }
    }

    /// Replay of DGX Spark `61dc3a`: a heavy prefill unit (`routed_experts`
    /// `nvfp4g16`, share ~0.095, 4.7s compile, 1.5s measure, 0.7s promote) that
    /// already spent >allowance discovering a 0.888x winner must still convert
    /// and publish its winner (`Stage::Promote` / `Stage::Confirm`) under 60s
    /// across shuffled registration orders, while verify/draft/prefill peers
    /// also capture value and every incumbent remains valid across expiry.
    #[test]
    fn dgx_spark_61dc3a_conversion_beats_sunk_effort_and_allowance() {
        #[derive(Clone, Copy, PartialEq, Eq, Debug)]
        enum Role {
            PrefillRoutedNvfp4,
            PrefillSegments,
            VerifyRouted,
            DraftProj,
            TailLowShare,
        }
        struct Spec {
            role: Role,
            share: f64,
            discovery_ms: u64,
            compile_ms: u64,
            measure_ms: u64,
            promotion_ms: u64,
            costs: &'static [f64],
        }
        let specs = [
            Spec {
                role: Role::PrefillRoutedNvfp4,
                share: 0.095,
                discovery_ms: 1500,
                compile_ms: 4700,
                measure_ms: 1500,
                promotion_ms: 700,
                costs: &[1.07, 0.96, 0.888],
            },
            Spec {
                role: Role::PrefillSegments,
                share: 0.12,
                discovery_ms: 1200,
                compile_ms: 3500,
                measure_ms: 900,
                promotion_ms: 600,
                costs: &[0.86],
            },
            Spec {
                role: Role::PrefillSegments,
                share: 0.10,
                discovery_ms: 1200,
                compile_ms: 3500,
                measure_ms: 900,
                promotion_ms: 600,
                costs: &[0.88],
            },
            Spec {
                role: Role::VerifyRouted,
                share: 0.18,
                discovery_ms: 1000,
                compile_ms: 2500,
                measure_ms: 800,
                promotion_ms: 500,
                costs: &[0.76],
            },
            Spec {
                role: Role::VerifyRouted,
                share: 0.14,
                discovery_ms: 1000,
                compile_ms: 2500,
                measure_ms: 800,
                promotion_ms: 500,
                costs: &[0.82],
            },
            Spec {
                role: Role::DraftProj,
                share: 0.08,
                discovery_ms: 900,
                compile_ms: 3000,
                measure_ms: 700,
                promotion_ms: 500,
                costs: &[0.85],
            },
            Spec { role: Role::TailLowShare, share: 0.015, discovery_ms: 800, compile_ms: 3000, measure_ms: 700, promotion_ms: 500, costs: &[0.95] },
            Spec { role: Role::TailLowShare, share: 0.015, discovery_ms: 800, compile_ms: 3000, measure_ms: 700, promotion_ms: 500, costs: &[0.95] },
            Spec { role: Role::TailLowShare, share: 0.015, discovery_ms: 800, compile_ms: 3000, measure_ms: 700, promotion_ms: 500, costs: &[0.95] },
            Spec { role: Role::TailLowShare, share: 0.015, discovery_ms: 800, compile_ms: 3000, measure_ms: 700, promotion_ms: 500, costs: &[0.95] },
            Spec { role: Role::TailLowShare, share: 0.015, discovery_ms: 800, compile_ms: 3000, measure_ms: 700, promotion_ms: 500, costs: &[0.95] },
            Spec { role: Role::TailLowShare, share: 0.015, discovery_ms: 800, compile_ms: 3000, measure_ms: 700, promotion_ms: 500, costs: &[0.95] },
        ];
        let orders: [Vec<usize>; 3] = [
            (0..specs.len()).collect(),
            (0..specs.len()).rev().collect(),
            vec![6, 7, 5, 8, 0, 9, 3, 10, 1, 11, 4, 2],
        ];
        for (order_idx, order) in orders.iter().enumerate() {
            let clock = Fake::default();
            let mut units: Vec<Synthetic> = order
                .iter()
                .enumerate()
                .map(|(slot, &idx)| {
                    let s = &specs[idx];
                    Synthetic {
                        discovery: Duration::from_millis(s.discovery_ms),
                        compile: Duration::from_millis(s.compile_ms),
                        measurement: Duration::from_millis(s.measure_ms),
                        promotion: Duration::from_millis(s.promotion_ms),
                        forms: 1,
                        ..Synthetic::new(slot, &clock, s.share, s.costs)
                    }
                })
                .collect();
            let mut log = Log::default();
            let mut workers = Overlapping::new(&clock, 4);
            let (_, outcome) = allocate(
                &mut units,
                &mut log,
                &clock,
                &mut workers,
                SECOND * 60,
                Duration::ZERO,
                Duration::ZERO,
            );
            assert!(outcome.is_ok(), "order {order_idx}: allocation failed: {outcome:?}");
            let mut prefill_won = false;
            let mut verify_won = false;
            let mut draft_won = false;
            for (slot, &idx) in order.iter().enumerate() {
                assert!(
                    units[slot].served <= 1.0,
                    "order {order_idx}: slot {slot} incumbent regressed above canonical"
                );
                match specs[idx].role {
                    Role::PrefillRoutedNvfp4 => {
                        assert!(
                            units[slot].served < 1.0,
                            "order {order_idx}: heavy prefill routed_experts nvfp4 must convert its winner instead of expiring (served={})",
                            units[slot].served
                        );
                        prefill_won = true;
                    }
                    Role::VerifyRouted if units[slot].served < 1.0 => verify_won = true,
                    Role::DraftProj if units[slot].served < 1.0 => draft_won = true,
                    _ => {}
                }
            }
            assert!(
                prefill_won && verify_won && draft_won,
                "order {order_idx}: expected value captured across prefill ({prefill_won}), verify ({verify_won}), and draft ({draft_won})"
            );
        }
    }

    /// `Unpriced` calibrates purely priced `Stage::Discovery` pieces against
    /// empirical `actual / priced` overruns (preventing 11x under-pricing when
    /// tiny-point quotes under-price heavy points) and keeps wholly unpriced
    /// first-point discovery separate from 0-residual tail points.
    #[test]
    fn discovery_pricing_calibrates_against_underpriced_and_zero_residual_tail_points() {
        let mut expected = Unpriced::default();
        // Point 0 (wholly unpriced): 2 ops taking 200 ms total -> 100 ms/op.
        let pt0 = Quote {
            priced: Duration::ZERO,
            unpriced: 2,
        };
        expected.observe(Stage::Discovery, "a", &pt0, Duration::from_millis(200));
        // Point 1 (tail with 1 unpriced planning op): priced 200 ms, actual
        // 80 ms because weights stayed resident -> 0 ms residual.
        let pt1_fast = Quote {
            priced: Duration::from_millis(200),
            unpriced: 1,
        };
        expected.observe(Stage::Discovery, "a", &pt1_fast, Duration::from_millis(80));
        // Next unit's wholly unpriced Point 0 must still be priced at ~200 ms,
        // NOT diluted down by the 0 ms tail residual.
        assert_eq!(
            expected.expected(Stage::Discovery, "b", &pt0, SECOND * 10),
            Duration::from_millis(200),
            "wholly unpriced Point 0 must not be diluted by 0-residual tail points"
        );
        // Purely priced discovery point under-priced by 11x (16 ms quoted vs
        // 176 ms actual): subsequent purely priced discovery points calibrate
        // to the observed 11x ratio.
        let underpriced = priced(Duration::from_millis(16));
        expected.observe(Stage::Discovery, "a", &underpriced, Duration::from_millis(176));
        let calibrated = expected.expected(Stage::Discovery, "b", &underpriced, SECOND * 10);
        assert!(
            calibrated >= Duration::from_millis(170) && calibrated <= Duration::from_millis(180),
            "expected ~176 ms after 11x calibration, got {calibrated:?}"
        );
    }

    /// Replay of GB10 `qwen3.8` cold-cache starvation (377 units, 46 s budget,
    /// discovery under-priced 11x at 16 ms vs 176 ms actual, 3-4 s NVRTC
    /// compiles): top-share units must complete `discovery -> form -> measure
    /// -> promote` instead of breadth-first exhausting the entire budget on
    /// 227 discovery stages with 0 promotions.
    #[test]
    fn cold_cache_377_units_with_underpriced_discovery_promotes_top_share_units() {
        let clock = Fake::default();
        let mut units = Vec::with_capacity(377);
        // Top 10 high-share units (~65% of total step time).
        let top_shares = [0.14, 0.11, 0.09, 0.07, 0.06, 0.05, 0.04, 0.035, 0.03, 0.025];
        for (idx, &share) in top_shares.iter().enumerate() {
            units.push(Synthetic {
                points: 2,
                discovery: Duration::from_millis(16),
                discovery_slow: 11.0, // 176 ms actual vs 16 ms quoted
                compile: Duration::from_millis(3500),
                measurement: Duration::from_millis(400),
                promotion: Duration::from_millis(300),
                forms: 1,
                ..Synthetic::new(idx, &clock, share, &[0.75, 0.70])
            });
        }
        // 367 low-share tail units (~35% combined, ~0.00095 each).
        let tail_share = 0.35 / 367.0;
        for idx in 10..377 {
            units.push(Synthetic {
                points: 2,
                discovery: Duration::from_millis(16),
                discovery_slow: 11.0, // 176 ms actual vs 16 ms quoted
                compile: Duration::from_millis(3500),
                measurement: Duration::from_millis(400),
                promotion: Duration::from_millis(300),
                forms: 1,
                ..Synthetic::new(idx, &clock, tail_share, &[0.95])
            });
        }
        let mut log = Log::default();
        let mut workers = Overlapping::new(&clock, 4);
        let (report, outcome) = allocate(
            &mut units,
            &mut log,
            &clock,
            &mut workers,
            SECOND * 46,
            Duration::from_millis(5),
            Duration::ZERO,
        );
        assert!(outcome.is_ok(), "allocation failed: {outcome:?}");
        let stage_log = stages(&log.borrow());
        let top_promoted = units[..10].iter().filter(|u| u.served < 1.0).count();
        let first_promotion = stage_log
            .iter()
            .position(|(_, stage)| *stage == Stage::Promote)
            .expect("top-share unit must reach Promote");
        let discoveries_before_first_promotion = stage_log[..first_promotion]
            .iter()
            .filter(|(_, stage)| *stage == Stage::Discovery)
            .count();
        let total_promotions = stage_log
            .iter()
            .filter(|(_, stage)| *stage == Stage::Promote)
            .count();
        assert!(
            top_promoted >= 8,
            "top-share units must reach Promote under tight 46 s cold-cache budget (got {top_promoted}/10 promoted, {total_promotions} promotions, {discoveries_before_first_promotion} discoveries before first promote, unused={:?})",
            report.unused()
        );
        assert!(
            discoveries_before_first_promotion < 30,
            "scheduler must promote top-share units before breadth-first discovering 150+ low-share units (ran {discoveries_before_first_promotion} discoveries before first promote, {total_promotions} total promotions)"
        );
    }

    /// Replay of M5 Pro `b5779c` (141 units, 60 s budget, optional compiles
    /// taking 2 s): once optional compiles run, an inflated prior compile bound
    /// is replaced by actual optional compile observations, top-share units
    /// promote, and budget is NOT stranded unused.
    #[test]
    fn cold_cache_141_units_does_not_strand_unused_budget_with_zero_promotions() {
        let clock = Fake::default();
        let mut units = Vec::with_capacity(141);
        let top_shares = [0.18, 0.14, 0.11, 0.08, 0.06, 0.05, 0.04, 0.03];
        for (idx, &share) in top_shares.iter().enumerate() {
            units.push(Synthetic {
                points: 2,
                unpriced_discovery: 2,
                discovery: Duration::from_millis(200),
                compile: Duration::from_millis(2000),
                measurement: Duration::from_millis(500),
                promotion: Duration::from_millis(300),
                forms: 1,
                ..Synthetic::new(idx, &clock, share, &[0.80, 0.72])
            });
        }
        let tail_share = 0.31 / 133.0;
        for idx in 8..141 {
            units.push(Synthetic {
                points: 2,
                unpriced_discovery: 2,
                discovery: Duration::from_millis(200),
                compile: Duration::from_millis(2000),
                measurement: Duration::from_millis(500),
                promotion: Duration::from_millis(300),
                forms: 1,
                ..Synthetic::new(idx, &clock, tail_share, &[0.95])
            });
        }
        let mut log = Log::default();
        let mut workers = Overlapping::new(&clock, 4);
        let (report, outcome) = allocate(
            &mut units,
            &mut log,
            &clock,
            &mut workers,
            SECOND * 60,
            Duration::from_millis(5),
            Duration::ZERO,
        );
        assert!(outcome.is_ok(), "allocation failed: {outcome:?}");
        let top_promoted = units[..8].iter().filter(|u| u.served < 1.0).count();
        assert_eq!(
            top_promoted, 8,
            "all 8 top-share units must promote in 60 s (got {top_promoted}/8, unused={:?})",
            report.unused()
        );
        assert!(
            report.unused() <= SECOND * 5,
            "budget must not be stranded unused (unused={:?})",
            report.unused()
        );
    }

    /// A fast zero-compile `Stage::Form` (e.g. 14 ms `routed_gate_up` on GB10)
    /// must not collapse `search_floor` and starve heavier compiling top-share
    /// units' `Stage::Measure` / `Stage::Promote` behind low-share discoveries.
    #[test]
    fn fast_no_compile_form_does_not_collapse_search_floor_and_starve_measures() {
        let clock = Fake::default();
        let mut units = Vec::with_capacity(160);
        // Unit 0: heavy prefill unit whose discovery takes 2.9 s and whose
        // first search piece compiles for 2.5 s and finds a 0.70x winner.
        units.push(Synthetic {
            discovery: Duration::from_millis(2900),
            compile: Duration::from_millis(2500),
            measurement: Duration::from_millis(400),
            promotion: Duration::from_millis(300),
            ..Synthetic::new(0, &clock, 0.09, &[0.70])
        });
        // Units 1..5: fast no-compile Stage::Form (14 ms) followed by a
        // compiling Stage::Measure (2.0 s) that finds a 0.75x winner.
        for idx in 1..5 {
            units.push(Synthetic {
                discovery: Duration::from_millis(20),
                compile: Duration::ZERO,
                measurement: Duration::from_millis(14),
                promotion: Duration::from_millis(20),
                forms: 1,
                ..Synthetic::new(idx, &clock, 0.06, &[1.0, 0.75])
            });
        }
        // Units 5..10: high-share compiling units (share 0.04 each).
        for idx in 5..10 {
            units.push(Synthetic {
                discovery: Duration::from_millis(180),
                compile: Duration::from_millis(2000),
                measurement: Duration::from_millis(400),
                promotion: Duration::from_millis(200),
                ..Synthetic::new(idx, &clock, 0.04, &[0.75])
            });
        }
        // 150 low-share tail units (share ~0.0031 each, fast 80 ms discovery).
        let tail_share = 0.47 / 150.0;
        for idx in 10..160 {
            units.push(Synthetic {
                discovery: Duration::from_millis(80),
                compile: Duration::from_millis(2000),
                measurement: Duration::from_millis(400),
                promotion: Duration::from_millis(200),
                ..Synthetic::new(idx, &clock, tail_share, &[0.95])
            });
        }
        let mut log = Log::default();
        let mut workers = Overlapping::new(&clock, 4);
        let (_, outcome) = allocate(
            &mut units,
            &mut log,
            &clock,
            &mut workers,
            SECOND * 46,
            Duration::from_millis(5),
            Duration::ZERO,
        );
        assert!(outcome.is_ok(), "allocation failed: {outcome:?}");
        assert!(
            units[0].served < 1.0,
            "top-share heavy unit 0 must promote after fast no-compile forms ran"
        );
        let top_compiling_promoted = units[5..10].iter().filter(|u| u.served < 1.0).count();
        assert!(
            top_compiling_promoted >= 4,
            "high-share compiling units must promote instead of starving behind tail discovery (got {top_compiling_promoted}/5)"
        );
    }
}
