//! The scope's own allocation changes ([`Changes`], [`Changing`], [`Owner`],
//! [`OpenChange`]) and the instants readings are sampled at ([`Sampled`]).
//!
//! The one change API, and its rules:
//!
//! - **What a change spans.** One OS effect of the process's memory (a native
//!   allocation or free, a driver call that takes or returns memory) and every
//!   record of its bytes in the ledgers, together: it begins before the effect
//!   and ends after the last record. No effect is made outside the change that
//!   records it, and no record outside one: a record outside any change panics
//!   (`Locked`), in the process's scope.
//! - **Who may begin one.** The owner's thread, as an owner's change
//!   ([`Changes::change`], [`OpenChange`]); any thread, as a step
//!   ([`Changes::back`]); and an entry's own change (`crate::entry::Entry::change`),
//!   which begins at once and waits for no sample. A change begun where its
//!   thread has one under way joins it: one logical change, one number.
//! - **What it keeps before it claims.** An owner's change runs in two phases
//!   ([`Keeping`], then [`Claiming`]): cache it takes up again is committed
//!   again only while it keeps, and memory is claimed, reserved or granted,
//!   and cache yields, only once it claims ([`Keeping::claims`]).
//! - **Who may wait inside one.** A change holds readings off for its length:
//!   a sample ([`Sampled::attempt`]) stands only where none was under way, and
//!   a settled one ([`Sampled::settled`]) waits for them to end.

use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::Instant;

/// A scope's own allocation changes across its stores: above
/// [`IN_FLIGHT_BITS`], how many were begun (a journaled change's number, and
/// the place a sample takes among them, [`Sampled`]); below, how many are
/// under way ([`Changing`]). A sample stands only where none was under way as
/// it began and none began while it read ([`Sampled::attempt`]): a change
/// numbered below its place was made, OS effect and record alike, before every
/// figure of the sample, and one at or above it after every figure.
pub struct Changes {
    /// A test's scope, no OS behind it: a record outside a change is a change
    /// of its own, until the test holds it to the process's rule
    /// ([`Self::strict`]).
    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) alone: std::sync::atomic::AtomicBool,
    pub(crate) count: AtomicU64,
    /// The threads that own the scope's memory now ([`Owner`]): only they
    /// begin an owner's change.
    pub(crate) owners: Mutex<Vec<std::thread::ThreadId>>,
    /// Where a change's end and a settled sample waiting for one meet
    /// ([`Sampled::settled`]).
    pub(crate) meet: Mutex<Meet>,
    /// Signalled as a change ends and as a waiting sample lets go.
    pub(crate) moved: Condvar,
    /// The owner's clock, which samples and changes are stamped by: the
    /// process's is `Instant::now`, a scripted test's its own.
    pub(crate) clock: Clock,
}

/// How many changes ended, how many settled samples wait to stand, and how
/// many changes under way are the owner's and whose thread is not itself
/// waiting in a settled sample.
#[derive(Default)]
pub(crate) struct Meet {
    ended: u64,
    wanted: usize,
    wanted_with_open: usize,
    owner: usize,
}

/// A scope's clock.
pub(crate) type Clock = Box<dyn Fn() -> Instant + Send + Sync>;

impl Default for Changes {
    fn default() -> Self {
        Self {
            #[cfg(any(test, feature = "fixtures"))]
            alone: std::sync::atomic::AtomicBool::default(),
            count: AtomicU64::default(),
            owners: Mutex::default(),
            meet: Mutex::default(),
            moved: Condvar::default(),
            clock: Box::new(Instant::now),
        }
    }
}

/// The bits of [`Changes`] that count changes under way.
const IN_FLIGHT_BITS: u32 = 20;

/// One change begun, in [`Changes`].
const ONE_CHANGE: u64 = 1 << IN_FLIGHT_BITS;

impl Changes {
    /// A scripted test's scope with a custom clock and `alone = true`.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn scripted(clock: impl Fn() -> Instant + Send + Sync + 'static) -> Self {
        Self {
            alone: std::sync::atomic::AtomicBool::new(true),
            clock: Box::new(clock),
            ..Self::default()
        }
    }

    /// Now, on the scope's clock.
    pub(crate) fn now(&self) -> Instant {
        (self.clock)()
    }

    fn meet(&self) -> MutexGuard<'_, Meet> {
        self.meet
            .lock()
            .expect("the changes' meet is never left by a panic")
    }

    /// Whether this is a test's scope in which a record outside a change is a
    /// change of its own; never the process's.
    pub(crate) fn alone(&self) -> bool {
        #[cfg(any(test, feature = "fixtures"))]
        return self.alone.load(Ordering::Relaxed);
        #[cfg(not(any(test, feature = "fixtures")))]
        return false;
    }

    /// A change of this scope begun on this thread, or the one this thread has
    /// under way already, which it joins: one logical change, one number,
    /// however its parts nest.
    pub(crate) fn begin(self: &Arc<Self>, owner: bool) -> Changing {
        if let Some(number) = self.open_here() {
            return Changing {
                changes: self.clone(),
                number,
                owner,
                joined: true,
            };
        }
        if owner {
            let here = std::thread::current().id();
            let owned = self
                .owners
                .lock()
                .expect("the changes' owners are never left by a panic")
                .contains(&here);
            assert!(
                owned || self.alone(),
                "invariant violated: an owner's change begun off its owner's thread"
            );
            self.meet().owner += 1;
        }
        let number = self.count.fetch_add(ONE_CHANGE + 1, Ordering::SeqCst) >> IN_FLIGHT_BITS;
        OPEN.with_borrow_mut(|open| {
            open.push(Open {
                key: self.key(),
                number,
                owner,
                claims: false,
            })
        });
        Changing {
            changes: self.clone(),
            number,
            owner,
            joined: false,
        }
    }

    /// This scope's identity among the threads' open changes.
    fn key(&self) -> usize {
        std::ptr::from_ref(self) as usize
    }

    /// The number of the change of this scope this thread has under way.
    pub(crate) fn open_here(&self) -> Option<u64> {
        OPEN.with_borrow(|open| {
            open.iter()
                .find(|open| open.key == self.key())
                .map(|open| open.number)
        })
    }

    /// Whether the change of this scope this thread has under way is an
    /// owner's ([`Self::change`], [`OpenChange`]).
    fn owner_open_here(&self) -> bool {
        OPEN.with_borrow(|open| {
            open.iter()
                .any(|open| open.key == self.key() && open.owner)
        })
    }

    /// Whether the change of this scope this thread has under way claims
    /// ([`Claiming`]).
    fn claims_here(&self) -> bool {
        OPEN.with_borrow(|open| {
            open.iter()
                .any(|open| open.key == self.key() && open.claims)
        })
    }

    /// The change of this scope this thread has under way claims from now.
    fn claim_here(&self) {
        OPEN.with_borrow_mut(|open| {
            let open = open
                .iter_mut()
                .find(|open| open.key == self.key())
                .expect("a change under way is open on its thread");
            open.claims = true;
        });
    }

    /// From now, a record outside a change panics in this test's scope, as in
    /// the process's.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn strict(&self) {
        self.alone.store(false, Ordering::Relaxed);
    }

    /// `change`, an OS change of the scope's memory on the owner's thread and
    /// its records in the ledgers, run as one: no sample beside it stands. The
    /// owner takes no reading while it runs. It is handed in its keep phase
    /// ([`Keeping`]), which it ends to claim.
    pub fn change<R>(self: &Arc<Self>, change: impl FnOnce(Keeping<'_>) -> R) -> R {
        let changing = self.begin(true);
        change(Keeping {
            changing: &changing,
            _thread: PhantomData,
        })
    }

    /// The calling thread as an owner of the scope's memory until the returned
    /// [`Owner`] drops.
    pub fn own(self: &Arc<Self>) -> Owner {
        let thread = std::thread::current().id();
        self.owners
            .lock()
            .expect("the changes' owners are never left by a panic")
            .push(thread);
        Owner {
            changes: self.clone(),
            thread,
        }
    }

    /// One step off the owner's thread as one change: no sample beside it
    /// stands. It begins once no settled sample waits to stand
    /// ([`Sampled::settled`]), so such a sample waits for the steps under way;
    /// beside a change of the owner's, which may wait on it, it waits for
    /// none. A step its thread runs within a change under way joins it. A step
    /// keeps nothing: it is handed its claim phase ([`Claiming`]).
    pub fn back<R>(self: &Arc<Self>, step: impl FnOnce(Claiming<'_>) -> R) -> R {
        if self.open_here().is_none() {
            let meet = self.meet();
            let waiting = |meet: &mut Meet| meet.wanted > 0 && meet.owner == 0;
            drop(
                self.moved
                    .wait_while(meet, waiting)
                    .expect("the changes' meet is never left by a panic"),
            );
        }
        let changing = self.begin(false);
        step(Claiming::of(&changing))
    }

    /// Current change epoch (number of changes begun so far).
    #[cfg(any(test, feature = "fixtures"))]
    pub(crate) fn current_epoch(&self) -> u64 {
        self.count.load(Ordering::SeqCst) >> IN_FLIGHT_BITS
    }
}

/// A thread's ownership of a scope's memory ([`Changes::own`]): an owner's
/// change begun on any other thread panics.
pub struct Owner {
    changes: Arc<Changes>,
    thread: std::thread::ThreadId,
}

impl Drop for Owner {
    fn drop(&mut self) {
        let mut owners = self
            .changes
            .owners
            .lock()
            .expect("the changes' owners are never left by a panic");
        let at = owners
            .iter()
            .position(|thread| *thread == self.thread)
            .expect("an owner is listed until it drops");
        owners.swap_remove(at);
    }
}

/// A change held open until its holder drops, its thread owning the scope
/// meanwhile. Every free and record its thread makes meanwhile is part of it,
/// so none is made apart from its change.
#[derive(Default)]
pub struct OpenChange {
    _open: Option<(Owner, Changing)>,
}

impl OpenChange {
    /// A change of `changes`' scope on the calling thread, its owner's, open
    /// from now.
    pub fn begin(changes: &Arc<Changes>) -> Self {
        let owner = changes.own();
        Self {
            _open: Some((owner, changes.begin(true))),
        }
    }
}

thread_local! {
    /// The change each scope has under way on this thread ([`Changes::begin`]):
    /// every record this thread makes is part of it.
    static OPEN: std::cell::RefCell<Vec<Open>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// A scope's change under way on a thread ([`OPEN`]).
struct Open {
    /// The scope's identity ([`Changes::key`]).
    key: usize,
    /// Its place among the scope's changes.
    number: u64,
    /// An owner's change ([`Changes::change`], [`OpenChange`]).
    owner: bool,
    /// Whether it claims ([`Claiming`]): it keeps nothing from then.
    claims: bool,
}

/// A change of the scope's memory under way ([`Changes::change`],
/// [`Changes::back`], [`crate::entry::Entry::change`]), from before its OS
/// effect until the ledger records it: no sample beside it stands.
pub struct Changing {
    changes: Arc<Changes>,
    /// Its place among the scope's changes.
    pub(crate) number: u64,
    /// An owner's change ([`Changes::change`]).
    owner: bool,
    /// Part of a change its thread had under way, which ends it.
    joined: bool,
}

impl Drop for Changing {
    fn drop(&mut self) {
        if self.joined {
            return;
        }
        OPEN.with_borrow_mut(|open| {
            let at = open
                .iter()
                .rposition(|open| open.key == self.changes.key())
                .expect("a change under way is open on its thread");
            open.remove(at);
        });
        self.changes.count.fetch_sub(1, Ordering::SeqCst);
        let mut meet = self.changes.meet();
        meet.ended += 1;
        meet.owner -= usize::from(self.owner);
        drop(meet);
        self.changes.moved.notify_all();
    }
}

/// An owner's change in its keep phase ([`Changes::change`]): cache it takes
/// up again is committed in place here before any claim of the change exists.
/// It claims nothing: it ends in its claim phase ([`Self::claims`]), which
/// keeps nothing, so no claim of a change can take the cache it keeps.
pub struct Keeping<'c> {
    changing: &'c Changing,
    _thread: PhantomData<*const ()>,
}

impl<'c> Keeping<'c> {
    /// The keep phase ended: the change claims from now.
    pub fn claims(self) -> Claiming<'c> {
        Claiming::of(self.changing)
    }

    /// Before a keep of cache held in a store of `changes`' scope: the change,
    /// joined ones and all, has claimed nothing yet.
    ///
    /// # Panics
    /// Where it has (a change joined to one that claims keeps nothing), or
    /// where it is another scope's change.
    pub(crate) fn may_keep(&self, changes: &Arc<Changes>) {
        assert!(
            Arc::ptr_eq(&self.changing.changes, changes),
            "invariant violated: cache kept in another scope's change"
        );
        assert!(
            !changes.claims_here(),
            "invariant violated: a change keeps cache after it claimed"
        );
    }
}

/// A change in its claim phase: the right to claim, reserve and grant memory
/// and to yield cache to a relief, in its scope's ledgers. It keeps nothing
/// ([`Keeping`]).
pub struct Claiming<'c> {
    changing: &'c Changing,
    _thread: PhantomData<*const ()>,
}

impl<'c> Claiming<'c> {
    pub(crate) fn of(changing: &'c Changing) -> Self {
        changing.changes.claim_here();
        Self {
            changing,
            _thread: PhantomData,
        }
    }

    /// Before a claim in a store of `changes`' scope.
    ///
    /// # Panics
    /// Where it is another scope's change.
    pub fn of_scope(&self, changes: &Arc<Changes>) {
        assert!(
            Arc::ptr_eq(&self.changing.changes, changes),
            "invariant violated: a claim made in another scope's change"
        );
    }
}

/// The instant a sample was taken at: its time on the owner's clock, and its
/// place among the process's own allocation changes ([`Changes`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Sampled {
    at: Instant,
    after: u64,
}

impl Sampled {
    /// `read`'s figures and the instant they were read at, where no change of
    /// the process's was under way as they began beside the `mine` its own
    /// thread has (the figures are then not read), and none began while they
    /// were read; none otherwise.
    pub fn attempt<T>(
        changes: &Changes,
        now: &impl Fn() -> Instant,
        read: &impl Fn() -> T,
        mine: u64,
    ) -> Option<(Self, T)> {
        let before = changes.count.load(Ordering::SeqCst);
        if before % ONE_CHANGE != mine {
            return None;
        }
        let at = Self {
            at: now(),
            after: before >> IN_FLIGHT_BITS,
        };
        let figures = read();
        (changes.count.load(Ordering::SeqCst) == before).then_some((at, figures))
    }

    /// `reconcile`, which settles the driver's own memory in the ledger and
    /// returns the grant its one query read, then [`Self::attempt`]: the
    /// reconcile is a change of its own that ends before the sample is
    /// stamped, so the sample's place counts it shown, and the grant read in
    /// its query is of the usage it charged.
    pub fn reconciled<G, T>(
        changes: &Changes,
        now: &impl Fn() -> Instant,
        reconcile: impl FnOnce() -> G,
        read: &impl Fn() -> T,
    ) -> Option<(Self, G, T)> {
        let mine = u64::from(changes.open_here().is_some());
        let grant = reconcile();
        Self::attempt(changes, now, read, mine).map(|(at, figures)| (at, grant, figures))
    }

    /// [`Self::reconciled`] where it stands, waiting for the changes beside it
    /// to end where it does not: each failed try waits on the scope's signal
    /// that a change ended, and steps off the owner's thread begin none while
    /// it waits ([`Changes::back`]). The reconcile runs again with each try,
    /// so its grant is always of the instant the sample stands at.
    pub fn settled<G, T>(
        changes: &Changes,
        now: &impl Fn() -> Instant,
        reconcile: impl Fn() -> G,
        read: &impl Fn() -> T,
    ) -> (Self, G, T) {
        let mine = u64::from(changes.open_here().is_some());
        let owned = usize::from(changes.owner_open_here());
        assert!(
            mine == 0 || owned == 1,
            "invariant violated: Sampled::settled called from a non-owner Change (ABBA deadlock)"
        );
        /// The wait for a sample, let go however it ends.
        struct Wanted<'a>(&'a Changes, usize, usize);
        impl Drop for Wanted<'_> {
            fn drop(&mut self) {
                let mut meet = self.0.meet();
                meet.wanted -= 1;
                meet.wanted_with_open -= self.1;
                meet.owner += self.2;
                drop(meet);
                self.0.moved.notify_all();
            }
        }
        let mut meet = changes.meet();
        assert!(
            mine == 0 || meet.wanted_with_open == 0,
            "invariant violated: concurrent Sampled::settled while holding open Changes (ABBA deadlock)"
        );
        meet.wanted += 1;
        meet.wanted_with_open += mine as usize;
        meet.owner -= owned;
        drop(meet);
        let _wanted = Wanted(changes, mine as usize, owned);
        loop {
            let grant = reconcile();
            let ended = changes.meet().ended;
            if let Some((at, figures)) = Self::attempt(changes, now, read, mine) {
                return (at, grant, figures);
            }
            let meet = changes.meet();
            drop(
                changes
                    .moved
                    .wait_while(meet, |meet| meet.ended == ended)
                    .expect("the changes' meet is never left by a panic"),
            );
        }
    }

    /// A test's sample of `changes` taken now at `at` with no change beside it.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn sampled_now(changes: &Changes, at: Instant) -> Self {
        Self {
            at,
            after: changes.current_epoch(),
        }
    }

    /// Whether this sample was begun no later than `other`, in time and among
    /// the changes alike.
    pub fn precedes(&self, other: &Self) -> bool {
        self.at <= other.at && self.after <= other.after
    }

    /// Its instant on the owner's clock.
    pub fn at(&self) -> Instant {
        self.at
    }

    /// Its place among the scope's changes: every change numbered below it was
    /// made before its figures.
    pub fn after(&self) -> u64 {
        self.after
    }
}
