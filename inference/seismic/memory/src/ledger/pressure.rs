//! The OS's memory pressure events of a store ([`Pressure`]): one watch per
//! physical source, whichever owners watch it, each event counted once in the
//! store's ledger and waking every owner that watches.
//!
//! Parameterized by [`PressureSource`] so `seismic-memory` carries zero OS
//! event-loop dependencies while preserving stale-watch generation rejection
//! and unlock-before-join / unlock-before-callback invariants.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use crate::observation::PressureWake;

/// A live OS memory pressure event stream waited on by one background thread.
pub trait PressureEventsHandle: Send + 'static {
    /// Blocks until the OS signals a pressure change or a waker unblocks it.
    fn wait(&self) -> PressureWake;
    /// Returns a wake callback that unblocks [`Self::wait`].
    fn waker(&self) -> Box<dyn Fn() + Send + Sync>;
}

/// Factory for opening a store's OS memory pressure event stream.
pub trait PressureSource: Send + Sync {
    /// Whether the underlying process source has been initialized yet.
    ///
    /// Returning `false` prevents [`Pressure::watch`] from permanently caching
    /// `Unwatchable` when called before process sources are registered.
    fn is_initialized(&self) -> bool {
        true
    }

    /// Open the OS pressure event source, or return `None` when the OS gives
    /// no unprivileged events.
    fn open(&self) -> Option<Box<dyn PressureEventsHandle>>;
}

/// A [`PressureSource`] that reports the OS as unwatchable (default for stores
/// without an OS pressure source or isolated tests).
pub struct NoPressureSource;

impl PressureSource for NoPressureSource {
    fn open(&self) -> Option<Box<dyn PressureEventsHandle>> {
        None
    }
}

/// A store's pressure events, shared by every owner in the scope through the
/// store's one ledger. The first owner that watches starts the one watch, a
/// thread of its own; each event is counted once, for the store's next reading
/// to take, and wakes every owner that watches. The watch stops as the last
/// owner's watch drops. Where the OS gives no unprivileged events, none is
/// watched in the store again.
pub struct Pressure {
    source: Arc<dyn PressureSource>,
    /// Events the OS delivered that no reading of the store took yet, counted
    /// under the watchers' lock ([`Self::event`]).
    events: AtomicU64,
    /// The times the OS's events ended without a way to set them again
    /// ([`PressureWake::Lost`]): from then on the store's pressure is read at
    /// its other events only.
    lost: AtomicU64,
    pub(crate) watchers: Mutex<Watchers>,
}

impl Default for Pressure {
    fn default() -> Self {
        Self::new(Arc::new(NoPressureSource))
    }
}

#[derive(Default)]
pub(crate) struct Watchers {
    next: u64,
    /// Each watching owner's wake, by its watch's id.
    woken: Vec<(u64, Arc<dyn Fn() + Send + Sync>)>,
    /// The watches started so far: the number of the next ([`Thread::watch`]).
    started: u64,
    pub(crate) watch: Watch,
}

/// Whether the store's events are watched.
#[derive(Default)]
pub(crate) enum Watch {
    /// No owner watches.
    #[default]
    Unasked,
    /// The one watch, while an owner watches.
    Events(Thread),
    /// The OS gives no unprivileged events.
    Unwatchable,
}

/// The thread waiting for the OS's events: stopped and joined as it drops.
pub(crate) struct Thread {
    /// Which of the store's watches it is: an event it delivers counts only
    /// while it is the current one ([`Pressure::event`]).
    watch: u64,
    /// Wakes the thread so it sees it is stopped.
    wake: Box<dyn Fn() + Send>,
    stopped: Arc<AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Thread {
    /// Stop: the thread ends at its next wake, and an event it delivers from
    /// now on is not counted, its watch no longer current.
    fn stop(&self) {
        self.stopped.store(true, Ordering::Release);
        (self.wake)();
    }
}

impl Drop for Thread {
    fn drop(&mut self) {
        self.stop();
        if let Some(thread) = self.thread.take() {
            thread
                .join()
                .expect("the memory pressure thread does not panic");
        }
    }
}

impl Pressure {
    /// Create a store's pressure coordinator backed by `source`.
    pub fn new(source: Arc<dyn PressureSource>) -> Self {
        Self {
            source,
            events: AtomicU64::new(0),
            lost: AtomicU64::new(0),
            watchers: Mutex::default(),
        }
    }

    /// One event of watch `watch`: counted for the store's next reading under
    /// the watchers' lock, then every watching owner woken after unlocking;
    /// dropped where `watch` is no longer the store's current one, so a watch
    /// restarted beside its stopping thread counts each OS event once.
    fn event(&self, watch: u64) {
        let watchers = self.watchers();
        if !matches!(&watchers.watch, Watch::Events(thread) if thread.watch == watch) {
            return;
        }
        self.count(watchers);
    }

    /// One event a test delivers in the OS's place, counted as a current
    /// watch's is.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn event_now(&self) {
        self.count(self.watchers());
    }

    /// Count one event under `watchers`, then snapshot callbacks and wake
    /// every watching owner with the lock let go.
    fn count(&self, watchers: MutexGuard<'_, Watchers>) {
        self.events.fetch_add(1, Ordering::AcqRel);
        let woken = watchers
            .woken
            .iter()
            .map(|(_, wake)| wake.clone())
            .collect::<Vec<_>>();
        drop(watchers);
        woken.iter().for_each(|wake| wake());
    }

    /// The OS's events ended and cannot be set again: no more will come.
    fn lose(&self) {
        tracing::warn!(
            target: "seismic::memory",
            "the OS's memory pressure events ended and cannot be set again: the store reads pressure at its other events only"
        );
        self.lost.fetch_add(1, Ordering::AcqRel);
    }

    /// The events no reading took yet, taken now.
    pub fn take(&self) -> u64 {
        self.events.swap(0, Ordering::AcqRel)
    }

    /// The times the store's OS pressure events ended with no way to set them
    /// again.
    pub fn lost(&self) -> u64 {
        self.lost.load(Ordering::Acquire)
    }

    fn watchers(&self) -> MutexGuard<'_, Watchers> {
        self.watchers
            .lock()
            .expect("pressure watchers lock poisoned")
    }

    /// Watch the store's events from now on: `wake` runs on each, the watch
    /// started where none runs yet. None where the OS gives none.
    ///
    /// Pass `keepalive` (e.g. an `Arc<Store>`) when the watch must keep the
    /// owning store alive through the last outstanding watch.
    pub fn watch(
        self: &Arc<Self>,
        wake: Arc<dyn Fn() + Send + Sync>,
        keepalive: Option<Arc<dyn std::any::Any + Send + Sync>>,
    ) -> Option<PressureWatch> {
        let mut watchers = self.watchers();
        if matches!(watchers.watch, Watch::Unasked) {
            if !self.source.is_initialized() {
                return None;
            }
            watchers.watch = match self.source.open() {
                Some(events) => {
                    let watch = watchers.started;
                    watchers.started += 1;
                    Watch::Events(self.start(events, watch))
                }
                None => Watch::Unwatchable,
            };
        }
        let watchers = &mut *watchers;
        match &watchers.watch {
            Watch::Unasked => unreachable!("the watch was just asked"),
            Watch::Unwatchable => None,
            Watch::Events(_) => {
                let id = watchers.next;
                watchers.next += 1;
                watchers.woken.push((id, wake));
                Some(PressureWatch {
                    pressure: self.clone(),
                    id,
                    _keepalive: keepalive,
                })
            }
        }
    }

    fn start(self: &Arc<Self>, events: Box<dyn PressureEventsHandle>, watch: u64) -> Thread {
        let (waker, stopped) = (events.waker(), Arc::new(AtomicBool::new(false)));
        let wake: Box<dyn Fn() + Send> = Box::new(move || waker());
        let (stopping, pressure) = (stopped.clone(), self.clone());
        let thread = seismic_threads::spawn("seismic-memory-pressure", move || loop {
            match events.wait() {
                _ if stopping.load(Ordering::Acquire) => return,
                PressureWake::Pressure => pressure.event(watch),
                PressureWake::Lost => pressure.lose(),
                PressureWake::Asked => {}
            }
        })
        .expect("invariant violated: the memory pressure thread could not start");
        Thread {
            watch,
            wake,
            stopped,
            thread: Some(thread),
        }
    }
}

/// One owner's watch of a store's pressure events: its wake runs on each until
/// it drops. The last to drop stops the store's watch (joining outside the
/// watchers lock).
pub struct PressureWatch {
    pressure: Arc<Pressure>,
    id: u64,
    _keepalive: Option<Arc<dyn std::any::Any + Send + Sync>>,
}

impl Drop for PressureWatch {
    fn drop(&mut self) {
        let mut watchers = self.pressure.watchers();
        watchers.woken.retain(|(id, _)| *id != self.id);
        if !watchers.woken.is_empty() {
            return;
        }
        // Stopped under the lock, so a watch started after it counts every
        // event from then on alone; joined with the lock let go, as the thread
        // takes it to wake.
        let Watch::Events(thread) = std::mem::take(&mut watchers.watch) else {
            unreachable!("a watch exists only while the store's events are watched");
        };
        thread.stop();
        drop(watchers);
        drop(thread);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    /// An event a replaced watch's thread delivers is never counted: the
    /// store's current watch is the second, its first's thread still
    /// delivering; the old watch's event counts nothing and wakes no owner,
    /// and the current watch's counts once.
    #[test]
    fn an_event_of_a_replaced_watch_is_not_counted() {
        let pressure = Pressure::default();
        let woken = Arc::new(AtomicUsize::new(0));
        let counted = woken.clone();
        {
            let mut watchers = pressure.watchers();
            let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                counted.fetch_add(1, Ordering::SeqCst);
            });
            watchers.woken.push((0, wake));
            watchers.watch = Watch::Events(Thread {
                watch: 1,
                wake: Box::new(|| {}),
                stopped: Arc::new(AtomicBool::new(false)),
                thread: None,
            });
        }
        pressure.event(0);
        assert_eq!(
            (pressure.take(), woken.load(Ordering::SeqCst)),
            (0, 0),
            "the replaced watch's event counts nothing"
        );
        pressure.event(1);
        assert_eq!(
            (pressure.take(), woken.load(Ordering::SeqCst)),
            (1, 1),
            "the current watch's counts once"
        );
    }
}
