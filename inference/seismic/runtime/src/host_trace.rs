//! Opt-in host timeline for a process-wide benchmark
//! window. All workers use the submission trace's monotonic clock. Durations
//! may nest or overlap; a worker blocked on a fence is not extra device work.
use crate::native::trace::host_seconds;
use serde::Serialize;
use std::sync::{
    atomic::{AtomicU64, Ordering},
    Mutex,
};

static WINDOW: AtomicU64 = AtomicU64::new(0);
static NEXT: AtomicU64 = AtomicU64::new(1);
static JOURNAL: Mutex<Option<HostTrace>> = Mutex::new(None);

thread_local! {
    static THREAD: u64 = {
        static NEXT_THREAD: AtomicU64 = AtomicU64::new(1);
        NEXT_THREAD.fetch_add(1, Ordering::Relaxed)
    };
}

#[derive(Debug, Copy, Clone, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Plan,
    Compile,
    Rebind,
    Encode,
    Submit,
    SyncWait,
}

#[derive(Debug, Serialize)]
pub struct Span {
    pub phase: Phase,
    pub thread: u64,
    pub start_ns: u64,
    pub elapsed_ns: u64,
    /// Worker still active at the end of this window (e.g. lookahead).
    pub clipped: bool,
    pub device: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Event {
    pub cache: &'static str,
    pub outcome: &'static str,
    pub reason: String,
    pub at_ns: u64,
    pub thread: u64,
}

#[derive(Debug, Serialize)]
pub struct HostTrace {
    pub origin_ns: u64,
    pub wall_ns: u64,
    pub spans: Vec<Span>,
    pub events: Vec<Event>,
}

fn now() -> u64 {
    (host_seconds() * 1e9).round() as u64
}

#[must_use]
pub struct HostTraceGuard(u64);

#[inline]
pub fn active() -> bool {
    WINDOW.load(Ordering::Acquire) != 0
}

pub fn start() -> HostTraceGuard {
    let mut trace = JOURNAL.lock().unwrap();
    assert!(trace.is_none(), "overlapping host trace windows");
    let id = NEXT.fetch_add(1, Ordering::Relaxed);
    *trace = Some(HostTrace {
        origin_ns: now(),
        wall_ns: 0,
        spans: Vec::new(),
        events: Vec::new(),
    });
    WINDOW.store(id, Ordering::Release);
    HostTraceGuard(id)
}

impl HostTraceGuard {
    fn take(&self) -> Option<HostTrace> {
        let mut journal = JOURNAL.lock().unwrap();
        if WINDOW.load(Ordering::Relaxed) != self.0 {
            return None;
        }
        WINDOW.store(0, Ordering::Release);
        let end = now();
        let mut trace = journal.take()?;
        trace.wall_ns = end - trace.origin_ns;
        for span in &mut trace.spans {
            if span.clipped {
                span.elapsed_ns = trace.wall_ns - span.start_ns;
            }
        }
        Some(trace)
    }

    pub fn finish(self) -> HostTrace {
        self.take().unwrap()
    }
}

impl Drop for HostTraceGuard {
    fn drop(&mut self) {
        let _ = self.take();
    }
}

#[must_use]
pub struct Timer(Option<(u64, usize)>);

#[inline]
pub fn phase(kind: Phase) -> Timer {
    timer(kind, || None)
}

#[inline]
pub fn device_phase(kind: Phase, device: impl FnOnce() -> String) -> Timer {
    timer(kind, || Some(device()))
}

#[inline]
fn timer(kind: Phase, device: impl FnOnce() -> Option<String>) -> Timer {
    let id = WINDOW.load(Ordering::Acquire);
    if id == 0 {
        return Timer(None);
    }
    let start = now();
    let device = device();
    let mut slot = None;
    append(id, |trace| {
        slot = Some((id, trace.spans.len()));
        trace.spans.push(Span {
            phase: kind,
            thread: THREAD.with(|t| *t),
            device,
            start_ns: start - trace.origin_ns,
            elapsed_ns: 0,
            clipped: true,
        });
    });
    Timer(slot)
}

fn append(id: u64, add: impl FnOnce(&mut HostTrace)) {
    let mut trace = JOURNAL.lock().unwrap();
    if WINDOW.load(Ordering::Relaxed) == id {
        add(trace.as_mut().unwrap());
    }
}

impl Drop for Timer {
    #[inline]
    fn drop(&mut self) {
        if let Some((id, slot)) = self.0.take() {
            let end = now();
            append(id, |trace| {
                let span = &mut trace.spans[slot];
                span.elapsed_ns = end - trace.origin_ns - span.start_ns;
                span.clipped = false;
            });
        }
    }
}

#[inline]
pub fn event(cache: &'static str, outcome: &'static str, reason: impl FnOnce() -> String) {
    let id = WINDOW.load(Ordering::Acquire);
    if id != 0 {
        let at = now();
        let reason = reason();
        append(id, |trace| {
            trace.events.push(Event {
                cache,
                outcome,
                reason,
                thread: THREAD.with(|t| *t),
                at_ns: at - trace.origin_ns,
            })
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_trace_windows_include_workers_but_never_a_previous_timer() {
        let first = start();
        let late = device_phase(Phase::Compile, || "previous window".to_owned());
        assert!(first
            .finish()
            .spans
            .iter()
            .any(|s| s.clipped && s.device.as_deref() == Some("previous window")));
        let current = start();
        drop(late);
        {
            let _plan = device_phase(Phase::Plan, || "host trace fixture".to_owned());
            std::thread::spawn(|| {
                let _worker = device_phase(Phase::Submit, || "host trace fixture".to_owned());
                event("fixture", "miss", || "changed shape".to_owned());
            })
            .join()
            .unwrap();
        }
        let trace = current.finish();
        let labels = trace
            .spans
            .iter()
            .filter(|s| s.device.as_deref() == Some("host trace fixture"))
            .collect::<Vec<_>>();
        assert_eq!(labels.len(), 2);
        assert_ne!(labels[0].thread, labels[1].thread);
        assert!(labels[0].start_ns <= labels[1].start_ns);
        assert!(labels
            .iter()
            .all(|s| s.start_ns + s.elapsed_ns <= trace.wall_ns));
        assert!(!trace
            .spans
            .iter()
            .any(|s| s.device.as_deref() == Some("previous window")));
        let miss = trace.events.iter().find(|e| e.cache == "fixture").unwrap();
        assert_eq!(miss.thread, labels[1].thread);
        assert_eq!(miss.reason, "changed shape");
        event("fixture", "inactive", || {
            panic!("disabled tracing evaluated diagnostics")
        });
    }
}
