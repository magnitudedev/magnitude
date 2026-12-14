//! Compiled grammars by source. Template grammars repeat across the turns of
//! a conversation, and compilation is pure, so a small most-recently-used
//! cache spares recompiling them, with single-flight deduplication so
//! concurrent misses for the same source compile once.
use crate::{compile, Compiled, GrammarError};
use std::{
    collections::{HashMap, VecDeque},
    sync::{Arc, Condvar, Mutex},
};

enum FlightState {
    InFlight,
    Ready(Result<Arc<Compiled>, GrammarError>),
    /// Leader panicked before publishing a result; waiters retry.
    Abandoned,
}

struct Flight {
    state: Mutex<FlightState>,
    done: Condvar,
    #[cfg(test)]
    waiters: std::sync::atomic::AtomicUsize,
}

impl Flight {
    fn new() -> Self {
        Self {
            state: Mutex::new(FlightState::InFlight),
            done: Condvar::new(),
            #[cfg(test)]
            waiters: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    fn wait(&self) -> Option<Result<Arc<Compiled>, GrammarError>> {
        let mut guard = self.state.lock().expect("compile flight lock");
        #[cfg(test)]
        self.waiters.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        loop {
            match &*guard {
                FlightState::InFlight => {
                    guard = self.done.wait(guard).expect("compile flight lock");
                }
                FlightState::Ready(result) => return Some(result.clone()),
                FlightState::Abandoned => return None,
            }
        }
    }

    fn finish(&self, state: FlightState) {
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *guard = state;
        self.done.notify_all();
    }
}

enum Role {
    Lead(Arc<Flight>),
    Wait(Arc<Flight>),
}

struct CacheState {
    entries: VecDeque<(String, Arc<Compiled>)>,
    in_flight: HashMap<String, Arc<Flight>>,
}

/// Removes an abandoned in-flight entry and wakes waiters if the leader
/// unwinds before publishing its result.
struct FlightGuard<'a> {
    cache: &'a CompileCache,
    key: String,
    flight: Arc<Flight>,
    completed: bool,
}

impl Drop for FlightGuard<'_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        {
            let mut state = self.cache.state.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(active) = state.in_flight.get(&self.key) {
                if Arc::ptr_eq(active, &self.flight) {
                    state.in_flight.remove(&self.key);
                }
            }
        }
        self.flight.finish(FlightState::Abandoned);
    }
}

fn promote(entries: &mut VecDeque<(String, Arc<Compiled>)>, gbnf: &str) -> Option<Arc<Compiled>> {
    let index = entries.iter().position(|(source, _)| source == gbnf)?;
    let entry = entries.remove(index).unwrap();
    let compiled = entry.1.clone();
    entries.push_back(entry);
    Some(compiled)
}

fn entry_bytes(entry: &(String, Arc<Compiled>)) -> usize {
    entry.0.len() + entry.1.grammar.lark().len()
}

pub struct CompileCache {
    state: Mutex<CacheState>,
    max_entries: usize,
    max_bytes: usize,
}

impl CompileCache {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            state: Mutex::new(CacheState {
                entries: VecDeque::new(),
                in_flight: HashMap::new(),
            }),
            max_entries,
            max_bytes,
        }
    }

    pub fn compile(&self, gbnf: &str) -> Result<Arc<Compiled>, GrammarError> {
        self.compile_with(gbnf, compile)
    }

    #[cfg(test)]
    pub(crate) fn in_flight_waiters(&self, gbnf: &str) -> usize {
        let state = self.state.lock().expect("compile cache lock");
        state
            .in_flight
            .get(gbnf)
            .map_or(0, |flight| flight.waiters.load(std::sync::atomic::Ordering::SeqCst))
    }

    pub(crate) fn compile_with<F>(
        &self,
        gbnf: &str,
        mut compiler: F,
    ) -> Result<Arc<Compiled>, GrammarError>
    where
        F: FnMut(&str) -> Result<Compiled, GrammarError>,
    {
        loop {
            let role = {
                let mut state = self.state.lock().expect("compile cache lock");
                if let Some(compiled) = promote(&mut state.entries, gbnf) {
                    return Ok(compiled);
                }
                if let Some(existing) = state.in_flight.get(gbnf).cloned() {
                    Role::Wait(existing)
                } else {
                    let flight = Arc::new(Flight::new());
                    state.in_flight.insert(gbnf.to_owned(), flight.clone());
                    Role::Lead(flight)
                }
            };
            match role {
                Role::Wait(flight) => {
                    if let Some(result) = flight.wait() {
                        return result;
                    }
                }
                Role::Lead(flight) => {
                    let mut guard = FlightGuard {
                        cache: self,
                        key: gbnf.to_owned(),
                        flight: flight.clone(),
                        completed: false,
                    };
                    let result = compiler(gbnf).map(Arc::new);
                    {
                        let mut state = self.state.lock().expect("compile cache lock");
                        if let Some(active) = state.in_flight.get(gbnf) {
                            if Arc::ptr_eq(active, &flight) {
                                state.in_flight.remove(gbnf);
                            }
                        }
                        if let Ok(ref compiled) = result {
                            let entry = (gbnf.to_owned(), compiled.clone());
                            if self.max_entries > 0 && entry_bytes(&entry) <= self.max_bytes {
                                state.entries.push_back(entry);
                                while state.entries.len() > self.max_entries
                                    || state.entries.iter().map(entry_bytes).sum::<usize>()
                                        > self.max_bytes
                                {
                                    state.entries.pop_front();
                                }
                            }
                        }
                    }
                    flight.finish(FlightState::Ready(result.clone()));
                    guard.completed = true;
                    return result;
                }
            }
        }
    }
}
