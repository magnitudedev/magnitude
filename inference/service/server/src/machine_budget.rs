//! The CPUs the service's processes may keep busy, and the share of them each process the
//! service starts may run its auxiliary threads on. An engine process's auxiliary pools (memory
//! fault-in, native-target workers, repack, formation) size themselves by its share
//! (`seismic::threads::share`), which the process is handed at its spawn ([`ThreadShare`]): the
//! serving worker the whole quota, a background job (the measurement job, a catalog
//! optimization) all but [`SERVING_RESERVE`] of it. The reserve does not reach a device's own
//! pools (the CPU device's, the expert-compute pool): their size is part of the device's
//! identity, which a job measures and serving then opens, so in the measurement job the reserve
//! reaches only its auxiliary pools. The service sets its own process's share to background work
//! at startup, which sizes its catalog assessment, inventory scans and the engine pools it opens.

use std::num::NonZeroUsize;
use std::sync::LazyLock;

/// The CPUs background work's auxiliary pools leave the serving worker: its dispatch thread and
/// the service's runtime, which receive a request and preempt the job.
pub const SERVING_RESERVE: usize = 2;

/// Hard ceiling on background CPU threads (`Duty::Background`) so background catalog/Explore
/// assessment and measurement jobs never saturate desktop or high-core machines.
pub const MAX_BACKGROUND_THREADS: usize = 4;

/// How the service process splits its total [`Duty::Background`] thread budget between
/// concurrent blocking assessments (`assessment_concurrency`) and its internal `seismic-pool`
/// (`pool_share`, which spawns `pool_share - 1` helper threads).
///
/// By construction, `assessment_concurrency + (pool_share - 1) == background_budget`, so
/// worst-case concurrent CPU-bound threads in `magnitude-inference serve` never exceed the
/// background budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServiceThreadSplit {
    pub pool_share: ThreadShare,
    pub assessment_concurrency: NonZeroUsize,
}

/// What a process the service starts is for, which decides its share of the machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Duty {
    /// The worker serving a load: requests wait on it.
    Serving,
    /// Work nothing waits on, which yields to serving: the measurement job, a catalog
    /// optimization, the service's catalog assessment and inventory scans.
    Background,
}

/// The threads one process may run at once, handed to an engine worker at its spawn
/// ([`crate::worker_process::WorkerLauncher::command`]) and set as its share at its startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadShare(NonZeroUsize);

impl ThreadShare {
    pub fn get(self) -> NonZeroUsize {
        self.0
    }
}

/// The machine as the service sees it: the logical CPUs its processes may keep busy at once, its
/// quota (`seismic::threads::quota`), read once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MachineBudget {
    quota: NonZeroUsize,
}

static HOST: LazyLock<MachineBudget> = LazyLock::new(|| MachineBudget { quota: seismic::threads::quota() });

impl MachineBudget {
    /// This machine's.
    pub fn host() -> &'static Self {
        &HOST
    }

    /// A budget for an explicit logical-CPU quota (for deterministic sizing and unit tests).
    pub fn for_quota(quota: NonZeroUsize) -> Self {
        Self { quota }
    }

    /// The share of a process for `duty`: the whole quota for serving; for background work at most
    /// `(quota / 3).clamp(1, MAX_BACKGROUND_THREADS)` (never exceeding `quota - SERVING_RESERVE`
    /// when `quota > SERVING_RESERVE`), leaving at least two-thirds of desktop CPUs free.
    pub fn share(&self, duty: Duty) -> ThreadShare {
        ThreadShare(match duty {
            Duty::Serving => self.quota,
            Duty::Background => {
                let capped = (self.quota.get() / 3).clamp(1, MAX_BACKGROUND_THREADS);
                let reserved = self.quota.get().saturating_sub(SERVING_RESERVE).max(1);
                NonZeroUsize::new(capped.min(reserved)).unwrap_or(NonZeroUsize::MIN)
            }
        })
    }

    /// Split `Duty::Background` across `serve`'s concurrent blocking assessment permits and its
    /// shared `seismic-pool` so total simultaneous runnable CPU threads
    /// (`assessment_concurrency + (pool_share - 1)`) stay strictly equal to the background budget.
    pub fn service_split(&self) -> ServiceThreadSplit {
        let total = self.share(Duty::Background).get().get();
        let assessment_concurrency = total.div_ceil(2);
        let pool_share = total.saturating_sub(assessment_concurrency) + 1;
        ServiceThreadSplit {
            pool_share: ThreadShare(NonZeroUsize::new(pool_share).unwrap_or(NonZeroUsize::MIN)),
            assessment_concurrency: NonZeroUsize::new(assessment_concurrency)
                .unwrap_or(NonZeroUsize::MIN),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// No share exceeds the quota, background stays strictly bounded to `(quota / 3).clamp(1, 4)`
    /// while preserving `SERVING_RESERVE`, and `service_split`'s combined blocking + pool threads
    /// never exceed the background budget.
    #[test]
    fn shares_never_exceed_the_quota_and_background_leaves_the_reserve() {
        for quota in 1..=256 {
            let budget = MachineBudget { quota: NonZeroUsize::new(quota).unwrap() };
            let (serving, background) = (
                budget.share(Duty::Serving).get().get(),
                budget.share(Duty::Background).get().get(),
            );
            assert_eq!(serving, quota);
            assert!(background <= quota);
            assert!(background <= MAX_BACKGROUND_THREADS);
            if quota > SERVING_RESERVE {
                assert!(background <= quota - SERVING_RESERVE);
            }
            let expected_bg = (quota / 3).clamp(1, MAX_BACKGROUND_THREADS);
            assert_eq!(background, expected_bg, "quota={quota}");

            let split = budget.service_split();
            let pool_workers = split.pool_share.get().get() - 1;
            let total_runnable = split.assessment_concurrency.get() + pool_workers;
            assert_eq!(
                total_runnable, background,
                "quota={quota}: assessment_concurrency ({}) + pool_workers ({pool_workers}) must equal background budget ({background})",
                split.assessment_concurrency.get()
            );
        }
    }

    /// The host's serving worker gets the process's whole quota of logical CPUs: what its pools
    /// sized themselves by before they read a share.
    #[test]
    fn the_host_serves_on_its_whole_quota() {
        assert_eq!(MachineBudget::host().share(Duty::Serving).get(), seismic::threads::quota());
    }
}
