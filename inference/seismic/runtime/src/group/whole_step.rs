//! One communicator owns enrollment, gate release and retirement. A rank
//! drops its issue sender only on definite refusal. After issue an absent
//! drain receipt is unsafe, even if the worker returned a local error.

use super::*;
use crate::execution::step_graph::{RankCollectiveGraph, RankRetirement};
use seismic_collectives::{FailedRankDisposition, WholeStepGate};

pub(super) struct Enrollment {
    sites: Vec<RankArrival>,
    graph: SyncSender<RankCollectiveGraph>,
}

impl RankDispatcher {
    pub(super) fn enroll(
        &mut self,
        specs: &[&CollectiveEffectSpec<'_>],
        capturable: bool,
    ) -> Result<Option<RankCollectiveGraph>, String> {
        let Some(owner) = self.enrollment.take() else {
            if specs.iter().any(|s| {
                s.realization
                    .as_ref()
                    .is_some_and(CollectiveRealization::is_whole_step)
            }) {
                return Err("whole-step exchange outside its enrolled cohort".into());
            }
            return Ok(None);
        };
        if !capturable {
            return Err(format!(
                "rank {:?} cannot capture the scheduled collective graph",
                self.rank
            ));
        }
        let sites = specs
            .iter()
            .map(|spec| {
                self.check_opening(spec)?;
                self.arrive(spec)
            })
            .collect::<Result<Vec<_>, String>>()?;
        let (graph, result) = sync_channel(1);
        owner
            .send(Enrollment { sites, graph })
            .map_err(|_| "collective owner closed before graph enrollment")?;
        result
            .recv()
            .map(Some)
            .map_err(|_| "communicator refused whole-step graph".into())
    }
}

struct Milestone<T> {
    report: Receiver<bool>,
    release: SyncSender<Result<T, String>>,
}

fn milestone<T: Send + 'static>() -> (Milestone<T>, Box<dyn Fn(bool) -> Result<T, String> + Send>) {
    let (tx, report) = sync_channel(1);
    let (release, rx) = sync_channel(1);
    (
        Milestone { report, release },
        Box::new(move |ok| {
            tx.send(ok)
                .map_err(|_| "collective owner left before rank report")?;
            rx.recv()
                .map_err(|_| "collective owner left before rank release")?
        }),
    )
}

struct Flight {
    issue: Milestone<()>,
    drain: Milestone<RankRetirement>,
}

impl<D: GroupDevice> DeviceGroup<D> {
    pub(super) fn serve_graph(
        &mut self,
        exchanges: &[(ReduceWriteMode, CollectiveRealization)],
        mut receivers: rendezvous::Arrivals<Enrollment>,
    ) -> Result<(), String> {
        let mut ranks = Vec::<Enrollment>::with_capacity(self.rank_count());
        let round = receivers
            .gather()
            .map_err(|rank| format!("rank {rank} left before graph enrollment"))?;
        for (rank, request) in round.enumerate() {
            if request.sites.len() != exchanges.len() {
                return Err(format!("rank {rank} has a different barrier count"));
            }
            for (i, (site, (_, expected))) in request.sites.iter().zip(exchanges).enumerate() {
                if site.contract.realization != *expected
                    || site.contract.dtype != CollectiveDType::F32
                    || ranks
                        .first()
                        .is_some_and(|r| site.contract != r.sites[i].contract)
                {
                    return Err(format!("rank {rank} disagrees on whole-step site {i}"));
                }
                let owner = self.devices()[rank].inner();
                let src = site.src.device_address();
                let dst = site.dst.device_address();
                if !Arc::ptr_eq(owner, site.src.device())
                    || !Arc::ptr_eq(owner, site.dst.device())
                    || src == 0
                    || dst == 0
                    || !src.is_multiple_of(16)
                    || !dst.is_multiple_of(16)
                    || (src != dst && src.abs_diff(dst) < site.contract.payload_bytes)
                {
                    return Err(format!(
                        "rank {rank} site {i} differs from measured CUDA bindings"
                    ));
                }
            }
            ranks.push(request);
        }

        let bytes = exchanges
            .iter()
            .map(|(_, route)| route.payload_bytes())
            .max()
            .ok_or("empty graph")?;
        let max = usize::try_from(bytes).map_err(|_| "graph payload exceeds usize")?;
        let gate = self
            .collectives
            .prepare_whole_step(exchanges.len(), max)
            .map_err(|e| e.to_string())?;
        let build = || {
            let cuda = self.collectives.as_cuda().ok_or("graph requires CUDA")?;
            let transport = if cuda.whole_step_uses_p2p() {
                CollectiveTransport::DirectP2p
            } else {
                CollectiveTransport::HostStaged
            };
            if exchanges[0].1.transport() != transport {
                return Err(
                    "prepared graph transport differs from its measured transport".to_owned(),
                );
            }
            ranks
                .iter()
                .enumerate()
                .map(|(rank, request)| {
                    let gate = self
                        .collectives
                        .start_gate_wait_op(rank)
                        .map_err(|e| e.to_string())?;
                    let barriers = request
                        .sites
                        .iter()
                        .zip(exchanges)
                        .enumerate()
                        .map(|(i, (site, (mode, _)))| {
                            self.collectives
                                .barrier_all_reduce_ops(
                                    rank,
                                    i,
                                    (site.contract.payload_bytes / 4) as usize,
                                    site.src.device_address(),
                                    site.dst.device_address(),
                                    *mode,
                                )
                                .map_err(|e| e.to_string())
                        })
                        .collect::<Result<_, _>>()?;
                    let (issue, notify) = milestone();
                    let (drain, drained) = milestone();
                    Ok((
                        Flight { issue, drain },
                        RankCollectiveGraph {
                            gate,
                            barriers,
                            notify,
                            drained,
                        },
                    ))
                })
                .collect::<Result<Vec<_>, String>>()
        };
        let prepared = match build() {
            Ok(graphs) => graphs,
            Err(err) => {
                self.collectives
                    .finish_whole_step(gate, true)
                    .map_err(|e| e.to_string())?;
                return Err(err);
            }
        };
        // All ranks have enrolled without queue order. Another communicator
        // must not issue a crossed subset of our devices while the workers
        // hold rank-local queue order awaiting the start decision.
        let order = self.collectives.as_cuda().expect("prepared CUDA graph").issue_order();
        let admission = order.acquire();
        // Finish distributing even on a lost receiver. Dropped issue
        // endpoints identify exactly those ranks which did not submit.
        let flights = prepared
            .into_iter()
            .zip(&ranks)
            .map(|((flight, graph), request)| {
                let _ = request.graph.send(graph);
                flight
            })
            .collect::<Vec<_>>();
        self.retire_graph(gate, flights, admission)
    }

    fn retire_graph(
        &mut self,
        gate: WholeStepGate,
        flights: Vec<Flight>,
        admission: seismic_cuda::peer::CollectiveIssue<'_>,
    ) -> Result<(), String> {
        let status = Flight::issued(&flights);
        let absent = status.as_deref().unwrap_or_default();
        let released = if let Err(reason) = &status {
            Err(reason.clone())
        } else if absent.is_empty() {
            self.collectives
                .commit_all_launched(&gate)
                .map_err(|e| e.to_string())
        } else {
            self.collectives
                .abort_partial_launch_ranks(&gate, absent, FailedRankDisposition::NotSubmitted)
                .map_err(|e| e.to_string())
        };
        if let Err(reason) = &released {
            admission.quarantine(reason);
            self.unfenced = Some(reason.clone());
            self.collectives
                .abort_partial_launch_ranks(&gate, &[], FailedRankDisposition::Uncertain)
                .map_err(|e| e.to_string())?;
        }
        // The gate is now open or every participating context is terminal.
        // Never hold another communicator behind a device drain.
        drop(admission);
        let clean = Flight::drained(&flights, &released, absent);
        let result = self
            .collectives
            .finish_whole_step(gate, clean)
            .map_err(|e| e.to_string())
            .and(released)
            .and_then(|_| {
                clean
                    .then_some(())
                    .ok_or_else(|| "whole-step drain failed".to_owned())
            });
        if let Err(reason) = &result {
            self.unfenced = Some(reason.clone());
        }
        Flight::publish(flights, &result, absent);
        result?;
        if !absent.is_empty() {
            return Err(format!("whole-step ranks {absent:?} refused before launch"));
        }
        Ok(())
    }
}

impl Flight {
    fn publish(flights: Vec<Self>, result: &Result<(), String>, absent: &[usize]) {
        let outcome = result.clone().map(|()| {
            if absent.is_empty() { RankRetirement::Complete } else { RankRetirement::Aborted }
        });
        for flight in flights {
            let _ = flight.drain.release.send(outcome.clone());
        }
    }

    fn issued(flights: &[Self]) -> Result<Vec<usize>, String> {
        let mut absent = Vec::new();
        let mut uncertain = false;
        for (rank, flight) in flights.iter().enumerate() {
            match flight.issue.report.recv() {
                Ok(true) => (),
                Ok(false) => uncertain = true,
                Err(_) => absent.push(rank),
            }
        }

        if uncertain {
            Err("uncertain whole-step submission".into())
        } else {
            Ok(absent)
        }
    }

    fn drained(flights: &[Self], released: &Result<(), String>, absent: &[usize]) -> bool {
        for flight in flights {
            let _ = flight.issue.release.send(released.clone());
        }
        let mut clean = released.is_ok();
        if clean {
            for (rank, flight) in flights.iter().enumerate() {
                if !absent.contains(&rank) {
                    clean &= flight.drain.report.recv() == Ok(true);
                }
            }
        }

        clean
    }
}

#[test]
fn whole_step_rank_notifications_distinguish_refusal_uncertainty_and_failed_drain() {
    for (issued, drained, clean) in [
        (None, None, true),
        (Some(false), None, false),
        (Some(true), None, false),
        (Some(true), Some(false), false),
        (Some(true), Some(true), true),
    ] {
        std::thread::scope(|scope| {
            let mut flights = Vec::new();
            for rank in 0..3 {
                let (issue, notify) = milestone();
                let (drain, finish) = milestone();
                flights.push(Flight { issue, drain });
                scope.spawn(move || {
                    if rank == 1 && issued.is_none() {
                        return;
                    }
                    let released = notify(rank != 1 || issued.unwrap());
                    assert_eq!(released.is_ok(), issued != Some(false));
                    if released.is_ok() && (rank != 1 || drained.is_some()) {
                        let result = finish(rank != 1 || drained.unwrap());
                        assert_eq!(result.is_ok(), clean);
                        if let Ok(outcome) = result {
                            assert_eq!(outcome == RankRetirement::Aborted, issued.is_none());
                        }
                    }
                });
            }
            let status = Flight::issued(&flights);
            assert_eq!(status.is_err(), issued == Some(false));
            let absent = status.as_deref().unwrap_or_default();
            if issued.is_none() {
                assert_eq!(absent, [1]);
            } else {
                assert!(absent.is_empty());
            }
            let released = status.clone().map(|_| ());
            assert_eq!(Flight::drained(&flights, &released, absent), clean);
            Flight::publish(flights, &clean.then_some(()).ok_or_else(|| "unfenced".into()), absent);
        });
    }
}
