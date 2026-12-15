//! Each rank has one persistent submission thread. Only the communicator
//! runs on the coordinator. A rank never borrows a transaction or a caller's
//! output lease across the channel.
use super::{DecoderProgram, Instant, RankGenerations, RankLaunch, RankOutput, RankReadout};
use crate::programs::decoder::RankFault;
use seismic::step::{
    CollectiveEffectDispatcher, CollectivePrecisionPolicy,
};
use std::sync::{
    mpsc::{self, Receiver, SyncSender},
    Arc, Mutex, MutexGuard,
};

pub(super) struct RankWork {
    pub exchanges: Arc<super::RankExchanges>,
    pub parts: Vec<RankLaunch>,
    pub first_generation: u64,
    pub fault: Option<RankFault>,
    pub dispatcher: Box<dyn CollectiveEffectDispatcher + Send>,
    pub wire: CollectivePrecisionPolicy,
    pub capture_features: bool,
}

type Reply = (RankGenerations, Result<RankOutput, String>);

pub(super) struct RankWorker {
    rank: usize,
    program: Arc<Mutex<DecoderProgram>>,
    requests: Option<SyncSender<RankWork>>,
    replies: Receiver<Reply>,
    worker: Option<std::thread::JoinHandle<()>>,
    pub generations: RankGenerations,
}

impl RankWorker {
    pub fn spawn(id: usize, program: DecoderProgram) -> Result<Self, String> {
        let program = Arc::new(Mutex::new(program));
        let owner = Arc::clone(&program);
        let (requests, work) = mpsc::sync_channel::<RankWork>(1);
        let (done, replies) = mpsc::sync_channel::<Reply>(1);
        let worker = seismic_threads::spawn(format!("decoder-rank-{id}"), move || {
            let mut generations = RankGenerations::default();
            while let Ok(job) = work.recv() {
                let result = seismic_threads::recoverable(|| {
                    let mut program = owner
                        .lock()
                        .expect("rank worker exclusively owns this step");
                    job.execute(id, &mut program, &mut generations)
                });
                match result {
                    Ok(reply) => {
                        if done.send((generations, reply)).is_err() {
                            break;
                        }
                    }
                    Err(panic) => {
                        let _ = done.send((
                            generations,
                            Err(format!("rank {id} panicked: {}", panic.message())),
                        ));
                        break;
                    }
                }
            }
        })
        .map_err(|e| format!("spawn decoder rank {id}: {e}"))?;
        Ok(Self {
            rank: id,
            program,
            requests: Some(requests),
            replies,
            worker: Some(worker),
            generations: RankGenerations::default(),
        })
    }

    pub fn program(&self) -> MutexGuard<'_, DecoderProgram> {
        self.program.lock().expect("rank is not quarantined")
    }

    pub fn is_poisoned(&self) -> bool {
        self.program.is_poisoned()
    }

    pub fn issue(&self, job: RankWork) -> Result<(), String> {
        self.requests
            .as_ref()
            .expect("active rank")
            .send(job)
            .map_err(|_| format!("rank {} worker unavailable", self.rank))
    }

    pub fn receive(&mut self) -> Result<RankOutput, String> {
        let (generations, result) = self.replies.recv().map_err(|_| {
            // A reply is the only proof this worker retired its submissions.
            self.generations.unfenced = true;
            format!("rank {} worker failed during step", self.rank)
        })?;
        self.generations = generations;
        result
    }
}

impl Drop for RankWorker {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl RankWorker {
    pub(super) fn shutdown(&mut self) {
        self.requests.take();
        if let Some(worker) = self.worker.take() {
            worker.join().expect("rank worker exited");
        }
    }
}

impl RankWork {
    fn execute(
        self,
        id: usize,
        program: &mut DecoderProgram,
        generations: &mut RankGenerations,
    ) -> Result<RankOutput, String> {
        let Self {
            exchanges,
            parts,
            first_generation,
            fault,
            mut dispatcher,
            wire,
            capture_features,
        } = self;
        generations.whole_step = false;
        if matches!(fault, Some(RankFault::RefuseLaunch)) {
            return Err(format!("simulated launch refusal on rank {id}"));
        }
        let _owner = program.rank_owner();
        let started = Instant::now();
        let single = parts.len() == 1;
        let mut whole_step = false;
        let graph_rows = exchanges.is_whole_step().then(|| parts[0].plan_key().row_class.rows());
        let mut pending = Vec::with_capacity(parts.len());
        let mut errors = Vec::new();
        for (part, launch) in parts.into_iter().enumerate() {
            let (metadata, state, mut inputs) = launch.into_parts();
            inputs.fault = fault.map(|stage| (id, stage));
            let submit = program.submit_rank_step(
                &metadata,
                &state,
                None,
                Some((&inputs, first_generation + part as u64, &exchanges)),
                Some(dispatcher.as_mut()),
                wire,
            );
            match submit {
                Ok(submission) => {
                    use seismic::kernel::StepExecutionMode;
                    generations.issued = submission.step_generation;
                    whole_step = single
                        && matches!(
                            submission.mode,
                            StepExecutionMode::RecordedAndLaunched
                                | StepExecutionMode::UpdatedAndReplayed
                        );
                    pending.push(submission);
                }
                Err(err) => {
                    generations.unfenced |= err.is_device_lost();
                    errors.push(format!("rank {id} submit: {err:?}"));
                    break;
                }
            }
        }
        drop(dispatcher);
        let submitted = Instant::now();
        let mut readout = None;
        let mut failed_completion = false;
        for submission in pending {
            let generation = submission.step_generation;
            match submission.finish() {
                Ok(output) => {
                    if !failed_completion {
                        generations.settled = generation;
                    }
                    readout = output.readout;
                }
                Err(e) => {
                    // A graph can retire without producing data when a peer
                    // refused launch. Discard this failed row's certificates
                    // and scratch fence, preserving independently valid rows.
                    if let Some(rows) = graph_rows.filter(|_| !e.is_device_lost()) {
                        program.evict_rows(|n| n == rows);
                    } else {
                        generations.unfenced = true;
                    }
                    failed_completion = true;
                    errors.push(format!("rank {id} completion: {e:?}"));
                }
            }
        }
        if matches!(fault, Some(RankFault::LoseCompletion)) {
            generations.unfenced = true;
            errors.push(format!("simulated loss of completion on rank {id}"));
        }
        if !errors.is_empty() {
            return Err(errors.join(", "));
        }
        generations.whole_step = whole_step;
        if whole_step {
            generations.captured += 1;
        } else {
            generations.direct += 1;
        }
        let completed = Instant::now();
        let result = match readout.as_ref() {
            Some(r) => match (&r.logits, &r.selected) {
                (Some(t), None) => Some(t.tensor().read_to_host().map(RankReadout::Logits)),
                (None, Some(t)) => Some(t.tensor().read_to_host().map(RankReadout::Winners)),
                (None, None) => None,
                (Some(_), Some(_)) => unreachable!("rank demands one readout kind"),
            },
            None => None,
        }
        .transpose()
        .map_err(|e| format!("rank {id} readout: {e}"))?;
        let features = if id == 0 && capture_features {
            let rows = readout.as_ref().ok_or("missing rank-zero feature rows")?;
            let view = rows.features.tensor();
            let bytes = view.read_to_host().map_err(|e| e.to_string())?;
            Some(
                crate::FeatureRows::new(bytes.into(), view.extents()[0] as usize)
                    .map_err(|e| format!("capture target features: {e}"))?,
            )
        } else {
            None
        };
        let captures = program.take_router_captures()?;
        Ok(RankOutput {
            readout: result,
            features,
            captures,
            started,
            submitted,
            completed,
        })
    }
}
