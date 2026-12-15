//! Private openings share an isolated artifact store and program registry.
//! Numerical qualification and calibrated timing have disjoint objectives.
//! Neither receipt can be converted to an execution authorization.
use super::{compile::FormedCompiledKernel, dispatch::{PreparedLaunch, ResolvedGrid}};
use crate::api::device::DeviceInner;
use serde::Serialize;
use std::{collections::BTreeMap, sync::{Arc, Mutex}};

type ProgramKey = (u64, String, [u8; 32], Option<(usize, usize)>);

#[derive(Default)]
pub(crate) struct QualificationLog {
    experiment: bool,
    records: Mutex<Records>,
}

#[derive(Default)]
struct Records {
    index: BTreeMap<ProgramKey, usize>,
    decisions: Vec<SearchEvidence>,
    programs: Vec<Program>,
    standalone: Vec<Invocation>,
    steps: Vec<CompletedStep>,
}

#[derive(Clone, Serialize)]
struct Program {
    id: usize,
    opening: u64,
    device: String,
    artifact: String,
    dispatch: [u8; 32],
    entry: String,
    precision: String,
    obligations: Vec<String>,
    submissions: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    choices: Vec<Choice>,
}

#[derive(Clone, PartialEq, Serialize)]
pub(super) struct Choice {
    pub decision: usize,
    pub region: usize,
    pub witness: [u8; 32],
    pub loaded: String,
}

#[derive(Clone, Serialize)]
struct SearchEvidence {
    id: usize,
    plan: String,
    examined: usize,
    ranking: &'static str,
    unpriced: Vec<Unpriced>,
    unresolved: Vec<String>,
    formation_exclusions: String,
}

#[derive(Clone, Serialize)]
struct Unpriced {
    ranges: usize,
    missing: Vec<&'static str>,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
pub(super) struct Invocation {
    program: usize,
    launches: Vec<Launch>,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
struct Launch {
    index: usize,
    base: [u32; 3],
    grid: [u64; 3],
    indirect_envelope: bool,
    block: [u32; 3],
    dynamic_smem_bytes: u32,
}

#[derive(Clone, PartialEq, Eq, Serialize)]
pub(super) struct StepIdentity {
    pub family: String,
    pub generation: u64,
    pub producer_digest: [u8; 32],
}

#[derive(Clone, PartialEq, Eq, Serialize)]
struct CompletedStep {
    #[serde(flatten)]
    identity: Option<Box<StepIdentity>>,
    step_generation: u64,
    graph_compat_digest: [u8; 32],
    mode: String,
    batch_submissions: usize,
    calls: Vec<Invocation>,
}

pub(super) struct StepRecord {
    log: Arc<QualificationLog>,
    identity: Option<Box<StepIdentity>>,
    calls: Vec<Invocation>,
}

impl StepRecord {
    pub(super) fn retired(self, step_generation: u64, graph_compat_digest: [u8; 32],
        mode: super::step_graph::StepExecutionMode, batch_submissions: usize) {
        let mut records = self.log.records.lock().expect("experiment log poisoned");
        for call in &self.calls {
            records.programs[call.program].submissions += 1;
        }
        records.steps.push(CompletedStep {
            identity: self.identity, step_generation, graph_compat_digest,
            mode: format!("{mode:?}"), batch_submissions, calls: self.calls,
        });
    }
}

/// This is a diagnostic record. It confers no authority to issue or time work.
#[derive(Serialize)]
pub struct QualificationReceipt {
    objective: &'static str,
    programs: Vec<Program>,
}

impl QualificationReceipt {
    pub fn dispatch_count(&self) -> u64 {
        self.programs.iter().map(|p| p.submissions).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.programs.is_empty()
    }
}

/// Measured-device evidence for one private step experiment. Standalone
/// entry invocations record submission. A step appears only after retirement.
#[derive(Serialize)]
pub struct StepExperimentReceipt {
    objective: &'static str,
    opening: u64,
    toolchain: String,
    calibration: crate::hardware_profile::HardwareProfile,
    decisions: Vec<SearchEvidence>,
    programs: Vec<Program>,
    standalone: Vec<Invocation>,
    steps: Vec<CompletedStep>,
    #[serde(skip)]
    origin: bool,
}

impl StepExperimentReceipt {
    pub fn dispatch_count(&self) -> u64 {
        self.programs.iter().map(|p| p.submissions).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.programs.is_empty()
    }

    pub fn step_count(&self) -> usize {
        self.steps.len()
    }

    pub fn decoder_step_count(&self) -> usize {
        self.steps.iter().filter(|s| s.identity.is_some() && !s.calls.is_empty()).count()
    }

    /// Extract a cell from cumulative snapshots of the same opening.
    pub fn since(&self, before: &Self) -> Result<Self, String> {
        if self.opening != before.opening || !self.origin || !before.origin
            || !self.steps.starts_with(&before.steps)
            || !self.standalone.starts_with(&before.standalone)
        {
            return Err("expected ordered snapshots of the same experiment opening".into());
        }
        let steps = self.steps[before.steps.len()..].to_vec();
        let standalone = self.standalone[before.standalone.len()..].to_vec();
        let mut counts = BTreeMap::<usize,u64>::new();
        for call in standalone.iter().chain(steps.iter().flat_map(|s| &s.calls)) {
            *counts.entry(call.program).or_default() += 1;
        }
        let programs = self.programs.iter().filter_map(|p| {
            let submissions = *counts.get(&p.id)?;
            Some(Program { submissions, ..p.clone() })
        }).collect::<Vec<_>>();
        let decisions = selected_decisions(&self.decisions, &programs);
        Ok(Self {
            objective: self.objective, opening: self.opening, toolchain: self.toolchain.clone(),
            calibration: self.calibration.clone(), decisions, programs, standalone, steps, origin: false,
        })
    }
}

fn selected_decisions(decisions: &[SearchEvidence], programs: &[Program]) -> Vec<SearchEvidence> {
    let ids = programs.iter().flat_map(|p| p.choices.iter().map(|choice| choice.decision))
        .collect::<std::collections::BTreeSet<_>>();
    decisions.iter().filter(|d| ids.contains(&d.id)).cloned().collect()
}

fn identity(device: &DeviceInner, kernel: &FormedCompiledKernel) -> ProgramKey {
    let manifest = kernel.prepared().dispatch_layout().manifest.as_ref()
        .expect("private evidence uses the sealed execution ABI");
    (device.device_id(), kernel.artifact_identity().0.clone(), manifest.graph_compat_digest, None)
}

impl QualificationLog {
    #[cfg(any(test, feature = "machine-line"))]
    pub(crate) fn experiment() -> Self {
        Self { experiment: true, ..Self::default() }
    }

    pub(crate) fn is_step_experiment(&self) -> bool {
        self.experiment
    }

    pub fn dispatch_count(&self) -> u64 {
        self.records.lock().expect("qualification log poisoned").programs
            .iter().map(|p| p.submissions).sum()
    }

    pub fn receipt(&self) -> QualificationReceipt {
        assert!(!self.experiment);
        let programs = self.records.lock().expect("qualification log poisoned").programs
            .iter().filter(|p| p.submissions > 0).cloned().collect();
        QualificationReceipt { objective: "numerical_qualification", programs }
    }

    pub(crate) fn step_receipt(&self, device: &DeviceInner) -> StepExperimentReceipt {
        assert!(self.experiment);
        let records = self.records.lock().expect("experiment log poisoned");
        let programs = records.programs.iter().filter(|p| p.submissions > 0).cloned().collect::<Vec<_>>();
        StepExperimentReceipt {
            objective: "feasible_step_experiment",
            opening: device.device_id(), toolchain: device.tuning_identity(),
            calibration: device.hardware_profile().clone(),
            decisions: selected_decisions(&records.decisions, &programs),
            programs,
            steps: records.steps.clone(), standalone: records.standalone.clone(), origin: true,
        }
    }

    /// One assessment per completed selection. Count factored ranges
    /// directly without expanding potentially exponential path sets.
    pub(super) fn selected(&self,
        search: &seismic_schedule::planning::partition::GlobalPartitionSearchResult,
    ) -> Option<usize> {
        if !self.experiment { return None; }
        use seismic_schedule::planner::{DecisionOutcome, PlanObligation};
        let mut unpriced = Vec::new();
        let ranking = match search.decision.outcome() {
            DecisionOutcome::NeedsEvidence(gaps) => {
                for gap in gaps {
                    if let PlanObligation::Unpriced { plans, missing } = gap {
                        unpriced.push(Unpriced {
                            ranges: plans.len(), missing: missing.names().collect(),
                        });
                    }
                }
                "unresolved"
            }
            DecisionOutcome::Bounded { .. } => "bounded",
            DecisionOutcome::Observed { .. } => "observed",
            DecisionOutcome::Priced { .. } => "priced",
        };
        let mut records = self.records.lock().expect("experiment log poisoned");
        let id = records.decisions.len();
        records.decisions.push(SearchEvidence {
            id, plan: search.winning_dag.id.clone(), examined: search.stats.complete_plans_evaluated,
            ranking, unpriced,
            unresolved: search.plan.unresolved.iter().map(|gap| format!("{gap:?}")).collect(),
            formation_exclusions: format!("{:?}", search.formation_exclusions),
        });
        Some(id)
    }

    pub(super) fn register(
        &self,
        device: &DeviceInner,
        kernel: &FormedCompiledKernel,
        missing: impl Iterator<Item = &'static str>,
        choice: Option<Choice>,
    ) -> usize {
        let mut key = identity(device, kernel);
        key.3 = choice.as_ref().map(|c| (c.decision, c.region));
        let mut records = self.records.lock().expect("qualification log poisoned");
        let Records { index, programs, .. } = &mut *records;
        let id = *index.entry(key).or_insert_with_key(|(opening, artifact, dispatch, _)| {
            let id = programs.len();
            programs.push(Program {
                id, opening: *opening, device: format!("{:?}", device.info.selector()),
                artifact: artifact.clone(), dispatch: *dispatch,
                entry: kernel.prepared().entry_name().to_owned(),
                precision: format!("{:?}", kernel.prepared().precision()),
                obligations: if !self.experiment { vec!["performance_uncertified".into()] }
                    else if kernel.is_native() { vec!["authored_program".into()] } else { Vec::new() },
                submissions: 0, choices: Vec::new(),
            });
            id
        });
        let program = &mut programs[id];
        for service in missing {
            if !program.obligations.iter().any(|s| s == service) {
                program.obligations.push(service.to_owned());
            }
        }
        if let Some(choice) = choice {
            assert!(self.experiment);
            assert!(program.choices.is_empty());
            program.choices.push(choice);
        }
        id
    }

    pub(super) fn program(&self, device: &DeviceInner, kernel: &FormedCompiledKernel) -> usize {
        kernel.experiment_program.unwrap_or_else(|| {
            assert!(!self.experiment || kernel.is_native());
            let key = identity(device, kernel);
            self.records.lock().expect("qualification log poisoned").index[&key]
        })
    }

    pub(super) fn invocation(&self, device: &DeviceInner, call: &PreparedLaunch<'_>) -> Option<Invocation> {
        let active = |launch: &&super::dispatch::PreparedKernelLaunch| match launch.grid {
            ResolvedGrid::Direct(grid) => !grid.contains(&0),
            ResolvedGrid::Indirect { .. } => true,
        };
        let mut launches = call.launches().iter().filter(active).peekable();
        launches.peek()?;
        let program = self.program(device, call.formed());
        let launches = if self.experiment {
            launches.map(|launch| {
                let (grid, indirect_envelope) = match launch.grid {
                    ResolvedGrid::Direct(grid) => (grid, false),
                    ResolvedGrid::Indirect { max_grid, .. } => (max_grid, true),
                };
                Launch {
                    index: launch.launch_index, base: launch.dispatch_base, grid, indirect_envelope,
                    block: launch.block, dynamic_smem_bytes: launch.dynamic_smem_bytes,
                }
            }).collect()
        } else { Vec::new() };
        Some(Invocation { program, launches })
    }

    pub(super) fn submitted(&self, device: &DeviceInner, call: &PreparedLaunch<'_>) {
        if let Some(invocation) = self.invocation(device, call) {
            let mut records = self.records.lock().expect("qualification log poisoned");
            records.programs[invocation.program].submissions += 1;
            if self.experiment {
                records.standalone.push(invocation);
            }
        }
    }

    pub(super) fn step(self: &Arc<Self>, calls: Vec<Invocation>, identity: Option<Box<StepIdentity>>) -> Option<Box<StepRecord>> {
        if self.experiment {
            return Some(Box::new(StepRecord { log: Arc::clone(self), calls, identity }));
        }
        let mut records = self.records.lock().expect("qualification log poisoned");
        for call in calls {
            records.programs[call.program].submissions += 1;
        }
        None
    }
}

#[cfg(test)]
#[test]
fn experiment_cell_keeps_only_retired_generation_of_shared_artifact() {
    use crate::hardware_profile::HardwareProfile;
    let snapshot = |count: usize| StepExperimentReceipt {
        objective: "feasible_step_experiment", opening: 17, toolchain: "fixture".into(),
        calibration: HardwareProfile {
            stream: None, working_set_reads: vec![], launch_trials: vec![], traversal_trials: vec![],
            vector_samples: vec![], l2_bw_gb_s: None, vec_fp32_tflops: 1.0, matrix: Default::default(),
            launch_overhead_us: 1.0, l1d_bytes: 0,
        },
        programs: (0..count).map(|id| Program {
            id, opening: 17, device: "fixture".into(), artifact: "same".into(), dispatch: [1;32],
            entry: "same".into(), precision: "same".into(), submissions: 1, obligations: vec![],
            choices: vec![Choice { decision: id, region: 0, witness: [2;32], loaded: String::new() }],
        }).collect(),
        decisions: (0..count).map(|id| SearchEvidence {
            id, plan: id.to_string(), examined: 1, ranking: "unresolved",
            unpriced: vec![], unresolved: vec!["unpriced".into()], formation_exclusions: String::new(),
        }).collect(),
        steps: (0..count).map(|program| CompletedStep {
            step_generation: program as u64, graph_compat_digest: [4;32], mode: "Direct".into(),
            batch_submissions: 1, calls: vec![Invocation { program, launches: vec![] }],
            identity: Some(Box::new(StepIdentity {
                family: "same".into(), generation: program as u64, producer_digest: [3;32],
            })),
        }).collect(),
        standalone: vec![], origin: true,
    };
    let before = snapshot(1);
    let after = snapshot(2);
    let cell = after.since(&before).unwrap();
    assert_eq!((cell.dispatch_count(), cell.decoder_step_count()), (1,1));
    assert_eq!(cell.programs[0].id, 1);
    assert_eq!(cell.decisions.len(), 1);
    assert_eq!(cell.decisions[0].id, 1);
    assert!(before.since(&after).is_err());
    assert!(after.since(&cell).is_err());
    let mut foreign = snapshot(1);
    foreign.opening += 1;
    assert!(after.since(&foreign).is_err());
}
