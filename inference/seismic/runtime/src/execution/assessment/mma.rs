//! Check the selected contract and attention origins against their own emitted
//! instructions. A sibling on the same physical launch cannot cover a fallback.
use crate::compile_bridge::ProgramPayload;
use crate::execution::{FormedCompiledKernel, FormedRegionStepPlan};
use seismic_operand::DialectVersionFloor;
use seismic_schedule::planning::partition::RegionAlternative;
use seismic_schedule::planning::providers::{
    ContractMapPayload, ReduceAttentionPayload, TypedOpExecutionPayload,
};
use seismic_schedule::ScheduledNodeKind;
use std::collections::BTreeSet;

impl FormedRegionStepPlan {
    /// Pair each winner with its own formed payload and immutable target.
    pub fn region_mma_verification(
        &self,
        index: usize,
        is_prefill: bool,
    ) -> Option<RegionMmaVerification> {
        let region = self.regions.get(index)?;
        Some(verify_region_launch_mma_isa(
            &region.entry_names,
            self.search_result
                .winning_region_alternative(region.region_idx),
            &region.formed,
            is_prefill,
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Fa2Kind {
    Matrix,
    Simt,
}

impl From<&seismic_schedule::FlashAttentionProduct> for Fa2Kind {
    fn from(product: &seismic_schedule::FlashAttentionProduct) -> Self {
        match product {
            seismic_schedule::FlashAttentionProduct::Matrix(_) => Self::Matrix,
            seismic_schedule::FlashAttentionProduct::Simt => Self::Simt,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ExpectedRealizationKind {
    ContractMma {
        /// `(a_tensor_id, b_tensor_id)` from `ContractMmaRealization`.
        operands: (u32, u32),
    },
    Fa2Prefill(Fa2Kind),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ExpectedOriginRealization {
    origin: String,
    kind: ExpectedRealizationKind,
    /// Physical launch indices owned by this origin. Empty indicates an unowned
    /// origin in a non-empty `launch_units` region (fails closed).
    launch_indices: Vec<usize>,
}

fn payload_expects_realization(
    payload: &TypedOpExecutionPayload,
) -> Option<ExpectedRealizationKind> {
    match payload {
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractTensorCoreMma {
            realization,
            ..
        }) => Some(ExpectedRealizationKind::ContractMma {
            operands: (
                realization.contract_map.a_tensor.0,
                realization.contract_map.b_tensor.0,
            ),
        }),
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) => {
            Some(ExpectedRealizationKind::Fa2Prefill((&cfg.product).into()))
        }
        TypedOpExecutionPayload::ContractMap(_)
        | TypedOpExecutionPayload::ReduceAttention(_)
        | TypedOpExecutionPayload::ScanWy(_)
        | TypedOpExecutionPayload::OrderedProtocol(_)
        | TypedOpExecutionPayload::RegionComposite(_) => None,
    }
}

/// Derive per-origin expected hardware MMA / FA2 realizations strictly from the
/// pre-lowering winning [`RegionAlternative`] (`origin_sub_dags` + `launch_units`,
/// falling back to `alternative.payload`), never from post-lowering `k.tile_pipeline()`.
///
/// Preserves each winning origin's exact associated launch index(es) and operand
/// identity so a sibling's MMA launch — even on a shared launch — can never mask
/// another origin's silent fallback, and an unowned origin in a non-empty
/// `launch_units` region is NEVER assigned to launch 0.
fn expected_region_realizations(winning_ra: &RegionAlternative) -> Vec<ExpectedOriginRealization> {
    let mut expected: Vec<ExpectedOriginRealization> = Vec::new();

    for sub in &winning_ra.origin_sub_dags {
        let Some(kind) = payload_expects_realization(&sub.alternative.payload) else {
            continue;
        };
        let base_indices: Vec<usize> = if !sub.launch_indices.is_empty() {
            sub.launch_indices.iter().map(|&idx| idx as usize).collect()
        } else if !winning_ra.launch_units.is_empty() {
            // Do NOT assign an unowned origin to launch 0: leave empty so
            // verification fails closed with an explicit unowned-origin error.
            winning_ra
                .launch_units
                .iter()
                .filter(|u| u.owned_origins.contains(&sub.origin))
                .map(|u| u.launch_index as usize)
                .collect()
        } else {
            vec![0]
        };
        let specific: Vec<usize> = base_indices
            .iter()
            .copied()
            .filter(|&li| {
                winning_ra.launch_units.iter().any(|u| {
                    u.launch_index as usize == li
                        && payload_expects_realization(&u.payload).is_some_and(|uk| {
                            matches!(
                                (kind, uk),
                                (
                                    ExpectedRealizationKind::ContractMma { .. },
                                    ExpectedRealizationKind::ContractMma { .. }
                                ) | (
                                    ExpectedRealizationKind::Fa2Prefill(_),
                                    ExpectedRealizationKind::Fa2Prefill(_)
                                )
                            )
                        })
                })
            })
            .collect();
        let launch_indices = if specific.is_empty() {
            base_indices
        } else {
            specific
        };
        expected.push(ExpectedOriginRealization {
            origin: format!("{:?}", sub.origin),
            kind,
            launch_indices,
        });
    }

    // Cover any launch unit whose own payload expects MMA/FA2 that was not already
    // represented by an `origin_sub_dags` entry (e.g. when `origin_sub_dags` is empty).
    for unit in &winning_ra.launch_units {
        let Some(kind) = payload_expects_realization(&unit.payload) else {
            continue;
        };
        let li = unit.launch_index as usize;
        let already_covered = expected.iter().any(|e| {
            e.launch_indices.contains(&li) && kind == e.kind
        });
        if !already_covered {
            let origin = if unit.owned_origins.is_empty() {
                format!("launch[{li}]({})", unit.diagnostic_label)
            } else {
                format!("{:?}", unit.owned_origins)
            };
            expected.push(ExpectedOriginRealization {
                origin,
                kind,
                launch_indices: vec![li],
            });
        }
    }

    if expected.is_empty() {
        if let Some(kind) = payload_expects_realization(&winning_ra.alternative.payload) {
            expected.push(ExpectedOriginRealization {
                origin: "region".to_owned(),
                kind,
                launch_indices: vec![0],
            });
        }
    }

    expected
}

/// Count hardware MMA instructions in a lowered GPU kernel payload.
fn count_hardware_mma_ops(dialect_floor: &DialectVersionFloor, payload: &ProgramPayload) -> usize {
    match (dialect_floor, payload) {
        (DialectVersionFloor::CudaPtx { .. }, ProgramPayload::Text(ptx)) => {
            ptx.matches("mma.sync").count()
                + ptx.matches("wgmma.mma_async").count()
                + ptx.matches("tcgen05.mma").count()
        }
        (DialectVersionFloor::MetalMsl { .. }, ProgramPayload::Text(msl)) => {
            msl.matches("simdgroup_multiply_accumulate").count()
                + msl.matches("tensor_ops::matmul").count()
        }
        (DialectVersionFloor::VulkanSpirv { .. }, ProgramPayload::SpirvWords(words)) => {
            spirv_count_coop_mat_mul_add(words)
        }
        _ => 0,
    }
}

struct LaunchRealizationSnapshot<'a> {
    has_tile_pipeline: bool,
    fa2: Option<Fa2Kind>,
    /// `(a_tensor_id, b_tensor_id)` pairs for each MMA-backed
    /// `ScheduledNodeKind::Contract` node in this launch's `ScheduledGraph`.
    realized_contracts: Vec<(u32, u32)>,
    payload: &'a ProgramPayload,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct PrefillMmaCandidates {
    /// Prefill GEMM contraction candidates (`ContractTensorCoreMma` or
    /// `ContractMultiRowWarp`). Excludes exact-contract serial contractions.
    gemm: usize,
    /// Exact-contract serial contractions (`ContractExactSerial`), tracked
    /// strictly separately from MMA candidates.
    exact_gemm: usize,
    /// Prefill FA2 attention candidates (`Fa2Prefill`). Excludes decode split-KV.
    fa2: usize,
}

fn classify_prefill_mma_candidate_payload(
    payload: &TypedOpExecutionPayload,
) -> PrefillMmaCandidates {
    match payload {
        TypedOpExecutionPayload::ContractMap(
            ContractMapPayload::ContractTensorCoreMma { .. }
            | ContractMapPayload::ContractMultiRowWarp { .. },
        ) => PrefillMmaCandidates {
            gemm: 1,
            exact_gemm: 0,
            fa2: 0,
        },
        TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractExactSerial {
            ..
        }) => PrefillMmaCandidates {
            gemm: 0,
            exact_gemm: 1,
            fa2: 0,
        },
        TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::Fa2Prefill(cfg)) => {
            PrefillMmaCandidates {
                gemm: 0,
                exact_gemm: 0,
                fa2: usize::from(Fa2Kind::from(&cfg.product) == Fa2Kind::Matrix),
            }
        }
        TypedOpExecutionPayload::ContractMap(_)
        | TypedOpExecutionPayload::ReduceAttention(_)
        | TypedOpExecutionPayload::ScanWy(_)
        | TypedOpExecutionPayload::OrderedProtocol(_)
        | TypedOpExecutionPayload::RegionComposite(_) => PrefillMmaCandidates::default(),
    }
}

/// Count prefill MMA candidate origins (GEMM contractions and prefill FA2 attention,
/// keeping exact-contract serial contractions strictly distinct and excluding decode
/// split-KV attention) in a winning [`RegionAlternative`]. These are candidate counts,
/// not a certified hardware floor.
fn prefill_mma_candidates(winning_ra: &RegionAlternative) -> PrefillMmaCandidates {
    let mut total = PrefillMmaCandidates::default();
    if !winning_ra.origin_sub_dags.is_empty() {
        for sub in &winning_ra.origin_sub_dags {
            let c = classify_prefill_mma_candidate_payload(&sub.alternative.payload);
            total.gemm += c.gemm;
            total.exact_gemm += c.exact_gemm;
            total.fa2 += c.fa2;
        }
    } else if !winning_ra.launch_units.is_empty() {
        for unit in &winning_ra.launch_units {
            let c = classify_prefill_mma_candidate_payload(&unit.payload);
            total.gemm += c.gemm;
            total.exact_gemm += c.exact_gemm;
            total.fa2 += c.fa2;
        }
    } else {
        total = classify_prefill_mma_candidate_payload(&winning_ra.alternative.payload);
    }
    total
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RegionMmaVerification {
    /// Distinct physical launches checked (`has_tile_pipeline || fa2.is_some()`,
    /// or targeted by at least one expected pre-lowering origin).
    pub launches_checked: usize,
    /// Distinct physical launches that failed verification (always `<= launches_checked`).
    pub launches_failed: usize,
    /// Pre-lowering origin expectations checked.
    pub origins_checked: usize,
    /// Pre-lowering origin expectations that failed (unowned or unrealized).
    pub origins_failed: usize,
    /// Prefill GEMM MMA candidate origins (excludes `ContractExactSerial`).
    pub candidate_gemm_origins: usize,
    /// Prefill GEMM origins that selected MMA and emitted verified hardware MMA instructions.
    pub emitted_gemm_origins: usize,
    /// Exact-contract serial GEMM origins (`ContractExactSerial`), kept distinct from MMA candidates.
    pub exact_gemm_origins: usize,
    /// Prefill FA2 attention MMA candidate origins (excludes `DecodeSplitKv`).
    pub candidate_fa2_origins: usize,
    /// Prefill FA2 attention origins that selected FA2 and emitted verified hardware FA2 MMA instructions.
    pub emitted_fa2_origins: usize,
    /// Detailed `(launch_idx, reason)` diagnostics for all launch and origin failures.
    pub errors: Vec<(usize, String)>,
}

fn verify_region_realizations(
    dialect_floor: &DialectVersionFloor,
    entry_names: &[String],
    expected: &[ExpectedOriginRealization],
    launches: &[LaunchRealizationSnapshot<'_>],
) -> RegionMmaVerification {
    let mut checked_launches: BTreeSet<usize> = BTreeSet::new();
    let mut failed_launches: BTreeSet<usize> = BTreeSet::new();
    let mut errors = Vec::new();

    for (this_idx, launch) in launches.iter().enumerate() {
        if !launch.has_tile_pipeline && launch.fa2.is_none() {
            continue;
        }
        checked_launches.insert(this_idx);
        let mma_ops = count_hardware_mma_ops(dialect_floor, launch.payload);
        if launch.has_tile_pipeline {
            let required_contract_mma_ops = launch.realized_contracts.len().max(1);
            if mma_ops < required_contract_mma_ops {
                failed_launches.insert(this_idx);
                errors.push((
                    this_idx,
                    format!(
                        "region {:?} launch[{this_idx}] selected TilePipelineSpec on {:?} with {required_contract_mma_ops} MMA contract(s) but emitted payload has {mma_ops} hardware MMA instruction(s)",
                        entry_names,
                        dialect_floor,
                    ),
                ));
            }
        }
        if launch.fa2 == Some(Fa2Kind::Matrix) && mma_ops < 2 {
            failed_launches.insert(this_idx);
            errors.push((
                this_idx,
                format!(
                    "region {:?} launch[{this_idx}] selected FlashAttentionMmaPlan on {:?} but emitted payload has {mma_ops} hardware MMA instruction(s) (expected >= 2 for Q@K^T + P@V)",
                    entry_names,
                    dialect_floor,
                ),
            ));
        }
    }

    // Track per-launch realization slots 1-to-1 so a sibling on a shared launch
    // can never mask missing work for another origin.
    let mut claimed_contracts: Vec<Vec<bool>> = launches
        .iter()
        .map(|l| vec![false; l.realized_contracts.len()])
        .collect();
    let mut claimed_fa2: Vec<bool> = vec![false; launches.len()];
    let mut origins_failed = 0usize;
    let mut emitted_gemm_origins = 0usize;
    let mut emitted_fa2_origins = 0usize;

    for exp in expected {
        if exp.launch_indices.is_empty() {
            origins_failed += 1;
            let kind_label = match exp.kind {
                ExpectedRealizationKind::ContractMma { .. } => "ContractTensorCoreMma",
                ExpectedRealizationKind::Fa2Prefill(_) => "Fa2Prefill",
            };
            errors.push((
                0,
                format!(
                    "region {:?} origin {} pre-lowering winner selected {kind_label} on {:?}, but it owns no launch in launch_units (unowned origin)",
                    entry_names,
                    exp.origin,
                    dialect_floor,
                ),
            ));
            continue;
        }
        for &li in &exp.launch_indices {
            if li < launches.len() {
                checked_launches.insert(li);
            }
        }
        let mut realized_launch: Option<usize> = None;
        for &li in &exp.launch_indices {
            let Some(launch) = launches.get(li) else {
                continue;
            };
            match exp.kind {
                ExpectedRealizationKind::ContractMma { operands } => {
                    if !launch.has_tile_pipeline {
                        continue;
                    }
                    if let Some(slot_idx) = launch
                        .realized_contracts
                        .iter()
                        .enumerate()
                        .position(|(si, &ops)| !claimed_contracts[li][si] && ops == operands)
                    {
                        claimed_contracts[li][slot_idx] = true;
                        realized_launch = Some(li);
                        break;
                    }
                }
                ExpectedRealizationKind::Fa2Prefill(kind) => {
                    if launch.fa2 == Some(kind) && !claimed_fa2[li] {
                        claimed_fa2[li] = true;
                        realized_launch = Some(li);
                        break;
                    }
                }
            }
        }
        if let Some(li) = realized_launch {
            if !failed_launches.contains(&li) {
                match exp.kind {
                    ExpectedRealizationKind::ContractMma { .. } => emitted_gemm_origins += 1,
                    ExpectedRealizationKind::Fa2Prefill(Fa2Kind::Matrix) => emitted_fa2_origins += 1,
                    ExpectedRealizationKind::Fa2Prefill(Fa2Kind::Simt) => {}
                }
            }
        } else {
            origins_failed += 1;
            for &li in &exp.launch_indices {
                if li < launches.len() {
                    failed_launches.insert(li);
                }
            }
            let report_idx = exp.launch_indices[0];
            match exp.kind {
                ExpectedRealizationKind::ContractMma { operands } => {
                    errors.push((
                        report_idx,
                        format!(
                            "region {:?} origin {} (launch(es) {:?}, operands {:?}) pre-lowering winner selected ContractTensorCoreMma on {:?}, but its lowered launch(es) did not realize a matching TilePipelineSpec Contract node (silent fallback to non-MMA)",
                            entry_names,
                            exp.origin,
                            exp.launch_indices,
                            operands,
                            dialect_floor,
                        ),
                    ));
                }
                ExpectedRealizationKind::Fa2Prefill(kind) => {
                    errors.push((
                        report_idx,
                        format!(
                            "region {:?} origin {} (launch(es) {:?}) pre-lowering winner selected Fa2Prefill ({kind:?}) on {:?}, but its lowered launch(es) did not realize a dedicated FlashAttentionMmaPlan (silent fallback to non-FA2)",
                            entry_names,
                            exp.origin,
                            exp.launch_indices,
                            dialect_floor,
                        ),
                    ));
                }
            }
        }
    }

    RegionMmaVerification {
        launches_checked: checked_launches.len(),
        launches_failed: failed_launches.len(),
        origins_checked: expected.len(),
        origins_failed,
        candidate_gemm_origins: 0,
        emitted_gemm_origins,
        exact_gemm_origins: 0,
        candidate_fa2_origins: 0,
        emitted_fa2_origins,
        errors,
    }
}

/// Per-launch emitted ISA verification: derive per-origin expected Contract MMA
/// and FA2 realizations from the pre-lowering winning [`RegionAlternative`] AND
/// verify that every lowered launch carrying a `TilePipelineSpec` or
/// matrix FA2 product emitted hardware MMA instructions. A SIMT FA2 winner
/// must retain its own SIMT product and contributes no hardware MMA credit.
///
/// Crucially, silent fallback to non-MMA / non-FA2 (where an origin's own
/// lowered launch(es) drop `k.tile_pipeline()`, drop its `ScheduledNodeKind::Contract`
/// node on a shared launch, or drop `k.flash_attention_mma()` despite a winning
/// `ContractTensorCoreMma` or `Fa2Prefill` alternative) is caught per origin
/// rather than skipped or masked by a sibling's MMA launch.
fn verify_region_launch_mma_isa(
    entry_names: &[String],
    winning_ra: &RegionAlternative,
    formed: &FormedCompiledKernel,
    is_prefill: bool,
) -> RegionMmaVerification {
    let expected = expected_region_realizations(winning_ra);
    let prepared = formed.prepared();
    let artifact = prepared.artifact();
    let selected = prepared.launches();
    let mut launches = Vec::with_capacity(selected.len());
    for launch in selected {
        let k = launch.kernel();
        let has_tile_pipeline = k.tile_pipeline().is_some();
        let realized_contracts = if has_tile_pipeline {
            k.graph()
                .nodes
                .iter()
                .filter_map(|n| match &n.kind {
                    ScheduledNodeKind::Contract { recipes, .. }
                        if recipes.len() >= 2
                            && recipes[0].1.mma().is_some()
                            && recipes[1].1.mma().is_some() =>
                    {
                        Some((recipes[0].0.0, recipes[1].0.0))
                    }
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        launches.push(LaunchRealizationSnapshot {
            has_tile_pipeline,
            fa2: k.flash_attention_mma().map(|plan| (&plan.product).into()),
            realized_contracts,
            payload: &launch.source().payload,
        });
    }
    let mut res = verify_region_realizations(
        &artifact.target().dialect_floor(),
        entry_names,
        &expected,
        &launches,
    );
    if is_prefill {
        let candidates = prefill_mma_candidates(winning_ra);
        res.candidate_gemm_origins = candidates.gemm;
        res.exact_gemm_origins = candidates.exact_gemm;
        res.candidate_fa2_origins = candidates.fa2;
    } else {
        res.candidate_gemm_origins = 0;
        res.emitted_gemm_origins = 0;
        res.exact_gemm_origins = 0;
        res.candidate_fa2_origins = 0;
        res.emitted_fa2_origins = 0;
    }
    res
}

/// Count `OpCooperativeMatrixMulAddKHR` (opcode 4459) occurrences in a SPIR-V instruction stream.
fn spirv_count_coop_mat_mul_add(words: &[u32]) -> usize {
    if words.len() < 5 || words[0] != 0x0723_0203 {
        return 0;
    }
    let mut count_ops = 0usize;
    let mut i = 5usize;
    while i < words.len() {
        let word = words[i];
        let opcode = word & 0xffff;
        let count = (word >> 16) as usize;
        if count == 0 || i + count > words.len() {
            break;
        }
        if opcode == 4459 {
            count_ops += 1;
        }
        i += count;
    }
    count_ops
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silent_fallback_from_contract_mma_is_caught() {
        let floor = DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        };
        let entries = vec!["dense_project".to_owned()];
        let expected = [ExpectedOriginRealization {
            origin: "origin_a".to_owned(),
            kind: ExpectedRealizationKind::ContractMma { operands: (1, 2) },
            launch_indices: vec![0],
        }];
        let scalar_msl = ProgramPayload::Text("kernel void k() { /* scalar fallback */ }".into());
        let launches = [LaunchRealizationSnapshot {
            has_tile_pipeline: false,
            fa2: None,
            realized_contracts: vec![],
            payload: &scalar_msl,
        }];
        let res = verify_region_realizations(&floor, &entries, &expected, &launches);
        assert_eq!(
            res.launches_checked, 1,
            "physical launch targeted by expected realization must be counted even on silent fallback"
        );
        assert_eq!(res.launches_failed, 1);
        assert_eq!(res.origins_checked, 1);
        assert_eq!(res.origins_failed, 1);
        assert_eq!(res.errors.len(), 1);
        assert!(
            res.errors[0].1.contains("silent fallback to non-MMA"),
            "unexpected error: {}",
            res.errors[0].1
        );
    }

    #[test]
    fn simt_fa2_requires_its_own_launch_without_hardware_mma_credit() {
        let floor = DialectVersionFloor::VulkanSpirv {
            spirv_major: 1, spirv_minor: 6, api_major: 1, api_minor: 3,
        };
        let payload = ProgramPayload::SpirvWords(vec![0x0723_0203, 0x0001_0600, 0, 1, 0]);
        let check = |kind, actual| {
            verify_region_realizations(
                &floor,
                &["attention_prefill".to_owned()],
                &[ExpectedOriginRealization {
                    origin: "prefill".to_owned(),
                    kind: ExpectedRealizationKind::Fa2Prefill(kind),
                    launch_indices: vec![0],
                }],
                &[LaunchRealizationSnapshot {
                    has_tile_pipeline: false,
                    fa2: actual,
                    realized_contracts: vec![],
                    payload: &payload,
                }],
            )
        };
        let simt = check(Fa2Kind::Simt, Some(Fa2Kind::Simt));
        assert_eq!(simt.launches_checked, 1);
        assert!(simt.errors.is_empty());
        assert_eq!(simt.emitted_fa2_origins, 0);
        assert_eq!(check(Fa2Kind::Simt, None).origins_failed, 1);
        assert_eq!(check(Fa2Kind::Matrix, Some(Fa2Kind::Simt)).origins_failed, 1);
        assert_eq!(check(Fa2Kind::Simt, Some(Fa2Kind::Matrix)).origins_failed, 1);
    }

    #[test]
    fn silent_fallback_from_fa2_prefill_is_caught() {
        let floor = DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        };
        let entries = vec!["attention_prefill".to_owned()];
        let expected = [ExpectedOriginRealization {
            origin: "origin_fa2".to_owned(),
            kind: ExpectedRealizationKind::Fa2Prefill(Fa2Kind::Matrix),
            launch_indices: vec![1],
        }];
        let scalar_ptx = ProgramPayload::Text(".entry k() { ret; }".into());
        let launches = [
            LaunchRealizationSnapshot {
                has_tile_pipeline: false,
                fa2: None,
                realized_contracts: vec![],
                payload: &scalar_ptx,
            },
            LaunchRealizationSnapshot {
                has_tile_pipeline: false,
                fa2: None,
                realized_contracts: vec![],
                payload: &scalar_ptx,
            },
        ];
        let res = verify_region_realizations(&floor, &entries, &expected, &launches);
        assert_eq!(res.launches_checked, 1);
        assert_eq!(res.launches_failed, 1);
        assert_eq!(res.origins_checked, 1);
        assert_eq!(res.origins_failed, 1);
        assert_eq!(res.errors.len(), 1);
        assert_eq!(res.errors[0].0, 1);
        assert!(
            res.errors[0].1.contains("silent fallback to non-FA2"),
            "unexpected error: {}",
            res.errors[0].1
        );
    }

    #[test]
    fn mixed_siblings_catch_origin_a_fallback_despite_origin_b_mma() {
        let floor = DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        };
        let entries = vec!["q_proj".to_owned(), "k_proj".to_owned()];
        let scalar_msl = ProgramPayload::Text("kernel void k() { /* scalar fallback */ }".into());
        let mma_msl = ProgramPayload::Text("simdgroup_multiply_accumulate(c, a, b, c);".into());

        // Case 1: origin A (launch 0) expects ContractMma and silently drops it,
        // while sibling origin B (launch 1, non-MMA in pre-lowering) unexpectedly
        // emits MMA. Region-level sum would be 1 == 1, but per-origin check MUST
        // catch origin A's fallback at launch 0.
        let expected_a_only = [ExpectedOriginRealization {
            origin: "origin_a".to_owned(),
            kind: ExpectedRealizationKind::ContractMma { operands: (1, 2) },
            launch_indices: vec![0],
        }];
        let swapped_launches = [
            LaunchRealizationSnapshot {
                has_tile_pipeline: false,
                fa2: None,
                realized_contracts: vec![],
                payload: &scalar_msl,
            },
            LaunchRealizationSnapshot {
                has_tile_pipeline: true,
                fa2: None,
                realized_contracts: vec![(1, 3)],
                payload: &mma_msl,
            },
        ];
        let res = verify_region_realizations(&floor, &entries, &expected_a_only, &swapped_launches);
        assert_eq!(res.launches_checked, 2);
        assert_eq!(res.launches_failed, 1);
        assert_eq!(res.origins_checked, 1);
        assert_eq!(res.origins_failed, 1);
        assert_eq!(
            res.errors.len(),
            1,
            "must catch origin A fallback: {:?}",
            res.errors
        );
        assert_eq!(res.errors[0].0, 0);
        assert!(
            res.errors[0].1.contains("origin_a")
                && res.errors[0].1.contains("silent fallback to non-MMA"),
            "unexpected error: {}",
            res.errors[0].1
        );

        // Case 2: both origin A (launch 0) and origin B (launches 1, 2) expect
        // ContractMma; origin A drops MMA while origin B realizes MMA on BOTH
        // launch 1 and launch 2 (aggregate actual == 2 == expected origins).
        let expected_both = [
            ExpectedOriginRealization {
                origin: "origin_a".to_owned(),
                kind: ExpectedRealizationKind::ContractMma { operands: (1, 2) },
                launch_indices: vec![0],
            },
            ExpectedOriginRealization {
                origin: "origin_b".to_owned(),
                kind: ExpectedRealizationKind::ContractMma { operands: (1, 3) },
                launch_indices: vec![1, 2],
            },
        ];
        let extra_b_launches = [
            LaunchRealizationSnapshot {
                has_tile_pipeline: false,
                fa2: None,
                realized_contracts: vec![],
                payload: &scalar_msl,
            },
            LaunchRealizationSnapshot {
                has_tile_pipeline: true,
                fa2: None,
                realized_contracts: vec![(1, 3)],
                payload: &mma_msl,
            },
            LaunchRealizationSnapshot {
                has_tile_pipeline: true,
                fa2: None,
                realized_contracts: vec![(1, 3)],
                payload: &mma_msl,
            },
        ];
        let res_both =
            verify_region_realizations(&floor, &entries, &expected_both, &extra_b_launches);
        assert_eq!(res_both.launches_checked, 3);
        assert_eq!(res_both.launches_failed, 1);
        assert_eq!(res_both.origins_checked, 2);
        assert_eq!(res_both.origins_failed, 1);
        assert_eq!(
            res_both.errors.len(),
            1,
            "must still catch origin A fallback: {:?}",
            res_both.errors
        );
        assert_eq!(res_both.errors[0].0, 0);
        assert!(
            res_both.errors[0].1.contains("origin_a")
                && res_both.errors[0].1.contains("silent fallback to non-MMA"),
            "unexpected error: {}",
            res_both.errors[0].1
        );

        // Case 3: when origin A realizes MMA on launch 0 and origin B realizes MMA
        // on launch 1, verification passes cleanly.
        let good_launches = [
            LaunchRealizationSnapshot {
                has_tile_pipeline: true,
                fa2: None,
                realized_contracts: vec![(1, 2)],
                payload: &mma_msl,
            },
            LaunchRealizationSnapshot {
                has_tile_pipeline: true,
                fa2: None,
                realized_contracts: vec![(1, 3)],
                payload: &mma_msl,
            },
        ];
        let res_ok = verify_region_realizations(&floor, &entries, &expected_both, &good_launches);
        assert_eq!(res_ok.launches_checked, 2);
        assert_eq!(res_ok.launches_failed, 0);
        assert_eq!(res_ok.origins_checked, 2);
        assert_eq!(res_ok.origins_failed, 0);
        assert!(
            res_ok.errors.is_empty(),
            "unexpected errors: {:?}",
            res_ok.errors
        );
    }

    #[test]
    fn shared_launch_sibling_mma_cannot_mask_missing_origin() {
        let floor = DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        };
        let entries = vec!["q_proj".to_owned(), "k_proj".to_owned()];
        let one_mma_msl = ProgramPayload::Text("simdgroup_multiply_accumulate(c, a, b, c);".into());
        let two_mma_msl = ProgramPayload::Text(
            "simdgroup_multiply_accumulate(c0, a, b0, c0); simdgroup_multiply_accumulate(c1, a, b1, c1);"
                .into(),
        );
        let shared_expected = [
            ExpectedOriginRealization {
                origin: "origin_q".to_owned(),
                kind: ExpectedRealizationKind::ContractMma { operands: (10, 20) },
                launch_indices: vec![0],
            },
            ExpectedOriginRealization {
                origin: "origin_k".to_owned(),
                kind: ExpectedRealizationKind::ContractMma { operands: (10, 21) },
                launch_indices: vec![0],
            },
        ];

        // Subcase 1: launch 0 has TilePipelineSpec ONLY for origin_k (10, 21);
        // origin_q (10, 20) silently fell back to scalar on the shared launch.
        let masked_launch = [LaunchRealizationSnapshot {
            has_tile_pipeline: true,
            fa2: None,
            realized_contracts: vec![(10, 21)],
            payload: &one_mma_msl,
        }];
        let res_masked =
            verify_region_realizations(&floor, &entries, &shared_expected, &masked_launch);
        assert_eq!(
            res_masked.launches_checked, 1,
            "shared launch is 1 physical launch"
        );
        assert_eq!(res_masked.launches_failed, 1);
        assert_eq!(res_masked.origins_checked, 2);
        assert_eq!(res_masked.origins_failed, 1);
        assert_eq!(res_masked.errors.len(), 1);
        assert!(
            res_masked.errors[0].1.contains("origin_q"),
            "must report missing origin_q: {}",
            res_masked.errors[0].1
        );

        // Subcase 2: both Contract nodes exist on launch 0, but codegen only emitted
        // 1 hardware MMA instruction instead of >= 2.
        let half_emitted = [LaunchRealizationSnapshot {
            has_tile_pipeline: true,
            fa2: None,
            realized_contracts: vec![(10, 20), (10, 21)],
            payload: &one_mma_msl,
        }];
        let res_half =
            verify_region_realizations(&floor, &entries, &shared_expected, &half_emitted);
        assert_eq!(res_half.launches_checked, 1);
        assert_eq!(res_half.launches_failed, 1);
        assert_eq!(res_half.origins_checked, 2);
        assert_eq!(res_half.origins_failed, 0);
        assert_eq!(res_half.errors.len(), 1);
        assert!(
            res_half.errors[0]
                .1
                .contains("2 MMA contract(s) but emitted payload has 1"),
            "unexpected error: {}",
            res_half.errors[0].1
        );

        // Subcase 3: both Contract nodes realized and >= 2 hardware MMA instructions emitted.
        let good_shared = [LaunchRealizationSnapshot {
            has_tile_pipeline: true,
            fa2: None,
            realized_contracts: vec![(10, 20), (10, 21)],
            payload: &two_mma_msl,
        }];
        let res_ok = verify_region_realizations(&floor, &entries, &shared_expected, &good_shared);
        assert_eq!(
            res_ok.launches_checked, 1,
            "shared launch denominator is 1 physical launch"
        );
        assert_eq!(res_ok.launches_failed, 0);
        assert_eq!(res_ok.origins_checked, 2);
        assert_eq!(res_ok.origins_failed, 0);
        assert!(
            res_ok.errors.is_empty(),
            "unexpected errors: {:?}",
            res_ok.errors
        );

        // Subcase 4: two Fa2Prefill origins sharing one launch — a single
        // FlashAttentionMmaPlan can only satisfy one origin.
        let shared_fa2 = [
            ExpectedOriginRealization {
                origin: "fa2_a".to_owned(),
                kind: ExpectedRealizationKind::Fa2Prefill(Fa2Kind::Matrix),
                launch_indices: vec![0],
            },
            ExpectedOriginRealization {
                origin: "fa2_b".to_owned(),
                kind: ExpectedRealizationKind::Fa2Prefill(Fa2Kind::Matrix),
                launch_indices: vec![0],
            },
        ];
        let fa2_launch = [LaunchRealizationSnapshot {
            has_tile_pipeline: false,
            fa2: Some(Fa2Kind::Matrix),
            realized_contracts: vec![],
            payload: &two_mma_msl,
        }];
        let res_fa2 = verify_region_realizations(&floor, &entries, &shared_fa2, &fa2_launch);
        assert_eq!(res_fa2.launches_checked, 1);
        assert_eq!(res_fa2.launches_failed, 1);
        assert_eq!(res_fa2.origins_checked, 2);
        assert_eq!(res_fa2.origins_failed, 1);
        assert_eq!(res_fa2.errors.len(), 1);
        assert!(
            res_fa2.errors[0].1.contains("fa2_b"),
            "must catch second FA2 origin on shared launch: {}",
            res_fa2.errors[0].1
        );
    }

    #[test]
    fn unowned_origin_fails_closed_without_assigning_launch_zero() {
        let floor = DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        };
        let entries = vec!["proj".to_owned()];
        let mma_msl = ProgramPayload::Text("simdgroup_multiply_accumulate(c, a, b, c);".into());

        // Even when launch 0 realizes MMA for sibling (1, 2), an unowned origin
        // (`launch_indices: vec![]`) MUST fail closed as an unowned origin and
        // NOT be credited to launch 0 or inflate `launches_checked`.
        let expected = [
            ExpectedOriginRealization {
                origin: "owned_sibling".to_owned(),
                kind: ExpectedRealizationKind::ContractMma { operands: (1, 2) },
                launch_indices: vec![0],
            },
            ExpectedOriginRealization {
                origin: "unowned_origin".to_owned(),
                kind: ExpectedRealizationKind::ContractMma { operands: (1, 2) },
                launch_indices: vec![],
            },
        ];
        let launches = [LaunchRealizationSnapshot {
            has_tile_pipeline: true,
            fa2: None,
            realized_contracts: vec![(1, 2)],
            payload: &mma_msl,
        }];
        let res = verify_region_realizations(&floor, &entries, &expected, &launches);
        assert_eq!(res.launches_checked, 1, "only physical launch 0 is counted");
        assert_eq!(res.launches_failed, 0, "physical launch 0 itself passed");
        assert_eq!(res.origins_checked, 2);
        assert_eq!(res.origins_failed, 1);
        assert_eq!(res.errors.len(), 1);
        assert!(
            res.errors[0].1.contains("unowned_origin")
                && res.errors[0].1.contains("unowned origin"),
            "unexpected error: {}",
            res.errors[0].1
        );

        // With zero MMA launches and one unowned origin, launches_checked stays 0
        // (never conflated with missing origin count) while origins_failed is 1.
        let scalar_msl = ProgramPayload::Text("kernel void k() {}".into());
        let no_mma_launches = [LaunchRealizationSnapshot {
            has_tile_pipeline: false,
            fa2: None,
            realized_contracts: vec![],
            payload: &scalar_msl,
        }];
        let res_zero =
            verify_region_realizations(&floor, &entries, &expected[1..], &no_mma_launches);
        assert_eq!(res_zero.launches_checked, 0);
        assert_eq!(res_zero.launches_failed, 0);
        assert_eq!(res_zero.origins_checked, 1);
        assert_eq!(res_zero.origins_failed, 1);
        assert_eq!(res_zero.errors.len(), 1);
    }

    #[test]
    fn mma_denominator_counts_distinct_physical_launches() {
        let floor = DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        };
        let entries = vec!["combined".to_owned()];
        let two_mma_msl = ProgramPayload::Text(
            "simdgroup_multiply_accumulate(s, q, k, s); simdgroup_multiply_accumulate(o, p, v, o);"
                .into(),
        );
        // A single physical launch carrying BOTH flags must still count as 1
        // physical launch in `launches_checked`, not 2.
        let launches = [LaunchRealizationSnapshot {
            has_tile_pipeline: true,
            fa2: Some(Fa2Kind::Matrix),
            realized_contracts: vec![(1, 2)],
            payload: &two_mma_msl,
        }];
        let res = verify_region_realizations(&floor, &entries, &[], &launches);
        assert_eq!(res.launches_checked, 1);
        assert_eq!(res.launches_failed, 0);
        assert_eq!(res.origins_checked, 0);
        assert_eq!(res.origins_failed, 0);
        assert!(res.errors.is_empty());
    }

    #[test]
    fn fa2_mma_requires_two_hardware_mma_ops_across_backends() {
        let entries = vec!["attention_prefill".to_owned()];
        let expected = [ExpectedOriginRealization {
            origin: "origin_fa2".to_owned(),
            kind: ExpectedRealizationKind::Fa2Prefill(Fa2Kind::Matrix),
            launch_indices: vec![0],
        }];

        // Metal MSL: 1 MMA fails, 2 MMAs pass.
        let metal = DialectVersionFloor::MetalMsl {
            gpu_family: 8,
            msl_major: 3,
            msl_minor: 2,
        };
        let one_msl = ProgramPayload::Text("simdgroup_multiply_accumulate(c, a, b, c);".into());
        let two_msl = ProgramPayload::Text(
            "simdgroup_multiply_accumulate(s, q, k, s); simdgroup_multiply_accumulate(o, p, v, o);"
                .into(),
        );
        let res_one = verify_region_realizations(
            &metal,
            &entries,
            &expected,
            &[LaunchRealizationSnapshot {
                has_tile_pipeline: false,
                fa2: Some(Fa2Kind::Matrix),
                realized_contracts: vec![],
                payload: &one_msl,
            }],
        );
        assert_eq!(res_one.launches_checked, 1);
        assert_eq!(res_one.launches_failed, 1);
        assert_eq!(res_one.errors.len(), 1);
        let res_two = verify_region_realizations(
            &metal,
            &entries,
            &expected,
            &[LaunchRealizationSnapshot {
                has_tile_pipeline: false,
                fa2: Some(Fa2Kind::Matrix),
                realized_contracts: vec![],
                payload: &two_msl,
            }],
        );
        assert_eq!(res_two.launches_checked, 1);
        assert_eq!(res_two.launches_failed, 0);
        assert_eq!(res_two.origins_checked, 1);
        assert_eq!(res_two.origins_failed, 0);
        assert!(
            res_two.errors.is_empty(),
            "unexpected errors: {:?}",
            res_two.errors
        );

        // Vulkan SPIR-V: header (5 words) + 2 OpCooperativeMatrixMulAddKHR (opcode 4459, word count 1).
        let vulkan = DialectVersionFloor::VulkanSpirv {
            spirv_major: 1,
            spirv_minor: 6,
            api_major: 1,
            api_minor: 3,
        };
        let spv_two = ProgramPayload::SpirvWords(vec![
            0x0723_0203,
            0x0001_0600,
            0,
            1,
            0,
            (1u32 << 16) | 4459,
            (1u32 << 16) | 4459,
        ]);
        let res_vk = verify_region_realizations(
            &vulkan,
            &entries,
            &expected,
            &[LaunchRealizationSnapshot {
                has_tile_pipeline: false,
                fa2: Some(Fa2Kind::Matrix),
                realized_contracts: vec![],
                payload: &spv_two,
            }],
        );
        assert_eq!(res_vk.launches_checked, 1);
        assert_eq!(res_vk.launches_failed, 0);
        assert_eq!(res_vk.origins_checked, 1);
        assert_eq!(res_vk.origins_failed, 0);
        assert!(
            res_vk.errors.is_empty(),
            "unexpected Vulkan errors: {:?}",
            res_vk.errors
        );
    }

    #[test]
    fn exact_serial_and_decode_split_kv_are_not_counted_as_prefill_mma_candidates() {
        let exact_payload =
            TypedOpExecutionPayload::ContractMap(ContractMapPayload::ContractExactSerial {
                form: seismic_schedule::planning::providers::contract_map::ContractForm::Dense2D,
                block_threads: 32,
            });
        let exact_cls = classify_prefill_mma_candidate_payload(&exact_payload);
        assert_eq!(
            exact_cls.gemm, 0,
            "ContractExactSerial must not count as MMA candidate"
        );
        assert_eq!(
            exact_cls.exact_gemm, 1,
            "ContractExactSerial must be tracked as exact_gemm"
        );
        assert_eq!(exact_cls.fa2, 0);

        let decode_split_kv =
            TypedOpExecutionPayload::ReduceAttention(ReduceAttentionPayload::DecodeSplitKv(
                seismic_schedule::planning::providers::reduce_attention::DecodeAttentionConfig {
                    w_cap: Some(128),
                    g_tile: 4,
                    sg_width: 32,
                    num_sg: 4,
                    split_count: 4,
                    execution: seismic_schedule::planning::providers::reduce_attention::DecodeExecution::RegisterSplit(
                        seismic_schedule::OnlineSoftmaxDecodePlan::derive(Some(128), Some(4), 128, 32, 4, true).unwrap(),
                    ),
                },
            ));
        let decode_cls = classify_prefill_mma_candidate_payload(&decode_split_kv);
        assert_eq!(decode_cls.gemm, 0);
        assert_eq!(decode_cls.exact_gemm, 0);
        assert_eq!(
            decode_cls.fa2, 0,
            "DecodeSplitKv must not count as prefill FA2 MMA candidate"
        );
    }
}
