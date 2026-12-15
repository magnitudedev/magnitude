//! Differential verification for Claim S3:
//! Noncontiguous Order-Convex Joins, Order-Ideal Recurrence, and Storage/Publication Ledger.
//!
//! Ports `S3_oracle.py`'s 5-label (absent, control, private, shared-bundle with repeated ports,
//! externally-retained) + competing-reader + readerless-output + optional-retention + disjoint
//! region-slot namespace checks directly against `seismic-schedule`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashSet};

use seismic_lang::precision::{DeclaredProvenance, PrecisionContract};
use seismic_lang::program::{ExactFloorSet, TractableLayout, WriteGranularity};
use seismic_lang::registry::dense;
use seismic_lang::types::DType;
use seismic_loop_ir::compute::{Computation, ComputationBlock, EntryValFacts, ViewDecl};
use seismic_loop_ir::{
    ControlScopeId, PhysicalView, RegionParam, RegionValue, StorageAccess, StorageId, SymExpr,
    TensorId, TensorRole, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
};
use seismic_operand::{
    DeviceCapabilities, DevicePhysics, DeviceSpec, DialectVersionFloor, HardExecutionLimits,
    PhysicalIdentity, ReportedResidency, ResidencyLimits, StorageCapabilities, SubgroupContract,
    SubgroupOps,
};
use seismic_schedule::{contraction_hierarchy, contraction_physics};
use seismic_schedule::physics::ResourceGraph;
use seismic_schedule::planner::{
    evaluate_dag_plan_critical_path_with_resources, CandidateEligibility, DagLaunchNode,
    DagPlanCandidate, EventDemand, PhysicalCandidateSpec,
};
use seismic_schedule::planning::partition::{
    search_optimal_partition_plan_with_resources, GlobalSearchConfig, IdealTransitionObserver,
    OpBarrierFlags, ProductionIdealTransition, RegionAlternative, RegionCandidateContext,
    RegionProposals, StepOpPortDesc, StepOperatorNode, WireGeometry,
};
use seismic_schedule::planning::providers::{
    BoundaryTensorLayout, ContinuationSignature, EffectBarrierContract, ExecutableAlternative,
    ExecutionPhaseSpec, RegionCompositePayload, TypedOpExecutionPayload,
};
use seismic_schedule::planning::region_compose::{
    compose_region_for_device_spec, EntryPortBinding, EntryResourceEstimate, ParallelDomainSummary,
    RegionDispatchRegime, RegionEntryInput, RegionPortTarget, RegionSlotKey, RegionValueId,
};
use seismic_schedule::scratch::LaunchLocalSmemLayout;

const N: usize = 4;
const FULL_MASK: u8 = (1 << N) - 1;
const PAIRS: [(usize, usize); 6] = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];

#[derive(Clone, Debug)]
struct OracleWire {
    vid: RegionValueId,
    producer: usize,
    consumers: Vec<usize>,
    force_materialize: bool,
    byte_size: u64,
}

type WireSig = (u32, u8, Vec<u8>, Option<u8>, Vec<usize>);
type PathSig = (u8, Vec<u8>, Vec<WireSig>);
/// Cut-level live wire publication ledger at `emitted`: `value_id -> Some(write_bytes)` once
/// published by a first reader in the prefix, `None` while still unpublished with pending readers.
type LiveWireLedger = BTreeMap<u32, Option<u64>>;
type IndexedTransition = (u8, u8, u8, LiveWireLedger);

struct OracleModel {
    ideals: BTreeSet<u8>,
    oracle_legal: BTreeSet<u8>,
    old_ordered: BTreeSet<u8>,
    ordered_plans_count: usize,
    distinct_covers_count: usize,
    target_signatures: BTreeSet<PathSig>,
    oracle_transitions: BTreeSet<(u8, u8, u8)>,
    oracle_indexed_transitions: BTreeSet<IndexedTransition>,
    oracle_reduced_paths: usize,
}

struct TransitionVerificationSummary {
    prod_transitions_count: usize,
    prod_reconstructed_paths: usize,
    prod_signatures: BTreeSet<PathSig>,
}

fn live_wire_ledger_from_sig(sig: &PathSig, wires: &[OracleWire]) -> LiveWireLedger {
    sig.2
        .iter()
        .filter(|(_, _, _, _, pending)| !pending.is_empty())
        .map(|&(vid, _, _, first_reader, _)| {
            let bytes = wires.iter().find(|w| w.vid.0 == vid).unwrap().byte_size;
            (vid, first_reader.map(|_| bytes))
        })
        .collect()
}

fn build_oracle_model(
    deps: &[u8; N],
    h: &[u8; N],
    bad: &[u8; N],
    wires: &[OracleWire],
) -> OracleModel {
    // 1. Oracle ideals and connected order-convex legal groups.
    let ideals: BTreeSet<u8> = (0..=FULL_MASK)
        .filter(|&i| (0..N).all(|v| (i >> v) & 1 == 0 || (deps[v] & !i) == 0))
        .collect();
    let mut differences = BTreeSet::new();
    for &j in &ideals {
        for &i in &ideals {
            if (i & !j) == 0 && i != j {
                differences.insert(j ^ i);
            }
        }
    }
    let oracle_legal: BTreeSet<u8> = differences
        .into_iter()
        .filter(|&g| connected(g, h) && (0..N).all(|u| (g >> u) & 1 == 0 || (bad[u] & g) == 0))
        .collect();
    let old_ordered: BTreeSet<u8> = oracle_legal
        .iter()
        .copied()
        .filter(|&g| {
            let members: Vec<usize> = (0..N).filter(|&u| (g >> u) & 1 != 0).collect();
            members[1..]
                .iter()
                .all(|&u| (h[u] & ((1u8 << u) - 1) & g) != 0)
        })
        .collect();

    // 2. Unreduced ideal DP target set of complete cover + publication signatures.
    let mut dp: BTreeMap<u8, Vec<Vec<u8>>> = BTreeMap::new();
    dp.insert(0, vec![Vec::new()]);
    for &i in &ideals {
        let Some(paths) = dp.get(&i).cloned() else {
            continue;
        };
        for &g in &oracle_legal {
            if (i & g) != 0 || !ideals.contains(&(i | g)) {
                continue;
            }
            let entry = dp.entry(i | g).or_default();
            for p in &paths {
                let mut next = p.clone();
                next.push(g);
                entry.push(next);
            }
        }
    }
    let full_paths = &dp[&FULL_MASK];
    let target_signatures: BTreeSet<PathSig> = full_paths
        .iter()
        .map(|p| oracle_signature(p, wires, FULL_MASK))
        .collect();
    let distinct_covers: BTreeSet<Vec<u8>> = full_paths
        .iter()
        .map(|p| {
            let mut c = p.clone();
            c.sort_unstable();
            c
        })
        .collect();

    // 3. Independent reduced first-hole + competing-reader transition relation.
    let mut oracle_transitions = BTreeSet::new();
    let mut oracle_indexed_transitions = BTreeSet::new();
    let mut oracle_reduced_paths = 0usize;
    #[allow(clippy::too_many_arguments)]
    fn visit_oracle(
        emitted: u8,
        path: &mut Vec<u8>,
        ideals: &BTreeSet<u8>,
        legal: &BTreeSet<u8>,
        deps: &[u8; N],
        wires: &[OracleWire],
        transitions: &mut BTreeSet<(u8, u8, u8)>,
        indexed_transitions: &mut BTreeSet<IndexedTransition>,
        reduced_paths: &mut usize,
    ) {
        if emitted == FULL_MASK {
            *reduced_paths += 1;
            return;
        }
        let remaining = FULL_MASK ^ emitted;
        let mut need = remaining & remaining.wrapping_neg();
        let mut seen = BTreeSet::new();
        while need != 0 {
            let v = need & need.wrapping_neg();
            need ^= v;
            for &g in legal {
                if (emitted & g) != 0 || (g & v) == 0 || !seen.insert(g) {
                    continue;
                }
                for u in 0..N {
                    if (g >> u) & 1 != 0 {
                        need |= deps[u] & !(emitted | g);
                    }
                }
                for w in wires {
                    if w.consumers.iter().any(|&c| (g >> c) & 1 != 0) {
                        for &c in &w.consumers {
                            need |= (1u8 << c) & !(emitted | g);
                        }
                    }
                }
                let next_emitted = emitted | g;
                if !ideals.contains(&next_emitted) {
                    continue;
                }
                path.push(g);
                let sig = oracle_signature(path, wires, next_emitted);
                let live_ledger = live_wire_ledger_from_sig(&sig, wires);
                transitions.insert((emitted, g, next_emitted));
                indexed_transitions.insert((emitted, g, next_emitted, live_ledger));
                visit_oracle(
                    next_emitted,
                    path,
                    ideals,
                    legal,
                    deps,
                    wires,
                    transitions,
                    indexed_transitions,
                    reduced_paths,
                );
                path.pop();
            }
        }
    }
    visit_oracle(
        0,
        &mut Vec::new(),
        &ideals,
        &oracle_legal,
        deps,
        wires,
        &mut oracle_transitions,
        &mut oracle_indexed_transitions,
        &mut oracle_reduced_paths,
    );

    OracleModel {
        ideals,
        oracle_legal,
        old_ordered,
        ordered_plans_count: full_paths.len(),
        distinct_covers_count: distinct_covers.len(),
        target_signatures,
        oracle_transitions,
        oracle_indexed_transitions,
        oracle_reduced_paths,
    }
}

fn verify_production_transitions(
    colors: [u8; 6],
    deps: &[u8; N],
    wires: &[OracleWire],
    oracle: &OracleModel,
    prod_transitions: &[ProductionIdealTransition],
) -> Result<TransitionVerificationSummary, String> {
    let mut prod_edge_set: BTreeSet<(u8, u8, u8)> = BTreeSet::new();
    let mut prod_indexed_set: BTreeSet<IndexedTransition> = BTreeSet::new();

    // 1. Validate EVERY actual pre-dominance transition and its production materialization ledger.
    for tr in prod_transitions {
        let from_mask = mask_of(&tr.from_ideal);
        let group_mask = mask_of(&tr.group);
        let to_mask = mask_of(&tr.to_ideal);
        if group_mask == 0 || (from_mask & group_mask) != 0 || to_mask != (from_mask | group_mask) {
            return Err(format!(
                "invalid ideal transition ({from_mask:#b}, {group_mask:#b}, {to_mask:#b}) for colors={colors:?}"
            ));
        }
        if !oracle.ideals.contains(&from_mask) || !oracle.ideals.contains(&to_mask) {
            return Err(format!(
                "non-ideal state in transition ({from_mask:#b} -> {to_mask:#b}) for colors={colors:?}"
            ));
        }
        if !oracle.oracle_legal.contains(&group_mask) {
            return Err(format!(
                "illegal group {group_mask:#b} expanded by production DP for colors={colors:?}"
            ));
        }

        let path_masks: Vec<u8> = tr.prefix_regions.iter().map(|r| mask_of(r)).collect();
        let sig = oracle_signature(&path_masks, wires, to_mask);

        // 1a. Verify cumulative materialized_bytes in production ledger.
        let expected_bytes: u64 = sig
            .2
            .iter()
            .map(|(vid, ..)| wires.iter().find(|w| w.vid.0 == *vid).unwrap().byte_size)
            .sum();
        if tr.ledger.materialized_bytes != expected_bytes {
            return Err(format!(
                "production ledger materialized_bytes mismatch at ideal {to_mask:#b} path={path_masks:?}: actual={} expected={} for colors={colors:?}",
                tr.ledger.materialized_bytes, expected_bytes
            ));
        }

        // 1b. Verify live producer interfaces (pending consumers + per-wire publication state).
        let mut expected_live_producers = Vec::new();
        for (ridx, &prod_g) in path_masks.iter().enumerate() {
            let pending_consumers: Vec<usize> = (0..N)
                .filter(|&c| (to_mask >> c) & 1 == 0 && (deps[c] & prod_g) != 0)
                .collect();
            if pending_consumers.is_empty() {
                continue;
            }
            let live_wires: Vec<(u32, Option<u64>)> = sig
                .2
                .iter()
                .filter(|&&(_, p_g, _, _, ref pending)| p_g == prod_g && !pending.is_empty())
                .map(|&(vid, _, _, first_reader, _)| {
                    let bytes = wires.iter().find(|w| w.vid.0 == vid).unwrap().byte_size;
                    (vid, first_reader.map(|_| bytes))
                })
                .collect();
            expected_live_producers.push((ridx, pending_consumers, live_wires));
        }
        let actual_live_producers: Vec<(usize, Vec<usize>, Vec<(u32, Option<u64>)>)> = tr
            .ledger
            .live_producers
            .iter()
            .map(|lp| {
                (
                    lp.producer_region_idx,
                    lp.pending_consumers.clone(),
                    lp.live_wires
                        .iter()
                        .map(|w| (w.value_id.0, w.published_global_bytes))
                        .collect(),
                )
            })
            .collect();
        if actual_live_producers != expected_live_producers {
            return Err(format!(
                "production live_producers ledger mismatch at ideal {to_mask:#b} path={path_masks:?}: actual={actual_live_producers:?} expected={expected_live_producers:?} for colors={colors:?}"
            ));
        }

        // 1c. Verify per-edge publication & prerequisite bytes whenever full prefix DAG was built.
        if let Some(region_edges) = &tr.ledger.region_edges {
            let mut expected_edges: BTreeMap<(usize, usize), (u64, u64)> = BTreeMap::new();
            for (prod_idx, &prod_g) in path_masks.iter().enumerate() {
                for (cons_idx, &cons_g) in path_masks.iter().enumerate() {
                    if prod_idx == cons_idx {
                        continue;
                    }
                    let has_dep = (0..N)
                        .any(|c| (cons_g >> c) & 1 != 0 && (deps[c] & prod_g) != 0);
                    if !has_dep {
                        continue;
                    }
                    let mut traffic = 0u64;
                    let mut prereq = 0u64;
                    for &(vid, p_g, ref readers, first_reader, _) in &sig.2 {
                        if p_g == prod_g && readers.contains(&cons_g) {
                            let b = wires.iter().find(|w| w.vid.0 == vid).unwrap().byte_size;
                            traffic += b;
                            if first_reader == Some(cons_g) {
                                traffic += b;
                            } else {
                                prereq += b;
                            }
                        }
                    }
                    expected_edges.insert((prod_idx, cons_idx), (traffic, prereq));
                }
            }
            let actual_edges: BTreeMap<(usize, usize), (u64, u64)> = region_edges
                .iter()
                .map(|e| {
                    (
                        (e.from_region_idx, e.to_region_idx),
                        (e.traffic_global_bytes, e.prerequisite_global_bytes),
                    )
                })
                .collect();
            if actual_edges != expected_edges {
                return Err(format!(
                    "production prefix DAG edge traffic/prerequisite mismatch at ideal {to_mask:#b} path={path_masks:?}: actual={actual_edges:?} expected={expected_edges:?} for colors={colors:?}"
                ));
            }
        }

        // Extract the production cut-level wire publication ledger directly from `tr.ledger`.
        let mut actual_live_wire_ledger: LiveWireLedger = BTreeMap::new();
        for lp in &tr.ledger.live_producers {
            for w in &lp.live_wires {
                actual_live_wire_ledger.insert(w.value_id.0, w.published_global_bytes);
            }
        }
        prod_edge_set.insert((from_mask, group_mask, to_mask));
        prod_indexed_set.insert((from_mask, group_mask, to_mask, actual_live_wire_ledger));
    }

    // 2. Exact per-ideal transition-set and `(emitted_ideal, materialization_ledger)`-indexed
    //    equality against the oracle's reduced competing-reader transition relation.
    if prod_edge_set != oracle.oracle_transitions {
        let missing: Vec<_> = oracle
            .oracle_transitions
            .difference(&prod_edge_set)
            .copied()
            .collect();
        let extra: Vec<_> = prod_edge_set
            .difference(&oracle.oracle_transitions)
            .copied()
            .collect();
        return Err(format!(
            "production ideal transition graph mismatch for colors={colors:?}: missing={missing:?} extra={extra:?}"
        ));
    }
    if prod_indexed_set != oracle.oracle_indexed_transitions {
        let missing: Vec<_> = oracle
            .oracle_indexed_transitions
            .difference(&prod_indexed_set)
            .cloned()
            .collect();
        let extra: Vec<_> = prod_indexed_set
            .difference(&oracle.oracle_indexed_transitions)
            .cloned()
            .collect();
        return Err(format!(
            "production (ideal, materialization_ledger)-indexed transition mismatch for colors={colors:?}: missing={missing:?} extra={extra:?}"
        ));
    }

    // 3. Reconstruct ALL complete paths & signatures strictly from the ACTUAL production
    //    transition graph and assert exact set equality against the UNREDUCED oracle!
    let mut outgoing: BTreeMap<u8, Vec<(u8, u8)>> = BTreeMap::new();
    for &(from_mask, group_mask, to_mask) in &prod_edge_set {
        outgoing.entry(from_mask).or_default().push((group_mask, to_mask));
    }
    let mut prod_signatures: BTreeSet<PathSig> = BTreeSet::new();
    let mut prod_reconstructed_paths = 0usize;
    fn reconstruct_from_production(
        emitted: u8,
        path: &mut Vec<u8>,
        outgoing: &BTreeMap<u8, Vec<(u8, u8)>>,
        prod_indexed_set: &BTreeSet<IndexedTransition>,
        wires: &[OracleWire],
        prod_signatures: &mut BTreeSet<PathSig>,
        prod_reconstructed_paths: &mut usize,
    ) -> Result<(), String> {
        if emitted == FULL_MASK {
            prod_signatures.insert(oracle_signature(path, wires, FULL_MASK));
            *prod_reconstructed_paths += 1;
            return Ok(());
        }
        let Some(edges) = outgoing.get(&emitted) else {
            return Ok(());
        };
        for &(group_mask, to_mask) in edges {
            path.push(group_mask);
            let step_sig = oracle_signature(path, wires, to_mask);
            let step_ledger = live_wire_ledger_from_sig(&step_sig, wires);
            if !prod_indexed_set.contains(&(emitted, group_mask, to_mask, step_ledger.clone())) {
                return Err(format!(
                    "reconstructed production path {path:?} step ({emitted:#b}, {group_mask:#b}, {to_mask:#b}) missing live ledger {step_ledger:?} in observed production transitions"
                ));
            }
            reconstruct_from_production(
                to_mask,
                path,
                outgoing,
                prod_indexed_set,
                wires,
                prod_signatures,
                prod_reconstructed_paths,
            )?;
            path.pop();
        }
        Ok(())
    }
    reconstruct_from_production(
        0,
        &mut Vec::new(),
        &outgoing,
        &prod_indexed_set,
        wires,
        &mut prod_signatures,
        &mut prod_reconstructed_paths,
    )?;

    if prod_signatures != oracle.target_signatures {
        let missing: Vec<_> = oracle
            .target_signatures
            .difference(&prod_signatures)
            .cloned()
            .collect();
        let extra: Vec<_> = prod_signatures
            .difference(&oracle.target_signatures)
            .cloned()
            .collect();
        return Err(format!(
            "production-reconstructed signature set != unreduced oracle target_signatures for colors={colors:?}: missing={missing:?} extra={extra:?}"
        ));
    }

    Ok(TransitionVerificationSummary {
        prod_transitions_count: prod_edge_set.len(),
        prod_reconstructed_paths,
        prod_signatures,
    })
}

fn mask_of(positions: &[usize]) -> u8 {
    positions.iter().fold(0u8, |m, &p| m | (1u8 << p))
}

fn connected(mask: u8, h: &[u8; N]) -> bool {
    if mask == 0 {
        return false;
    }
    let mut reached = mask & mask.wrapping_neg();
    loop {
        let mut next = reached;
        for u in 0..N {
            if (reached >> u) & 1 != 0 {
                next |= h[u] & mask;
            }
        }
        if next == reached {
            return next == mask;
        }
        reached = next;
    }
}

fn test_gpu_device() -> DeviceSpec {
    let mut storage = StorageCapabilities::default();
    storage.workgroup_16bit = true;
    storage.storage_buffer_16bit = true;
    storage.shader_float16 = true;
    storage.shader_int8 = true;
    storage.shader_int16 = true;
    storage.shader_int64 = true;
    storage.buffer_int64_atomics = true;
    storage.shader_fma_float32 = true;
    let capabilities = DeviceCapabilities {
        subgroup: SubgroupContract::GuaranteedFixed(32),
        subgroup_ops: SubgroupOps {
            basic: true,
            vote: true,
            ballot: true,
            shuffle: true,
            arithmetic: true,
            quad: true,
        },
        matrix_atoms: Vec::new(),
        packed_dots: Vec::new(),
        storage,
        float_controls: Default::default(),
        execution_mode_edges: Vec::new(),
    };
    let limits = HardExecutionLimits {
        max_threads_per_cta: 1024,
        max_subgroups_per_cta: None,
        max_local_size: [1024, 1024, 64],
        residency: ResidencyLimits::Reported(ReportedResidency {
            max_ctas_per_sm: 16,
            max_warps_per_sm: 48,
            max_regs_per_thread: 255,
            max_regs_per_sm: 65_536,
            reg_alloc_granularity: 8,
        }),
        max_smem_bytes_per_cta: 96 * 1024,
        max_static_smem_bytes_per_cta: 96 * 1024,
        reserved_smem_bytes_per_cta: 0,
        max_param_bytes: 4096,
        max_grid_dim: [65_535, 65_535, 65_535],
        min_buffer_alignment_bytes: 256,
        supports_in_dispatch_host_poll: true,
    };
    let hierarchy = contraction_hierarchy(64, false, 32.0, 128.0, 1000.0, 3000.0);
    DeviceSpec::try_new(
        PhysicalIdentity::Host {
            machine: "s3-differential-gpu".into(),
        },
        capabilities,
        limits,
        DialectVersionFloor::CudaPtx {
            sm_arch: 86,
            ptx_major: 8,
            ptx_minor: 0,
        },
        hierarchy,
    )
    .expect("valid S3 test DeviceSpec")
}

fn test_gpu_physics() -> DevicePhysics {
    let device = test_gpu_device();
    contraction_physics(&device, 32.0, 128.0, 1000.0, 3000.0)
}

fn make_port(
    port_name: String,
    vid: RegionValueId,
    byte_size: u64,
    escaped_external: bool,
    has_implicit_or_inverse_consumer: bool,
    has_external_state_effect: bool,
) -> StepOpPortDesc {
    StepOpPortDesc {
        port_name,
        value_id: Some(vid),
        dtype: DType::F32,
        repr: dense(DType::F32),
        geometry: WireGeometry::dense_row(4, DType::F32),
        byte_size,
        escaped_external,
        has_implicit_or_inverse_consumer,
        has_external_state_effect,
    }
}

fn build_colored_case(
    colors: [u8; 6],
) -> (
    Vec<StepOperatorNode>,
    Vec<Vec<usize>>,
    [u8; N],
    [u8; N],
    [u8; N],
    Vec<OracleWire>,
) {
    let mut deps = [0u8; N];
    let mut h = [0u8; N];
    let mut bad = [0u8; N];
    let mut predecessors = vec![Vec::<usize>::new(); N];
    let mut nodes: Vec<StepOperatorNode> = (0..N)
        .map(|i| StepOperatorNode {
            node_idx: i,
            entry_name: format!("op_{i}"),
            bindings_signature: "s3".into(),
            regime: RegionDispatchRegime::General,
            parallel_domain: ParallelDomainSummary {
                row_extent: Some("M".into()),
                col_extent: Some("N".into()),
                row_owned_cta: true,
            },
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            inputs: Vec::new(),
            outputs: Vec::new(),
        })
        .collect();

    let mut next_vid = 0u32;
    let mut bundle_vids: [Option<[RegionValueId; 2]>; N] = [None; N];
    let mut wires: BTreeMap<RegionValueId, OracleWire> = BTreeMap::new();
    let mut input_counter = 0usize;

    for (&(u, v), &color) in PAIRS.iter().zip(&colors) {
        if color == 0 {
            continue;
        }
        deps[v] |= 1u8 << u;
        predecessors[v].push(u);
        match color {
            1 => {
                // Pure required order (control dependency without data wire).
                bad[u] |= 1u8 << v;
                bad[v] |= 1u8 << u;
            }
            2 => {
                // Fresh private elidable value.
                h[u] |= 1u8 << v;
                h[v] |= 1u8 << u;
                let vid = RegionValueId(next_vid);
                next_vid += 1;
                let bytes = 16u64 + u64::from(vid.0) * 4;
                nodes[u].outputs.push(make_port(
                    format!("out_w{}", vid.0),
                    vid,
                    bytes,
                    false,
                    false,
                    false,
                ));
                nodes[v].inputs.push(make_port(
                    format!("in_w{}_{}", vid.0, input_counter),
                    vid,
                    bytes,
                    false,
                    false,
                    false,
                ));
                input_counter += 1;
                wires.insert(
                    vid,
                    OracleWire {
                        vid,
                        producer: u,
                        consumers: vec![v],
                        force_materialize: false,
                        byte_size: bytes,
                    },
                );
            }
            3 => {
                // Shared bundle of 2 named wires with repeated ports `[v, v]` per consumer.
                bad[u] |= 1u8 << v;
                bad[v] |= 1u8 << u;
                let vids = *bundle_vids[u].get_or_insert_with(|| {
                    let a = RegionValueId(next_vid);
                    let b = RegionValueId(next_vid + 1);
                    next_vid += 2;
                    for vid in [a, b] {
                        let bytes = 16u64 + u64::from(vid.0) * 4;
                        nodes[u].outputs.push(make_port(
                            format!("out_w{}", vid.0),
                            vid,
                            bytes,
                            true,
                            false,
                            false,
                        ));
                        wires.insert(
                            vid,
                            OracleWire {
                                vid,
                                producer: u,
                                consumers: Vec::new(),
                                force_materialize: true,
                                byte_size: bytes,
                            },
                        );
                    }
                    [a, b]
                });
                for vid in vids {
                    let bytes = wires[&vid].byte_size;
                    for _ in 0..2 {
                        nodes[v].inputs.push(make_port(
                            format!("in_w{}_{}", vid.0, input_counter),
                            vid,
                            bytes,
                            true,
                            false,
                            false,
                        ));
                        input_counter += 1;
                        wires.get_mut(&vid).unwrap().consumers.push(v);
                    }
                }
            }
            4 => {
                // Externally retained value.
                bad[u] |= 1u8 << v;
                bad[v] |= 1u8 << u;
                let vid = RegionValueId(next_vid);
                next_vid += 1;
                let bytes = 16u64 + u64::from(vid.0) * 4;
                nodes[u].outputs.push(make_port(
                    format!("out_w{}", vid.0),
                    vid,
                    bytes,
                    true,
                    false,
                    false,
                ));
                nodes[v].inputs.push(make_port(
                    format!("in_w{}_{}", vid.0, input_counter),
                    vid,
                    bytes,
                    true,
                    false,
                    false,
                ));
                input_counter += 1;
                wires.insert(
                    vid,
                    OracleWire {
                        vid,
                        producer: u,
                        consumers: vec![v],
                        force_materialize: true,
                        byte_size: bytes,
                    },
                );
            }
            _ => unreachable!(),
        }
    }

    // Shared consumers of any wire are horizontal siblings in H.
    for w in wires.values() {
        let distinct: BTreeSet<usize> = w.consumers.iter().copied().collect();
        let list: Vec<usize> = distinct.into_iter().collect();
        for i in 0..list.len() {
            for j in (i + 1)..list.len() {
                h[list[i]] |= 1u8 << list[j];
                h[list[j]] |= 1u8 << list[i];
            }
        }
    }

    (
        nodes,
        predecessors,
        deps,
        h,
        bad,
        wires.into_values().collect(),
    )
}

fn oracle_signature(path: &[u8], wires: &[OracleWire], emitted: u8) -> PathSig {
    let mut owner = [0u8; N];
    for &g in path {
        for v in 0..N {
            if (g >> v) & 1 != 0 {
                owner[v] = g;
            }
        }
    }
    let mut cover: Vec<u8> = path.to_vec();
    cover.sort_unstable();
    let mut backings = Vec::new();
    for w in wires {
        let prod_g = owner[w.producer];
        if prod_g == 0 {
            continue;
        }
        let mut readers_in_order = Vec::new();
        for &g in path {
            if g != prod_g && w.consumers.iter().any(|&c| (g >> c) & 1 != 0) {
                readers_in_order.push(g);
            }
        }
        let first_reader = readers_in_order.first().copied();
        let mut readers_sorted = readers_in_order;
        readers_sorted.sort_unstable();
        let pending: Vec<usize> = w
            .consumers
            .iter()
            .copied()
            .filter(|&c| owner[c] == 0)
            .collect();
        if !readers_sorted.is_empty() || !pending.is_empty() || w.force_materialize {
            backings.push((w.vid.0, prod_g, readers_sorted, first_reader, pending));
        }
    }
    backings.sort();
    (emitted, cover, backings)
}

fn synthetic_region_alternative(ctx: &RegionCandidateContext<'_>) -> RegionAlternative {
    let elided: HashSet<RegionValueId> = ctx.elided_values.iter().copied().collect();
    let mut inputs = Vec::new();
    let mut escaping_outputs = Vec::new();
    for &pos in ctx.node_positions {
        for inp in &ctx.nodes[pos].inputs {
            if inp.value_id.is_none_or(|vid| !elided.contains(&vid)) {
                inputs.push(BoundaryTensorLayout::global_row_major(
                    inp.port_name.clone(),
                    Some(inp.repr),
                    16,
                ));
            }
        }
        for out in &ctx.nodes[pos].outputs {
            if out.value_id.is_none_or(|vid| !elided.contains(&vid)) {
                escaping_outputs.push(BoundaryTensorLayout::global_row_major(
                    out.port_name.clone(),
                    Some(out.repr),
                    16,
                ));
            }
        }
    }
    let continuation =
        ContinuationSignature::global_row_major(None, 16, &CandidateEligibility::generic())
            .with_inputs(inputs)
            .with_escaping_outputs(escaping_outputs);
    let node_indices: Vec<usize> = ctx
        .node_positions
        .iter()
        .map(|&p| ctx.nodes[p].node_idx)
        .collect();
    let spec = PhysicalCandidateSpec {
        id: format!("s3_{:?}", ctx.node_positions),
        block_threads: 32,
        subgroup_width: 32,
        estimated_grid: [1, 1, 1],
        smem_bytes: 0,
        regs_per_thread: 16,
        union_tax_extra_regs: 0,
        compute: seismic_schedule::planner::ComputeDemand::vector_fp32(64.0),
        link_us: 0.0,
        global_bytes: 256,
        l2_bytes: 0,
        repeated_read_bytes: 0,
        instruction_demand: Default::default(),
        workgroup_traffic: None,
        dynamic_barriers_per_cta: EventDemand::Exact(0),
        launch_count: 1,
    };
    RegionAlternative {
        exchange: None,
        alternative: ExecutableAlternative {
            payload: TypedOpExecutionPayload::RegionComposite(RegionCompositePayload {
                node_indices,
                is_horizontal_sibling: ctx.is_horizontal_sibling,
                equal_col_extent: ctx.equal_col_extent,
            }),
            diagnostic_label: "s3_oracle_region",
            phases: vec![ExecutionPhaseSpec::single_launch(0, "s3_oracle_exec")],
            selected_planes: Vec::new(),
            local_temps: Vec::new(),
            eligibility: CandidateEligibility::generic(),
            proof_obligations: Vec::new(),
            bind_requirements: Vec::new(),
            physical_spec: spec,
        },
        local_layout: LaunchLocalSmemLayout {
            total_smem_bytes: 0,
            allocations: Vec::new(),
        },
        derived_fences: Vec::new(),
        continuation,
        effects: EffectBarrierContract::from_fences(&[], false, false),
        internal_edges: Vec::new(),
        internal_global_bytes: 0,
        origin_sub_dags: Vec::new(),
        launch_units: Vec::new(),
    }
}

#[test]
fn s3_oracle_5_label_end_to_end_differential() {
    let physics = test_gpu_physics();
    let resources = ResourceGraph::from_physics(&physics);

    let mut total_ideals = 0usize;
    let mut total_groups = 0usize;
    let mut total_missing_old = 0usize;
    let mut total_ordered_plans = 0usize;
    let mut total_covers = 0usize;
    let mut total_full_signatures = 0usize;
    let mut total_prod_reconstructed_paths = 0usize;
    let mut total_prod_transitions = 0usize;

    for code in 0..(5usize.pow(6)) {
        let mut x = code;
        let mut colors = [0u8; 6];
        for c in &mut colors {
            *c = (x % 5) as u8;
            x /= 5;
        }
        let (nodes, predecessors, deps, h, bad, wires) = build_colored_case(colors);
        let oracle = build_oracle_model(&deps, &h, &bad, &wires);

        // Run Rust `search_optimal_partition_plan_with_resources` end-to-end and observe
        // EVERY pre-dominance production transition `(from_ideal, group, to_ideal, ledger)`!
        let mut observed_groups: BTreeSet<u8> = BTreeSet::new();
        let captured_transitions: RefCell<Vec<ProductionIdealTransition>> =
            RefCell::new(Vec::new());
        let observer_fn = |tr: ProductionIdealTransition| {
            captured_transitions.borrow_mut().push(tr);
        };
        let config = GlobalSearchConfig {
            predecessors: Some(&predecessors),
            transition_observer: Some(IdealTransitionObserver(&observer_fn)),
            ..Default::default()
        };
        let (result, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &config,
            |ctx| {
                let g = mask_of(ctx.node_positions);
                assert!(
                    observed_groups.insert(g),
                    "duplicate group {g:#b} offered for colors={colors:?}"
                );
                // Check elided values & bytes for this group against the oracle.
                let expected_elided: Vec<RegionValueId> = wires
                    .iter()
                    .filter(|w| {
                        !w.force_materialize
                            && (g >> w.producer) & 1 != 0
                            && w.consumers.len() == 1
                            && (g >> w.consumers[0]) & 1 != 0
                    })
                    .map(|w| w.vid)
                    .collect();
                let expected_elided_bytes: u64 = wires
                    .iter()
                    .filter(|w| expected_elided.contains(&w.vid))
                    .map(|w| w.byte_size)
                    .sum();
                assert_eq!(ctx.elided_values, expected_elided.as_slice());
                assert_eq!(ctx.elided_bytes, expected_elided_bytes);

                Ok(RegionProposals::from(vec![(
                    synthetic_region_alternative(ctx),
                    (),
                )]))
            },
        )
        .expect("every 4-vertex DAG has a valid partition");

        assert_eq!(
            observed_groups, oracle.oracle_legal,
            "Rust structural_extensions mismatch for colors={colors:?}"
        );

        // Verify the ACTUAL pre-dominance production transition graph indexed by
        // `(emitted_ideal, materialization_ledger)` and exact set equality of
        // production-reconstructed signatures against the UNREDUCED oracle `target_signatures`!
        let prod_transitions = captured_transitions.into_inner();
        let summary = verify_production_transitions(
            colors,
            &deps,
            &wires,
            &oracle,
            &prod_transitions,
        )
        .unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(summary.prod_reconstructed_paths, oracle.oracle_reduced_paths);
        assert_eq!(summary.prod_signatures, oracle.target_signatures);

        // Verify winning terminal `materialize` backings and `winning_dag` publication edges.
        let winning_path: Vec<u8> = result
            .plan
            .regions
            .iter()
            .map(|r| mask_of(&r.node_indices))
            .collect();
        let winning_sig = oracle_signature(&winning_path, &wires, FULL_MASK);
        assert!(
            summary.prod_signatures.contains(&winning_sig),
            "winning partition signature not in production-reconstructed target set for colors={colors:?}"
        );

        let expected_backing_bytes: u64 = winning_sig
            .2
            .iter()
            .map(|(vid, ..)| wires.iter().find(|w| w.vid.0 == *vid).unwrap().byte_size)
            .sum();
        assert_eq!(
            result.plan.fused_scratch_bytes(),
            expected_backing_bytes,
            "terminal scratch_backings bytes mismatch for colors={colors:?}"
        );
        assert_eq!(result.plan.scratch_backings.len(), winning_sig.2.len());
        for backing in &result.plan.scratch_backings {
            let entry = winning_sig
                .2
                .iter()
                .find(|(vid, ..)| *vid == backing.value_id.0)
                .expect("terminal backing must be in oracle signature");
            let prod_mask = mask_of(&result.plan.regions[backing.producer_region].node_indices);
            assert_eq!(prod_mask, entry.1);
            let mut cons_masks: Vec<u8> = backing
                .consumer_regions
                .iter()
                .map(|&r| mask_of(&result.plan.regions[r].node_indices))
                .collect();
            cons_masks.sort_unstable();
            assert_eq!(cons_masks, entry.2);
        }

        // Verify `winning_dag.edges` (from `build_prefix_dag`) match per-edge publication traffic.
        let mut expected_edge_traffic: BTreeMap<(usize, usize), u64> = BTreeMap::new();
        for (prod_idx, &prod_g) in winning_path.iter().enumerate() {
            for (cons_idx, &cons_g) in winning_path.iter().enumerate() {
                if prod_idx == cons_idx {
                    continue;
                }
                let has_dep = (0..N).any(|c| {
                    (cons_g >> c) & 1 != 0 && (deps[c] & prod_g) != 0
                });
                if !has_dep {
                    continue;
                }
                let mut traffic = 0u64;
                for &(vid, p_g, ref readers, first_reader, _) in &winning_sig.2 {
                    if p_g == prod_g && readers.contains(&cons_g) {
                        let b = wires.iter().find(|w| w.vid.0 == vid).unwrap().byte_size;
                        traffic += b;
                        if first_reader == Some(cons_g) {
                            traffic += b;
                        }
                    }
                }
                expected_edge_traffic.insert((prod_idx, cons_idx), traffic);
            }
        }
        let actual_edge_traffic: BTreeMap<(usize, usize), u64> = result
            .winning_dag
            .edges
            .iter()
            .map(|e| ((e.from, e.to), e.traffic.global))
            .collect();
        assert_eq!(
            actual_edge_traffic, expected_edge_traffic,
            "winning_dag publication edges mismatch for colors={colors:?}"
        );

        total_ideals += oracle.ideals.len();
        total_groups += observed_groups.len();
        total_missing_old += oracle.oracle_legal.difference(&oracle.old_ordered).count();
        total_ordered_plans += oracle.ordered_plans_count;
        total_covers += oracle.distinct_covers_count;
        total_full_signatures += summary.prod_signatures.len();
        total_prod_reconstructed_paths += summary.prod_reconstructed_paths;
        total_prod_transitions += summary.prod_transitions_count;
    }

    assert_eq!(total_ideals, 90_400);
    assert_eq!(total_groups, 76_181);
    assert_eq!(total_missing_old, 329);
    assert_eq!(total_ordered_plans, 46_187);
    assert_eq!(total_covers, 30_164);
    assert_eq!(total_full_signatures, 30_638);
    assert_eq!(total_prod_reconstructed_paths, 32_300);
    assert!(total_prod_transitions > 0);
}

#[test]
fn s3_negative_control_missing_transition_with_identical_group_union_is_caught() {
    // 0 -> 1 and 0 -> 2 share a 2-wire bundle with repeated ports; 3 is independent.
    // PAIRS = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)] -> colors = [3, 3, 0, 0, 0, 0].
    // Legal groups: {0}, {1}, {2}, {3}, {1, 2}.
    // Competing-reader transitions include BOTH:
    //   - ({0, 1}, {2}, {0, 1, 2})  (first reader = [1])
    //   - ({0, 2}, {1}, {0, 1, 2})  (first reader = [2])
    // Removing ONLY ({0, 2}, {1}, {0, 1, 2}) keeps the union of groups across all
    // transitions IDENTICAL ({0}, {1}, {2}, {3}, {1, 2}) AND keeps the winning
    // partition [[0], [1, 2], [3]] unchanged, yet loses the valid competing-reader
    // signature where [2] publishes before [1].
    let colors = [3, 3, 0, 0, 0, 0];
    let (nodes, predecessors, deps, h, bad, wires) = build_colored_case(colors);
    let oracle = build_oracle_model(&deps, &h, &bad, &wires);
    let physics = test_gpu_physics();
    let resources = ResourceGraph::from_physics(&physics);

    let captured: RefCell<Vec<ProductionIdealTransition>> = RefCell::new(Vec::new());
    let observer_fn = |tr: ProductionIdealTransition| {
        captured.borrow_mut().push(tr);
    };
    let config = GlobalSearchConfig {
        predecessors: Some(&predecessors),
        transition_observer: Some(IdealTransitionObserver(&observer_fn)),
        ..Default::default()
    };
    let (result, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &config,
        |ctx| {
            Ok(RegionProposals::from(vec![(
                synthetic_region_alternative(ctx),
                (),
            )]))
        },
    )
    .expect("competing-reader 4-vertex DAG must partition");
    let prod_transitions = captured.into_inner();

    // Positive control: the unmodified production transition trace passes completely.
    let ok = verify_production_transitions(colors, &deps, &wires, &oracle, &prod_transitions)
        .expect("unmodified production transitions must pass differential verification");
    assert_eq!(ok.prod_signatures, oracle.target_signatures);

    // Negative Control A: remove ONE valid transition ({0, 2} --{1}--> {0, 1, 2})
    // while keeping the union of groups AND the winning signature 100% identical.
    let dropped_from = mask_of(&[0, 2]);
    let dropped_group = mask_of(&[1]);
    let dropped_to = mask_of(&[0, 1, 2]);
    let mutated_missing_transition: Vec<ProductionIdealTransition> = prod_transitions
        .iter()
        .filter(|tr| {
            !(mask_of(&tr.from_ideal) == dropped_from
                && mask_of(&tr.group) == dropped_group
                && mask_of(&tr.to_ideal) == dropped_to)
        })
        .cloned()
        .collect();
    assert!(
        mutated_missing_transition.len() < prod_transitions.len(),
        "test setup must actually remove transition ({dropped_from:#b}, {dropped_group:#b}, {dropped_to:#b})"
    );

    // Prove the old group-union + winning-signature checks would have MISSED this defect:
    let mutated_group_union: BTreeSet<u8> = mutated_missing_transition
        .iter()
        .map(|tr| mask_of(&tr.group))
        .collect();
    assert_eq!(
        mutated_group_union, oracle.oracle_legal,
        "negative control requires identical group union across remaining transitions"
    );
    let winning_path: Vec<u8> = result
        .plan
        .regions
        .iter()
        .map(|r| mask_of(&r.node_indices))
        .collect();
    let winning_sig = oracle_signature(&winning_path, &wires, FULL_MASK);
    assert!(
        oracle.target_signatures.contains(&winning_sig),
        "winning signature remains valid even when the competing-reader transition is lost"
    );

    // Prove our new transition-indexed differential check CATCHES the single missing transition:
    let err = verify_production_transitions(
        colors,
        &deps,
        &wires,
        &oracle,
        &mutated_missing_transition,
    )
    .err()
    .expect("missing transition at ideal {0, 2} -> {0, 1, 2} must be caught");
    assert!(
        err.contains("production ideal transition graph mismatch"),
        "unexpected error message: {err}"
    );

    // Also prove directly that reconstructing signatures from the mutated transition graph
    // loses the competing-reader signature [[0], [2], [1], [3]] vs `oracle.target_signatures`:
    let mut mutated_outgoing: BTreeMap<u8, BTreeSet<(u8, u8)>> = BTreeMap::new();
    for tr in &mutated_missing_transition {
        mutated_outgoing
            .entry(mask_of(&tr.from_ideal))
            .or_default()
            .insert((mask_of(&tr.group), mask_of(&tr.to_ideal)));
    }
    let mut mutated_sigs = BTreeSet::new();
    fn walk(
        emitted: u8,
        path: &mut Vec<u8>,
        outgoing: &BTreeMap<u8, BTreeSet<(u8, u8)>>,
        wires: &[OracleWire],
        sigs: &mut BTreeSet<PathSig>,
    ) {
        if emitted == FULL_MASK {
            sigs.insert(oracle_signature(path, wires, FULL_MASK));
            return;
        }
        if let Some(edges) = outgoing.get(&emitted) {
            for &(g, next) in edges {
                path.push(g);
                walk(next, path, outgoing, wires, sigs);
                path.pop();
            }
        }
    }
    walk(0, &mut Vec::new(), &mutated_outgoing, &wires, &mut mutated_sigs);
    assert_ne!(
        mutated_sigs, oracle.target_signatures,
        "reconstructed signature set must strictly shrink when one valid transition is removed"
    );
    let lost_competing_reader_sig = oracle_signature(
        &[mask_of(&[0]), mask_of(&[2]), mask_of(&[1]), mask_of(&[3])],
        &wires,
        FULL_MASK,
    );
    assert!(oracle.target_signatures.contains(&lost_competing_reader_sig));
    assert!(!mutated_sigs.contains(&lost_competing_reader_sig));

    // Negative Control B: keep ALL (from_ideal, group, to_ideal) transitions AND group union
    // intact, but corrupt ONE wire publication entry in the materialization ledger
    // (marking an already-published shared wire as unpublished at ideal {0, 1}).
    let mut mutated_ledger = prod_transitions.clone();
    let mut corrupted = false;
    for tr in &mut mutated_ledger {
        if mask_of(&tr.from_ideal) == mask_of(&[0])
            && mask_of(&tr.group) == mask_of(&[1])
            && mask_of(&tr.to_ideal) == mask_of(&[0, 1])
        {
            for lp in &mut tr.ledger.live_producers {
                if let Some(w) = lp
                    .live_wires
                    .iter_mut()
                    .find(|w| w.published_global_bytes.is_some())
                {
                    w.published_global_bytes = None;
                    corrupted = true;
                    break;
                }
            }
        }
    }
    assert!(corrupted, "test setup must corrupt one published wire entry");
    let ledger_err = verify_production_transitions(
        colors,
        &deps,
        &wires,
        &oracle,
        &mutated_ledger,
    )
    .err()
    .expect("corrupted materialization/publication ledger must be caught");
    assert!(
        ledger_err.contains("live_producers ledger mismatch"),
        "unexpected ledger error message: {ledger_err}"
    );
}

#[test]
fn s3_noncontiguous_order_convex_join_0_2_3_is_offered_and_selectable() {
    // Canonical S3 fixture from S3-design.md: 0 -> 3 <- 2 with isolated 1.
    // PAIRS = [(0,1), (0,2), (0,3), (1,2), (1,3), (2,3)] -> colors = [0, 0, 2, 0, 0, 2].
    let (nodes, predecessors, ..) = build_colored_case([0, 0, 2, 0, 0, 2]);
    let physics = test_gpu_physics();
    let resources = ResourceGraph::from_physics(&physics);
    let config = GlobalSearchConfig {
        predecessors: Some(&predecessors),
        ..Default::default()
    };

    let mut saw_0_2_3 = false;
    let (result, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &config,
        |ctx| {
            if ctx.node_positions == [0, 2, 3] {
                saw_0_2_3 = true;
                assert_eq!(ctx.elided_values.len(), 2);
                Ok(RegionProposals::from(vec![(
                    synthetic_region_alternative(ctx),
                    (),
                )]))
            } else if ctx.node_positions == [1] {
                Ok(RegionProposals::from(vec![(
                    synthetic_region_alternative(ctx),
                    (),
                )]))
            } else {
                // Only admit `[0, 2, 3]` and `[1]` so the search MUST select the noncontiguous join.
                Ok(RegionProposals::from(Vec::new()))
            }
        },
    )
    .expect("noncontiguous join {[0,2,3], [1]} must be selectable");

    assert!(saw_0_2_3, "structural_extensions must offer [0, 2, 3]");
    assert_eq!(result.plan.regions.len(), 2);
    assert!(result
        .plan
        .regions
        .iter()
        .any(|r| r.node_indices == vec![0, 2, 3]));
    assert!(result.plan.scratch_backings.is_empty());
    assert_eq!(result.plan.fused_scratch_bytes(), 0);
}

#[test]
fn s3_competing_readers_charge_write_once_at_first_reader_and_prerequisite_at_later_readers() {
    // 0 -> 1 (shared wire w0, 64B, repeated ports) and 0 -> 2 (same shared wire w0, repeated ports).
    let vid = RegionValueId(0);
    let nodes = vec![
        StepOperatorNode {
            node_idx: 0,
            entry_name: "prod".into(),
            bindings_signature: "s3".into(),
            regime: RegionDispatchRegime::General,
            parallel_domain: ParallelDomainSummary::default(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            inputs: Vec::new(),
            outputs: vec![make_port("out_w0".into(), vid, 64, true, false, false)],
        },
        StepOperatorNode {
            node_idx: 1,
            entry_name: "reader_a".into(),
            bindings_signature: "s3".into(),
            regime: RegionDispatchRegime::General,
            parallel_domain: ParallelDomainSummary::default(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            inputs: vec![
                make_port("in_a0".into(), vid, 64, true, false, false),
                make_port("in_a1".into(), vid, 64, true, false, false),
            ],
            outputs: Vec::new(),
        },
        StepOperatorNode {
            node_idx: 2,
            entry_name: "reader_b".into(),
            bindings_signature: "s3".into(),
            regime: RegionDispatchRegime::General,
            parallel_domain: ParallelDomainSummary::default(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            inputs: vec![
                make_port("in_b0".into(), vid, 64, true, false, false),
                make_port("in_b1".into(), vid, 64, true, false, false),
            ],
            outputs: Vec::new(),
        },
    ];
    let predecessors = vec![vec![], vec![0], vec![0]];
    let physics = test_gpu_physics();
    let resources = ResourceGraph::from_physics(&physics);
    let config = GlobalSearchConfig {
        predecessors: Some(&predecessors),
        ..Default::default()
    };

    // Offer only singletons so both readers remain distinct competing regions.
    let (result, _) = search_optimal_partition_plan_with_resources(
        &nodes,
        &physics,
        &resources,
        &config,
        |ctx| {
            if ctx.node_positions.len() == 1 {
                Ok(RegionProposals::from(vec![(
                    synthetic_region_alternative(ctx),
                    (),
                )]))
            } else {
                Ok(RegionProposals::from(Vec::new()))
            }
        },
    )
    .expect("competing reader DAG must partition");

    assert_eq!(result.plan.scratch_backings.len(), 1);
    assert_eq!(result.plan.scratch_backings[0].byte_size, 64);
    assert_eq!(result.plan.scratch_backings[0].consumer_regions, vec![1, 2]);
    assert_eq!(result.plan.fused_scratch_bytes(), 64);

    // First reader edge (0 -> 1): 64B write + 64B read = 128B traffic, 0B prerequisite.
    // Second reader edge (0 -> 2): 64B read = 64B traffic, 64B prerequisite.
    let e01 = result
        .winning_dag
        .edges
        .iter()
        .find(|e| e.from == 0 && e.to == 1)
        .expect("edge 0 -> 1");
    let e02 = result
        .winning_dag
        .edges
        .iter()
        .find(|e| e.from == 0 && e.to == 2)
        .expect("edge 0 -> 2");
    assert_eq!(e01.traffic.global, 128);
    assert_eq!(e02.traffic.global, 64);

    // Verify prerequisite charging through the public DAG critical-path evaluator:
    // isolating each edge between zero-work launches (launch_ns = 1 ns = 0.001 us,
    // dram = 1 B/ns = 1000 B/us) exposes `service_load.dram_us` (= traffic) vs
    // `critical_path_us - 2 * launch_us` (= traffic + prerequisite).
    let edge_probe_physics = test_gpu_device()
        .calibrate_fixture(|service| {
            Ok(match service {
                seismic_operand::PhysicalService::DramRead => 1.0,
                seismic_operand::PhysicalService::L2Read => 3.0,
                seismic_operand::PhysicalService::Launch => 1.0,
                _ => 1_000.0,
            })
        })
        .expect("edge-probe physics");
    let edge_probe_resources = ResourceGraph::from_physics(&edge_probe_physics);
    let zero_node = |id: &str| {
        let spec = PhysicalCandidateSpec {
            id: id.into(),
            block_threads: 32,
            subgroup_width: 32,
            estimated_grid: [1, 1, 1],
            smem_bytes: 0,
            regs_per_thread: 16,
            union_tax_extra_regs: 0,
            compute: seismic_schedule::planner::ComputeDemand::zero(),
            link_us: 0.0,
            global_bytes: 0,
            l2_bytes: 0,
            repeated_read_bytes: 0,
            instruction_demand: Default::default(),
            workgroup_traffic: None,
            dynamic_barriers_per_cta: EventDemand::Exact(0),
            launch_count: 1,
        };
        DagLaunchNode {
            id: id.into(),
            launch: spec,
            residency: None,
        }
    };
    let solo_e01 = DagPlanCandidate {
        id: "solo_e01".into(),
        exchanges: Vec::new(),
        nodes: vec![zero_node("n0"), zero_node("n1"), zero_node("n2")],
        edges: vec![e01.clone()],
    };
    let solo_e02 = DagPlanCandidate {
        id: "solo_e02".into(),
        exchanges: Vec::new(),
        nodes: vec![zero_node("n0"), zero_node("n1"), zero_node("n2")],
        edges: vec![e02.clone()],
    };
    let cost_e01 = evaluate_dag_plan_critical_path_with_resources(
        &solo_e01,
        &edge_probe_physics,
        &edge_probe_resources,
    )
    .expect("solo_e01 must evaluate");
    let cost_e02 = evaluate_dag_plan_critical_path_with_resources(
        &solo_e02,
        &edge_probe_physics,
        &edge_probe_resources,
    )
    .expect("solo_e02 must evaluate");
    let e01_nodes_us = cost_e01.node_costs()[0].predicted_critical_path_us
        + cost_e01.node_costs()[1].predicted_critical_path_us;
    let e02_nodes_us = cost_e02.node_costs()[0].predicted_critical_path_us
        + cost_e02.node_costs()[2].predicted_critical_path_us;
    let delay_e01_us = cost_e01.critical_path_us - e01_nodes_us;
    let delay_e02_us = cost_e02.critical_path_us - e02_nodes_us;
    let traffic_e01_us = cost_e01.service_load.working_set_us;
    let traffic_e02_us = cost_e02.service_load.working_set_us;
    // e01: 128B traffic, 0B prerequisite => edge delay == working_set_us (0.128 us).
    assert!(
        (delay_e01_us - traffic_e01_us).abs() < 1e-12,
        "first reader edge must carry 0B prerequisite: delay={delay_e01_us} traffic={traffic_e01_us}"
    );
    // e02: 64B traffic, 64B prerequisite => edge delay == 2 * working_set_us (0.128 us == 2 * 0.064 us).
    assert!(
        (delay_e02_us - 2.0 * traffic_e02_us).abs() < 1e-12,
        "second reader edge must carry 64B prerequisite (2x its 64B read traffic): delay={delay_e02_us} traffic={traffic_e02_us}"
    );
    assert!(
        (delay_e02_us - delay_e01_us).abs() < 1e-12,
        "both reader edges wait on the same 128B write+read critical path"
    );
}

#[test]
fn s3_readerless_output_prefix_and_terminal_backings_match() {
    let physics = test_gpu_physics();
    let resources = ResourceGraph::from_physics(&physics);
    let predecessors = vec![Vec::new()];
    let config = GlobalSearchConfig {
        predecessors: Some(&predecessors),
        ..Default::default()
    };

    for (escape, hidden, state) in [
        (false, false, false),
        (false, true, false),
        (false, false, true),
        (true, false, false),
    ] {
        let vid = RegionValueId(0);
        let nodes = vec![StepOperatorNode {
            node_idx: 0,
            entry_name: "readerless_prod".into(),
            bindings_signature: "s3".into(),
            regime: RegionDispatchRegime::General,
            parallel_domain: ParallelDomainSummary::default(),
            barrier_flags: OpBarrierFlags::default(),
            resource_estimate: EntryResourceEstimate::default(),
            shared_input_key: None,
            inputs: Vec::new(),
            outputs: vec![make_port("out_0".into(), vid, 17, escape, hidden, state)],
        }];
        let (result, _) = search_optimal_partition_plan_with_resources(
            &nodes,
            &physics,
            &resources,
            &config,
            |ctx| {
                Ok(RegionProposals::from(vec![(
                    synthetic_region_alternative(ctx),
                    (),
                )]))
            },
        )
        .expect("readerless single-node DAG must succeed");

        assert_eq!(result.plan.scratch_backings.len(), 1);
        assert_eq!(result.plan.scratch_backings[0].value_id, vid);
        assert_eq!(result.plan.scratch_backings[0].byte_size, 17);
        assert!(result.plan.scratch_backings[0].consumer_regions.is_empty());
        assert_eq!(result.plan.fused_scratch_bytes(), 17);
        assert_eq!(result.plan.regions[0].materialized_outputs, vec![vid]);
    }
}

#[test]
fn s3_optional_retention_three_way_join_storage_controls() {
    // Direct port of `S3_oracle.py::storage_controls()`.
    let vals = [(1u32, 17u64), (2u32, 48u64), (3u32, 8u64)];
    let total: u64 = vals.iter().map(|(_, b)| *b).sum();
    let cap = 48u64;
    let mut answers: BTreeSet<(Vec<u32>, u64)> = BTreeSet::new();
    for m1 in [false, true] {
        for m2 in [false, true] {
            let m3 = true; // mandatory external tap on value 3
            let modes = [m1, m2, m3];
            let published: Vec<u32> = vals
                .iter()
                .zip(modes)
                .filter_map(|((v, _), is_pub)| is_pub.then_some(*v))
                .collect();
            let pub_bytes: u64 = vals
                .iter()
                .zip(modes)
                .filter_map(|((_, b), is_pub)| is_pub.then_some(*b))
                .sum();
            let local = total - pub_bytes;
            if local <= cap {
                answers.insert((published, local));
            }
        }
    }
    let expected: BTreeSet<(Vec<u32>, u64)> = BTreeSet::from([
        (vec![1, 3], 48),
        (vec![2, 3], 17),
        (vec![1, 2, 3], 0),
    ]);
    assert_eq!(answers, expected);
    assert!(vals[0].1.max(vals[1].1) <= cap && cap < vals[0].1 + vals[1].1);
}

#[test]
fn s3_region_slot_key_disjoint_typed_namespace_prevents_region_io_collision() {
    // 1. Typed disjointness and injective flat-string encoding across adversarial names.
    let explicit = RegionSlotKey::External("__region_io_0".into());
    let internal = RegionSlotKey::RegionIo(RegionValueId(0));
    assert_ne!(explicit, internal);
    assert_ne!(explicit.to_injective_name(), internal.to_injective_name());
    assert_eq!(
        RegionSlotKey::from_injective_name(&explicit.to_injective_name()),
        Some(explicit.clone())
    );
    assert_eq!(
        RegionSlotKey::from_injective_name(&internal.to_injective_name()),
        Some(internal.clone())
    );
    for adversarial in ["__region_io_0", "io:0", "ext:io:0", "ext:__region_io_0", ""] {
        let ext = RegionSlotKey::External(adversarial.into());
        assert_ne!(ext.to_injective_name(), internal.to_injective_name());
        assert_eq!(
            RegionSlotKey::from_injective_name(&ext.to_injective_name()),
            Some(ext)
        );
    }

    // 2. End-to-end `compose_region_for_device_spec` with an escaped intermediate wire
    //    `RegionValueId(0)` alongside an explicit external port literally named `"__region_io_0"`.
    let make_program = || {
        let view = |id: u32, storage: u32, role: TensorRole, access: StorageAccess| {
            ViewDecl::Physical {
                id: TensorId(id),
                role,
                view: PhysicalView {
                    storage: StorageId(storage),
                    access,
                    extents: vec![SymExpr::Const(4)],
                    strides: vec![SymExpr::Const(1)],
                    byte_offset: SymExpr::Const(0),
                    generation: 0,
                    decoded_dtype: DType::F32,
                    repr: dense(DType::F32),
                    slab: None,
                },
                layout: TractableLayout {
                    modes: Vec::new(),
                    is_canonical_contiguous: true,
                    min_origin_align_bytes: 16,
                },
                granularity: WriteGranularity {
                    data_word_elems: 1,
                    data_word_bytes: 4,
                    scale_block_elems: None,
                    scale_block_bytes: None,
                    packed_axis: None,
                },
            }
        };
        Computation {
            dim_facts: EntryValFacts::default(),
            extent_bounds: Vec::new(),
            source_hash: 0,
            params: vec![
                RegionParam::Tensor(TensorId(0)),
                RegionParam::Tensor(TensorId(1)),
            ],
            views: vec![
                view(0, 0, TensorRole::Input, StorageAccess::DeviceRead),
                view(1, 1, TensorRole::Output, StorageAccess::DeviceReadWrite),
            ],
            rings: Vec::new(),
            lease_params: Vec::new(),
            lease_returns: Vec::new(),
            body: ComputationBlock {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: Vec::new(),
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tuple(Vec::new()),
            use_edges: Vec::new(),
            precision: PrecisionContract::default_fidelity_margin(),
            exact_floors: ExactFloorSet::default(),
            provenance: DeclaredProvenance::default(),
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::StraightLine,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
        }
    };

    let entry0 = RegionEntryInput {
        entry_name: "producer".into(),
        bindings_signature: "f32_4".into(),
        program: make_program(),
        port_bindings: vec![
            EntryPortBinding {
                local_tensor: TensorId(0),
                port_name: "x".into(),
                target: RegionPortTarget::External {
                    name: "input_x".into(),
                    is_mut: false,
                },
            },
            EntryPortBinding {
                local_tensor: TensorId(1),
                port_name: "y".into(),
                target: RegionPortTarget::Intermediate {
                    value_id: RegionValueId(0),
                    is_producer: true,
                    escaped_external: true,
                    has_implicit_or_inverse_consumer: false,
                    has_external_state_effect: false,
                },
            },
        ],
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };
    let entry1 = RegionEntryInput {
        entry_name: "consumer".into(),
        bindings_signature: "f32_4".into(),
        program: make_program(),
        port_bindings: vec![
            EntryPortBinding {
                local_tensor: TensorId(0),
                port_name: "x".into(),
                target: RegionPortTarget::External {
                    name: "__region_io_0".into(),
                    is_mut: false,
                },
            },
            EntryPortBinding {
                local_tensor: TensorId(1),
                port_name: "y".into(),
                target: RegionPortTarget::External {
                    name: "final_out".into(),
                    is_mut: true,
                },
            },
        ],
        parallel_domain: ParallelDomainSummary::default(),
        resource_estimate: EntryResourceEstimate::default(),
    };

    let device = test_gpu_device();
    let composed =
        compose_region_for_device_spec(&[entry0, entry1], RegionDispatchRegime::General, &device)
            .expect("disjoint typed slots must compose without collision");

    let slots = composed.boundary_slots();
    assert_eq!(slots.len(), 4);
    let ext_tid = slots[&RegionSlotKey::External("__region_io_0".into())];
    let io_tid = slots[&RegionSlotKey::RegionIo(RegionValueId(0))];
    assert_ne!(
        ext_tid, io_tid,
        "explicit external '__region_io_0' must never alias RegionIo(0)"
    );
    assert_eq!(composed.external_tensors["__region_io_0"], ext_tid);
    assert_eq!(composed.intermediate_tensors[&RegionValueId(0)], io_tid);

    let flat = composed.injective_boundary_slots();
    assert_eq!(flat.len(), 4);
    assert_eq!(flat["ext:__region_io_0"], ext_tid);
    assert_eq!(flat["io:0"], io_tid);
}
