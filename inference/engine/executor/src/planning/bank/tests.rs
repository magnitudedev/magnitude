use super::*;
use super::records::record_bytes;
use crate::error::PlanError;
use magnitude_family_contracts::WeightKind;
use magnitude_kernels::constants::VERIFY_ROWS;
use crate::planning::ModelLoadPlan;
use crate::planning::weights::{Holding, representation_bytes};
use magnitude_family_contracts::{ImportTransform, ModelDefinition, Operator};

impl ModelLoadPlan {
    /// The plan at its bank's least slots, of one chain place.
    pub(crate) fn with_expert_bank_at_floor(self, definition: &ModelDefinition, substrate: BankSubstrate) -> Result<Self, PlanError> {
        let floor = self.bank_floor(definition, 1, FlightDepth::PIPELINED, substrate)?;
        self.with_expert_bank(definition, floor, None, 1, FlightDepth::PIPELINED, substrate)
    }
}

/// A CUDA device's substrate beside `host`, without KV slabs.
pub(crate) fn cuda(host: HostTier) -> BankSubstrate {
    BankSubstrate {
        backend: seismic::BackendName::Cuda,
        allocations: seismic::NativeAllocations::EXACT,
        host,
        has_side_queue: true,
        wddm_scheduler: false,
        site_workers: 1,
        mapped_bank: matches!(host, HostTier::Unified(_)),
        graph_cost: seismic::GraphCost::None,
    }
}

/// The fixture a partial bank streams through on the device
/// (`ngram_steps_tests::a_partial_banks_shared_graphs_read_each_layers_own_experts`):
/// at 128 experts a layer its banks' weights rise with their slots, a
/// granule of the pool a record, on unified memory's one store and beside
/// a linked host tier, so a cap below the whole bank's admits a partial
/// one.
#[test]
fn a_fixture_of_more_experts_admits_a_partial_bank() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition_of, streamed_experts_manifest};
    for (backend, host) in [(seismic::BackendName::Metal, HostTier::Unified(Parking::InKernels)), (seismic::BackendName::Cuda, HostTier::Linked)] {
        let definition = qwen4exp_fixture_definition_of(3, 128);
        let manifest = streamed_experts_manifest(&definition);
        let selection = crate::ComponentSelection { head: false, vision: false };
        let resident = crate::ModelLoadPlan::derive(&manifest, &definition, selection, crate::resident_layout(crate::ExecutionPath::Native, backend), crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS)
            .unwrap();
        let substrate = BankSubstrate {
            backend,
            allocations: seismic::NativeAllocations::EXACT,
            host,
            has_side_queue: backend.fills_beside_compute(),
            wddm_scheduler: false,
            site_workers: 1,
            mapped_bank: matches!(host, HostTier::Unified(_)),
            graph_cost: seismic::GraphCost::None,
        };
        let floor = resident.bank_floor(&definition, 1, FlightDepth::PIPELINED, substrate).unwrap();
        let [floor, half, whole] = [floor, 64, 128].map(|slots| {
            resident.clone().with_expert_bank(&definition, slots, None, 1, FlightDepth::PIPELINED, substrate).unwrap().weight_bytes().unwrap()
        });
        assert!(floor < half && half < whole, "{backend:?}: {floor} {half} {whole}");
    }
}

/// `bank_growth_device_claim_bytes` prices only the incremental growth owned by
/// `bank_growth`:
/// - Non-tiered floor-only (`defer_bank_floor = false`, `slots == floor`):
///   `growth == 0` returns `Ok(0)` without underflowing on layout/table bytes
///   already covered by `floor_demand`.
/// - Non-tiered above-floor (`defer_bank_floor = false`, `slots > floor`):
///   prices pooled slot growth + incremental slab-table deltas only.
/// - Tiered (`defer_bank_floor = true`): prices pooled bank + full
///   `unpooled_device_allocations` (layout, floor, shared stage, slab tables).
#[test]
fn bank_growth_device_claim_bytes_handles_non_tiered_floor_above_floor_and_tiered() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition_of, streamed_experts_manifest};
    let definition = qwen4exp_fixture_definition_of(3, 128);
    let manifest = streamed_experts_manifest(&definition);
    let selection = crate::ComponentSelection { head: false, vision: false };
    let backend = seismic::BackendName::Cuda;
    let resident = crate::ModelLoadPlan::derive(
        &manifest,
        &definition,
        selection,
        crate::resident_layout(crate::ExecutionPath::Native, backend),
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();

    // 1. Non-tiered streamed bank (`defer_bank_floor = false`): floor_demand includes bank floor.
    let non_tiered_sub = cuda(HostTier::Unified(Parking::InKernels));
    let floor_slots = resident
        .bank_floor(&definition, 1, FlightDepth::PIPELINED, non_tiered_sub)
        .unwrap();
    let above_load = resident
        .clone()
        .with_expert_bank(&definition, 64, None, 1, FlightDepth::PIPELINED, non_tiered_sub)
        .unwrap();
    let floor_load = above_load.clone().with_load_slots(floor_slots, 0).unwrap();
    let floor_demand = floor_load.target_weight_demand().unwrap();
    let floor_bank = floor_load.expert_bank().unwrap();
    assert!(
        !floor_bank.unpooled_device_allocations().unwrap().is_empty(),
        "fixture bank has non-empty unpooled device allocations"
    );
    // Floor-only (`slots == floor`): growth == 0 -> Ok(0), never underflows!
    assert_eq!(
        crate::planning::bank_growth_device_claim_bytes(
            backend,
            floor_bank,
            floor_bank,
            0,
            false,
            0,
        )
        .unwrap(),
        0
    );
    // Above-floor (`slots > floor`): prices pooled growth + incremental slab-table deltas cleanly.
    let above_growth = above_load
        .target_weight_demand()
        .unwrap()
        .checked_minus(floor_demand)
        .unwrap();
    let above_priced = crate::planning::bank_growth_device_claim_bytes(
        backend,
        above_load.expert_bank().unwrap(),
        floor_bank,
        above_growth.device,
        false,
        above_growth.device,
    )
    .unwrap();
    assert!(above_priced >= above_growth.device);

    // 2. Tiered streamed bank (`defer_bank_floor = true`): floor_demand excludes bank.
    let tiered_sub = cuda(HostTier::Linked);
    let t_floor_slots = resident
        .bank_floor(&definition, 1, FlightDepth::PIPELINED, tiered_sub)
        .unwrap();
    let t_floor_load = resident
        .clone()
        .with_expert_bank(&definition, t_floor_slots, None, 1, FlightDepth::PIPELINED, tiered_sub)
        .unwrap();
    let t_floor_demand = t_floor_load.target_weight_demand_without_bank().unwrap();
    let t_growth = t_floor_load
        .target_weight_demand()
        .unwrap()
        .checked_minus(t_floor_demand)
        .unwrap();
    let t_bank = t_floor_load.expert_bank().unwrap();
    let t_priced = crate::planning::bank_growth_device_claim_bytes(
        backend,
        t_bank,
        t_bank,
        t_growth.device,
        true,
        t_growth.device,
    )
    .unwrap();
    assert!(
        t_priced >= t_growth.device,
        "tiered bank_growth backing ({t_priced}) must cover logical bank growth ({})",
        t_growth.device
    );
}

/// A shrink crosses a charge's plateaus to the shallowest holding that
/// releases what is owed, never past the floor, and none where the
/// floor releases nothing.
#[test]
fn physical_shrink_targets_cross_plateaus_and_preserve_the_floor() {
    let charge = |slots: u64| Ok::<_, ()>(slots.max(2).div_ceil(4) * 4096);
    assert_eq!(releasing(12, 2, 0, charge).unwrap(), Some(8));
    assert_eq!(releasing(12, 2, 5000, charge).unwrap(), Some(4));
    assert_eq!(releasing(12, 2, u64::MAX, charge).unwrap(), Some(4));
    assert_eq!(releasing(4, 2, 1, charge).unwrap(), None);
    // The host record minimum keeps its allocation even at zero slots.
    assert_eq!(releasing(1, 0, 1, |slots| Ok::<_, ()>(slots.max(1))).unwrap(), None);
    assert_eq!(releasing(9, 2, 4, |slots| Ok::<_, ()>(slots)).unwrap(), Some(5));
    assert_eq!(releasing(12, 2, 1, |slots| if slots == 7 { Err("charge refused") } else { Ok(slots) }), Err("charge refused"));
}

use crate::{ArtifactComponent, ArtifactComponentKind};
use magnitude_artifacts::ArtifactIdentity;
use magnitude_family_contracts::WeightDescriptor;
use seismic::Layout;

fn tensor(source: &str, resident: &str) -> RecordTensor {
    RecordTensor {
        source: Element::named(source).unwrap(),
        resident: Element::stored(resident, Layout::Rows16).unwrap(),
        matrix: [512, 2048],
    }
}

/// A stand-in for a layer's resident plans, which only tuning reads.
fn resident() -> WeightPlan {
    WeightPlan {
        role: WeightRole {
            scope: WeightScope::Target,
            kind: WeightKind::ExpertDown,
        },
        component: ArtifactComponent {
            kind: ArtifactComponentKind::Target,
            identity: ArtifactIdentity([7; 32]),
        },
        source: Element::f16(),
        upload: Element::f16(),
        resident: Element::f16(),
        shape: vec![1],
        descriptor: WeightDescriptor::stored("experts", [1]),
        source_bytes: 2,
        resident_bytes: 2,
        scale: None,
        bound: 0,
        holding: Holding::Whole,
        slice: crate::mesh::AxisSlice::Full,
    }
}

/// A list of no items is refused, so the greatest of a list made exists:
/// a bank's widest layer and floor are its layers', never a default.
#[test]
fn a_non_empty_list_has_a_greatest_item() {
    assert_eq!(NonEmpty::<u64>::new(Vec::new()), None);
    let mut list = NonEmpty::one(3u64);
    list.push(7);
    list.push(5);
    assert_eq!((list.max_of(|&item| item), list.len()), (7, 3));
    // A group's widest member prices its records, not the bank's widest.
    let plan = bank_of(&[2, 1], 4, |layer| [64, 256, 128][layer], RecordForm::Gated);
    assert_eq!(plan.widest().get(), 256);
    assert_eq!((plan.widest_member(0), plan.widest_member(1)), (256, 128));
}

fn bank(groups: &[usize], slots: u64) -> ExpertBankPlan {
    bank_of(groups, slots, |_| 256, RecordForm::Gated)
}

/// A bank of groups of `groups` layers each, layer `l` of `experts(l)`
/// experts, records of `form`.
fn bank_of(groups: &[usize], slots: u64, experts: impl Fn(usize) -> u64, form: RecordForm) -> ExpertBankPlan {
    let mut layers = Vec::new();
    let groups: Vec<BankGroup> = groups
        .iter()
        .enumerate()
        .map(|(index, &members)| {
            let down = [("gguf_q4_k", "q4k"), ("gguf_q6_k", "q6k")][index % 2];
            let record = form
                .each(|kind| {
                    Ok::<_, ()>(match kind {
                        RoutedTensor::Down => tensor(down.0, down.1),
                        _ => tensor("gguf_q4_k", "q4k"),
                    })
                })
                .unwrap();
            let first = layers.len();
            for _ in 0..members {
                let visit = layers.len();
                layers.push(BankLayer {
                    scope: WeightScope::Target,
                    group: index,
                    physical_stack: visit,
                    experts: experts(visit),
                    selected: 8,
                    resident: form.each(|_| Ok::<_, ()>(resident())).unwrap(),
                    shared_down: None,
                    expert_output_norm: false,
                    input_basis: None,
                    shared_rht: (0, 0),
                });
            }
            BankGroup {
                record,
                layers: NonEmpty::new((first..first + members).collect()).unwrap(),
            }
        })
        .collect();
    let layers = BankLayers::new(layers).unwrap();
    let structured = conveyor::Structured::new(
        seismic::BackendName::Cuda,
        seismic::GraphCost::None,
        8,
        HostTier::Linked,
        groups,
        layers,
        None,
        VERIFY_ROWS,
    )
    .unwrap();
    let allocations = seismic::NativeAllocations::EXACT;
    let blocks = size_pool_blocks(structured.granules(), allocations).unwrap();
    let residency = ResidencyOrder::default_for(
        structured.groups(),
        structured.layers(),
        VERIFY_ROWS,
        1,
        HostTier::Linked.placer(),
        true,
    );
    ExpertBankPlan {
        structured,
        has_side_queue: true,
        wddm_scheduler: false,
        mapped_bank: false,
        allocations,
        blocks,
        slots,
        ceiling: slots,
        resident: false,
        host_slots: 0,
        host_cap: None,
        decode_stage_cap: None,
        places: 1,
        head_steps: 1,
        pass: crate::PassLaunches::FLOOR,
        direct_prefill_once: false,
        pass_chunk_div: 1,
        pass_experts_shared: false,
        prefill_idle_class_bytes: 0,
        prefill_idle_host_bytes: 0,
        flights: FlightDepth::PIPELINED,
        tables: Vec::new(),
        sites: BankSites::Unadmitted,
        site_workers: 1,
        paths: BankPaths::Priced { line: LINE, records: PATHS },
        prefill_stage: None,
        recording: false,
        residency,
    }
}

/// The path records the fixtures' banks are priced at (`PathRecords::of`,
/// as a settle prices them): 16 records in flight, and as many free beside
/// the device's reads.
const PATHS: magnitude_cost_model::PathRecords = magnitude_cost_model::PathRecords { ahead: 16, reserve: 16 };

/// The fixtures' stored read line.
const LINE: magnitude_cost_model::ReadLine = match magnitude_cost_model::ReadLine::new(100e-6, 1. / 2e9) {
    Ok(line) => line,
    Err(_) => panic!("a fixture's line"),
};

/// `plan` with its structure changed by `change`, and that structure's
/// lending.
fn restructured(
    plan: ExpertBankPlan,
    change: impl FnOnce(&mut HostTier, &mut Vec<BankGroup>),
) -> ExpertBankPlan {
    let decode_rows = plan.decode_rows();
    let head_steps = plan.head_steps;
    let has_side_queue = plan.has_side_queue;
    let backend = plan.backend();
    let graph_cost = plan.graph_cost();
    let (selected, mut host, mut groups, layers) = plan.structured.into_parts();
    change(&mut host, &mut groups);
    let structured = conveyor::Structured::new(backend, graph_cost, selected, host, groups, layers, None, decode_rows).unwrap();
    let blocks = size_pool_blocks(structured.granules(), plan.allocations).unwrap();
    let tier_copy_dma = host == HostTier::Linked && backend.fills_beside_compute() && has_side_queue;
    let residency = ResidencyOrder::default_for(
        structured.groups(),
        structured.layers(),
        decode_rows,
        head_steps,
        host.placer(),
        tier_copy_dma,
    );
    let mapped_bank = matches!(host, HostTier::Unified(_));
    ExpertBankPlan { structured, blocks, residency, mapped_bank, ..plan }
}

/// `plan` with its scratch bounded to `window_slots` experts of a layer,
/// and its structure's lending derived again; or why it cannot be.
fn windowed(plan: &ExpertBankPlan, window_slots: u64) -> Result<ExpertBankPlan, String> {
    let backend = plan.backend();
    let graph_cost = plan.graph_cost();
    let decode_rows = plan.decode_rows();
    let (selected, host, groups, layers) = plan.structured.clone().into_parts();
    let structured = conveyor::Structured::new(backend, graph_cost, selected, host, groups, layers, Some(window_slots), decode_rows)?;
    Ok(ExpertBankPlan { structured, ..plan.clone() })
}

/// `plan` beside `host`.
fn beside(plan: ExpertBankPlan, host: HostTier) -> ExpertBankPlan {
    restructured(plan, |tier, _| *tier = host)
}

/// The bank's minimum is its derivation (`least_records`), on groups of
/// 37 layers and 3 of 256 experts, `K` 8 (Qwen3.6-35B-A3B's shape):
/// across a link no step takes a bank record, so each group holds one
/// record and the floor is no slot; on
/// unified memory each group holds one decode launch's distinct experts
/// (`VERIFY_ROWS · K`, at most a layer's experts) beside the tier's
/// reserve, its priced path's, and the floor is the most slots
/// within them. A group commits its least records at every slots up to
/// the floor, its record regions so committed, and no other group more
/// for it.
#[test]
fn the_minimum_is_what_progress_holds_at_once() {
    let linked = beside(bank(&[37, 3], 0), HostTier::Linked);
    let unified = beside(bank(&[37, 3], 1), HostTier::Unified(Parking::InKernels));
    let request = (VERIFY_ROWS * 8).min(256);
    // The tier's reserve: its priced path's (a demand reclaims at its park).
    let reserve = PATHS.reserve;
    assert_eq!((request, reserve, linked.tier_reserve()), (128, 16, 16));
    for group in 0..2 {
        for plan in [&linked, &unified] {
            let need = plan.decode_records(group).max(plan.prompt_records(group)).max(1);
            assert_eq!(plan.least_records(group), need);
        }
    }
    // Only the lender holds a prompt group's records: its lent scratch,
    // one widest layer of every form, beside a host tier; on the one
    // store the conveyor and the reserve beside it. The other group
    // holds what a decode step does.
    // Beside a host tier the scratch is one widest layer of the widest
    // form, 256 Q6_K down records, in the lender's 589,824-byte Q4_K
    // records; on the one store scratch lies at offset 0 and the conveyor's
    // two rounds lie past scratch (`conveyor.bytes.down` is the combined end).
    let (q4, q6) = (tensor("gguf_q4_k", "q4k").record_bytes().unwrap(), tensor("gguf_q6_k", "q6k").record_bytes().unwrap());
    let conveyor = unified.conveyor().conveyor.bytes;
    let (scratch, lent) = ((256 * q6).div_ceil(q4), conveyor.down.div_ceil(q4));
    assert_eq!((scratch, lent), (374, 502));
    assert_eq!((linked.scratch().lender.records, unified.scratch().lender.records), (scratch, lent));
    assert_eq!((linked.least_records(0), linked.least_records(1)), (scratch, 1));
    let group_reserve = unified.group_tier_reserve();
    assert_eq!((unified.least_records(0), unified.least_records(1)), (lent + group_reserve, request + group_reserve));
    // Linked, the small group's one record holds no slot of its three
    // layers; unified, the lender's least holds 502 / 37 = 13 slots.
    assert_eq!((linked.needed_slots(), unified.needed_slots()), (0, 13));
    // A load holds what a step needs to make progress, and no more is
    // required of it: fewer slots cost the decode reads, which the settle
    // weighs.
    assert_eq!((linked.floor(), unified.floor()), (0, 13));
    for plan in [&linked, &unified] {
        for slots in 0..=plan.needed_slots() {
            assert_eq!(plan.records_at(0, slots), plan.least_records(0));
            assert_eq!(plan.records_at(1, slots), plan.least_records(1));
        }
        let layout = plan.layout().unwrap();
        for (group, records) in layout.groups.iter().enumerate() {
            for (kind, records) in records.records.iter() {
                assert_eq!(records, &BankAllocation::Records { tier: BankTier::Bank, group, kind }, "a group's records are its store's regions");
            }
        }
    }
    // Past the floor the large group commits its slots, the small one
    // its least records until its slots exceed them.
    assert_eq!((unified.records_at(0, 14), unified.records_at(1, 14)), (37 * 14 + group_reserve, request + group_reserve));
    assert_eq!(unified.records_at(1, 43), 3 * 43 + group_reserve);
    // Beside a host tier the lender holds its lent scratch until its
    // slots exceed it, the other group its slots.
    assert_eq!((linked.records_at(0, 10), linked.records_at(1, 10)), (scratch, 30));
    assert_eq!((linked.records_at(0, 11), linked.records_at(1, 1)), (37 * 11, 3));
}

/// All staging pools carried by the same tensor share one conveyor region
/// starting at offset 0 (mirroring `ScratchLayout`), so each carrier's bytes
/// equal `records * max_pool_record_bytes` rather than the sum across pools.
#[test]
fn the_lent_conveyors_share_one_region_in_their_carriers() {
    let plan = restructured(bank(&[37, 3], 64), |host, groups| {
        *host = HostTier::Unified(Parking::InKernels);
        // Mixed-quant down tensors across groups: Q5_K and Q6_K beside Q4_K.
        groups[0].record.down = tensor("gguf_q5_k", "q4k");
    });
    let pools = plan.staging_pools().0;
    let form = plan.form();
    let records = plan.conveyor_records();
    let conveyor = plan.structure().conveyor_layout(&pools, records).unwrap();
    let mut max_end = [0u64; 3];
    for (pool, &offset) in pools.iter().zip(&conveyor.offsets) {
        assert_eq!(offset, 0, "every pool shares its carrier from offset 0");
        let end = &mut max_end[form.carrier(pool.kind) as usize];
        *end = (*end).max(records * pool.record_bytes().unwrap());
    }
    for (kind, &bytes) in conveyor.bytes.iter() {
        assert_eq!(bytes, max_end[kind as usize], "{kind:?}'s conveyor reaches its largest pool's records");
    }
}

/// Multi-quant (`P >= 3` staging pools on one carrier) shares one slot array
/// (`total_bytes == conveyor_records * max_pool_record_bytes`, not `P * ...`)
/// and `HostTier::Linked` uses `2 * round_records` (not `widest`).
#[test]
fn multi_quant_conveyor_shares_one_slot_array_and_linked_uses_two_rounds() {
    let base = bank(&[37, 3], 64);
    let plan = restructured(base, |host, _| {
        *host = HostTier::Linked;
    });
    assert_eq!(plan.conveyor_records(), (2 * plan.round_records()).min(plan.window_slots()));
    assert!(plan.conveyor_records() < plan.widest().get(), "linked uses 2 * round_records, not widest");
    let q4 = tensor("gguf_q4_k", "q4k");
    let q5 = tensor("gguf_q5_k", "q4k");
    let q6 = tensor("gguf_q6_k", "q6k");
    let pools = vec![
        StagingPool::of(RoutedTensor::Gate, q4),
        StagingPool::of(RoutedTensor::Up, q4),
        StagingPool::of(RoutedTensor::Down, q4),
        StagingPool::of(RoutedTensor::Down, q5),
        StagingPool::of(RoutedTensor::Down, q6),
    ];
    let records = plan.conveyor_records();
    let layout = plan.structure().conveyor_layout(&pools, records).unwrap();
    assert_eq!(layout.offsets, vec![0; pools.len()]);
    let max_down = q4.stored_bytes().unwrap().max(q5.stored_bytes().unwrap()).max(q6.stored_bytes().unwrap());
    let sum_down = q4.stored_bytes().unwrap() + q5.stored_bytes().unwrap() + q6.stored_bytes().unwrap();
    assert_eq!(layout.bytes.gate, Some(records * max_down));
    assert!(layout.bytes.gate.unwrap() < records * sum_down, "3 down pools share one slot array, not end-to-end");
}

/// Each bank group gets its own record-slab granule (deduplicated across
/// identical groups, so uniform models still open 1 pool), so a mixed-quant
/// bank charges `sum(group_granule * group_records)` instead of
/// `max_granule * total_records` for both VRAM and Host RAM, and a linked host
/// tier sizes its host pools at 4 KiB host page granularity rather than VRAM's
/// 2 MiB granularity.
#[test]
fn per_group_granules_charge_each_groups_own_slab_on_vram_and_host() {
    let plan = bank(&[3, 1], 64);
    let slabs = (0..plan.groups().len())
        .map(|group| {
            let regions = plan.regions(group);
            assert!(regions.iter().map(|(kind, _)| *kind).eq(plan.groups()[group].record.iter().map(|(kind, _)| kind)));
            let regions = regions.into_iter().map(|(_, region)| region).collect::<Vec<_>>();
            PoolSlab::of(&seismic::SlabLayout::for_regions(1, plan.records(group), &regions).unwrap())
        })
        .collect::<Vec<_>>();
    for (group, slab) in slabs.iter().enumerate() {
        let record = plan.groups()[group].record.iter().map(|(_, tensor)| tensor.record_bytes().unwrap()).sum::<u64>();
        assert!(slab.bytes >= record, "group {group}'s slab holds its record");
        assert_eq!(plan.group_granule(group), slab.granule().unwrap(), "group {group} gets its own exact slab granule");
    }
    let small_granule = plan.group_granule(0);
    let large_granule = plan.group_granule(1);
    assert!(small_granule < large_granule, "q4k group granule ({small_granule}) must be smaller than q6k group granule ({large_granule})");
    assert_eq!(plan.granules(), &[small_granule, large_granule], "distinct granules deduplicated in group order");
    assert_eq!(plan.group_pools(), &[0, 1]);
    assert_eq!(plan.table_granule(), large_granule, "banked stored tables use the largest granule pool");
    assert!(plan.tiered());
    assert!(!beside(plan.clone(), HostTier::Unified(Parking::InKernels)).tiered());

    // VRAM charge at slots = 128 (past group 0's lent scratch records, so BOTH
    // groups hold pooled records): each group is charged its own granule (under
    // EXACT allocations), strictly less than charging all groups at max_granule.
    let slots = 128;
    assert!(plan.records_at(0, slots) > plan.lent(0), "group 0 must hold pooled VRAM records at {slots} slots");
    assert!(plan.records_at(1, slots) > plan.lent(1), "group 1 must hold pooled VRAM records at {slots} slots");
    let vram_expected: u64 = (0..plan.groups().len())
        .map(|group| {
            (plan.records_at(group, slots) - plan.lent(group)) * plan.group_granule(group)
        })
        .sum();
    let vram_max_granule: u64 = (0..plan.groups().len())
        .map(|group| plan.records_at(group, slots) - plan.lent(group))
        .sum::<u64>()
        * large_granule;
    assert_eq!(plan.resident_charge(slots).unwrap(), vram_expected);
    assert!(vram_expected < vram_max_granule, "per-group VRAM charge ({vram_expected}) must save over max-granule ({vram_max_granule})");

    // Host RAM charge: each group charged its own granule in the device's
    // native allocation blocks (matching Linux 2 MiB large-page registration
    // granularity), strictly less than charging all groups at max_granule.
    let blocks = plan.blocks();
    let host_expected: u64 = (0..plan.groups().len())
        .map(|group| {
            let pool = plan.group_pool(group);
            let pooled = plan.host_records(group, 64) - plan.host_lent(group);
            blocks[pool].charge(plan.group_granule(group), pooled).unwrap()
        })
        .sum();
    let host_max_granule: u64 = (0..plan.groups().len())
        .map(|group| plan.host_records(group, 64) - plan.host_lent(group))
        .sum::<u64>()
        * large_granule;
    assert_eq!(plan.host_charge(64).unwrap(), host_expected);
    assert!(host_expected < host_max_granule, "per-group Host charge ({host_expected}) must save over max-granule ({host_max_granule})");

    // Uniform 1-group bank opens only 1 distinct granule pool (zero overhead).
    let uniform = bank(&[4], 64);
    assert_eq!(uniform.granules().len(), 1);
    assert_eq!(uniform.blocks().len(), 1);

    // Under CUDA's 2 MiB granularity, a 1.4 MiB granule packs multiple records
    // per block so linked host tiers batch `cuMemHostRegister` into 2 MiB-aligned
    // large-page blocks rather than 1-record allocations.
    let cuda_allocs = seismic::NativeAllocations { least: 0, granularity: 2 << 20, max_allocation: u64::MAX, target_pool_objects: 0 };
    let cuda_blocks = size_pool_blocks(&[1_468_006u64.next_multiple_of(4096)], cuda_allocs).unwrap();
    assert!(
        cuda_blocks[0].granules(1_468_006u64.next_multiple_of(4096)) > 1,
        "2 MiB registration granularity must batch multiple ~1.4 MiB records per block"
    );
}

/// A disjoint host tier grows in one step from `from` toward every expert not
/// held in VRAM (`host_saturation_at(device_slots)`), within its room
/// ([`growth_target`] on its charge, `BankCounts::host_growth`); a bank without
/// a tier grows none, nor a whole one or one out of room.
#[test]
fn a_host_tier_grows_toward_every_expert_within_its_room() {
    let without = beside(bank(&[3, 1], 26), HostTier::Unified(Parking::InKernels));
    // Two identical-workload target groups of 256 experts advance in lockstep
    // (`max_slots == 256`). At `slots = 26`, each group holds 26 VRAM slots,
    // leaving `256 - 26 = 230` disjoint host slots.
    let mut plan = beside(without.clone(), HostTier::Linked);
    plan.ceiling = plan.max_slots();
    let sat = plan.host_saturation_at(26);
    assert_eq!(sat, 256, "partial tiered bank host saturation covers all 256 experts for tier_complete()");
    let all = u64::MAX;
    let counts = plan.counts().unwrap();
    assert_eq!(counts.host_growth(0, 26, all), Some(sat), "every non-VRAM expert");
    assert_eq!(counts.host_growth(sat, 26, all), None, "saturated");
    assert_eq!(counts.host_growth(0, plan.max_slots(), all), None, "whole device bank needs 0 host slots");
    assert_eq!(without.counts().unwrap().host_growth(0, 26, all), None, "no tier");
    let room = plan.host_charge(40).unwrap() - plan.host_charge(0).unwrap();
    let grown = counts.host_growth(0, 26, room).expect("within its room");
    assert!(grown >= 40 && counts.host_charge(grown) - counts.host_charge(0) <= room);
    // Disjoint host slots start covering non-VRAM experts from slot 1 (no
    // wasted `0..=bank_slots` inclusive prefix): a room for 40 host slots fits
    // disjointly even beside 50 device slots.
    assert_eq!(counts.host_growth(0, 50, room), Some(grown), "disjoint host grows from 0 regardless of device slots");
    // Up to the landing reserve, host slots cost nothing extra beyond floor.
    let free_slots = counts.host_growth(0, 26, 0);
    if let Some(free) = free_slots {
        assert_eq!(counts.host_charge(free), counts.host_charge(0));
        assert_eq!(counts.host_growth(free, 26, 0), None, "no room past free landing reserve");
    }
}

/// A bank's counts are the plan's derivations at every count it may hold:
/// each group's records and their charge at every slot count up to the
/// ceiling, the host tier's at every host slot count, the records the host
/// lands into, and the floor.
#[test]
fn a_banks_counts_are_its_plans_derivations_at_every_count() {
    let unified = beside(bank(&[37, 3], 1), HostTier::Unified(Parking::InKernels));
    let linked = beside(bank(&[37, 3], 0), HostTier::Linked);
    for mut plan in [unified, linked] {
        // Growth reaches every expert.
        plan.ceiling = plan.max_slots();
        let counts = plan.counts().unwrap();
        assert_eq!(counts.floor(), plan.floor());
        for slots in 0..=plan.ceiling {
            assert_eq!(counts.resident_charge(slots), plan.resident_charge(slots).unwrap(), "{slots} slots");
            assert_eq!(counts.host_saturation_at(slots), plan.host_saturation_at(slots), "{slots} host saturation");
            for group in 0..plan.groups().len() {
                assert_eq!(counts.records_at(group, slots), plan.records_at(group, slots), "group {group} at {slots} slots");
                if plan.placer() == Placer::Bank {
                    assert_eq!(counts.landed_records(group, slots), plan.records_at(group, slots), "the host lands in the one store's slots");
                }
            }
        }
        let Some(ceiling) = plan.host_ceiling() else {
            assert_eq!(counts.host_charge(0), 0, "no host tier is charged");
            continue;
        };
        for host in 0..=ceiling {
            assert_eq!(counts.host_charge(host), plan.host_charge(host).unwrap(), "{host} host slots");
            for group in 0..plan.groups().len() {
                assert_eq!(counts.host_records(group, host), plan.host_records(group, host), "group {group} at {host} host slots");
                assert_eq!(counts.landed_records(group, host), plan.host_records(group, host), "a host tier lands at its host slots");
            }
        }
    }
}

/// A tiered record prices the misses its host tier holds as served by
/// the cost function at once, not after a storage read: beside a bank of
/// one slot, a disjoint tier of `saturation - 1` host slots holds every
/// remaining miss, and the step costs what serving them from it does, the CPU
/// and the link bounded together by the host memory they read
/// ([`magnitude_cost_model::StepInputs`]).
#[test]
fn a_tiered_records_host_held_misses_are_priced_as_served() {
    use magnitude_cost_model::{DecodePrice, ExpertLines, FormSeconds, HeldSlots, StreamedLayers};
    let lines = ExpertLines::reference(1_000_000);
    let layers = StreamedLayers::new(vec![4], 4, std::sync::Arc::from([lines]));
    let decode = crate::domain::fixtures::misses_at(3, 100);
    let price = DecodePrice::new(layers, decode, crate::domain::fixtures::READ, FormSeconds { resident: 0.015, streamed: 0.015 });
    let sat = price.saturation().expect("the decode found its reads") as usize;
    assert_eq!(sat, 4, "the misses stop falling at the decode's 4 slots");
    let held = HeldSlots::tiered(1, sat - 1);
    let step = |held: &HeldSlots| price.step(held);
    let (bank_alone, tiered) = (step(&HeldSlots::bank(1)), step(&held));
    assert!(tiered.total_seconds < bank_alone.total_seconds, "{tiered:?} against {bank_alone:?}");
    // Four cold tier misses of one row a step and no hit, of 1 MB records:
    // under HostRam bus contention (`effective_cpu`), the optimal 2+2 split
    // runs 2 on CPU (4 + 2 · 37.1 µs = 78.2 µs) and 2 over the link
    // (2 · 44.56 µs = 89.12 µs), which bounds the 4-record memory term
    // (4 · 19.7 µs = 78.8 µs).
    let cpu = lines.effective_cpu().unwrap();
    let served = (cpu.handshake.get() + 2. * cpu.expert.nanoseconds(1.)).max(2. * lines.gpu.link.nanoseconds(1.)) * 1e-9;
    let memory = 4. * lines.host.memory.unwrap().get() * 1e-9;
    let expected = served.max(memory);
    assert!((tiered.exposed_seconds - expected).abs() < 1e-12, "{tiered:?} vs {expected}");
}

/// A host tier is each group's record tensors again in their resident
/// form, regions of a slab store in the tier's own pool for every expert
/// of the group's layers (what the host lands file misses into and the
/// device reads in place and promotes from) and committed by host slots,
/// a record of every layer each and at least the landing reserve; its
/// charge is a granule of its pool for each record so committed past the
/// conveyor's lent ones, counted host storage. Staging is the file form's
/// one shared space with or without it, and a bank without a tier binds
/// none.
#[test]
fn a_host_tier_holds_each_groups_records_in_their_resident_form() {
    let without = beside(bank(&[3, 1], 26), HostTier::Unified(Parking::InKernels));
    let plan = beside(without.clone(), HostTier::Linked);
    // Partial tiered bank host ceiling beside 26 VRAM slots on E=256 is full cover (256).
    assert_eq!((plan.host_ceiling(), without.host_ceiling()), (Some(256), None));
    let lent = plan.conveyor().carrier.lender().records;
    assert_eq!((plan.host_extent(0), plan.host_extent(1), without.host_extent(0)), (3 * 256 + lent, 256, 0));
    // Never fewer than the landing reserve (`VERIFY_ROWS * selected + ahead` = 16 * 8 + 16 = 144).
    assert_eq!(plan.landing_records(), 144);
    assert_eq!(
        (plan.host_records(0, 0), plan.host_records(0, 30), plan.host_records(0, 60), plan.host_records(1, 30)),
        (144 + lent, 144 + lent, 180 + lent, 144)
    );
    assert_eq!(
        plan.host_records(0, 300),
        3 * 256 + lent,
        "a host tier holds at most E per partial layer"
    );
    assert_eq!(without.host_records(0, 2), 0);
    let layout = plan.layout().unwrap();
    let tiers = layout.host.as_ref().expect("a tier's record tensors");
    assert_eq!(tiers.len(), 2);
    for (group, tier) in tiers.iter().enumerate() {
        for (kind, records) in tier.iter() {
            assert_eq!(records, &BankAllocation::Records { tier: BankTier::Host, group, kind });
        }
    }
    assert!(without.layout().unwrap().host.is_none());
    // Both `Placer::Tier` and `Placer::Bank` (`without`) share the same unified
    // byte-typed staging allocations (one per routed tensor) with alignment
    // headroom for zero-bounce direct staging (`AllowAlignedLead`).
    for ((_, tier_staging), (_, bank_staging)) in layout.staging.iter().zip(without.layout().unwrap().staging.iter()) {
        let tier_bytes = tier_staging.storage_demand(plan.host()).unwrap().checked_bytes().unwrap();
        let bank_bytes = bank_staging.storage_demand(without.host()).unwrap().checked_bytes().unwrap();
        assert_eq!(tier_bytes, bank_bytes, "Placer::Tier and Placer::Bank staging must both include alignment headroom");
    }
    // Charged each group's granule in its host pool's blocks past the lent
    // ones, which their lent allocation holds.
    let blocks = plan.blocks();
    let charge_host = |g0: u64, g1: u64| {
        blocks[0].charge(plan.group_granule(0), g0).unwrap()
            + blocks[1].charge(plan.group_granule(1), g1).unwrap()
    };
    assert_eq!(plan.host_lent(0), lent);
    assert_eq!(plan.host_charge(30).unwrap(), charge_host(144, 144));
    assert_eq!(plan.host_charge(60).unwrap(), charge_host(180, 144));
    assert_eq!(plan.host_charge(0).unwrap(), charge_host(144, 144));
    assert_eq!(without.host_charge(2).unwrap(), 0);
    // A host tier adds its records, host memory, and the words the
    // device serves from it by: each layer's tier map; and each layer's
    // CPU site table, rows and output, four bytes each.
    let site = |layer: usize| {
        let binding = plan.binding(layer).unwrap();
        let (table, hidden) = (binding.words.site(), binding.record.down.matrix[0]);
        table.words() + table.slots() * 2 * VERIFY_ROWS * hidden
    };
    let words = plan.layers().iter().map(|layer| layer.experts).sum::<u64>() + (0..plan.layers().len()).map(site).sum::<u64>();
    // The conveyor and the scratch lie in their lenders' lent records,
    // allocations of their own beside the pools.
    let (held, bare) = (plan.storage_demand().unwrap(), without.storage_demand().unwrap());
    let lent = |plan: &ExpertBankPlan| {
        let layout = plan.layout().unwrap();
        ClaimDemand::checked_sum(layout.lent.iter().flat_map(|lent| lent.iter().map(|(_, lent)| lent.storage_demand(plan.host()).unwrap()))).unwrap()
    };
    // Beside the commits, each placer's own slab records' span.
    let commits = |plan: &ExpertBankPlan| (0..plan.groups().len()).map(|group| 4 * plan.slab_records(group)).sum::<u64>();
    // Every landing launch declares its list, whoever places.
    assert_eq!(
        held.shared - lent(&plan).shared - commits(&plan),
        bare.shared - lent(&without).shared - commits(&without) + 4 * words
    );
    assert_eq!(
        (held.host - lent(&plan).host) - (bare.host - lent(&without).host),
        plan.host_charge(0).unwrap() + plan.absent_demand().host + plan.slab_table_demand().unwrap().host
    );
    // Admission charges a site only for the layers it admitted one for,
    // and only where a tier lets the plan hold one; a refusal is kept.
    let sites = (0..plan.layers().len())
        .map(|layer| if layer == 0 { LayerSite::Served } else { LayerSite::Refused("refused".into()) })
        .collect::<Vec<_>>();
    let admitted = plan.clone().with_sites(sites.clone()).unwrap();
    assert_eq!(plan.bytes().unwrap() - admitted.bytes().unwrap(), 4 * (1..plan.layers().len()).map(site).sum::<u64>());
    assert!(admitted.layout().unwrap().layers.iter().map(|layer| layer.sited.is_some()).eq((0..plan.layers().len()).map(|layer| layer == 0)));
    assert!(admitted.part_shape(0, BankPart::SiteOutput).is_ok());
    assert!(admitted.part_shape(1, BankPart::SiteOutput).is_err());
    assert_eq!(admitted.refused_sites(), (1..plan.layers().len()).map(|layer| (layer, "refused".to_owned())).collect::<Vec<_>>());
    assert!(without.clone().with_sites(sites).is_err(), "no site without a tier");
    assert!(plan.with_sites(vec![LayerSite::Served]).is_err(), "an admission names every layer");
}

/// The demand reserve holds the widest decode request's distinct misses
/// (`decode_set(K, widest) = (VERIFY_ROWS · K).min(widest)`) on every host
/// tier (unified in-kernel, unified at-boundaries, and linked): 64 of
/// `VERIFY_ROWS · 8` on layers of 256 experts. Every layer has its own
/// landing list and each round's, of a request's choices and a round's
/// records.
#[test]
fn the_demand_reserve_holds_the_widest_decode_set() {
    let expected = (VERIFY_ROWS * 8).min(256);
    let parked = |parking| beside(bank(&[37, 3], 1), HostTier::Unified(parking));
    let (kernels, boundaries) = (parked(Parking::InKernels), parked(Parking::AtBoundaries));
    assert_eq!((kernels.demand_records(), boundaries.demand_records()), (expected, expected));
    assert_eq!(beside(bank(&[37, 3], 0), HostTier::Linked).demand_records(), expected);
    let words = |(_, extents): (seismic::Element, Vec<u64>)| extents.iter().product::<u64>();
    for layer in [0, 39] {
        assert_eq!(words(kernels.part_shape(layer, BankPart::LandingList).unwrap()), kernels.binding(layer).unwrap().words.landing_words());
        for round in 0..kernels.rounds() {
            let list = kernels.part_shape(layer, BankPart::RoundList { round: round as u8 }).unwrap();
            assert_eq!(words(list), magnitude_kernels::constants::LANDING_ENTRY(kernels.round_records()));
        }
    }
}

/// `demand_records()` equals `K` when `widest == 1` (so `K == 1`) and
/// `decode_set(K, widest)` for `widest > 1` on both
/// `HostTier::Unified(Parking::InKernels)` and `HostTier::Linked`, while
/// `staging_records()` leaves `hint_records()` free beyond the reserve.
#[test]
fn demand_records_sizes_for_single_and_multi_row_decode() {
    let with_shape = |selected: u64, widest: u64, host: HostTier| {
        let mut plan = bank_of(&[2], 1, |_| widest, RecordForm::Gated);
        let backend = plan.backend();
        let graph_cost = plan.graph_cost();
        let decode_rows = plan.decode_rows();
        let (_, _, groups, layers) = plan.structured.into_parts();
        plan.structured = conveyor::Structured::new(backend, graph_cost, selected, host, groups, layers, None, decode_rows).unwrap();
        plan
    };
    for host in [HostTier::Unified(Parking::InKernels), HostTier::Linked] {
        let single = with_shape(1, 1, host);
        assert_eq!(single.demand_records(), 1, "{host:?} widest == 1");
        assert_eq!(single.staging_records() - single.demand_records(), single.ahead_records(), "{host:?} widest == 1");

        let capped = with_shape(8, 24, host);
        assert_eq!(capped.demand_records(), (VERIFY_ROWS * 8).min(24), "{host:?} widest == 24");
        assert_eq!(capped.staging_records() - capped.demand_records(), capped.ahead_records(), "{host:?} widest == 24");

        let wide = with_shape(8, 256, host);
        assert_eq!(wide.demand_records(), (VERIFY_ROWS * 8).min(256), "{host:?} widest == 256");
        assert_eq!(wide.staging_records() - wide.demand_records(), wide.ahead_records(), "{host:?} widest == 256");
    }
}

/// On unified memory the bank is the one store: no tier records or
/// maps, so no promotion, and its landings land into bank records, so a
/// group commits its landing reserve; across a link the tier is its
/// own.
#[test]
fn a_unified_bank_is_one_store_the_host_places_into() {
    let without = beside(bank(&[3, 1], 26), HostTier::Unified(Parking::InKernels));
    let linked = beside(without.clone(), HostTier::Linked);
    let unified = beside(without.clone(), HostTier::Unified(Parking::InKernels));
    assert_eq!((linked.placer(), unified.placer()), (Placer::Tier, Placer::Bank));
    assert_eq!((linked.tiered(), unified.tiered()), (true, false));
    assert_eq!((unified.host_ceiling(), unified.host_extent(0), unified.host_records(0, 30)), (None, 0, 0));
    assert_eq!(unified.holding_storage(crate::BankHolding::Host), None);
    let layout = unified.layout().unwrap();
    assert!(layout.host.is_none(), "no tier records");
    assert!(layout.layers.iter().all(|layer| layer.tier.is_none()), "no tier map");
    assert!(unified.part_shape(0, BankPart::TierMap).is_err());
    assert_eq!(unified.binding(0).unwrap().placer, Placer::Bank);
    // The host's landing reserve lies in the bank's own records, and the
    // group holds a decode request beside it; across a link no step
    // takes a bank record.
    assert_eq!(unified.records_at(1, 26), unified.least_records(1));
    assert_eq!(linked.records_at(1, 26), 26, "a group that lends nothing holds its slots alone");
}

/// The scratch lender holds one widest layer of scratch for every group,
/// whatever its record form, and every group commits, at every slot
/// count, what a decode step and a prompt group hold live at once
/// (`least_records`): the lender its lent scratch (and on the one store
/// the conveyor and the reserve beside it), any other group only what a
/// decode step holds. At the Qwen3.6-35B q4 geometry (groups of 37, 2 and
/// 1 layers of 256 experts) from the floor to every expert, the one
/// store's and beside a host tier, and at a two-group fixture; each
/// layer's scratch view fits the region of its tensor.
#[test]
fn the_scratch_lender_holds_one_widest_layer_across_forms() {
    for (groups, host) in [&[37, 2, 1][..], &[3, 1]]
        .into_iter()
        .flat_map(|groups| [HostTier::Unified(Parking::InKernels), HostTier::Linked].map(|host| (groups, host)))
    {
        {
            let plan = beside(bank(groups, 26), host);
            let scratch = plan.scratch();
            assert_eq!(scratch.lender.group, 0, "the group of the most experts lends");
            // Each tensor's scratch region starts at offset 0 for both unified
            // (conveyor follows scratch) and linked host tiers, end to end.
            let start = plan.form().each(|_| Ok::<_, String>(0u64)).unwrap();
            let (forms, experts) = plan.structure().scratch_forms();
            for (kind, &bytes) in scratch.layout.bytes.iter() {
                let from = *start.get(kind).unwrap();
                let largest = forms
                    .iter()
                    .zip(&experts)
                    .filter(|(form, _)| form.kind == kind)
                    .map(|(form, &rows)| {
                        let record = record_bytes(form.resident, form.matrix).unwrap();
                        let (_, alignment) = seismic::Tensor::canonical_layout(form.resident, &[rows, form.matrix[0], form.matrix[1]]).unwrap();
                        from.next_multiple_of(alignment.max(1)) + rows * record
                    })
                    .max()
                    .unwrap();
                assert_eq!(bytes, largest, "{groups:?} {host:?}: {kind:?}'s region is its largest form's");
            }
            let forms = plan.layer_scratch_forms();
            for (layer, of) in forms.iter().enumerate() {
                let binding = plan.binding(layer).unwrap();
                for (kind, &form) in of.iter() {
                    let tensor = binding.record.get(kind).unwrap();
                    let view = record_bytes(tensor.resident, tensor.matrix).unwrap() * 256;
                    assert!(scratch.layout.offsets[form] + view <= *scratch.layout.bytes.get(kind).unwrap(), "layer {layer}'s view fits its tensor's region");
                }
            }
            for slots in plan.floor()..=256 {
                for group in 0..groups.len() {
                    let committed = plan.records_at(group, slots);
                    assert!(committed >= plan.prompt_records(group) && committed >= plan.decode_records(group), "{groups:?} {host:?} group {group} at {slots} slots");
                    assert!(committed <= plan.records(group));
                }
            }
            // The one-layer group at 145 slots (16 GB) holds its slots and
            // the reserve beside them: no scratch, which the lender lends.
            if groups.len() == 3 && host == HostTier::Unified(Parking::InKernels) {
                assert_eq!(plan.records_at(2, 145), 145 + plan.group_tier_reserve());
            }
        }
    }
}

/// Past every group's decode request, a slot commits `slot_bytes`, a
/// record of every layer in its group's form, and nothing else the bank
/// holds; the pool is charged a granule for each record committed.
#[test]
fn a_slot_commits_a_record_of_every_layer() {
    // Past the slots at which a group commits only its least records.
    let small = bank(&[3, 2], 129);
    let large = bank(&[3, 2], 130);
    let records = |plan: &ExpertBankPlan| {
        plan.layers()
            .iter()
            .map(|layer| {
                plan.groups()[layer.group]
                    .record
                    .iter()
                    .map(|(_, tensor)| plan.slots * tensor.record_bytes().unwrap())
                    .sum::<u64>()
            })
            .sum::<u64>()
    };
    assert_eq!(records(&large) - records(&small), small.slot_bytes().unwrap());
    // A record of each of the five layers, its own group's granule each.
    let pooled = large.resident_charge(130).unwrap() - small.resident_charge(129).unwrap();
    let expected_pooled: u64 = small.layers().iter().map(|layer| small.group_granule(layer.group)).sum();
    assert_eq!(pooled, expected_pooled);
    assert_eq!(
        large.charged_beyond_records().unwrap() - small.charged_beyond_records().unwrap(),
        pooled - small.slot_bytes().unwrap(),
        "beyond its records the bank holds only the granules' room past them"
    );
}

/// The bank's lent allocations are each one allocation of its lender's
/// lent records of a routed tensor: the largest is the most lent records
/// of any of the lender's tiers in its largest record, which the
/// device's single allocation bounds (`UnstreamedExperts::Allocation`).
#[test]
fn the_largest_lent_allocation_is_the_lenders_largest_record_tensor() {
    for host in [HostTier::Unified(Parking::InKernels), HostTier::Linked] {
        let plan = beside(bank(&[37, 3], 64), host);
        let lender = plan.scratch().lender.group;
        let record = plan.groups()[lender].record.iter().map(|(_, tensor)| tensor.record_bytes().unwrap()).max().unwrap();
        let lent = plan.lent(lender).max(plan.host_lent(lender));
        assert_eq!(plan.largest_lent().unwrap(), lent * record, "{host:?}");
        let layout = plan.layout().unwrap();
        assert_eq!(layout.lent.len(), match host {
            HostTier::Unified(_) => 1,
            HostTier::Linked => 2,
        });
    }
}

/// A bank holds a stored table's slots in records of the most rows a
/// granule of its pool holds, as many as the fixed slots hold, from the
/// floor of the most rows a step names, and no more than its rows fill
/// whole; unbanked, the table is planned fixed again. Beside a link,
/// where the host does not write the bank's pool, it stays fixed, as does
/// a table whose row exceeds a granule.
#[test]
fn a_bank_holds_its_stored_table_in_granule_records() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest};
    // The load of a whole table (its fixed slots are its rows) of `rows`
    // rows, resident and banked.
    let load = |rows: u64| {
        let mut definition = qwen4exp_fixture_definition();
        let (heads, width) = match &mut definition.decoder.blocks[0].sublayers[2].op {
            Operator::NGramInput(input) => {
                input.table.shape[0] = rows;
                (input.hash.heads().unwrap(), input.width)
            }
            _ => unreachable!("the fixture's first block ends in its n-gram input"),
        };
        let manifest = streamed_experts_manifest(&definition);
        let selection = crate::ComponentSelection { head: false, vision: false };
        let resident = ModelLoadPlan::derive(&manifest, &definition, selection, Layout::Rows32, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
        // CUDA's 2 MiB allocation granularity: the pool's blocks hold
        // several granules.
        let substrate = BankSubstrate {
            allocations: seismic::NativeAllocations { least: 0, granularity: 2 << 20, max_allocation: u64::MAX, target_pool_objects: 0 },
            ..cuda(HostTier::Unified(Parking::InKernels))
        };
        let banked = resident.clone().with_expert_bank_at_floor(&definition, substrate).unwrap();
        (definition, heads, width, resident, banked)
    };
    // Rows no number of records fills exactly, a record short of the
    // probe's: the table's records leave spare granules in their last block.
    let probe = load((1 << 20) + 1).4;
    let probe = probe.expert_bank().unwrap();
    let table_rows = (1 << 20) + 1 - probe.tables[0].record_rows.get();
    let (definition, heads, width, resident, banked) = load(table_rows);
    let fixed = resident.target().iter().find(|weight| weight.stored_in_slots()).unwrap().clone();
    assert_eq!(fixed.shape, [1, table_rows, width]);
    let bank = banked.expert_bank().unwrap();
    let [table] = &bank.tables[..] else {
        panic!("the bank holds the stored table");
    };
    let granule = bank.table_granule();
    let row = representation_bytes(fixed.resident, &[1, width]).unwrap();
    let (records, record_rows, record_bytes) = (table.records.get(), table.record_rows.get(), table.record_bytes.get());
    assert_eq!(record_rows, granule / row);
    assert_eq!(record_bytes, record_rows * row);
    assert!(record_bytes <= granule && granule - record_bytes < row);
    assert_eq!(records, table_rows / record_rows);
    assert!(records * record_rows <= table_rows);
    let step_rows = heads * magnitude_batching::MAX_CLASS_ROWS as u64;
    assert_eq!(table.floor, step_rows.div_ceil(record_rows));
    let held = banked.target().iter().find(|weight| weight.role == fixed.role).unwrap();
    assert_eq!(held.shape, [records, record_rows, width]);
    // The table's records are its own, a granule each: what its slots are
    // charged as they hold them (`StoredTable::charged_bytes`). They leave
    // spare granules in the last block, the bank's pool's, which the bank
    // is charged beyond its records' (`ExpertBankPlan::storage_beyond_records`).
    assert_eq!(held.resident_bytes, BankTable::held_bytes(granule, records).unwrap());
    assert_ne!(records % bank.table_block().granules(granule), 0, "the table's records leave spare granules in their last block");
    let blocks = BankTable::charge(bank.table_block(), granule, records).unwrap();
    assert!(blocks > held.resident_bytes);
    assert_eq!(bank.tables_charge().unwrap(), blocks);
    let bare = ExpertBankPlan { tables: Vec::new(), ..bank.clone() };
    assert_eq!(
        bank.charged_beyond_records().unwrap() - bare.charged_beyond_records().unwrap(),
        blocks - held.resident_bytes,
        "the pool's spare granules are the bank's"
    );
    assert_eq!(held.record_table_entries().unwrap(), records);
    let ported = banked.clone().with_record_ports(seismic::BackendName::Cuda);
    assert_eq!(ported.weight_device_allocations(held).unwrap(), Vec::<u64>::new(), "banked stored table's slot table is host-shared, not device-only");
    let directory = held.storage_bytes().unwrap() - held.resident_bytes;
    let slot_table = seismic::record_table_bytes(records).unwrap();
    assert_eq!(
        ported.weight_storage_bytes(held).unwrap(),
        held.resident_bytes + directory + slot_table,
        "planned storage bytes include the banked stored table's host-shared slot address table"
    );
    assert_eq!(banked.clone().unbanked().target(), resident.target());
    let linked = resident.clone().with_expert_bank_at_floor(&definition, cuda(HostTier::Linked)).unwrap();
    assert!(linked.expert_bank().unwrap().tables.is_empty());
    assert_eq!(linked.target().iter().find(|weight| weight.role == fixed.role), Some(&fixed));
    // A granule short of a row holds none: the table stays fixed.
    assert_eq!(BankTable::of(&fixed, 1, row - 1).unwrap(), None);
}

#[test]
fn bank_tables_deduplicate_only_when_backing_subrange_layout_and_holding_match() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest};
    use magnitude_family_contracts::ImportTransform;

    let table_rows = 1 << 20;
    let build = |second_name: Option<&str>| {
        let mut definition = qwen4exp_fixture_definition();
        let mut second_ngram = definition.decoder.blocks[0].sublayers[2].clone();
        if let Operator::NGramInput(input) = &mut definition.decoder.blocks[0].sublayers[2].op {
            input.table.shape[0] = table_rows;
        }
        if let Operator::NGramInput(input) = &mut second_ngram.op {
            input.table.shape[0] = table_rows;
            if let Some(name) = second_name {
                input.table.name = name.to_owned();
            }
        }
        definition.decoder.blocks[1].sublayers.push(second_ngram);
        let manifest = streamed_experts_manifest(&definition);
        let selection = crate::ComponentSelection { head: false, vision: false };
        let resident = ModelLoadPlan::derive(
            &manifest,
            &definition,
            selection,
            Layout::Rows32,
            crate::PlannedMethod::Plain,
            crate::planning::fixtures::LIMITS,
        )
        .unwrap();
        let substrate = BankSubstrate {
            allocations: seismic::NativeAllocations { least: 0, granularity: 2 << 20, max_allocation: u64::MAX, target_pool_objects: 0 },
            ..cuda(HostTier::Unified(Parking::InKernels))
        };
        let banked = resident.clone().with_expert_bank_at_floor(&definition, substrate).unwrap();
        (resident, banked)
    };

    // Identical backing, subrange, layout, and holding: two n-gram layers
    // deduplicate into one physical BankTable with both roles tracked.
    let (resident_shared, banked_shared) = build(None);
    let bank = banked_shared.expert_bank().unwrap();
    assert_eq!(bank.tables.len(), 1, "identical shared stored tables must deduplicate");
    let table = &bank.tables[0];
    let roles: Vec<_> = table.roles().collect();
    assert_eq!(roles.len(), 2);
    assert!(table.has_role(roles[0]));
    assert!(table.has_role(roles[1]));
    assert_eq!(
        banked_shared.clone().unbanked().target(),
        resident_shared.target(),
        "unbanking must restore every role sharing a deduplicated BankTable"
    );

    // Distinct backing tensor names must NOT deduplicate.
    let (_, banked_distinct) = build(Some("per_layer_token_embd_second.weight"));
    assert_eq!(
        banked_distinct.expert_bank().unwrap().tables.len(),
        2,
        "distinct backing tensors must not deduplicate"
    );

    // Differing subrange, resident layout, or holding must NOT match `shares_storage_with`.
    let mut subrange_diff = table.clone();
    subrange_diff
        .fixed
        .descriptor
        .transforms
        .push(ImportTransform::Rows(magnitude_family_contracts::RowRange {
            start: 0,
            rows: 1024,
        }));
    assert!(!table.shares_storage_with(&subrange_diff));

    let mut layout_diff = table.clone();
    layout_diff.fixed.resident = seismic::Element::f32();
    assert!(!table.shares_storage_with(&layout_diff));

    let mut shape_diff = table.clone();
    shape_diff.fixed.shape[1] += 1;
    assert!(!table.shares_storage_with(&shape_diff));

    let mut holding_diff = table.clone();
    if let crate::planning::weights::Holding::Streamed(streamed) = &mut holding_diff.fixed.holding {
        streamed.directory = match streamed.directory {
            crate::planning::DirectoryForm::Dense => crate::planning::DirectoryForm::Hashed,
            crate::planning::DirectoryForm::Hashed => crate::planning::DirectoryForm::Dense,
        };
    }
    assert!(!table.shares_storage_with(&holding_diff));
}

/// A bank's layers are at least one, each of experts, so the most any
/// has is positive: none, or a layer of none, is no bank's.
#[test]
fn a_banks_layers_have_experts() {
    let layers = bank(&[3, 1], 26).layers().to_vec();
    assert_eq!(BankLayers::new(layers.clone()).unwrap().widest().get(), 256);
    assert_eq!(BankLayers::new(Vec::new()), None);
    let mut empty = layers;
    empty[1].experts = 0;
    assert_eq!(BankLayers::new(empty), None);
}

/// Every routed layer's expert stacks become its group's records: the
/// shape every member addresses, charged its own slots, imported from
/// nothing; the weights grow by a granule a record a slot commits, and the program
/// plan names each streamed block's bank.
#[test]
fn a_bank_plans_every_routed_layer_into_its_groups_records() {
    use crate::planning::fixtures::{
        qwen4exp_fixture_definition, stored_table_manifest, streamed_experts_manifest,
    };
    let definition = qwen4exp_fixture_definition();
    let manifest = streamed_experts_manifest(&definition);
    let selection = crate::ComponentSelection {
        head: false,
        vision: false,
    };
    // Dense experts bank as packed ones do: the fill converts each
    // element as `import_dense` imports it.
    let dense = ModelLoadPlan::derive(
        &stored_table_manifest(&definition),
        &definition,
        selection,
        Layout::Rows32,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    assert!(dense.with_expert_bank_at_floor(&definition, cuda(HostTier::Linked)).is_ok());
    let resident =
        ModelLoadPlan::derive(&manifest, &definition, selection, Layout::Rows32, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
    let banked = |slots| resident.clone().with_expert_bank(&definition, slots, None, 1, FlightDepth::PIPELINED, cuda(HostTier::Linked)).unwrap();
    let floor = resident.bank_floor(&definition, 1, FlightDepth::PIPELINED, cuda(HostTier::Linked)).unwrap();
    let (three, four) = (banked(floor), banked(floor + 1));
    let bank = three.expert_bank().unwrap();
    assert_eq!((bank.widest().get(), bank.selected(), bank.groups().len()), (32, 2, 1));
    assert_eq!(bank.layers().len(), 2);
    // Where the device places, a prompt group's lent scratch is all a
    // step takes of the bank: the floor holds a layer's experts; each
    // slot past it a record of each layer.
    assert_eq!(floor, 16);
    assert_eq!(bank.floor(), floor);
    assert_eq!(banked(floor).expert_bank().unwrap().committed_records(0), 32);
    assert_eq!(banked(floor + 1).expert_bank().unwrap().committed_records(0), 34);
    for weight in three.target() {
        let Some(group) = weight.banked() else {
            continue;
        };
        let tensor = *bank.groups()[group].record.get(RoutedTensor::of(weight.role.kind).unwrap()).unwrap();
        assert_eq!(bank.slab_records(group), 64 + bank.decode_stage_slots(group));
        assert_eq!(weight.shape, [bank.slab_records(group), tensor.matrix[0], tensor.matrix[1]]);
        assert_eq!(weight.resident_bytes, floor * tensor.record_bytes().unwrap());
        assert_eq!(weight.source_bytes, 0);
    }
    assert_eq!(three.target().iter().filter(|weight| weight.banked().is_some()).count(), 6);
    // A slot past the floor commits a record of each layer, a granule of
    // its group's pool each.
    assert_eq!(four.weight_bytes().unwrap() - three.weight_bytes().unwrap(), 2 * bank.group_granule(0));
    assert!(bank.group_granule(0) >= bank.slot_bytes().unwrap() / 2);
    let programs = three
        .program_plan(&definition, magnitude_state::KvCodec::AffineK8V4)
        .unwrap();
    assert!(
        programs
            .target()
            .blocks()
            .iter()
            .enumerate()
            .all(|(layer, block)| block.bank().map(|(_, bank)| bank) == Some(bank.binding(layer).unwrap()))
    );
    // A bank goes only beside routed experts: never a lone mixer's.
    let first = programs.target().blocks()[0];
    assert_eq!(first.bank().map(|(banked, _)| banked.slot()), first.feed_forward());
    let lone = crate::TargetBlockProgramSlot::new(first.mixer(), None);
    assert!(lone.with_bank(bank.binding(0).unwrap()).is_err());
    // From its floor to every expert: a bank of every expert is whole,
    // its layers' homes its records end to end. On unified memory a
    // bank below its floor is refused.
    assert!(resident.clone().with_expert_bank(&definition, 33, None, 1, FlightDepth::PIPELINED, cuda(HostTier::Linked)).is_err());
    let unified = |slots| resident.clone().with_expert_bank(&definition, slots, None, 1, FlightDepth::PIPELINED, cuda(HostTier::Unified(Parking::InKernels)));
    let floor = unified(32).unwrap().expert_bank().unwrap().floor();
    assert!(floor > 0 && unified(floor).is_ok() && unified(floor - 1).is_err(), "unified floor {floor}");
    let whole = resident.clone().with_expert_bank(&definition, 32, None, 1, FlightDepth::PIPELINED, cuda(HostTier::Linked)).unwrap();
    let bank = whole.expert_bank().unwrap();
    assert!(bank.whole() && !three.expert_bank().unwrap().whole());
    assert_eq!((bank.home(0), bank.home(1)), (0, 32));
    assert_eq!(bank.committed_records(0), bank.records(0));
    // Without its bank the plan is the resident one.
    assert_eq!(whole.unbanked(), resident);
}

/// A banked load's target graphs build on Metal at every class, beside a
/// linked tier and as the one store: the streamed decode and
/// scratch-served forms check against the entries' contracts and
/// natives (a convert's conveyor and scratch, views of one store's
/// records, alias no binding).
#[test]
fn banked_target_graphs_build_on_metal() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest};
    use crate::{
        ExecutionPath, PlannedMethod, ResourceCapacity, ResourceLimits, ResourcePlanner,
        resident_layout,
    };
    let backend = seismic::BackendName::Metal;
    let definition = qwen4exp_fixture_definition();
    let manifest = streamed_experts_manifest(&definition);
    let selection = crate::ComponentSelection {
        head: false,
        vision: false,
    };
    let codec = magnitude_state::KvCodec::Dense;
    let limits = ResourceLimits {
        max_launch_rows: 64,
        max_prefill_rows: 64,
        max_launch_slots: 8,
        max_selected_rows: 64,
        max_drafting_slots: 8,
        exported_logits_rows: 0,
        max_images_per_request: 1,
        max_image_cells: 0,
        lookahead: false,
        chain_capacity: std::num::NonZeroUsize::MIN,
        conversations: std::num::NonZeroUsize::MIN,
    };
    for host in [HostTier::Linked, HostTier::Unified(Parking::InKernels)] {
    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        selection,
        resident_layout(ExecutionPath::Native, backend),
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let substrate = crate::planning::bank_substrate(
        backend,
        seismic::NativeAllocations::EXACT,
        Some(host),
        backend.fills_beside_compute(),
        false,
        &definition,
    )
    .unwrap();
    let load = resident.with_expert_bank_at_floor(&definition, substrate).unwrap();
    let plan = load.program_plan(&definition, codec).unwrap();
    let state = ResourcePlanner::state_plan(
        &definition,
        &load,
        PlannedMethod::Plain,
        codec,
        limits,
        ResourceCapacity {
            domain_bytes: 16 * 1024 * 1024 * 1024,
            tensor_operations: crate::TensorOperations::Absent,
            allocations: seismic::NativeAllocations::EXACT,
        },
    )
    .unwrap();
    let upload_regions = crate::programs::native_target_graph::checked_target_family(
        backend,
        &load,
        &definition.decoder,
        &state,
        plan.target(),
        limits,
        crate::PassLaunches::whole_chain(limits),
    )
    .unwrap_or_else(|error| panic!("{error}"))
    .upload_regions;
    // A step's runs that hold an upload region: its entry, the launch's
    // controls, which every block binds (the mixers' and the n-gram
    // input's tables), and block 0's front, which writes its sequence.
    assert_eq!(upload_regions.len(), 3);
    }
}

/// A recorded discrete Vulkan device (the RTX 3090's) reads files into its
/// host tier, linked across its link: the plan's carrier is the tier's,
/// so a conveyor in memory the host does not read into has no
/// representation.
#[test]
fn a_discrete_vulkan_conveyor_lies_in_its_host_tier() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest};
    let topology = seismic::fixtures::recorded::rtx3090();
    let executor = topology.executors().iter().find(|executor| executor.backend() == seismic::BackendName::Vulkan).unwrap();
    let host = crate::platform::host_tier(&topology, executor).unwrap();
    assert_eq!(host, HostTier::Linked, "a discrete device's tier is linked");
    let definition = qwen4exp_fixture_definition();
    let manifest = streamed_experts_manifest(&definition);
    let selection = crate::ComponentSelection { head: false, vision: false };
    let resident = ModelLoadPlan::derive(&manifest, &definition, selection, Layout::Rows32, crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
    let load = resident
        .with_expert_bank_at_floor(
            &definition,
            BankSubstrate {
                backend: seismic::BackendName::Vulkan,
                allocations: seismic::NativeAllocations::EXACT,
                host,
                has_side_queue: executor.has_side_queue(),
                wddm_scheduler: executor.uses_wddm_scheduler(),
                site_workers: 1,
                mapped_bank: matches!(host, HostTier::Unified(_)),
                graph_cost: seismic::GraphCost::None,
            },
        )
        .unwrap();
    let bank = load.expert_bank().unwrap();
    assert!(matches!(bank.conveyor().carrier, ConveyorCarrier::HostTier(_)));
    assert!(bank.layout().unwrap().host.is_some());
    assert!(
        bank.tier_copy_dma(),
        "discrete Vulkan with a side queue enables prefill ScratchRing tier_copy_dma"
    );
}

/// Vulkan enables `tier_copy_dma` and `decode_dma` ONLY when the device is
/// discrete (`HostTier::Linked`) AND exposes a distinct side queue
/// (`has_side_queue == true`). Single-queue Vulkan devices and unified-memory
/// Vulkan devices keep both `tier_copy_dma == false` and `decode_dma == false`.
#[test]
fn vulkan_tier_copy_dma_and_decode_dma_require_side_queue_and_tiered_host() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest};
    let definition = qwen4exp_fixture_definition();
    let manifest = streamed_experts_manifest(&definition);
    let selection = crate::ComponentSelection { head: false, vision: false };
    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        selection,
        Layout::Rows32,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();

    let with_side_linked = resident
        .clone()
        .with_expert_bank_at_floor(
            &definition,
            BankSubstrate {
                backend: seismic::BackendName::Vulkan,
                allocations: seismic::NativeAllocations::EXACT,
                host: HostTier::Linked,
                has_side_queue: true,
                wddm_scheduler: false,
                site_workers: 1,
                mapped_bank: false,
                graph_cost: seismic::GraphCost::None,
            },
        )
        .unwrap();
    assert!(with_side_linked.expert_bank().unwrap().tier_copy_dma());
    assert!(
        with_side_linked
            .expert_bank()
            .unwrap()
            .decode_dma(seismic::BackendName::Vulkan),
        "discrete Vulkan with a side queue must enable decode_dma"
    );

    let single_queue_linked = resident
        .clone()
        .with_expert_bank_at_floor(
            &definition,
            BankSubstrate {
                backend: seismic::BackendName::Vulkan,
                allocations: seismic::NativeAllocations::EXACT,
                host: HostTier::Linked,
                has_side_queue: false,
                wddm_scheduler: false,
                site_workers: 1,
                mapped_bank: false,
                graph_cost: seismic::GraphCost::None,
            },
        )
        .unwrap();
    assert!(
        !single_queue_linked.expert_bank().unwrap().tier_copy_dma(),
        "single-queue Vulkan device must not enable tier_copy_dma"
    );
    assert!(
        !single_queue_linked
            .expert_bank()
            .unwrap()
            .decode_dma(seismic::BackendName::Vulkan),
        "single-queue Vulkan device must not enable decode_dma"
    );

    let unified_with_side = resident
        .with_expert_bank_at_floor(
            &definition,
            BankSubstrate {
                backend: seismic::BackendName::Vulkan,
                allocations: seismic::NativeAllocations::EXACT,
                host: HostTier::Unified(Parking::AtBoundaries),
                has_side_queue: true,
                wddm_scheduler: false,
                site_workers: 1,
                mapped_bank: true,
                graph_cost: seismic::GraphCost::None,
            },
        )
        .unwrap();
    assert!(
        !unified_with_side.expert_bank().unwrap().tier_copy_dma(),
        "unified Vulkan device must not enable tier_copy_dma"
    );
    assert!(
        !unified_with_side
            .expert_bank()
            .unwrap()
            .decode_dma(seismic::BackendName::Vulkan),
        "unified Vulkan device must not enable decode_dma"
    );

    assert!(
        crate::experts::decode_dma_enabled(seismic::BackendName::Vulkan),
        "decode_dma_enabled must be true for Vulkan"
    );

    // Boundary-parked Vulkan disables decode_dma when the backed host tier
    // guarantees full expert coverage through `floor()` (no mandatory 3-tier
    // SSD file CE waves) AND every group routes decode misses directly via
    // SM-pull (`ce_min_experts() > selected`, e.g. slow SDMA V710 3.38 vs
    // 26.69 GB/s OR near-parity RX 9070 XT 28.63 vs 28.68 GB/s, #1006).
    // Uncapped RAM-limited partial host (`host_cap = None, host_slots = 0`),
    // host tiers that only cover current `slots` but not `floor()`, 3-tier
    // SSD-capped banks, and fast-SDMA links where `ce_min_experts() <= selected`
    // all keep decode_dma enabled.
    let mut vk_slow_sdma = with_side_linked.expert_bank().unwrap().clone();
    vk_slow_sdma.prefill_stage = Some(crate::planning::PrefillStageRates {
        h2d: magnitude_cost_model::ReadLine::new(10e-6, 1.0 / 3.38e9).unwrap(),
        sm_pull: magnitude_cost_model::ReadLine::new(0.0, 1.0 / 26.69e9).unwrap(),
        vram: magnitude_cost_model::ReadLine::new(0.0, 1.0 / 336.6e9).unwrap(),
        stall_share: None,
        sm_stage: None,
        step_round_trip: None,
    });
    let required_at_floor = vk_slow_sdma.host_saturation_at(vk_slow_sdma.floor());
    assert!(required_at_floor > 0, "partial bank must require host slots at floor");

    // (a) Uncapped partial host (`host_cap = None, host_slots = 0`) still
    // needs file misses and must keep decode_dma enabled.
    let mut vk_uncapped_partial_host = vk_slow_sdma.clone();
    vk_uncapped_partial_host.host_cap = None;
    vk_uncapped_partial_host.host_slots = 0;
    assert!(
        vk_uncapped_partial_host.decode_dma(seismic::BackendName::Vulkan),
        "uncapped partial host (host_cap=None, host_slots=0) must keep decode_dma enabled"
    );

    // (b) Host slots covering only current `slots` (strictly less than
    // `host_saturation_at(floor())`) must keep decode_dma enabled for runtime
    // shrink down to `floor()`.
    let mut vk_shrink_exposed = vk_slow_sdma.clone();
    vk_shrink_exposed.host_cap = None;
    vk_shrink_exposed.host_slots = required_at_floor - 1;
    assert!(
        vk_shrink_exposed.decode_dma(seismic::BackendName::Vulkan),
        "host_slots below host_saturation_at(floor()) must keep decode_dma enabled for runtime shrink"
    );

    // Full host coverage through `floor()` when all groups are `direct_tier`
    // disables boundary-parked Vulkan decode_dma while keeping CUDA enabled.
    vk_slow_sdma.host_slots = required_at_floor;
    assert!(
        !vk_slow_sdma.decode_dma(seismic::BackendName::Vulkan),
        "boundary-parked Vulkan must skip decode_dma when all groups are direct_tier and host covers all through floor"
    );
    assert!(
        vk_slow_sdma.decode_dma(seismic::BackendName::Cuda),
        "CUDA parks in kernels and keeps decode_dma enabled regardless of sm_pull vs h2d"
    );

    // 3-tier host cap (mandatory SSD file CE waves) keeps decode_dma enabled
    // even when all groups are direct_tier.
    let mut vk_three_tier = vk_slow_sdma.clone();
    vk_three_tier.host_cap = Some(0);
    assert!(
        vk_three_tier.decode_dma(seismic::BackendName::Vulkan),
        "3-tier Vulkan bank with SSD file misses must keep decode_dma enabled"
    );

    // Issue #1006 regression (RX 9070 XT: h2d = 28.63 GB/s, sm_pull = 28.68 GB/s,
    // host covers all): `ce_min_experts() > selected` so every group is
    // `direct_tier` and CE DMA can never fire on decode; Vulkan must disable
    // `decode_dma` to collapse into single-CB execution (zero per-layer
    // `vkQueueSubmit2` cuts), while partial host still keeps `decode_dma`.
    let mut vk_rx9070xt = with_side_linked.expert_bank().unwrap().clone();
    vk_rx9070xt.host_slots = required_at_floor;
    vk_rx9070xt.prefill_stage = Some(crate::planning::PrefillStageRates {
        h2d: magnitude_cost_model::ReadLine::new(10e-6, 1.0 / 28.63e9).unwrap(),
        sm_pull: magnitude_cost_model::ReadLine::new(0.0, 1.0 / 28.68e9).unwrap(),
        vram: magnitude_cost_model::ReadLine::new(0.0, 1.0 / 600.0e9).unwrap(),
        stall_share: None,
        sm_stage: None,
        step_round_trip: None,
    });
    assert!(
        (0..vk_rx9070xt.groups().len()).all(|g| vk_rx9070xt.direct_tier_for_group(g)),
        "RX 9070 XT near-parity link must classify every group as direct_tier"
    );
    assert!(
        !vk_rx9070xt.decode_dma(seismic::BackendName::Vulkan),
        "RX 9070 XT Vulkan with host_covers_all and all groups direct_tier must disable decode_dma (#1006)"
    );
    assert!(
        vk_rx9070xt.decode_dma(seismic::BackendName::Cuda),
        "CUDA parks in kernels and keeps decode_dma enabled"
    );
    let mut vk_rx9070xt_partial = vk_rx9070xt.clone();
    vk_rx9070xt_partial.host_slots = required_at_floor - 1;
    assert!(
        vk_rx9070xt_partial.decode_dma(seismic::BackendName::Vulkan),
        "RX 9070 XT Vulkan without full host coverage must keep decode_dma enabled for file misses"
    );

    // Fast SDMA link (`h2d = 53 GB/s >> sm_pull = 26.69 GB/s` with positive
    // CE latency so `ce_min_experts() <= selected`): even with full host
    // coverage, CE DMA beats SM pull and must keep `decode_dma` enabled.
    let mut vk_fast_sdma = with_side_linked.expert_bank().unwrap().clone();
    vk_fast_sdma.host_slots = required_at_floor;
    vk_fast_sdma.prefill_stage = Some(crate::planning::PrefillStageRates {
        h2d: magnitude_cost_model::ReadLine::new(1e-6, 1.0 / 53.0e9).unwrap(),
        sm_pull: magnitude_cost_model::ReadLine::new(0.0, 1.0 / 26.69e9).unwrap(),
        vram: magnitude_cost_model::ReadLine::new(0.0, 1.0 / 336.6e9).unwrap(),
        stall_share: None,
        sm_stage: None,
        step_round_trip: None,
    });
    assert!(
        vk_fast_sdma.decode_dma(seismic::BackendName::Vulkan),
        "discrete Vulkan must keep decode_dma enabled when ce_min_experts <= selected"
    );
    assert!(
        !(0..vk_fast_sdma.groups().len()).all(|g| vk_fast_sdma.direct_tier_for_group(g)),
        "fast SDMA link must have at least one non-direct_tier group"
    );
}

/// The conveyor lies in the bottom records of the group of the most
/// experts, two rounds' records of each staging pool end to end, in the
/// store the host reads files into: on unified memory the bank's own, its
/// lent records the scratch's too; beside a discrete device the host
/// tier's, so the bank's least records count its lent scratch alone. The
/// lent records are each lender's allocation of their own, which the
/// store's bottom records view.
#[test]
fn the_conveyor_lies_in_the_store_the_host_reads_into() {
    let discrete = bank(&[37, 3], 64);
    let unified = beside(discrete.clone(), HostTier::Unified(Parking::InKernels));
    // Gate and up have one stored form, down two: Q4_K then Q6_K.
    let q4 = tensor("gguf_q4_k", "q4k").stored_bytes().unwrap();
    let q6 = tensor("gguf_q6_k", "q6k").stored_bytes().unwrap();
    // Both linked and unified settle on the demand-only two-round baseline.
    let expected = (2 * unified.round_records()).min(unified.window_slots());
    assert_eq!((discrete.conveyor_records(), unified.conveyor_records()), (expected, expected));
    for plan in [&discrete, &unified] {
        let records = plan.conveyor_records();
        let conveyor = plan.conveyor();
        assert_eq!(conveyor.carrier.lender().group, 0, "the group of the most experts lends");
        // Each tensor's conveyor in the next tensor's records: gate's in
        // up's, up's in down's, down's in gate's. On linked hosts pools share
        // offset 0; on unified memory the conveyor follows scratch.
        let base = match plan.host() {
            HostTier::Linked => RecordTensors { gate: Some(0), up: 0, down: 0 },
            HostTier::Unified(_) => plan.scratch().layout.bytes,
        };
        assert_eq!(
            conveyor.conveyor.bytes,
            RecordTensors {
                gate: Some(base.gate.unwrap() + records * q4.max(q6)),
                up: base.up + records * q4,
                down: base.down + records * q4,
            }
        );
        assert_eq!(plan.binding(0).unwrap().conveyor, records);
    }
    let ConveyorCarrier::HostTier(lender) = discrete.conveyor().carrier else {
        panic!("beside a discrete device the host tier carries the conveyor");
    };
    assert!(lender.records > 0);
    assert_eq!(discrete.host_extent(0), 37 * 256 + lender.records);
    assert_eq!(discrete.host_extent(1), 3 * 256);
    assert_eq!(discrete.prompt_records(0), discrete.scratch().lender.records, "a discrete bank's scratch alone");
    assert_eq!(discrete.prompt_records(1), 0, "a group that lends nothing");
    let ConveyorCarrier::Bank(lender) = unified.conveyor().carrier else {
        panic!("on unified memory the one store carries the conveyor");
    };
    assert_eq!(lender, unified.scratch().lender, "one lending, the conveyor's and the scratch's");
    assert_eq!(unified.prompt_records(0), lender.records + unified.group_tier_reserve());
    assert_eq!(unified.prompt_records(1), 0, "a group that lends nothing");
    assert!(unified.least_records(0) >= unified.prompt_records(0));
    assert!(unified.records_at(0, unified.floor()) >= unified.prompt_records(0));
    // Each lent allocation: the lender's lent records of each of its
    // routed tensors, in its tier.
    for (plan, lent) in [(&unified, vec![(BankTier::Bank, unified.lent(0))]), (&discrete, vec![(BankTier::Bank, discrete.lent(0)), (BankTier::Host, discrete.host_lent(0))])] {
        let layout = plan.layout().unwrap();
        assert_eq!(layout.lent.len(), lent.len());
        for (allocations, (tier, records)) in layout.lent.iter().zip(lent) {
            for ((kind, allocation), (_, tensor)) in allocations.iter().zip(plan.groups()[0].record.iter()) {
                assert_eq!(
                    allocation,
                    &BankAllocation::Lent { tier, group: 0, kind, element: tensor.resident, extents: vec![records, tensor.matrix[0], tensor.matrix[1]] }
                );
            }
        }
    }
}

/// The bank's bytes are its layout's, each allocation as charged, and its
/// pools' granules of the records it commits: every word part of every
/// layer, group and the load at its graph ports' shape, the staging
/// pools and the lent records.
#[test]
fn a_bank_charges_every_allocation_of_its_layout() {
    let plan = bank(&[3, 1], 64);
    let layout = plan.layout().unwrap();
    // Group 0's three layers, then group 1's one: a layer's words and
    // a group's map and commits as its parts are shaped.
    for (index, layer) in layout.layers.iter().enumerate() {
        let words = |part| {
            let (element, extents) = plan.part_shape(index, part).unwrap();
            BankAllocation::Words { element, extents }
        };
        assert_eq!(layer.front, words(BankPart::Front));
        assert_eq!(layer.rounds.len() as u64, plan.rounds(), "a round list of every round, the layer's own");
    }
    assert_eq!(layout.staging.iter().count(), plan.form().tensors().len());
    // The floor's one chain place of each placed part, at its stride.
    let floor = plan.placed(std::num::NonZeroU64::MIN).unwrap();
    assert_eq!(floor.step, [(Element::i32(), vec![plan.place_stride(0, BankPart::Step).unwrap()])]);
    let floor = floor
        .iter()
        .map(|(element, extents)| BankAllocation::Words { element: *element, extents: extents.clone() })
        .collect::<Vec<_>>();
    let total = layout
        .iter()
        .chain(&floor)
        .map(|allocation| allocation.charged_bytes(plan.host()).unwrap())
        .sum::<u64>()
        + plan.resident_charge(plan.slots).unwrap()
        + plan.host_charge(0).unwrap()
        + plan.absent_demand().bytes()
        + plan.shared_decode_stage_bytes().unwrap()
        + plan.slab_table_demand().unwrap().bytes();
    assert_eq!(plan.bytes().unwrap(), total);
    let records = (0..plan.layers().len()).map(|index| plan.banked_bytes(index).unwrap().into_iter().sum::<u64>());
    assert_eq!(plan.charged_beyond_records().unwrap(), total - records.sum::<u64>());
}

/// A group's placed words are each placed part's shape once a chain
/// place, its group reads once a step in flight, and are charged as
/// they grow; no group holds more places than its plan's.
#[test]
fn a_banks_placed_words_grow_with_its_places() {
    let plan = ExpertBankPlan { places: 3, ..bank(&[3, 1], 64) };
    let places = std::num::NonZeroU64::new(3).unwrap();
    let (one, all) = (plan.placed(std::num::NonZeroU64::MIN).unwrap(), plan.placed(places).unwrap());
    let rows = |(_, extents): &(Element, Vec<u64>)| extents[0];
    // Each place's step words apart, a place's own.
    assert_eq!(all.step, [&one.step[..]; 3].concat());
    assert_eq!(rows(&all.flags), 3 * rows(&one.flags));
    for (one, all) in one.layers.iter().zip(&all.layers) {
        assert_eq!(
            rows(&all.group_reads) * plan.flights.steps(1),
            rows(&one.group_reads) * plan.flights.steps(3)
        );
    }
    assert!(plan.placed_bytes(places).unwrap() > plan.placed_bytes(std::num::NonZeroU64::MIN).unwrap());
    assert!(plan.placed(places.checked_add(1).unwrap()).is_err(), "beyond the plan's places");
}

/// Fixed-lifetime `BankLayout::vram_stage` single-authority admission & sizing:
/// - Missing measurements (`prefill_stage == None`) -> `None` (`0 B` charge, SM-pull),
/// - Tight-VRAM (`slots < 32`, e.g. 12 GB RTX 3060) -> `None` (`0 B` charge),
/// - RTX 5090 geometry (`50.1 GB/s` CE vs `50.6 GB/s` SM-pull, `1,640 GB/s` VRAM)
///   -> admitted (`k = 1`, exact aligned bytes `<= slot_bytes()`, CE overlaps SM compute),
/// - RTX 3090 geometry (`21.6 GB/s` CE vs `20.0 GB/s` SM-pull, `836 GB/s` VRAM)
///   -> admitted (CE overlaps SM compute, freeing 95% of SM transfer time),
/// - UMA (`vram ~= sm_pull`) or severely crippled CE -> rejected (`None`, `0 B` charge).
#[test]
fn vram_stage_records_derives_from_link_plateau_and_residency_budget() {
    use magnitude_cost_model::ReadLine;
    let ds4_expert_bytes = 3 * 3_041_280u64;
    let gen5_real = PrefillStageRates {
        h2d: ReadLine::new(20e-6, 1.0 / 50.12e9).unwrap(),
        sm_pull: ReadLine::new(0.0, 1.0 / 50.58e9).unwrap(),
        vram: ReadLine::new(0.0, 1.0 / 1640e9).unwrap(),
        stall_share: StallShare::new(0.13),
        sm_stage: None,
        step_round_trip: None,
    };
    let gen4_3090_real = PrefillStageRates {
        h2d: ReadLine::new(25e-6, 1.0 / 21.6e9).unwrap(),
        sm_pull: ReadLine::new(0.0, 1.0 / 20.0e9).unwrap(),
        vram: ReadLine::new(0.0, 1.0 / 836e9).unwrap(),
        // Measured RTX 3090 concurrent-DMA stall ratio (`1 - 0.0275 / 0.0400 = 0.3125`).
        stall_share: StallShare::new(0.3125),
        sm_stage: None,
        step_round_trip: None,
    };
    let uma_like = PrefillStageRates {
        h2d: ReadLine::new(0.0, 1.0 / 400e9).unwrap(),
        sm_pull: ReadLine::new(0.0, 1.0 / 400e9).unwrap(),
        vram: ReadLine::new(0.0, 1.0 / 400e9).unwrap(),
        stall_share: None,
        sm_stage: None,
        step_round_trip: None,
    };
    let crippled_ce = PrefillStageRates {
        h2d: ReadLine::new(20e-6, 1.0 / 20.0e9).unwrap(),
        sm_pull: ReadLine::new(0.0, 1.0 / 50.0e9).unwrap(),
        vram: ReadLine::new(0.0, 1.0 / 1640e9).unwrap(),
        stall_share: StallShare::new(0.50),
        sm_stage: None,
        step_round_trip: None,
    };
    assert!(
        super::layout::prefill_stage_beats_sm_pull(gen5_real, ds4_expert_bytes, 124.0 / 384.0),
        "Gen5 RTX 5090 CE DMA + VRAM convert must beat SM-pull even when isolated sm_pull ~= h2d"
    );
    assert!(
        super::layout::prefill_stage_beats_sm_pull(gen4_3090_real, ds4_expert_bytes, 130.0 / 384.0),
        "Gen4 RTX 3090 CE DMA + VRAM convert must beat SM-pull by freeing SM compute"
    );
    assert!(
        !super::layout::prefill_stage_beats_sm_pull(uma_like, ds4_expert_bytes, 0.5),
        "UMA geometry (vram ~= sm_pull) must reject CE staging"
    );
    assert!(
        !super::layout::prefill_stage_beats_sm_pull(crippled_ce, ds4_expert_bytes, 0.5),
        "severely slower/contended CE must reject CE staging"
    );
    // Degenerate `>= 1.0` / non-finite values are unrepresentable in `StallShare`
    // and rejected by `prefill_stage_rates_of`.
    for bad_stall in [1.0, 1.5, f64::NAN, f64::INFINITY] {
        assert!(StallShare::new(bad_stall).is_none(), "bad stall_share={bad_stall} must be rejected");
    }
    // Guard against inverting `ExecutorCosts::weight_rate` (bytes/sec -> seconds/byte):
    // `prefill_stage_rates_of` must produce `vram.seconds_per_byte() == 1.0 / weight_rate`.
    let synth_costs = crate::assessment::synthetic::costs();
    let mut synth_figures = crate::assessment::synthetic::streamed_figures();
    synth_figures.transfer = Some(gen5_real.h2d);
    synth_figures.sm_pull_bulk = Some(gen5_real.sm_pull);
    synth_figures.transfer_stall_share = Some(0.10);
    let derived = crate::planning::prefill_stage_rates_of(&synth_costs, &synth_figures)
        .expect("synthetic measured rates derive PrefillStageRates");
    assert_eq!(derived.stall_share, StallShare::new(0.10));
    let mut bad_figures = synth_figures;
    bad_figures.transfer_stall_share = Some(1.0);
    assert!(crate::planning::prefill_stage_rates_of(&synth_costs, &bad_figures).is_none());
    let expected_bps = synth_costs.weight_rate(
        seismic::measure::pricing::Storage::Device,
        seismic::Element::bf16(),
    );
    assert!(
        (derived.vram.seconds_per_byte() - 1.0 / expected_bps).abs() < 1e-18,
        "vram rate must be 1 / weight_rate ({}), got {}",
        1.0 / expected_bps,
        derived.vram.seconds_per_byte()
    );

    // For tiny synthetic fixture experts in `bank(&[3, 1], 64)`, use zero-latency
    // H2D so launch overhead does not dominate the tiny fixture record size.
    let gen5_fixture = PrefillStageRates {
        h2d: ReadLine::new(0.0, 1.0 / 50.12e9).unwrap(),
        sm_pull: ReadLine::new(0.0, 1.0 / 50.58e9).unwrap(),
        vram: ReadLine::new(0.0, 1.0 / 1640e9).unwrap(),
        stall_share: StallShare::new(0.13),
        sm_stage: None,
        step_round_trip: None,
    };
    let base_large = ExpertBankPlan {
        places: 4,
        host_slots: 64,
        ..beside(bank(&[3, 1], 64), HostTier::Linked)
    };
    let cuda_unmeasured = base_large.clone();
    let cuda_5090 = ExpertBankPlan { prefill_stage: Some(gen5_fixture), ..base_large.clone() };
    let cuda_uma = ExpertBankPlan { prefill_stage: Some(uma_like), ..base_large };
    let cuda_tight = ExpertBankPlan {
        places: 4,
        prefill_stage: Some(gen5_fixture),
        ..beside(bank(&[3, 1], 24), HostTier::Linked)
    };
    let multi = std::num::NonZeroU64::new(4).unwrap();

    // Missing measurements NEVER admit vram_stage (0 B charge, SM-pull).
    assert!(cuda_unmeasured.vram_stage_half_bytes().unwrap().is_none());
    assert!(cuda_unmeasured.layout().unwrap().vram_stage.is_none());
    // Tight-VRAM (`slots < 32`) NEVER allocates vram_stage even with fast rates.
    assert!(cuda_tight.vram_stage_half_bytes().unwrap().is_none());
    assert!(cuda_tight.layout().unwrap().vram_stage.is_none());
    // UMA geometry (`vram ~= sm_pull`) cleanly selects 0 B SM-pull fallback.
    assert!(cuda_uma.vram_stage_half_bytes().unwrap().is_none());
    assert!(cuda_uma.layout().unwrap().vram_stage.is_none());
    // `placed_demand` never carries vram_stage device bytes (no `GroupClass`/`idle_class` tax).
    assert_eq!(cuda_5090.placed_demand(multi).unwrap().device, 0);

    // Gen5 RTX 5090 (`50.2 GB/s` CE vs `26.4 GB/s` SM-pull) admits `vram_stage`
    // within exact aligned `slot_bytes()`.
    let (stage_records, halves) = cuda_5090
        .vram_stage_half_bytes()
        .unwrap()
        .expect("vram_stage admitted on Gen5 RTX 5090 geometry");
    assert_eq!(stage_records, 1);
    let total_stage_bytes: u64 = halves.iter().map(|(_, &h)| 2 * h).sum();
    let slot_bytes = cuda_5090.slot_bytes().unwrap();
    assert!(
        total_stage_bytes <= slot_bytes,
        "exact aligned vram_stage {total_stage_bytes} B must stay within one settled slot ({slot_bytes} B)"
    );
    assert!(cuda_5090.layout().unwrap().vram_stage.is_some());
}

/// Exact aligned charge boundary check: when `2 * sum(align_up(k * max_rb, align))`
/// crosses a slot budget boundary due to carrier alignment rounding,
/// `largest_aligned_stage_records` strictly obeys `aligned_total(k) <= budget`.
#[test]
fn vram_stage_aligned_budget_respects_exact_alignment_boundary() {
    let align = 4096u64;
    let max_rb = 4097u64; // rounds up to 8192 for k=1, 12288 for k=2
    let carriers = [(max_rb, align), (max_rb, align), (max_rb, align)];
    // Unaligned `2 * 3 * (2 * 4097) = 49_164`, whereas aligned `2 * 3 * 12_288 = 73_728`.
    // At budget = 60_000, unaligned division would pick k=2 (73_728 > 60_000!),
    // while `largest_aligned_stage_records` cleanly selects k=1 (49_152 <= 60_000).
    assert_eq!(super::layout::largest_aligned_stage_records(18, 60_000, &carriers), Some(1));
    assert_eq!(super::layout::largest_aligned_stage_records(18, 73_728, &carriers), Some(2));
    assert_eq!(super::layout::largest_aligned_stage_records(18, 73_727, &carriers), Some(1));
    // Exact boundary for k=1 (49_152 fits; 49_151 returns None -> zero staging charge).
    assert_eq!(super::layout::largest_aligned_stage_records(18, 49_152, &carriers), Some(1));
    assert_eq!(super::layout::largest_aligned_stage_records(18, 49_151, &carriers), None);
}

/// Issue #413 Bug #1: `vram_stage_half_bytes()` must admit CE DMA H2D staging
/// on streamed discrete CUDA banks (`!whole() && !resident`) even when
/// `may_hold_homes()` is true (including deferred-open `slots = 0, host_slots = 256`
/// and partial `slots < max_slots`), while keeping 0 B (`None`) on truly whole
/// resident banks (`whole() || resident`), and `storage_demand_at()` must match
/// `storage_demand()` bit-for-bit across both regimes.
#[test]
fn vram_stage_admitted_for_elastic_streamed_and_omitted_for_whole_resident() {
    use magnitude_cost_model::ReadLine;

    // Exact RTX 4080 SUPER WDDM measured rates from Issue #413:
    // h2d = 28.80 GB/s, sm_pull = 11.01 GB/s, vram = 628.6 GB/s, stall = 6%.
    let rtx4080s = PrefillStageRates {
        h2d: ReadLine::new(0.0, 1.0 / 28.80e9).unwrap(),
        sm_pull: ReadLine::new(0.0, 1.0 / 11.01e9).unwrap(),
        vram: ReadLine::new(0.0, 1.0 / 628.6e9).unwrap(),
        stall_share: StallShare::new(0.06),
        sm_stage: None,
        step_round_trip: None,
    };

    let mut elastic = ExpertBankPlan {
        places: 4,
        prefill_stage: Some(rtx4080s),
        ..beside(bank(&[3, 1], 64), HostTier::Linked)
    };
    let max_slots = elastic.max_slots();
    elastic.ceiling = max_slots;
    elastic.host_slots = elastic.widest().get();
    elastic.resident = false;
    assert!(elastic.may_hold_homes(), "setup: ceiling == max_slots makes may_hold_homes() true");
    assert!(!elastic.whole(), "setup: partial slots < max_slots");

    // Partial elastic bank (`slots = 64 < max_slots`, `may_hold_homes() == true`)
    // must admit `vram_stage` within one slot.
    let (stage_records, halves) = elastic
        .vram_stage_half_bytes()
        .unwrap()
        .expect("partial elastic CUDA bank with may_hold_homes() must admit vram_stage");
    assert!(stage_records >= 1);
    let total_stage_bytes: u64 = halves.iter().map(|(_, &h)| 2 * h).sum();
    assert!(total_stage_bytes <= elastic.slot_bytes().unwrap());
    assert!(elastic.layout().unwrap().vram_stage.is_some());
    assert_eq!(
        elastic
            .storage_demand_at(elastic.slots, elastic.places, elastic.paths)
            .unwrap(),
        elastic.storage_demand().unwrap(),
        "storage_demand_at must match storage_demand with vram_stage admitted"
    );

    // Deferred-open elastic bank (`slots = floor`, `host_slots = widest`,
    // `ceiling = max_slots`, `resident = false`) must also admit `vram_stage`.
    let mut deferred_open = elastic.clone();
    deferred_open.slots = deferred_open.floor();
    assert!(deferred_open.may_hold_homes() && !deferred_open.whole());
    assert!(
        deferred_open.vram_stage_half_bytes().unwrap().is_some(),
        "deferred-open streamed bank at floor slots must admit vram_stage"
    );

    // Truly whole-resident bank (`slots = max_slots`, `resident = true`) must
    // omit `vram_stage` (0 B VRAM), and `storage_demand_at` from partial -> whole
    // must match `whole.storage_demand()` bit-for-bit.
    let mut whole = elastic.clone();
    whole.slots = max_slots;
    whole.resident = true;
    assert!(whole.whole() && whole.resident);
    assert!(
        whole.vram_stage_half_bytes().unwrap().is_none(),
        "whole-resident bank must omit vram_stage (0 B)"
    );
    assert!(whole.layout().unwrap().vram_stage.is_none());
    assert_eq!(
        elastic
            .storage_demand_at(max_slots, elastic.places, elastic.paths)
            .unwrap(),
        whole.storage_demand().unwrap(),
        "storage_demand_at(max_slots) must match whole bank storage_demand without vram_stage"
    );
}

/// Layers routing over different expert counts (Nemotron 3.5 Bolt's) and
/// up-only records take one rule: each layer's homes, slots and words
/// are its own experts', and what every layer shares in turn (the
/// conveyor, the scratch flags, the seed list, the rounds) is the
/// widest layer's; the floor holds each group's least records, and the
/// bank is whole once the slots reach the widest.
#[test]
fn layers_of_different_expert_counts_size_their_records_by_their_own() {
    let experts = [240, 496, 304];
    let plan = bank_of(&[2, 1], 300, |layer| experts[layer], RecordForm::Up);
    assert_eq!(plan.widest().get(), 496);
    assert_eq!((plan.records(0), plan.records(1)), (240 + 496, 304));
    assert_eq!((plan.home(0), plan.home(1), plan.home(2)), (0, 240, 0));
    // Under marginal-value residency, groups with different expert counts
    // advance by their own marginal hit-rate curves and reach whole at `max_slots()`.
    let expected_g0 = (plan.layer_vram_slots(&plan.layers()[0], 300) + plan.layer_vram_slots(&plan.layers()[1], 300))
        .max(plan.least_records(0));
    let expected_g1 = plan.layer_vram_slots(&plan.layers()[2], 300).max(plan.least_records(1));
    assert_eq!((plan.committed_records(0), plan.committed_records(1)), (expected_g0, expected_g1));
    assert!(!plan.whole() && bank_of(&[2, 1], plan.max_slots(), |layer| experts[layer], RecordForm::Up).whole());
    let shape = |layer, part| plan.part_shape(layer, part).unwrap().1;
    assert_eq!(shape(0, BankPart::SlotMap), [240, constants::MAP_WORDS]);
    assert_eq!(shape(0, BankPart::Map), [240 + 496, constants::MAP_WORDS]);
    assert_eq!(shape(1, BankPart::GroupReads), [496]);
    assert_eq!(shape(0, BankPart::ScratchFlags), [496]);
    assert_eq!(shape(2, BankPart::Scratch { kind: RoutedTensor::Up })[0], 304);
    assert_eq!(shape(0, BankPart::Conveyor { kind: RoutedTensor::Down })[0], plan.conveyor_records());
    assert_eq!(plan.rounds(), 496_u64.div_ceil(plan.round_records()));
    // An up-only record's group holds no gate records.
    let layout = plan.layout().unwrap();
    assert!(layout.groups.iter().all(|group| group.records.gate.is_none()));
}

/// A banked stack is read from its stored experts' bytes as they lie:
/// whole, or a range of each expert's rows (Gemma 4's gate‖up halves),
/// whose first row it reads from; a second-level scale leaves the bytes
/// as stored, and any other host preparation is refused.
#[test]
fn a_banked_stack_is_its_stored_experts_or_a_row_range_of_each() {
    use magnitude_family_contracts::{RowRange, WeightDescriptor};
    let with = |transforms| WeightDescriptor {
        transforms,
        ..WeightDescriptor::stored("blk.0.ffn_gate_up_exps.weight", [128, 704, 2816])
    };
    assert_eq!(stored_rows(&with(vec![])), Some(0));
    assert_eq!(stored_rows(&with(vec![ImportTransform::Rows(RowRange { start: 704, rows: 704 })])), Some(704));
    assert_eq!(stored_rows(&with(vec![ImportTransform::PermuteRows { order: vec![1, 0] }])), None);
    let ranges = vec![ImportTransform::Rows(RowRange { start: 0, rows: 704 }); 2];
    assert_eq!(stored_rows(&with(ranges)), None);
}

/// Every byte the bank demands has its owner: the owners' charges sum
/// to its demand, with a host tier or without.
#[test]
fn every_byte_the_bank_demands_has_its_owner() {
    let without = beside(bank(&[3, 1], 26), HostTier::Unified(Parking::InKernels));
    let with = beside(without.clone(), HostTier::Linked);
    for plan in [without, with] {
        let charges = plan.charges().unwrap();
        let total = charges.iter().try_fold(ClaimDemand::default(), |total, &(_, demand)| total.checked_plus(demand)).unwrap();
        assert_eq!(total, plan.storage_demand().unwrap());
        assert!(charges.iter().any(|&(owner, _)| owner == "staging"), "{charges:?}");
    }
}

/// CPU site host demand accounts for persistent `[E, H]` F32 `output_norm`
/// weights and per-flight-slot `down_out` + `norm_sum_sq` buffers on normed
/// sited layers using the plan's target-derived `site_workers` bound
/// (independently of host CPU count), reconciles with `charges()`, and drops
/// when a site is refused.
#[test]
fn cpu_site_host_demand_accounts_norm_weights_and_flight_buffers() {
    let plan = beside(bank(&[2], 26), HostTier::Linked).with_site_workers(4);
    let base_demand = plan.storage_demand().unwrap();
    // Non-normed plan returns 0 regardless of site_workers.
    assert_eq!(plan.site_host_demand().unwrap(), ClaimDemand::default());

    let mut normed = plan.clone();
    let mut layers = normed.layers().iter().cloned().collect::<Vec<_>>();
    layers[0].expert_output_norm = true;
    let flight = normed.site_slots();
    let hidden = normed.groups()[layers[0].group].record.down.matrix[0];
    let entries = VERIFY_ROWS * layers[0].selected;
    let expected_host_4 = layers[0].experts * hidden * 4
        + flight * entries * hidden * 4
        + flight * 4 * entries * 4;
    let structured = conveyor::Structured::new(
        normed.backend(),
        normed.graph_cost(),
        normed.selected(),
        normed.host(),
        normed.groups().to_vec(),
        BankLayers::new(layers).unwrap(),
        None,
        VERIFY_ROWS,
    )
    .unwrap();
    normed.structured = structured;

    // 4-worker plan charges `flight * 4 * VERIFY_ROWS * K * 4` for `norm_sum_sq`
    // independently of the host's CPU count.
    let site_host_4 = normed.site_host_demand().unwrap();
    assert_eq!(site_host_4, ClaimDemand { host: expected_host_4, ..ClaimDemand::default() });
    assert_eq!(
        normed.storage_demand().unwrap().host,
        base_demand.host + expected_host_4,
    );
    let charges = normed.charges().unwrap();
    let total = charges.iter().try_fold(ClaimDemand::default(), |total, &(_, demand)| total.checked_plus(demand)).unwrap();
    assert_eq!(total, normed.storage_demand().unwrap());
    assert!(charges.iter().any(|&(owner, demand)| owner == "layer: CPU site host" && demand == site_host_4));

    // Changing `site_workers` from 4 to 8 increases `site_host_demand().host`
    // by exactly `flight * 4 * VERIFY_ROWS * K * 4` per normed sited layer.
    let normed_8 = normed.clone().with_site_workers(8);
    let site_host_8 = normed_8.site_host_demand().unwrap();
    assert_eq!(site_host_8.host - site_host_4.host, flight * 4 * entries * 4);

    // Refusing layer 0's site drops its CPU site host demand to zero.
    let refused = normed
        .with_sites(vec![LayerSite::Refused("refused".into()), LayerSite::Served])
        .unwrap();
    assert_eq!(refused.site_host_demand().unwrap(), ClaimDemand::default());
}

/// Rounds deliver every expert, half the staging at a time; a step's
/// scratch slot holds its request's lane, then a lane each round.
#[test]
fn scratch_rounds_deliver_every_expert() {
    let plan = bank(&[4], 64);
    assert_eq!(plan.staging_records(), (VERIFY_ROWS * 8).min(256) + PATHS.ahead);
    assert_eq!(plan.round_records(), 64);
    assert_eq!(plan.rounds(), 4);
    let table = plan.binding(0).unwrap().words.scratch();
    assert_eq!(table.lanes(), constants::ROUND_LANE(4));
    assert_eq!(table.width(), constants::SCRATCH_SLOT);
    assert_eq!(table.lane(1, constants::ROUND_LANE(3)), (table.lanes() + constants::ROUND_LANE(3)) * table.width());
}

/// Every placed part's instances begin at whole u64s at any count of
/// places, so each place's words the host views (`experts::Words`) are
/// 8-byte aligned, whatever the part's own words (here odd expert
/// counts, so a group reads' and the flags' are odd).
#[test]
fn every_placed_parts_stride_is_whole_u64s() {
    let experts = [241, 497, 305];
    let plan = bank_of(&[2, 1], 300, |layer| experts[layer], RecordForm::Up);
    for places in 1..=plan.places {
        let places = std::num::NonZeroU64::new(places).unwrap();
        let placed = plan.placed(places).unwrap();
        for (layer, part) in (0..plan.layers().len()).flat_map(|layer| {
            [BankPart::Step, BankPart::ScratchFlags, BankPart::GroupReads].map(|part| (layer, part))
        }) {
            let stride = plan.place_stride(layer, part).unwrap();
            assert_eq!(stride % 2, 0, "{part:?} of layer {layer} at {places} places");
            assert!(stride >= plan.part_shape(layer, part).unwrap().1[0]);
        }
        let rows = |(_, extents): &(Element, Vec<u64>)| extents[0];
        assert_eq!(rows(&placed.flags) % 2, 0);
        assert!(placed.layers.iter().all(|layer| rows(&layer.group_reads) % 2 == 0));
    }
    assert!(plan.place_stride(0, BankPart::FileTable).is_err(), "a part bound whole has no stride");
}

/// Item 63: a linked tier's landing rows are a committed claim at load, a
/// request's misses and the hints' records (`landing_records`), each a
/// record of every group as resident; unified memory lands in the bank's
/// own records, which its floor holds.
#[test]
fn a_linked_tiers_landing_rows_are_its_loads_claim() {
    let linked = beside(bank(&[37, 3], 0), HostTier::Linked);
    let unified = beside(bank(&[37, 3], 1), HostTier::Unified(Parking::InKernels));
    let row: u64 = linked
        .groups()
        .iter()
        .map(|group| group.record.iter().map(|(_, tensor)| tensor.record_bytes().unwrap()).sum::<u64>())
        .sum();
    assert_eq!(
        linked.landing().unwrap(),
        Some(crate::memory::ledger::Need::LandingRows { tier: crate::planning::BankTier::Host, rows: linked.landing_records(), slot_bytes: row })
    );
    assert_eq!(unified.landing().unwrap(), None);
}

/// Windowed scratch (`W < widest`) bounds `ScratchPlan`, `BankPart::Scratch`,
/// `prompt_records`, `least_records`, `floor`, `Window`, and `WindowTable`,
/// while `W == widest` leaves `P == 1` and every plan byte-identical.
#[test]
fn windowed_scratch_bounds_lending_and_layout() {
    let full = bank(&[4], 64);
    let widest = full.widest().get();
    let round = full.round_records();
    assert_eq!(full.window_slots(), widest);
    assert_eq!(full.windows(), 1);
    assert_eq!(full.window_rounds(), widest.div_ceil(round));
    assert_eq!(full.rounds(), full.window_rounds());
    assert_eq!(full.layer_window(0), widest);
    assert_eq!(full.expert_list_words(), constants::LIST_ENTRY(widest));
    assert_eq!(windowed(&full, widest).unwrap(), full);

    assert!(windowed(&full, round - 1).is_err());
    assert!(windowed(&full, widest + 1).is_err());

    let w = round;
    let win = windowed(&full, w).unwrap();
    let p = widest.div_ceil(w);
    assert_eq!(win.window_slots(), w);
    assert_eq!(win.windows(), p);
    assert_eq!(win.window_rounds(), 1);
    assert_eq!(win.rounds(), p);
    assert_eq!(win.layer_window(0), w);
    assert_eq!(win.expert_list_words(), constants::LIST_ENTRY(w));
    assert!(win.prompt_records(0) < full.prompt_records(0));
    assert!(win.least_records(0) < full.least_records(0));
    assert!(win.lent(0) < full.lent(0));

    let shape = |part| win.part_shape(0, part).unwrap().1;
    assert_eq!(shape(BankPart::Scratch { kind: RoutedTensor::Up })[0], w);
    assert_eq!(shape(BankPart::Window), [1]);
    assert_eq!(shape(BankPart::WindowTable), [widest]);
    assert!(BankPart::Window.windowed() && BankPart::WindowTable.windowed() && BankPart::RoundList { round: 0 }.windowed());
    assert!(!BankPart::Step.windowed());

    let layout = win.layout().unwrap();
    assert_eq!(layout.load.window, vec![BankAllocation::Device { element: Element::i32(), extents: vec![1] }; p as usize]);
    assert_eq!(layout.layers[0].windows, vec![BankAllocation::Words { element: Element::i32(), extents: vec![widest] }; p as usize]);
    assert_eq!(layout.layers[0].rounds.len(), win.rounds() as usize);
}

/// A bank's staging and its tier's reserve are its priced path's records
/// (`ExpertBankPlan::paths`): staging the demand reserve and the moves in
/// flight, a step's landings its choices and those moves, the tier's
/// reserve the path's free records, which the one store holds beside every
/// expert. Unpriced, a bank reads nothing ahead: staging holds demand
/// alone and the tier keeps nothing free.
#[test]
fn a_banks_staging_and_reserve_are_its_priced_paths() {
    let priced = |plan: ExpertBankPlan, paths| ExpertBankPlan { paths, ..plan };
    let paths = BankPaths::Priced { line: LINE, records: magnitude_cost_model::PathRecords { ahead: 5, reserve: 23 } };
    for host in [HostTier::Linked, HostTier::Unified(Parking::InKernels)] {
        let plan = priced(beside(bank(&[4], 64), host), paths);
        assert_eq!(plan.staging_records(), plan.demand_records() + 5, "{host:?}");
        assert_eq!(plan.landing_records(), plan.table_choices() + 5, "{host:?}");
        assert_eq!(plan.tier_reserve(), 23, "{host:?}");
        let unpriced = priced(plan.clone(), BankPaths::Unpriced);
        assert_eq!((unpriced.staging_records(), unpriced.tier_reserve()), (plan.demand_records(), 0), "{host:?}");
    }
    let unified = priced(beside(bank(&[4], 64), HostTier::Unified(Parking::InKernels)), paths);
    assert_eq!(unified.records(0), (4 * 256 + 23).max(unified.least_records(0)), "the one store holds the reserve beside every expert");
}

/// Two streamed fused layers that share an expert record group, expert count,
/// and site status, but differ in `SharedDown` quant, produce distinct
/// `routed_output` `Kind`s and therefore must get distinct `RoutedKind`s so
/// `Census::new` does not panic.
#[test]
fn layers_with_different_shared_down_quants_get_distinct_routed_kinds_in_census() {
    use magnitude_cost_model::{Census, Kind, LaunchCounts, LayerCall, RoutedCall};
    use seismic::measure::pricing::{Bytes, Format, Work};

    let mut plan = bank(&[2], 64);
    let mut layers: Vec<BankLayer> = plan.layers().to_vec();
    let q4 = Element::stored("q4k", Layout::Rows16).unwrap();
    let q6 = Element::stored("q6k", Layout::Rows16).unwrap();
    layers[0].shared_down = Some((q4, 1024, vec![64, 64]));
    layers[1].shared_down = Some((q6, 1536, vec![64, 64]));
    plan.structured = conveyor::Structured::new(
        plan.backend(),
        plan.graph_cost(),
        plan.selected(),
        HostTier::Linked,
        plan.groups().to_vec(),
        BankLayers::new(layers).unwrap(),
        None,
        plan.decode_rows(),
    )
    .unwrap();

    let kinds = plan.routed_kinds();
    assert_ne!(kinds[0], kinds[1], "distinct SharedDown quants must yield distinct RoutedKinds");

    let decode_rows = 1u64;
    let call = |format: &'static str, bytes: u64, layer: usize| {
        (
            Kind {
                work: Work {
                    weights: vec![Bytes { format: Format(format), bytes }],
                    ..Work::default()
                },
                launches: LaunchCounts::new(vec![Ok(1); decode_rows as usize]),
            },
            Some(LayerCall::Routed(RoutedCall { kind: kinds[layer], layer })),
        )
    };
    let census = Census::new([call("q4k", 1024, 0), call("q6k", 1536, 1)], 0, decode_rows);
    assert_eq!(census.kinds().len(), 2);
}

/// On unified memory (`HostTier::Unified`, where lent allocations live in
/// `Contract::Shared` while pooled records live in `device`), growing a
/// mixed-quant bank from `floor` to any `slots > floor` — including while the
/// lender group is still below `lent(lender)` — must keep `shared` constant
/// and grow `device` monotonically by `resident_charge(slots) - resident_charge(floor)`,
/// so `full.checked_minus(floor_demand)` never underflows.
#[test]
fn unified_mixed_quant_target_weight_demand_never_underflows_floor() {
    let mut plan = beside(bank(&[3, 1], 64), HostTier::Unified(Parking::InKernels));
    let floor = plan.floor();
    let widest = plan.widest().get();
    plan.slots = floor;
    plan.ceiling = widest;
    let mut target = Vec::new();
    for (index, layer) in plan.layers().iter().enumerate() {
        let banked = plan.banked_bytes(index).unwrap();
        for (kind, mut weight) in layer.resident.clone().into_tensors() {
            weight.role = WeightRole {
                scope: WeightScope::TargetSublayer(magnitude_family_contracts::SublayerIndex { block: index as u32, sublayer: 0 }),
                kind: kind.kind(),
            };
            weight.descriptor.name = format!("layer{index}.{kind:?}");
            weight.shape[0] = plan.records(layer.group);
            weight.source_bytes = 0;
            weight.resident_bytes = *banked.get(kind).unwrap();
            weight.holding = Holding::Banked { group: layer.group };
            target.push(weight);
        }
    }
    let load = ModelLoadPlan::for_bank_test(target, plan);

    let floor_plan = load.clone().with_load_slots(floor, 0).unwrap();
    let floor_demand = floor_plan.target_weight_demand().unwrap();
    let floor_bank = floor_plan.expert_bank().unwrap();
    let floor_resident = floor_bank.resident_charge(floor).unwrap();

    // Exercise the exact regime where `slots > floor` while the lender group
    // (group 0) still commits only its lent records.
    let mut exercised_lent_regime = false;
    for slots in floor..=widest {
        let sized = load.clone().with_load_slots(slots, 0).unwrap();
        let full = sized.target_weight_demand().unwrap();
        let delta = full
            .checked_minus(floor_demand)
            .unwrap_or_else(|| panic!("bank growth demand underflowed floor demand at slots={slots} (floor={floor})"));
        let resident = sized.expert_bank().unwrap().resident_charge(slots).unwrap();
        assert_eq!(delta.shared, 0, "shared/lent demand must stay constant at slots={slots}");
        assert_eq!(delta.device, resident - floor_resident, "device delta must equal pooled record growth at slots={slots}");
        assert_eq!(delta.host, 0);
        if slots > floor && floor_bank.records_at(0, slots) == floor_bank.least_records(0) {
            exercised_lent_regime = true;
        }
    }
    assert!(exercised_lent_regime, "test must exercise slots > floor while lender group is still at its lent floor");
}

/// Build a linked bank with `target_layers` target layers (group 0, smaller
/// Q4_K records) and `draft_layers` draft-only layers (group 1, larger BF16
/// records) so draft-only staging pools and groups are distinct from target.
fn target_and_draft_bank(target_layers: usize, draft_layers: usize, paths: BankPaths) -> ExpertBankPlan {
    let mut plan = beside(bank(&[target_layers, draft_layers], 64), HostTier::Linked);
    let mut groups = plan.groups().to_vec();
    let mut layers = plan.layers().to_vec();
    // Make group 1 (draft) strictly larger per record (q6k vs q4k) so any
    // draft leak into target conveyor or host_lent is immediately visible.
    let big = tensor("gguf_q6_k", "q6k");
    groups[1].record = RecordTensors { gate: Some(big), up: big, down: big };
    for &layer_idx in groups[1].layers.iter() {
        layers[layer_idx].scope = WeightScope::DraftSublayer(magnitude_family_contracts::SublayerIndex {
            block: layer_idx as u32,
            sublayer: 0,
        });
    }
    let structured = conveyor::Structured::new(
        plan.backend(),
        plan.graph_cost(),
        plan.selected(),
        HostTier::Linked,
        groups,
        BankLayers::new(layers).unwrap(),
        None,
        plan.decode_rows(),
    )
    .unwrap();
    plan.blocks = size_pool_blocks(structured.granules(), plan.allocations).unwrap();
    plan.residency = ResidencyOrder::default_for(
        structured.groups(),
        structured.layers(),
        plan.decode_rows(),
        plan.head_steps,
        HostTier::Linked.placer(),
        plan.tier_copy_dma(),
    );
    plan.structured = structured;
    plan.paths = paths;
    plan
}

/// `conveyor_alone()` covers draft pools too (since DSpark runs conditioning
/// prefill on the prompt using the prefill conveyor) and scales `conveyor_records`
/// proportionally with `decode_rows`.
#[test]
fn conveyor_alone_includes_draft_pools_and_scales_with_decode_rows() {
    let wide = target_and_draft_bank(10, 3, BankPaths::Unpriced);
    let mut narrow = wide.clone();
    narrow.structured = conveyor::Structured::new(
        wide.backend(),
        wide.graph_cost(),
        wide.selected(),
        HostTier::Linked,
        wide.groups().to_vec(),
        wide.layers().clone(),
        None,
        4,
    )
    .unwrap();
    assert_eq!(wide.conveyor().conveyor.offsets, vec![0; wide.staging_pools().0.len()]);
    assert_eq!(narrow.conveyor().conveyor.offsets, vec![0; narrow.staging_pools().0.len()]);
    assert!(
        narrow.conveyor_records() < wide.conveyor_records(),
        "narrow decode_rows=4 conveyor_records ({}) must shrink below decode_rows=16 ({})",
        narrow.conveyor_records(),
        wide.conveyor_records(),
    );
    assert!(
        narrow.host_lent(0) < wide.host_lent(0),
        "narrow decode_rows=4 host_lent ({}) must shrink below decode_rows=16 ({})",
        narrow.host_lent(0),
        wide.host_lent(0),
    );
}

/// Draft-only staging pools omit `hint_records()` from their staging extent
/// (`demand_records` only), draft groups omit `hint_records()` from their
/// `host_records` floor (`choices` only), and `storage_demand_at` / `landing`
/// accounting stays exact.
#[test]
fn draft_only_staging_pools_and_host_records_omit_hint_records() {
    let paths = BankPaths::Priced {
        line: LINE,
        records: magnitude_cost_model::PathRecords { ahead: 103, reserve: 16 },
    };
    let plan = target_and_draft_bank(10, 3, paths);
    let layout = plan.layout().unwrap();
    // Unified byte-typed staging allocates one buffer per routed tensor
    // (shared across both target and draft quant forms) sized to
    // `demand_records + ahead`, so draft layers add zero extra staging buffers.
    assert_eq!(layout.staging.iter().count(), plan.form().tensors().len());
    for (_, alloc) in layout.staging.iter() {
        let BankAllocation::SharedRecords { extents, .. } = alloc else {
            panic!("unified staging allocation must be SharedRecords");
        };
        assert_eq!(extents[0], plan.demand_records() + 103);
    }

    assert!(plan.group_has_hints(0));
    assert!(!plan.group_has_hints(1));
    assert_eq!(
        plan.host_records(0, 0),
        (plan.table_choices() + 103 + plan.host_lent(0)).min(plan.host_extent(0)),
        "target group host_records floor includes hint_records",
    );
    assert_eq!(
        plan.host_records(1, 0),
        (plan.table_choices() + plan.host_lent(1)).min(plan.host_extent(1)),
        "draft-only group host_records floor omits hint_records",
    );
    for group in 0..plan.groups().len() {
        assert_eq!(
            plan.host_records(group, 0),
            plan.host_records_with_paths(group, 0, paths),
            "host_records_with_paths must match host_records for group {group}",
        );
    }

    // storage_demand_at must match storage_demand bit-for-bit without underflow.
    assert_eq!(
        plan.storage_demand_at(plan.slots, plan.places, paths).unwrap(),
        plan.storage_demand().unwrap(),
    );

    // landing() bytes must never exceed host_charge(0) so ledger::carve never panics.
    let need = plan.landing().unwrap().expect("linked bank has landing rows");
    let crate::memory::ledger::Need::LandingRows { rows, slot_bytes, .. } = need else {
        panic!("expected LandingRows");
    };
    assert!(
        rows * slot_bytes <= plan.host_charge(0).unwrap(),
        "landing bytes ({}) must not exceed host_charge(0) ({})",
        rows * slot_bytes,
        plan.host_charge(0).unwrap(),
    );
}

/// Unified marginal-value residency allocator vs unconstrained 2D optimal split
/// at actual RTX 5090 64 GB, RTX 3090 24 GB, and M5 Pro 48 GB byte budgets
/// using real pooled block charges (`resident_charge` / `host_charge`).
///
/// Verifies:
/// 1. Smooth single-group increments across `0..=max_slots` (zero cliff on
///    RTX 3090 24 GB or any other budget).
/// 2. 1D monotone prefix miss time is within `< 2%` of the unconstrained 2D
///    global optimum `(V_t*, V_d*)` on BOTH RTX 5090 64 GB (asymmetric
///    split-DMA target vs zero-copy draft) AND M5 Pro 48 GB (symmetric SSD).
/// 3. Disjoint host-tier sizing (`H_d <= E_d - V_d`, `H_t <= E_t - V_t`)
///    reclaims duplicate Host RAM without under-covering any expert.
#[test]
fn unified_marginal_residency_matches_optimal_2d_split_on_rtx5090_and_m5_pro() {
    use magnitude_cost_model::MissModel;

    // Build DS4 + DSpark geometry:
    //   Group 0 (target): 40 layers, E=384, K=6, ~8.80 MB/record
    //   Group 1 (draft):   3 layers, E=128, K=6, ~18.84 MB/record
    let make_ds4_dspark = |host: HostTier, decode_rows: u64, miss_s_per_byte: &[f64]| -> ExpertBankPlan {
        let mut plan = target_and_draft_bank(40, 3, BankPaths::Unpriced);
        let mut groups = plan.groups().to_vec();
        for (idx, group) in groups.iter_mut().enumerate() {
            // F16 (2 B/elem) × 3 tensors (gate, up, down):
            //   target: 1100 × 1334 × 2 × 3 = 8,804,400 B (~8.80 MB)
            //   draft:  1570 × 2000 × 2 × 3 = 18,840,000 B (18.84 MB)
            let matrix = if idx == 0 { [1100u64, 1334] } else { [1570u64, 2000] };
            let rt = RecordTensor { source: seismic::Element::f16(), resident: seismic::Element::f16(), matrix };
            group.record = RecordTensors { gate: Some(rt), up: rt, down: rt };
        }
        let mut layers: Vec<BankLayer> = plan.layers().iter().cloned().collect();
        for layer in &mut layers {
            layer.selected = 6;
            layer.experts = if layer.is_draft() { 128 } else { 384 };
        }
        let layers = BankLayers::new(layers).unwrap();
        let structured = conveyor::Structured::new(plan.backend(), plan.graph_cost(), 6, host, groups, layers, None, decode_rows).unwrap();
        let blocks = size_pool_blocks(structured.granules(), plan.allocations).unwrap();
        plan.structured = structured;
        plan.blocks = blocks;
        plan.set_residency_costs(miss_s_per_byte);
        plan.ceiling = plan.max_slots();
        plan
    };

    let target_model = MissModel::of(384, 6);
    let draft_model = MissModel::of(128, 6);
    let round_miss_seconds = |v_t: u64, v_d: u64, b_t: f64, b_d: f64, s_t: f64, s_d: f64, decode_rows: u64| -> f64 {
        let r_t = decode_rows as f64;
        let r_d = decode_rows.saturating_sub(1).max(1) as f64;
        let u_t = (v_t..384).map(|j| target_model.marginal_hits(j, r_t)).sum::<f64>();
        let u_d = (v_d..128).map(|j| draft_model.marginal_hits(j, r_d)).sum::<f64>();
        40.0 * b_t * u_t * s_t + 3.0 * b_d * u_d * s_d
    };

    // Scenario 1: RTX 5090 64 GB (Placer::Tier, split-DMA target 44 GB/s, zero-copy draft 22 GB/s)
    let decode_rows = 6u64;
    let s_t_5090 = 1.0 / 44e9;
    let s_d_5090 = 1.0 / 22e9;
    let mut costs_5090 = vec![s_t_5090; 40];
    costs_5090.extend(std::iter::repeat_n(s_d_5090, 3));
    let mut plan_5090 = make_ds4_dspark(HostTier::Linked, decode_rows, &costs_5090);
    let b_t = plan_5090.group_granule(0) as f64;
    let b_d = plan_5090.group_granule(1) as f64;

    // Smooth single-group steps: every step advances exactly one group by 1 slot.
    assert_eq!(plan_5090.max_slots(), 384 + 128);
    for s in 0..plan_5090.max_slots() {
        let dt = plan_5090.group_vram_slots(0, s + 1) - plan_5090.group_vram_slots(0, s);
        let dd = plan_5090.group_vram_slots(1, s + 1) - plan_5090.group_vram_slots(1, s);
        assert_eq!(dt + dd, 1, "step {s} must advance exactly one group by 1 slot");
    }

    // Actual pool charge function for arbitrary 2D (v_t, v_d) split.
    let pool_charge_2d = |plan: &ExpertBankPlan, v_t: u64, v_d: u64| -> u64 {
        let recs_t = (40 * v_t).max(plan.least_records(0)).saturating_sub(plan.lent(0));
        let recs_d = (3 * v_d).max(plan.least_records(1)).saturating_sub(plan.lent(1));
        plan.pooled_charge_for(plan.blocks(), |g| if g == 0 { recs_t } else { recs_d })
            .expect("2D pool charge fits u64")
    };

    // RTX 5090 32 GB VRAM budget matching baseline (41 target + 128 draft).
    let base_5090 = plan_5090.resident_charge(0).unwrap();
    let budget_5090_total = pool_charge_2d(&plan_5090, 41, 128);
    let budget_5090_room = budget_5090_total.saturating_sub(base_5090);
    let slots_5090 = growth_target(0, plan_5090.max_slots(), budget_5090_room, |to| {
        Ok::<_, ()>(plan_5090.resident_charge(to).unwrap() - base_5090)
    })
    .unwrap()
    .expect("5090 budget fits above floor");
    let (vt_5090, vd_5090) = (plan_5090.group_vram_slots(0, slots_5090), plan_5090.group_vram_slots(1, slots_5090));
    let cost_1d_5090 = round_miss_seconds(vt_5090, vd_5090, b_t, b_d, s_t_5090, s_d_5090, decode_rows);

    // Exhaustive unconstrained 2D optimum over all feasible (v_t, v_d) at `budget_5090_total`.
    let mut best_2d_5090 = (f64::INFINITY, 0u64, 0u64);
    for vd in 0..=128 {
        for vt in 0..=384 {
            if pool_charge_2d(&plan_5090, vt, vd) <= budget_5090_total {
                let c = round_miss_seconds(vt, vd, b_t, b_d, s_t_5090, s_d_5090, decode_rows);
                if c < best_2d_5090.0 {
                    best_2d_5090 = (c, vt, vd);
                }
            }
        }
    }
    let gap_5090 = (cost_1d_5090 - best_2d_5090.0) / best_2d_5090.0;
    assert!(
        gap_5090 < 0.02,
        "RTX 5090 1D split ({vt_5090}, {vd_5090}) cost {:.4} ms must be within 2% of 2D opt ({}, {}) cost {:.4} ms (gap={:.3}%)",
        cost_1d_5090 * 1e3,
        best_2d_5090.1,
        best_2d_5090.2,
        best_2d_5090.0 * 1e3,
        gap_5090 * 100.0,
    );

    // Verify disjoint Host RAM sizing on RTX 5090 64 GB (~44 GB host budget).
    plan_5090.slots = slots_5090;
    let host_budget_5090 = 44_000_000_000u64;
    let host_ceiling_5090 = plan_5090.host_ceiling().unwrap();
    let host_5090 = growth_target(0, host_ceiling_5090, host_budget_5090, |to| {
        Ok::<_, ()>(plan_5090.host_cache(to).unwrap())
    })
    .unwrap()
    .unwrap_or(0);
    let ht_5090 = plan_5090.layer_host_slots(&plan_5090.layers()[0], slots_5090, host_5090);
    let hd_5090 = plan_5090.layer_host_slots(&plan_5090.layers()[40], slots_5090, host_5090);
    assert!(ht_5090 <= 384 && ht_5090 > 0, "target Host slots bounded by E=384: {ht_5090}");
    assert!(hd_5090 <= 128, "draft Host slots bounded by E=128: {hd_5090}");
    assert_eq!(
        hd_5090,
        if vd_5090 >= 128 { 0 } else { host_5090.min(128) },
        "44 GB Host RAM fills partial DSpark host slots up to host_5090.min(128)"
    );

    // Scenario 2: RTX 3090 24 GB (tight ~11 GB VRAM budget) — cliff-free!
    let budget_3090_room = 11_000_000_000u64.saturating_sub(base_5090);
    let slots_3090 = growth_target(0, plan_5090.max_slots(), budget_3090_room, |to| {
        Ok::<_, ()>(plan_5090.resident_charge(to).unwrap() - base_5090)
    })
    .unwrap()
    .expect("3090 budget fits above floor");
    let (vt_3090, vd_3090) = (plan_5090.group_vram_slots(0, slots_3090), plan_5090.group_vram_slots(1, slots_3090));
    assert!(vt_3090 > 0 && vd_3090 > 0 && vd_3090 < 128, "RTX 3090 splits smoothly without pinning cliff: ({vt_3090}, {vd_3090})");

    // Scenario 3: M5 Pro 48 GB (Unified memory, symmetric SSD 5.0 GB/s)
    let s_ssd = 1.0 / 5e9;
    let costs_m5 = vec![s_ssd; 43];
    let plan_m5 = make_ds4_dspark(HostTier::Unified(Parking::InKernels), decode_rows, &costs_m5);
    let base_m5 = plan_m5.resident_charge(0).unwrap();
    let budget_m5_total = pool_charge_2d(&plan_m5, 77, 77);
    let budget_m5_room = budget_m5_total.saturating_sub(base_m5);
    let slots_m5 = growth_target(0, plan_m5.max_slots(), budget_m5_room, |to| {
        Ok::<_, ()>(plan_m5.resident_charge(to).unwrap() - base_m5)
    })
    .unwrap()
    .expect("M5 Pro budget fits above floor");
    let (vt_m5, vd_m5) = (plan_m5.group_vram_slots(0, slots_m5), plan_m5.group_vram_slots(1, slots_m5));
    let cost_1d_m5 = round_miss_seconds(vt_m5, vd_m5, b_t, b_d, s_ssd, s_ssd, decode_rows);

    let mut best_2d_m5 = (f64::INFINITY, 0u64, 0u64);
    for vd in 0..=128 {
        for vt in 0..=384 {
            if pool_charge_2d(&plan_m5, vt, vd) <= budget_m5_total {
                let c = round_miss_seconds(vt, vd, b_t, b_d, s_ssd, s_ssd, decode_rows);
                if c < best_2d_m5.0 {
                    best_2d_m5 = (c, vt, vd);
                }
            }
        }
    }
    let gap_m5 = (cost_1d_m5 - best_2d_m5.0) / best_2d_m5.0;
    assert!(
        gap_m5 < 0.02,
        "M5 Pro 1D split ({vt_m5}, {vd_m5}) cost {:.4} ms must be within 2% of 2D opt ({}, {}) cost {:.4} ms (gap={:.3}%)",
        cost_1d_m5 * 1e3,
        best_2d_m5.1,
        best_2d_m5.2,
        best_2d_m5.0 * 1e3,
        gap_m5 * 100.0,
    );
    eprintln!(
        "ALLOCATIONS: 5090=(Vt={vt_5090}, Vd={vd_5090}, Ht={ht_5090}, Hd={hd_5090}, 2D_opt=({},{}), gap={:.3}%) \
         3090=(Vt={vt_3090}, Vd={vd_3090}) \
         M5Pro=(Vt={vt_m5}, Vd={vd_m5}, 2D_opt=({},{}), gap={:.3}%)",
        best_2d_5090.1,
        best_2d_5090.2,
        gap_5090 * 100.0,
        best_2d_m5.1,
        best_2d_m5.2,
        gap_m5 * 100.0,
    );
}

/// `whole -> partial -> whole` resize transitions and GPU-pressure shrink
/// safety on a multi-group discrete bank with disjoint host-tier sizing:
/// - Opening whole sets `host_reference_slots() == 0` so the host tier has
///   full range if the bank later shrinks to partial, while `host_saturation_at(max)`
///   is `0` (so `host_growth` returns `None` while whole).
/// - Shrinking GPU under pressure (`mid -> floor`) never changes
///   `counts.host_charge(current_host)` (no synchronous host growth required!).
/// - Regrowing GPU back to `whole` drops `host_saturation_at(max)` back to `0`.
#[test]
fn whole_partial_whole_disjoint_host_tier_resize_and_shrink_safety() {
    let mut plan = target_and_draft_bank(4, 2, BankPaths::Unpriced);
    let max = plan.max_slots();
    plan.slots = max;
    plan.ceiling = max;
    plan.resident = true;
    assert!(plan.whole());
    assert_eq!(plan.host_reference_slots(), 0);
    assert_eq!(plan.host_saturation_at(max), 0);

    let counts = plan.counts().unwrap();
    // 1. Whole: host tier wants 0 slots.
    assert_eq!(counts.host_saturation_at(max), 0);
    assert_eq!(counts.host_growth(0, max, u64::MAX), None);

    // 2. Whole -> partial: host tier can now grow up to `host_saturation_at(mid)`.
    let mid = max / 2;
    let sat_mid = counts.host_saturation_at(mid);
    assert!(sat_mid > 0, "partial device bank has non-zero disjoint host saturation");
    let grown_host = counts
        .host_growth(0, mid, u64::MAX)
        .expect("partial device bank admits disjoint host growth");
    assert_eq!(grown_host, sat_mid);
    let host_charge_at_mid = counts.host_charge(grown_host);

    // 3. GPU shrinks further under pressure (`mid -> floor`):
    //    existing host holding charge is completely unchanged (no synchronous
    //    host growth required under GPU pressure!).
    let floor = counts.floor();
    assert_eq!(
        counts.host_charge(grown_host),
        host_charge_at_mid,
        "GPU shrink must never force synchronous host growth"
    );
    assert!(
        counts.host_saturation_at(floor) >= sat_mid,
        "deeper GPU shrink can only make more host slots useful asynchronously"
    );

    // 4. Partial -> whole: host saturation returns to 0 and no further host
    //    growth is admitted.
    assert_eq!(counts.host_saturation_at(max), 0);
    assert_eq!(counts.host_growth(grown_host, max, u64::MAX), None);
}

/// An embedded causal MTP head's routed layer (`WeightScope::HeadSublayer`)
/// streams through the expert bank when its expert stacks are raw streamable
/// records, and is gracefully left `Holding::Whole` (without refusing the
/// target model's expert bank) when its expert stacks were transformed on
/// import (e.g. `ImportTransform::DraftQ4_0`, `upload != source`).
#[test]
fn causal_head_sublayer_banks_when_streamable_and_falls_back_when_transformed() {
    use crate::planning::fixtures::{
        expert_stacks, qwen4exp_fixture_definition_of, relaid_manifest, stored_table_manifest,
        with_mtp_head,
    };
    let mut definition = with_mtp_head(qwen4exp_fixture_definition_of(2, 128));
    // Give the MTP head block a routed FFN matching the target's routed block
    // (as on Qwen3.8-Flash-Next and GLM-5.3-Flash), keeping the head's own
    // `ResidualForm::Single` input norm and residual output.
    let target_routed = definition.decoder.blocks[0].sublayers[1].op.clone();
    definition.head.as_mut().unwrap().blocks[0].blocks[0].sublayers[1].op = target_routed;

    let stacks = expert_stacks(&definition).into_iter().flatten().collect::<Vec<_>>();
    let manifest = relaid_manifest(
        stored_table_manifest(&definition),
        &stacks,
        magnitude_artifacts::gguf::Encoding::Q4_0,
        18,
    );
    let backend = seismic::BackendName::Cuda;
    let layout = crate::resident_layout(crate::ExecutionPath::Native, backend);
    let selection = crate::ComponentSelection { head: true, vision: false };
    let resident = crate::ModelLoadPlan::derive(
        &manifest,
        &definition,
        selection,
        layout,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let substrate = cuda(HostTier::Linked);

    // 1. Streamable HeadSublayer (raw stored records): all 3 target layers + 1
    //    HeadSublayer are banked and share the marginal-value schedule without
    //    pinning whole at partial slots.
    let banked = resident
        .clone()
        .with_expert_bank(&definition, 64, None, 1, FlightDepth::PIPELINED, substrate)
        .unwrap();
    let bank = banked.expert_bank().expect("banked plan holds its bank");
    let head_scope = WeightScope::HeadSublayer(magnitude_family_contracts::SublayerIndex {
        block: 0,
        sublayer: 1,
    });
    assert_eq!(bank.layers().len(), 4, "3 target layers + 1 HeadSublayer");
    let (_, head_layer) = bank.layer(head_scope).expect("HeadSublayer is banked");
    assert!(head_layer.is_draft());
    let head_vram = bank.layer_vram_slots(head_layer, bank.max_slots() / 2);
    assert!(
        head_vram > 0 && head_vram < head_layer.experts,
        "HeadSublayer must stream partially at half-bank slots ({}) instead of pinning whole: got {head_vram}",
        bank.max_slots() / 2
    );

    // 2. Transformed HeadSublayer (`ImportTransform::DraftQ4_0`, upload != source):
    //    target layers STILL bank cleanly while HeadSublayer stays Holding::Whole.
    let mut narrowed = resident;
    for weight in narrowed.head.as_mut().unwrap().weights.iter_mut() {
        if weight.role.scope == head_scope
            && matches!(
                weight.role.kind,
                WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
            )
        {
            weight.descriptor.transforms.push(ImportTransform::DraftQ4_0);
        }
    }
    let banked_target_only = narrowed
        .with_expert_bank(&definition, 64, None, 1, FlightDepth::PIPELINED, substrate)
        .expect("transformed HeadSublayer must not refuse the target expert bank");
    let bank = banked_target_only.expert_bank().expect("target bank succeeds");
    assert_eq!(bank.layers().len(), 3, "only the 3 target layers are banked");
    assert!(bank.layer(head_scope).is_none(), "transformed HeadSublayer stays Holding::Whole");
    assert!(
        banked_target_only
            .head
            .as_ref()
            .unwrap()
            .weights
            .iter()
            .filter(|w| w.role.scope == head_scope
                && matches!(w.role.kind, WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown))
            .all(|w| w.holding == Holding::Whole),
        "skipped HeadSublayer expert stacks remain Holding::Whole"
    );
}

#[test]
fn banked_mtp_head_sizes_routing_records_for_max_head_steps() {
    use crate::planning::fixtures::{
        expert_stacks, qwen4exp_fixture_definition_of, relaid_manifest, stored_table_manifest,
        with_mtp_head,
    };
    use magnitude_family_contracts::{ImportTransform, WeightKind, WeightScope};

    let mut definition = with_mtp_head(qwen4exp_fixture_definition_of(2, 128));
    let target_routed = definition.decoder.blocks[0].sublayers[1].op.clone();
    definition.head.as_mut().unwrap().blocks[0].blocks[0].sublayers[1].op = target_routed;

    let stacks = expert_stacks(&definition).into_iter().flatten().collect::<Vec<_>>();
    let manifest = relaid_manifest(
        stored_table_manifest(&definition),
        &stacks,
        magnitude_artifacts::gguf::Encoding::Q4_0,
        18,
    );
    let backend = seismic::BackendName::Cuda;
    let layout = crate::resident_layout(crate::ExecutionPath::Native, backend);
    let selection = crate::ComponentSelection { head: true, vision: false };
    let method = crate::PlannedMethod::Mtp {
        greedy_proposals: 15,
        sampled_proposals: 15,
        widths: crate::DraftWidths::Adaptive,
    };
    let resident = crate::ModelLoadPlan::derive(
        &manifest,
        &definition,
        selection,
        layout,
        method,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let substrate = cuda(HostTier::Linked);

    // Regression case: `places = 7` with `FlightDepth::PIPELINED` previously
    // allocated `2 * 7 = 14` routing records while MTP submitted 15-step head
    // groups (`repeat:4k` high-acceptance MTP).
    let banked = resident
        .clone()
        .with_expert_bank(&definition, 64, None, 7, FlightDepth::PIPELINED, substrate)
        .unwrap();
    let bank = banked.expert_bank().expect("banked plan holds its bank");
    assert_eq!(bank.places, 7);
    assert_eq!(bank.head_steps, 15);
    assert_eq!(bank.group_steps(), 15);
    assert_eq!(bank.flight(), 30);
    for layer in 0..bank.layers().len() {
        assert_eq!(bank.binding(layer).unwrap().words.flight, 30);
    }
    let bank_layout = bank.layout().unwrap();
    for layer in &bank_layout.layers {
        let BankAllocation::Words { extents, .. } = &layer.routing else {
            panic!("routing must be Words");
        };
        assert_eq!(extents[0], 30);
        let BankAllocation::Words { extents, .. } = &layer.keys else {
            panic!("keys must be Words");
        };
        assert_eq!(extents[0], 30);
    }
    assert_eq!(
        bank.storage_demand_at(bank.slots, bank.places, bank.paths).unwrap(),
        bank.storage_demand().unwrap(),
        "storage_demand_at must match storage_demand when head_steps > places"
    );

    // Verify `Steps` built with `plan.group_steps()` accepts two concurrent
    // 15-step `DraftDecode` head groups without exceeding routing records.
    let shared = crate::experts::ExpertStep::unbanked(bank.flights, bank.group_steps());
    let make_15 = || {
        let mut chain = crate::programs::Chain::one(0usize);
        for i in 1..15 {
            chain.push(i);
        }
        chain
    };
    let (first, _) = shared
        .begin(
            make_15(),
            |_| crate::experts::StepRoute::DraftDecode,
            |_| crate::operation::LaunchWork::Generation,
            || Ok(crate::experts::GroupServing::streamed(false)),
        )
        .map_err(|(error, _)| error)
        .expect("first 15-step head group must fit in 30 routing records");
    let (second, _) = shared
        .begin(
            make_15(),
            |_| crate::experts::StepRoute::DraftDecode,
            |_| crate::operation::LaunchWork::Generation,
            || Ok(crate::experts::GroupServing::streamed(false)),
        )
        .map_err(|(error, _)| error)
        .expect("second concurrent 15-step head group must fit in 30 routing records");
    drop((first, second));

    // When `places > head_steps`, `group_steps` follows `places`.
    let wider = resident
        .clone()
        .with_expert_bank(&definition, 64, None, 20, FlightDepth::PIPELINED, substrate)
        .unwrap();
    let wider_bank = wider.expert_bank().unwrap();
    assert_eq!(wider_bank.group_steps(), 20);
    assert_eq!(wider_bank.flight(), 40);

    // When `HeadSublayer` is NOT banked, `head_steps` stays 1 (no overhead).
    let head_scope = WeightScope::HeadSublayer(magnitude_family_contracts::SublayerIndex {
        block: 0,
        sublayer: 1,
    });
    let mut unbanked_head = resident;
    for weight in unbanked_head.head.as_mut().unwrap().weights.iter_mut() {
        if weight.role.scope == head_scope
            && matches!(
                weight.role.kind,
                WeightKind::ExpertGate | WeightKind::ExpertUp | WeightKind::ExpertDown
            )
        {
            weight.descriptor.transforms.push(ImportTransform::DraftQ4_0);
        }
    }
    let target_only = unbanked_head
        .with_expert_bank(&definition, 64, None, 7, FlightDepth::PIPELINED, substrate)
        .unwrap();
    let target_only_bank = target_only.expert_bank().unwrap();
    assert_eq!(target_only_bank.head_steps, 1);
    assert_eq!(target_only_bank.group_steps(), 7);
    assert_eq!(target_only_bank.flight(), 14);
}

/// Class-wide adversarial regression for Split A (`decode_rows < VERIFY_ROWS`
/// vs `M <= VERIFY_ROWS` short prompts / verify batches) and Split B
/// (`RegionWords::sites` vs `head_steps`):
/// 1. `(decode_rows = 1, Unified(InKernels))` and `(decode_rows = 1, Unified(AtBoundaries))`
///    for both `K = 6` and `K = 10` (`E = 256`):
///    - `BankPart::LandingList` holds `VERIFY_ROWS * K` entries (`binding.words.landing_words()`),
///      accepting a full `M = VERIFY_ROWS` short prompt missing `min(E, VERIFY_ROWS * K)`
///      distinct experts without overflowing `LandingList::append`.
///    - Unified `decode_records(0)` and `least_records(0)` (and `records_at(0, floor)`)
///      hold at least `min(E, VERIFY_ROWS * K)` records so Turn-2 `M = 16` short prompts
///      never deadlock in `Decode::waiting` after bank shrink.
///    - `Unified(AtBoundaries)` sizes `demand_records()` to `min(E, VERIFY_ROWS * K)` so
///      staging cannot deadlock before `SLOT_ANSWER`, while `Unified(InKernels)` keeps
///      `demand_records()` at `K` (since `LANDING_DONE` recycles staging mid-step).
/// 2. `(decode_rows = 1, Linked, head_steps = 15, places = 7, sited = true, bank at floor)`:
///    - `landing_records()` and `host_records(0, 0)` hold at least `min(E, VERIFY_ROWS * K)`
///      records so a floor-sized host tier never deadlocks on a `M = 16` short prompt.
///    - `RegionWords::sites == plan.site_slots() == flights.steps(15) == 30`, matching
///      `SiteTable` and `Parks::publications` so 15 chained `DraftDecode` steps in flight
///      never clobber earlier steps' publication slots.
#[test]
fn class_wide_hard_capacities_hold_for_short_prompts_and_chained_head_steps() {
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu)
        .expect("cpu device");
    let words_of = |(_, extents): (seismic::Element, Vec<u64>)| extents.iter().product::<u64>();

    for selected in [6u64, 10] {
        let max_distinct = (VERIFY_ROWS * selected).min(256);
        let expected_landing_words = magnitude_kernels::constants::LANDING_ENTRY(VERIFY_ROWS * selected);
        let with_selected = |plan: &ExpertBankPlan| {
            let mut layers: Vec<BankLayer> = plan.layers().to_vec();
            for layer in &mut layers {
                layer.selected = selected;
            }
            BankLayers::new(layers).unwrap()
        };

        for host in [HostTier::Unified(Parking::InKernels), HostTier::Unified(Parking::AtBoundaries)] {
            let mut plan = bank_of(&[2], 1, |_| 256, RecordForm::Gated);
            let layers = with_selected(&plan);
            let backend = plan.backend();
            let graph_cost = plan.graph_cost();
            let (_, _, groups, _) = plan.structured.into_parts();
            plan.structured = conveyor::Structured::new(backend, graph_cost, selected, host, groups, layers, None, 1).unwrap();
            assert_eq!(plan.decode_rows(), 1);
            assert_eq!(plan.table_choices(), VERIFY_ROWS * selected);

            let binding = plan.binding(0).unwrap();
            assert_eq!(binding.words.choices, VERIFY_ROWS * selected);
            assert_eq!(binding.words.landing_words(), expected_landing_words);
            assert_eq!(words_of(plan.part_shape(0, BankPart::LandingList).unwrap()), expected_landing_words);

            // Hard floor on unified memory holds all `min(E, VERIFY_ROWS * K)` distinct
            // experts of a Turn-2 `M = VERIFY_ROWS` short prompt even at `floor()`.
            assert!(
                plan.decode_records(0) >= max_distinct,
                "{host:?} K={selected}: decode_records {} < {max_distinct}",
                plan.decode_records(0),
            );
            assert!(
                plan.least_records(0) >= max_distinct,
                "{host:?} K={selected}: least_records {} < {max_distinct}",
                plan.least_records(0),
            );
            let floor_records = plan.records_at(0, plan.floor());
            assert!(
                floor_records >= max_distinct,
                "{host:?} K={selected}: floor records {floor_records} < {max_distinct}",
            );

            // Staging demand reserve: `AtBoundaries` cannot recycle staging mid-step so
            // it must hold all `max_distinct` misses; `InKernels` recycles via DONE.
            match host {
                HostTier::Unified(Parking::AtBoundaries) => assert_eq!(plan.demand_records(), max_distinct),
                HostTier::Unified(Parking::InKernels) => assert_eq!(plan.demand_records(), selected),
                HostTier::Linked => unreachable!(),
            }

            // Append all `max_distinct` entries for one `Step` into a `LandingList`
            // built from the planned shape (previously panicked at entry `selected`).
            let backing = crate::experts::Words::on_cpu(&device, expected_landing_words, 0);
            let bounds = crate::experts::ListBounds { from: binding.staging, to: floor_records, lent: 0 };
            let list = crate::experts::LandingList::new(backing, bounds);
            assert_eq!(list.entries() as u64, binding.words.choices);
            for i in 0..max_distinct {
                let from = (i % binding.staging) as i32;
                let to = i as i32;
                assert_eq!(list.append(1, from, to), Some(i as usize));
            }
            assert_eq!(list.listed(1).len(), max_distinct as usize);
        }

        // Linked discrete GPU at floor (`host_slots = 0`), `decode_rows = 1`,
        // `head_steps = 15`, `places = 7`, `sited = true`.
        let mut linked = bank_of(&[2], 1, |_| 256, RecordForm::Gated);
        let layers = with_selected(&linked);
        let backend = linked.backend();
        let graph_cost = linked.graph_cost();
        let (_, _, groups, _) = linked.structured.into_parts();
        linked.structured =
            conveyor::Structured::new(backend, graph_cost, selected, HostTier::Linked, groups, layers, None, 1).unwrap();
        linked.places = 7;
        linked.head_steps = 15;
        linked.flights = FlightDepth::PIPELINED;
        linked.sites = BankSites::Admitted(vec![LayerSite::Served; linked.layers().len()]);
        assert_eq!(linked.decode_rows(), 1);
        assert_eq!(linked.demand_records(), selected);
        assert!(
            linked.landing_records() >= VERIFY_ROWS * selected,
            "K={selected}: landing_records {} < {}",
            linked.landing_records(),
            VERIFY_ROWS * selected,
        );
        assert!(
            linked.host_records(0, 0) >= max_distinct + linked.host_lent(0),
            "K={selected}: host_records at floor {} < {}",
            linked.host_records(0, 0),
            max_distinct + linked.host_lent(0),
        );

        let binding = linked.binding(0).unwrap();
        assert_eq!(linked.site_slots(), FlightDepth::PIPELINED.steps(15));
        assert_eq!(binding.words.sites, 30);
        assert_eq!(binding.words.site().slots(), 30);
        assert_eq!(linked.part_shape(0, BankPart::SiteTable).unwrap().1[0], 30);
        assert_eq!(linked.part_shape(0, BankPart::SiteRows).unwrap().1[0], 30);
        assert_eq!(linked.part_shape(0, BankPart::SiteOutput).unwrap().1[0], 30);

        // 15 chained `DraftDecode` steps in flight map to 15 distinct publication slots
        // (`step % 30`) with zero clobbering.
        let slots = binding.words.site().slots();
        let used: std::collections::BTreeSet<u64> = (1..=15).map(|step| step % slots).collect();
        assert_eq!(used.len(), 15, "15 chained head steps must occupy 15 distinct site/publication slots");
    }
}

/// Looped MoE models unroll `P` physical expert stacks across `V > P` visits
/// (e.g. 2 physical stacks visited twice => 4 monotonic visits). The bank must
/// allocate and charge only `P` stacks, map shared visits to the exact same
/// home record / slot map slice, allocate `TierMap` and `expert_scales` once
/// per physical stack, and preserve monotonic `visit_layer` execution order.
#[test]
fn shared_physical_stacks_allocate_p_stacks_and_share_homes_across_visits() {
    let base = bank_of(&[2], 64, |_| 128, RecordForm::Gated);
    let rep0 = base.layers()[0].clone();
    let rep1 = base.layers()[1].clone();
    let sub = |block| WeightScope::TargetSublayer(magnitude_family_contracts::SublayerIndex { block, sublayer: 0 });
    // Unroll 2 physical stacks (0, 1) across 4 visits: [stack 0, stack 1, stack 0, stack 1].
    let looped_layers = vec![
        BankLayer { scope: sub(0), physical_stack: 0, ..rep0.clone() },
        BankLayer { scope: sub(1), physical_stack: 1, ..rep1.clone() },
        BankLayer { scope: sub(2), physical_stack: 0, ..rep0 },
        BankLayer { scope: sub(3), physical_stack: 1, ..rep1 },
    ];
    let layers = BankLayers::new(looped_layers).expect("valid looped BankLayers");
    assert_eq!(layers.len(), 4, "4 monotonic visit layers");
    assert_eq!(layers.num_stacks(), 2, "2 distinct physical stacks");
    assert_eq!(layers.stack_representatives(), &[0, 1]);
    assert_eq!(layers.last_visits(), &[2, 3]);
    assert_eq!(layers.next_visit_of(0), Some(2));
    assert_eq!(layers.next_visit_of(1), Some(3));
    assert_eq!(layers.next_visit_of(2), None);
    assert_eq!(layers.next_visit_of(3), None);

    // Group holds only the representative visit of each physical stack (0, 1).
    let groups = vec![BankGroup {
        record: base.groups()[0].record,
        layers: NonEmpty::new(vec![0, 1]).unwrap(),
    }];
    let structured = conveyor::Structured::new(base.backend(), base.graph_cost(), 8, HostTier::Linked, groups, layers, None, VERIFY_ROWS).unwrap();
    let allocations = seismic::NativeAllocations::EXACT;
    let blocks = size_pool_blocks(structured.granules(), allocations).unwrap();
    let looped = ExpertBankPlan { structured, blocks, ..base.clone() };

    assert_eq!(looped.num_stacks(), 2);
    assert_eq!(looped.home(0), looped.home(2), "shared visits map to the same home");
    assert_eq!(looped.home(1), looped.home(3), "shared visits map to the same home");
    assert_ne!(looped.home(0), looped.home(1));
    assert_eq!(looped.group_experts(0), base.group_experts(0), "group experts count P stacks, not V visits");
    assert_eq!(looped.records(0), base.records(0), "group records allocate P stacks, not V visits");
    assert_eq!(looped.slot_bytes().unwrap(), base.slot_bytes().unwrap(), "slot bytes count P stacks");
    assert_eq!(looped.unheld_bytes().unwrap(), base.unheld_bytes().unwrap(), "unheld bytes count P stacks");

    let layout = looped.layout().unwrap();
    assert_eq!(layout.layers.len(), 4, "execution words exist for all V visits");
    assert!(layout.layers[0].tier.is_some() && layout.layers[1].tier.is_some(), "representative visits own TierMap");
    assert!(layout.layers[2].tier.is_none() && layout.layers[3].tier.is_none(), "duplicate visits share TierMap");

    // Invariant check: BankLayers::new rejects mismatched experts on a shared physical_stack.
    let mut bad = looped.layers().to_vec();
    bad[2].experts = 64;
    assert!(BankLayers::new(bad).is_none(), "shared physical stack must agree on expert count");
}

/// Gemma 4 26B-A4B's experts stream through a CUDA bank beside a linked host
/// tier, as on a 4 GB card: its weight placement's four parts sum to every
/// byte of the tensors the load reads. Each expert's gate and up are the two
/// row halves of one stored `ffn_gate_up_exps` tensor; the placement once
/// counted that tensor by its first half alone, while the bank's records
/// charge both halves, so the parts outgrew the weights ("a plan's tiers
/// hold more than its weights") once enough experts left the device.
#[test]
fn gemma4_26b_streamed_weight_placement_sums_to_its_stored_tensors() {
    use magnitude_family_contracts::ModelFamily;
    let identity = magnitude_artifacts::PackageIdentity { target: ArtifactIdentity([7; 32]), projector: None };
    let target = magnitude_family_common::headers::artifact("gemma-4-26b-a4b-it-qat-q4");
    let definition = magnitude_family_gemma4::Gemma4Family.inspect(&target, None, identity).unwrap();
    let manifest = magnitude_artifacts::PackageManifest {
        identity,
        target: magnitude_artifacts::ComponentManifest {
            files: vec![magnitude_artifacts::ComponentFile {
                path: "gemma-4-26b-a4b-it-qat-q4.gguf".into(),
                size: target.tensors.iter().map(|tensor| tensor.nbytes).sum(),
            }],
            identity: identity.target,
            tensors: target.tensors.clone(),
        },
        projector: None,
        draft: None,
    };
    let backend = seismic::BackendName::Cuda;
    let selection = crate::ComponentSelection { head: false, vision: false };
    let resident = ModelLoadPlan::derive(&manifest, &definition, selection, crate::resident_layout(crate::ExecutionPath::Native, backend), crate::PlannedMethod::Plain, crate::planning::fixtures::LIMITS).unwrap();
    let load = resident.with_expert_bank_at_floor(&definition, cuda(HostTier::Linked)).unwrap();
    let read = load
        .target
        .iter()
        .map(|weight| weight.descriptor.name.as_str())
        .chain(load.host_tables.iter().map(|table| table.descriptor.name.as_str()))
        .collect::<std::collections::BTreeSet<_>>();
    let stored = target.tensors.iter().filter(|tensor| read.contains(tensor.name.as_str())).map(|tensor| tensor.nbytes).sum::<u64>();
    let placement = load.weight_placement().unwrap();
    let crate::WeightPlacement { held, host, streamed, tables } = placement;
    assert!(streamed + host > 0, "the experts stream: {placement:?}");
    assert_eq!(held + host + streamed + tables, stored, "{placement:?}");
}

/// When a multi-group plan's 1D monotonic coordinate `slots` exceeds a target
/// layer's expert count `E_target` (for example `slots = 477 > 384` across 9
/// target groups + 1 draft group), per-layer reporting and cost-model pricing
/// must project through `target_vram_slots` / `held_slots` rather than
/// mistaking raw `slots` for `477/384` (100% resident). Furthermore, when all
/// mixed-quant target groups share uniform PCIe DMA miss bandwidth, they tie
/// identically in lockstep (`max_slots == E_target + E_draft == 512`).
#[test]
fn multi_group_raw_slots_exceeding_target_experts_reports_actual_target_vram_slots() {
    use magnitude_cost_model::{ExpertLines, HeldSlots, StreamedLayers};
    use magnitude_family_contracts::SublayerIndex;

    // 9 target groups (E = 384, 4 layers each = 36 target layers) + 1 draft
    // group (E = 128, 4 draft layers).
    let counts = [4usize; 10];
    let mut plan = bank_of(
        &counts,
        1,
        |layer| if layer < 36 { 384 } else { 128 },
        RecordForm::Gated,
    );
    let backend = plan.backend();
    let graph_cost = plan.graph_cost();
    let (_, _, groups, layers) = plan.structured.into_parts();
    let mut layers_vec = layers.to_vec();
    for (i, layer) in layers_vec.iter_mut().enumerate() {
        layer.scope = if i < 36 {
            WeightScope::TargetSublayer(SublayerIndex { block: i as u32, sublayer: 0 })
        } else {
            WeightScope::DraftSublayer(SublayerIndex { block: (i - 36) as u32, sublayer: 0 })
        };
    }
    plan.structured = conveyor::Structured::new(
        backend,
        graph_cost,
        8,
        HostTier::Linked,
        groups,
        BankLayers::new(layers_vec).unwrap(),
        None,
        VERIFY_ROWS,
    )
    .unwrap();

    // Case 1: distinct per-group miss costs break ties across the 9 target
    // groups so raw 1D coordinate `slots = 477 > 384` while each target layer
    // holds only ~46/384 VRAM slots.
    let distinct_costs: Vec<f64> = plan
        .layers()
        .iter()
        .map(|layer| {
            if layer.is_draft() {
                1.0 / 28e9
            } else {
                // Slight per-group spread (1% per target group) breaks lockstep.
                (1.0 / 50e9) * (1.0 + 0.01 * layer.group as f64)
            }
        })
        .collect();
    plan.set_residency_costs(&distinct_costs);
    assert!(plan.max_slots() > 384, "distinct-cost multi-group max_slots {} should exceed 384", plan.max_slots());

    let raw_slots = 477u64;
    let host_slots = 132u64;
    let target_vram = plan.target_vram_slots(raw_slots);
    assert!(
        target_vram > 0 && target_vram < 384,
        "target_vram_slots({raw_slots}) = {target_vram} must reflect actual per-layer target VRAM slots (< 384), not raw coordinate",
    );
    let table = plan.target_vram_slots_table();
    assert_eq!(table[raw_slots as usize], target_vram);
    assert!(!plan.whole_at(raw_slots), "raw_slots={raw_slots} > 384 must NOT be treated as whole");

    // Issue #1006: `project_target_resize` projects raw 1D `ResidencyOrder`
    // resizes into `0..=widest` (matching `slots`/`floor`/`ceiling`) and
    // returns `None` when a resize only moved draft/MTP slots without changing
    // target VRAM slots.
    let widest = plan.widest().get();
    let raw_shrank = crate::BankResize::Shrank {
        to: raw_slots - 20,
        by: std::num::NonZeroU64::new(20).unwrap(),
        at_unix_ms: 42,
    };
    let proj_shrank = plan
        .project_target_resize(raw_shrank)
        .expect("multi-group target shrink must project to non-zero target delta");
    match proj_shrank {
        crate::BankResize::Shrank { to, by, at_unix_ms } => {
            assert_eq!(to, plan.target_vram_slots(raw_slots - 20));
            assert_eq!(to + by.get(), plan.target_vram_slots(raw_slots));
            assert!(to + by.get() <= widest, "projected shrink must stay <= widest ({widest})");
            assert_eq!(at_unix_ms, 42);
        }
        other => panic!("expected projected Shrank, got {other:?}"),
    }
    let raw_grew = crate::BankResize::Grew {
        from: raw_slots - 20,
        by: std::num::NonZeroU64::new(20).unwrap(),
        at_unix_ms: 99,
    };
    let proj_grew = plan
        .project_target_resize(raw_grew)
        .expect("multi-group target growth must project to non-zero target delta");
    match proj_grew {
        crate::BankResize::Grew { from, by, at_unix_ms } => {
            assert_eq!(from, plan.target_vram_slots(raw_slots - 20));
            assert_eq!(from + by.get(), plan.target_vram_slots(raw_slots));
            assert!(from + by.get() <= widest, "projected growth must stay <= widest ({widest})");
            assert_eq!(at_unix_ms, 99);
        }
        other => panic!("expected projected Grew, got {other:?}"),
    }
    // Find a raw step that only moves draft slots (projected target slots unchanged):
    // `project_target_resize` must return `None` so `by > 0` holds and previous
    // target-slot `last_resize` is preserved.
    let draft_only_raw = (1..plan.max_slots())
        .find(|&s| plan.target_vram_slots(s) == plan.target_vram_slots(s - 1))
        .expect("multi-group schedule with draft group has steps where target_vram_slots is unchanged");
    assert_eq!(
        plan.project_target_resize(crate::BankResize::Shrank {
            to: draft_only_raw - 1,
            by: std::num::NonZeroU64::new(1).unwrap(),
            at_unix_ms: 100,
        }),
        None,
        "draft-only resize with unchanged projected target slots must return None"
    );

    let experts: Vec<u64> = plan.layers().iter().map(|l| l.experts).collect();
    let lines: std::sync::Arc<[ExpertLines]> = vec![ExpertLines::reference(1_000_000); experts.len()].into();
    let streamed = StreamedLayers::new(experts, 8, lines);

    let held = plan.held_slots(raw_slots, host_slots);
    let held_runtime = plan.held_slots_runtime(raw_slots, host_slots);
    for h in [&held, &held_runtime] {
        for layer_idx in 0..36 {
            let (v_t, _) = h.layer(layer_idx);
            assert!(
                v_t < 384,
                "target layer {layer_idx} held VRAM {v_t} must be < 384 at raw_slots={raw_slots}",
            );
        }
        assert!(
            !streamed.whole(h),
            "StreamedLayers::whole must be false at raw_slots={raw_slots} (target layers hold ~{target_vram}/384, not 100% resident)",
        );
        // Contrast with mistakenly passing raw_slots as scalar HeldSlots::tiered(477, 132):
        let bogus_scalar = HeldSlots::tiered(raw_slots as usize, host_slots as usize);
        assert!(
            streamed.whole(&bogus_scalar),
            "scalar HeldSlots::tiered({raw_slots}, {host_slots}) would falsely report 100% resident",
        );
    }

    // Case 2: uniform PCIe DMA miss bandwidth across all 9 target groups ties
    // them identically in lockstep (`max_slots == 384 + 128 == 512`).
    let uniform_dma_costs: Vec<f64> = plan
        .layers()
        .iter()
        .map(|layer| if layer.is_draft() { 1.0 / 28e9 } else { 1.0 / 50e9 })
        .collect();
    plan.set_residency_costs(&uniform_dma_costs);
    assert_eq!(
        plan.max_slots(),
        384 + 128,
        "uniform PCIe DMA target groups must advance in lockstep (max_slots == E_target + E_draft)",
    );
}

/// A banked load with a separate drafter (`own_history == false`, e.g. DSpark
/// or DFlash) sets `fronts_target() == true` and `chains_front() == false`,
/// copies token rows for `kept_guesses` without keeping host token rows for
/// `guess_chain`, and certifies target entry graphs with `kept_guesses` bound.
#[test]
fn banked_separate_drafter_fronts_target_without_chaining() {
    use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};
    use crate::planning::weights::HeadWeightsPlan;
    use crate::programs::native_target_graph::checked_entry_graph_storage;

    let definition = qwen4exp_fixture_definition_of(2, 16);
    let manifest = streamed_experts_manifest(&definition);
    let backend = seismic::BackendName::Cpu;
    let resident = crate::ModelLoadPlan::derive(
        &manifest,
        &definition,
        crate::ComponentSelection { head: false, vision: false },
        crate::resident_layout(crate::ExecutionPath::Native, backend),
        crate::PlannedMethod::Plain,
        LIMITS,
    )
    .unwrap();
    let substrate = BankSubstrate {
        backend,
        allocations: seismic::NativeAllocations::EXACT,
        host: HostTier::Linked,
        has_side_queue: false,
        wddm_scheduler: false,
        site_workers: 1,
        mapped_bank: false,
        graph_cost: seismic::GraphCost::None,
    };

    // 1. Banked plain (no drafter): neither fronts_target nor chains_front.
    let plain = resident.with_expert_bank_at_floor(&definition, substrate).unwrap();
    assert!(!plain.fronts_target());
    assert!(!plain.chains_front());
    assert_eq!(plain.copies_token_rows(), plain.notifies_selection() || plain.keeps_token_rows());

    // 2. Banked separate drafter (`own_history == false`, e.g. DSpark / DFlash):
    //    fronts_target == true, chains_front == false, copies_token_rows == true,
    //    keeps_token_rows unchanged from plain, and target entry graph seals
    //    cleanly with `kept_guesses` bound.
    let mut separate = plain.clone();
    separate.head = Some(HeadWeightsPlan {
        weights: Vec::new(),
        own_history: false,
        residual_conditioning: None,
    });
    assert!(separate.fronts_target(), "banked separate drafter must set fronts_target() == true");
    assert!(!separate.chains_front(), "banked separate drafter must set chains_front() == false");
    assert!(separate.copies_token_rows(), "banked separate drafter must copy guesses at entry");
    assert_eq!(
        separate.keeps_token_rows(),
        plain.keeps_token_rows(),
        "banked separate drafter must not force keeps_token_rows for guess_chain"
    );
    checked_entry_graph_storage(backend, &separate, &definition.decoder, 8, true)
        .expect("target entry graph for banked separate drafter must seal with kept_guesses bound");

    // 3. Banked embedded head (`own_history == true`): both fronts_target and chains_front.
    let mut embedded = plain.clone();
    embedded.head = Some(HeadWeightsPlan {
        weights: Vec::new(),
        own_history: true,
        residual_conditioning: None,
    });
    assert!(embedded.fronts_target());
    assert!(embedded.chains_front());
    assert!(embedded.copies_token_rows());
    assert!(embedded.keeps_token_rows());

    // 4. Unbanked separate drafter (`bank == None`): neither fronts_target nor chains_front.
    let mut unbanked = separate;
    unbanked.bank = None;
    assert!(!unbanked.fronts_target());
    assert!(!unbanked.chains_front());
}

/// Unified byte-typed staging pools across a 9-group mixed-quant model:
/// 1. Total staging bytes scale as `1 × max_form` per routed tensor (`Gate`,
///    `Up`, `Down`) rather than `9 × sum(forms)` on both `HostTier::Linked`
///    (`Placer::Tier`) and `HostTier::Unified(Parking::InKernels)` (`Placer::Bank`).
/// 2. `Tensor::carried_records` views for distinct quant forms over the single
///    unified backing buffer share the backing allocation while slots taken
///    from the global `StagingPool` never alias across concurrent forms.
#[test]
fn unified_staging_pool_scales_with_one_max_form_across_nine_quant_groups() {
    let quants = [
        Element::stored("iq2xxs", Layout::Rows16).unwrap(),
        Element::stored("iq2xs", Layout::Rows16).unwrap(),
        Element::stored("iq2s", Layout::Rows16).unwrap(),
        Element::stored("iq3xxs", Layout::Rows16).unwrap(),
        Element::stored("iq3s", Layout::Rows16).unwrap(),
        Element::stored("q2k", Layout::Rows16).unwrap(),
        Element::stored("q3k", Layout::Rows16).unwrap(),
        Element::stored("q4k", Layout::Rows16).unwrap(),
        Element::stored("q6k", Layout::Rows16).unwrap(),
    ];
    let paths = BankPaths::Priced {
        line: LINE,
        records: magnitude_cost_model::PathRecords { ahead: 64, reserve: 16 },
    };
    let make_plan = |host: HostTier| {
        let base = beside(bank(&[1; 9], 8), host);
        let (backend, graph_cost, selected, decode_rows) = (base.backend(), base.graph_cost(), base.selected(), base.decode_rows());
        let (_, _, mut groups, layers) = base.structured.into_parts();
        for (group, &quant) in groups.iter_mut().zip(&quants) {
            for (_, tensor) in group.record.iter_mut() {
                tensor.source = quant;
                tensor.resident = quant;
            }
        }
        let structured = conveyor::Structured::new(backend, graph_cost, selected, host, groups, layers, None, decode_rows).unwrap();
        let blocks = structured
            .granules()
            .iter()
            .map(|&granule| seismic::block_bytes(seismic::BlockSizing { granule, allocations: base.allocations }).unwrap())
            .collect();
        ExpertBankPlan { structured, blocks, paths, ..base }
    };

    for host in [HostTier::Linked, HostTier::Unified(Parking::InKernels)] {
        let plan = make_plan(host);
        let (pools, _) = plan.staging_pools();
        assert_eq!(pools.len(), 27, "9 distinct quant groups × 3 routed tensors");

        let layout = plan.layout().unwrap();
        assert_eq!(
            layout.staging.iter().count(),
            3,
            "{host:?}: unified staging must allocate 1 buffer per routed tensor, not 27",
        );

        let count = plan.unified_staging_records_with_paths(paths);
        let sum_all_forms: u64 = pools
            .iter()
            .map(|pool| plan.staging_slot_bytes(pool).unwrap() * count)
            .sum();
        let expected_unified: u64 = RoutedTensor::ALL
            .iter()
            .map(|&kind| plan.unified_staging_slot_bytes(kind).unwrap() * count)
            .sum();
        let actual_unified: u64 = layout
            .staging
            .iter()
            .map(|(_, alloc)| alloc.storage_demand(host).unwrap().checked_bytes().unwrap())
            .sum();

        assert_eq!(actual_unified, expected_unified, "{host:?}: unified staging bytes mismatch");
        assert!(
            actual_unified * 4 < sum_all_forms,
            "{host:?}: unified staging ({actual_unified}) must be far smaller than per-form sum ({sum_all_forms})",
        );
        assert_eq!(
            plan.storage_demand_at(plan.slots, plan.places, paths).unwrap(),
            plan.storage_demand().unwrap(),
            "{host:?}: storage_demand_at must match storage_demand bit-for-bit",
        );
    }

    // Verify zero-copy `carried_records` views across distinct quant forms over
    // one unified backing buffer never alias when slots come from the global ring.
    let device = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu)
        .expect("cpu device");
    let charges = seismic::Charges::tally(&device);
    let plan = make_plan(HostTier::Unified(Parking::InKernels));
    let (pools, _) = plan.staging_pools();
    let count = 4u64;
    let slot_bytes = plan.unified_staging_slot_bytes(RoutedTensor::Gate).unwrap();
    let backing = seismic::Tensor::shared_records(&charges, Element::i32(), &[count, slot_bytes / 4], slot_bytes).unwrap();
    let gate_pools: Vec<_> = pools.iter().filter(|p| p.kind == RoutedTensor::Gate).collect();
    assert_eq!(gate_pools.len(), 9);

    let views: Vec<seismic::Tensor> = gate_pools
        .iter()
        .map(|pool| backing.carried_records(pool.source, &[count, pool.matrix[0], pool.matrix[1]], slot_bytes).unwrap())
        .collect();
    // Concurrent slots 0 and 1 held by two different quant forms (iq2_xxs vs q6k)
    // must resolve to disjoint host addresses spaced exactly `slot_bytes` apart.
    let slot0 = views[0].slice_leading(0, 1).unwrap();
    let slot1 = views[8].slice_leading(1, 2).unwrap();
    let addr0 = slot0.shared_address().unwrap().as_ptr() as usize;
    let addr1 = slot1.shared_address().unwrap().as_ptr() as usize;
    assert_eq!(addr1 - addr0, slot_bytes as usize, "different quant forms in distinct slots must never alias");
}

/// Non-circular capacity-neutral conveyor widening across both UMA and discrete
/// `HostTier::Linked`:
/// 1. UMA with spare lender records above `scratch + reserve` widens strictly
///    inside that envelope without changing any group's `records_at(g, slots)`,
///    `needed_slots() <= slots`, or total charged bank bytes.
/// 2. UMA at the bank's floor (zero spare lender slack) or high residency
///    (`E - V <= base`) keeps the baseline conveyor unchanged.
/// 3. Discrete `HostTier::Linked` widens `conveyor_records()` capacity-neutrally
///    with ZERO VRAM growth (`lent`, `seeded_from`, `records_at`, `resident_charge`
///    all invariant), respects `host_slack_bytes`, respects `max_allocation_bytes`,
///    and falls back cleanly when `host_slack_bytes == Some(0)` or `whole()`.
#[test]
fn capacity_neutral_conveyor_uses_only_spare_envelope_and_falls_back_with_no_slack() {
    let base_unified = beside(bank(&[37, 3], 64), HostTier::Unified(Parking::InKernels));
    let base_records = base_unified.conveyor_records();
    let total_charge = |plan: &ExpertBankPlan| -> u64 {
        let lender = plan.lender_group();
        plan.resident_charge(plan.slots).unwrap() + plan.lent(lender) * plan.group_granule(lender)
    };
    let widened = base_unified.with_capacity_neutral_conveyor(None, None);
    assert!(
        widened.conveyor_records() > base_records,
        "UMA bank with spare lender slots must widen conveyor above {base_records} (got {})",
        widened.conveyor_records()
    );
    assert_eq!(widened.slots, base_unified.slots);
    assert!(widened.needed_slots() <= base_unified.slots);
    for g in 0..base_unified.groups().len() {
        assert_eq!(widened.records_at(g, base_unified.slots), base_unified.records_at(g, base_unified.slots));
    }
    assert!(
        total_charge(&widened) <= total_charge(&base_unified),
        "capacity-neutral widening must never grow charged bytes ({} > {})",
        total_charge(&widened),
        total_charge(&base_unified)
    );
    // Unlent seed-destination entitlement (`decode_records(lender)`) must remain
    // strictly preserved above `lent(lender)`, AND `seeded_from(lender)` must
    // stay at baseline `base_unified.lent(lender)` so the bulk extension
    // `[base_lent, wide_lent)` lives in the seed-addressable `Records` backing
    // without duplicating memory or shrinking `Directory::seed` capacity.
    let lender_idx = widened.lender_group();
    assert!(
        widened.records_at(lender_idx, widened.slots).saturating_sub(widened.lent(lender_idx))
            >= widened.decode_records(lender_idx),
        "widened UMA conveyor must preserve decode_records(lender) unlent seedable slots"
    );
    assert_eq!(
        widened.seeded_from(lender_idx),
        base_unified.lent(lender_idx),
        "widened UMA conveyor must keep seeded_from at baseline lent so bulk extension is seed-addressable"
    );
    assert!(
        widened.seeded_from(lender_idx) < widened.lent(lender_idx),
        "widened UMA conveyor must have non-empty bulk extension [seeded_from, lent)"
    );

    // No-slack fallback: at floor slots, lender has zero spare records beyond
    // `scratch + base_conveyor + reserve`, so widening must stay at baseline.
    let floor = base_unified.floor();
    let mut tight = base_unified.clone();
    tight.slots = floor;
    let tight_after = tight.with_capacity_neutral_conveyor(None, None);
    assert_eq!(tight_after.conveyor_records(), base_records, "no-slack UMA bank must keep baseline conveyor");

    // High-residency UMA bank (V/E = 78%): conveyor loan must stay capped at
    // `max(base, E - V)` and preserve exact `lent(lender)` so prefill never
    // over-leases lender bank records and evicts additional hot decode residents.
    let mut high_res = base_unified.clone();
    high_res.slots = 200; // 200 / 256 = 78% resident -> E - V = 56 < base (128)
    let high_res_after = high_res.with_capacity_neutral_conveyor(None, None);
    let lender = high_res.lender_group();
    assert_eq!(
        high_res_after.conveyor_records(),
        base_records,
        "high-residency UMA bank (E - V <= base) must not widen conveyor past baseline"
    );
    assert_eq!(
        high_res_after.lent(lender),
        high_res.lent(lender),
        "high-residency UMA bank must retain exact baseline lender loan (zero extra hot-resident eviction)"
    );

    // Discrete `HostTier::Linked` widens capacity-neutrally with zero VRAM cost.
    let linked = beside(bank(&[37, 3], 64), HostTier::Linked);
    let linked_lender = linked.lender_group();
    let linked_base = linked.conveyor_records();
    let linked_wide = linked.with_capacity_neutral_conveyor(None, None);
    assert!(
        linked_wide.conveyor_records() > linked_base,
        "discrete Linked bank with spare host slack must widen conveyor above {linked_base} (got {})",
        linked_wide.conveyor_records()
    );
    assert_eq!(linked_wide.lent(linked_lender), linked.lent(linked_lender), "discrete widening must add 0 VRAM lent records");
    assert_eq!(linked_wide.seeded_from(linked_lender), linked.seeded_from(linked_lender), "discrete widening must keep VRAM seeded_from unchanged");
    assert_eq!(linked_wide.resident_charge(linked.slots).unwrap(), linked.resident_charge(linked.slots).unwrap(), "discrete widening must add 0 VRAM pooled bytes");
    for g in 0..linked.groups().len() {
        assert_eq!(linked_wide.records_at(g, linked.slots), linked.records_at(g, linked.slots));
    }
    assert!(linked_wide.host_lent(linked_lender) > linked.host_lent(linked_lender), "discrete widening expands HostTier conveyor");

    // Discrete `HostTier::Linked` with zero host slack stays cleanly at baseline.
    let linked_no_slack = linked.with_capacity_neutral_conveyor(Some(0), None);
    assert_eq!(linked_no_slack.conveyor_records(), linked_base, "zero host slack must keep baseline conveyor");

    // Discrete `HostTier::Linked` with bounded host slack respects exact byte cap.
    let granule = linked.group_granule(linked_lender);
    let slack_bytes = 4 * granule;
    let linked_bounded = linked.with_capacity_neutral_conveyor(Some(slack_bytes), None);
    assert!(linked_bounded.conveyor_records() > linked_base);
    assert!(linked_bounded.conveyor_records() < linked_wide.conveyor_records());
    let delta_records = linked_bounded.host_lent(linked_lender) - linked.host_lent(linked_lender);
    assert!(delta_records * granule <= slack_bytes, "discrete widening must stay within host_slack_bytes");
}

/// DGX Spark GB10 candidate geometry (`E = 384`, `V = 303/384` resident ->
/// `E - V = 81 <= base_conveyor`): UMA conveyor must NOT widen past baseline,
/// must preserve exact `lent(lender)`, and must keep `seeded_from(lender) == lent(lender)`
/// (zero bulk-extension loan activation).
#[test]
fn dgx_spark_high_residency_uma_has_no_bulk_extension_loan() {
    let spark = beside(
        bank_of(&[14, 14, 14], 303, |_| 384, RecordForm::Gated),
        HostTier::Unified(Parking::InKernels),
    );
    let lender = spark.lender_group();
    let base_conveyor = spark.conveyor_records();
    let base_lent = spark.lent(lender);
    let after = spark.with_capacity_neutral_conveyor(None, None);
    assert_eq!(
        after.conveyor_records(),
        base_conveyor,
        "DGX Spark V=303/384 (E-V=81 <= base) must keep baseline conveyor depth"
    );
    assert_eq!(
        after.lent(lender),
        base_lent,
        "DGX Spark V=303/384 must not grow lender loan"
    );
    assert_eq!(
        after.seeded_from(lender),
        after.lent(lender),
        "DGX Spark V=303/384 must have zero bulk-extension slice (seeded_from == wide_lent)"
    );
}

/// On Strix Halo Windows (#322), heap 1 (96 GiB device-local) exposes
/// `DL|HV|HC` (host-visible uncached) while heap 0 (15.82 GiB non-device-local
/// shared Windows RAM) is the only `HOST_CACHED` heap. A unified expert bank
/// (`BankTier::Bank`) must use `Contract::Upload` so its slabs land on heap 1
/// first instead of being confined to heap 0 and exhausting shared RAM before
/// `vkQueueSubmit2`.
#[test]
fn strix_halo_windows_unified_bank_places_in_device_local_heap_first() {
    let topology = seismic::fixtures::recorded::strix_halo_windows();
    let vulkan = topology
        .executors()
        .iter()
        .find(|executor| executor.backend() == seismic::BackendName::Vulkan)
        .expect("strix halo windows vulkan executor");
    assert!(topology.shared_ranges_lie_in_device_memory(vulkan));
    let bank_contract = BankTier::Bank.contract(&topology, vulkan);
    assert_eq!(bank_contract, seismic::Contract::Upload);
    let kinds: Vec<u32> = vulkan
        .placement(bank_contract)
        .iter()
        .map(|&id| topology.kind(id).unwrap().native().id)
        .collect();
    let shared_kinds: Vec<u32> = vulkan
        .placement(seismic::Contract::Shared)
        .iter()
        .map(|&id| topology.kind(id).unwrap().native().id)
        .collect();
    // In `STRIX_HALO_WINDOWS_LAYOUT`, memory types 0..8 lie in heap 0 (15.82 GiB
    // non-device-local shared Windows RAM) and memory types 8..16 lie in heap 1
    // (96 GiB device-local). `Contract::Shared` is confined to heap 0 (`HOST_CACHED`),
    // while `Contract::Upload` places on heap 1 (`DL|HV|HC`, type 9) first with
    // heap 0 (type 0) as fallback.
    assert_eq!(shared_kinds, vec![1], "Shared is confined to heap 0 (HOST_CACHED)");
    assert_eq!(kinds.len(), 2, "Upload spans both device-local and shared heaps");
    assert!(
        kinds[0] >= 8,
        "first unified bank memory type must be on device-local heap 1 (id >= 8), got {:?}",
        kinds,
    );
    assert!(
        kinds[1] < 8,
        "second unified bank memory type must be on shared fallback heap 0 (id < 8), got {:?}",
        kinds,
    );
}

/// `ExpertBankPlan::decode_dma` must follow immutable load-time `resident`
/// authority (`!self.resident`), never mutable `!self.whole()`: when post-upload
/// `claim_bank_growth` (`with_load_slots`) grows a streamed CUDA bank to
/// `max_slots`, `decode_dma(Cuda)` stays `true` so `ExpertBank::open` still
/// starts `DecodeReactor` matching graphs already sealed before import.
#[test]
fn decode_dma_tracks_resident_flag_across_load_growth() {
    use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};

    let definition = qwen4exp_fixture_definition_of(2, 32);
    let manifest = streamed_experts_manifest(&definition);
    let backend = seismic::BackendName::Cuda;
    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        crate::ComponentSelection { head: false, vision: false },
        crate::resident_layout(crate::ExecutionPath::Native, backend),
        crate::PlannedMethod::Plain,
        LIMITS,
    )
    .unwrap();
    let substrate = BankSubstrate {
        backend,
        allocations: seismic::NativeAllocations::EXACT,
        host: HostTier::Linked,
        has_side_queue: true,
        wddm_scheduler: false,
        site_workers: 1,
        mapped_bank: false,
        graph_cost: seismic::GraphCost::None,
    };

    // Whole resident bank (`with_whole_expert_bank`) sets `resident == true` and
    // keeps `decode_dma` disabled on all backends.
    let whole = resident
        .with_whole_expert_bank(&definition, None, 1, FlightDepth::PIPELINED, substrate)
        .unwrap();
    let whole_bank = whole.expert_bank().unwrap();
    assert!(whole_bank.resident);
    assert!(whole_bank.whole());
    assert!(!whole_bank.decode_dma(backend));

    // A streamed bank planned below max_slots has `resident == false`.
    let floor = whole_bank.floor();
    let max_slots = whole_bank.max_slots();
    assert!(floor < max_slots);
    let streamed = whole.with_bank_slots(floor, max_slots).unwrap();
    let floor_bank = streamed.expert_bank().unwrap();
    assert!(!floor_bank.resident);
    assert!(!floor_bank.whole());
    assert!(floor_bank.decode_dma(backend));
    assert!(!floor_bank.decode_dma(seismic::BackendName::Cpu));

    // Post-upload `claim_bank_growth` (`with_load_slots`) grows `slots` to
    // `max_slots` while preserving `resident == false`: `decode_dma(Cuda)`
    // must remain `true` so `DecodeReactor` starts and matches sealed graphs.
    let floor_may_hold_homes = floor_bank.may_hold_homes();
    let grown = streamed.clone().with_load_slots(max_slots, 0).unwrap();
    let grown_bank = grown.expert_bank().unwrap();
    assert!(grown_bank.whole(), "grown bank holds every expert in VRAM");
    assert!(!grown_bank.resident, "with_load_slots preserves streamed import authority");
    assert!(
        grown_bank.decode_dma(backend),
        "decode_dma(Cuda) must stay true after with_load_slots grows to max_slots"
    );
    assert!(
        floor_may_hold_homes && grown_bank.may_hold_homes(),
        "elastic bank with ceiling == max_slots must allow home views across load growth"
    );

    // A weight-capped bank whose ceiling stays strictly below max_slots never
    // holds homes.
    if floor + 1 < max_slots {
        let capped = streamed.with_bank_slots(floor, max_slots - 1).unwrap();
        let capped_bank = capped.expert_bank().unwrap();
        assert!(!capped_bank.may_hold_homes(), "capped bank below max_slots cannot hold homes");
    }
}

/// Under Windows WDDM VidSch (`wddm_scheduler == true`, both native Windows
/// WDDM and WSL2 `/dev/dxg`), a non-resident `Placer::Tier` bank on CUDA and
/// Vulkan disables unified `decode_dma` while keeping prefill
/// `tier_copy_dma()` enabled; native Linux and Windows TCC
/// (`wddm_scheduler == false`) keep both enabled.
#[test]
fn wddm_disables_cuda_and_vulkan_decode_dma_while_keeping_tier_copy_dma() {
    use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};

    let definition = qwen4exp_fixture_definition_of(2, 32);
    let manifest = streamed_experts_manifest(&definition);
    for backend in [seismic::BackendName::Cuda, seismic::BackendName::Vulkan] {
        let resident = ModelLoadPlan::derive(
            &manifest,
            &definition,
            crate::ComponentSelection { head: false, vision: false },
            crate::resident_layout(crate::ExecutionPath::Native, backend),
            crate::PlannedMethod::Plain,
            LIMITS,
        )
        .unwrap();

        let wddm_substrate = BankSubstrate {
            backend,
            allocations: seismic::NativeAllocations::EXACT,
            host: HostTier::Linked,
            has_side_queue: true,
            wddm_scheduler: true,
            site_workers: 1,
            mapped_bank: false,
            graph_cost: seismic::GraphCost::None,
        };
        let wddm_load = resident
            .clone()
            .with_expert_bank_at_floor(&definition, wddm_substrate)
            .unwrap();
        let wddm_bank = wddm_load.expert_bank().unwrap();
        assert_eq!(wddm_bank.placer(), Placer::Tier);
        assert!(!wddm_bank.resident);
        assert!(wddm_bank.substrate().wddm_scheduler);
        assert!(
            !wddm_bank.decode_dma(backend),
            "Windows WDDM VidSch must disable unified decode_dma on streamed {backend:?} banks"
        );
        assert!(
            wddm_bank.tier_copy_dma(),
            "Windows WDDM VidSch must keep prefill tier_copy_dma enabled on {backend:?}"
        );

        let non_wddm_substrate = BankSubstrate { wddm_scheduler: false, ..wddm_substrate };
        let non_wddm_load = resident
            .with_expert_bank_at_floor(&definition, non_wddm_substrate)
            .unwrap();
        let non_wddm_bank = non_wddm_load.expert_bank().unwrap();
        assert_eq!(non_wddm_bank.placer(), Placer::Tier);
        assert!(!non_wddm_bank.resident);
        assert!(!non_wddm_bank.substrate().wddm_scheduler);
        assert!(
            non_wddm_bank.decode_dma(backend),
            "Native Linux and Windows TCC (wddm_scheduler == false) must keep unified decode_dma enabled on {backend:?}"
        );
        assert!(non_wddm_bank.tier_copy_dma());
    }
}

/// Regression for GitHub Issue #1034 (while preserving #986):
/// On WSL2 CUDA (`/dev/dxg`: `cuda.luid = Some(...)`, `reports.adapters = []`),
/// the executor must:
/// 1. Keep non-WDDM `DiscreteCacheReservePolicy::Fixed` (`!is_wddm()`,
///    preserving #986 so no 1 GiB DXGI `WddmLocal` reserve is deducted), AND
/// 2. Report `uses_wddm_scheduler() == true` (`WddmMode::Paravirtual`) so
///    `bank_substrate` disables `decode_dma` (`DecodeReactor`) while keeping
///    prefill `tier_copy_dma()`, preventing WDDM VidSch `copy_stream`
///    starvation and warm-up watchdog `SIGABRT`.
#[test]
fn issue_1034_wsl2_cuda_keeps_fixed_reserve_and_disables_decode_dma() {
    use crate::memory::headroom::DiscreteCacheReservePolicy;
    use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};

    const GIB: u64 = 1 << 30;
    let uuid = seismic::fixtures::rtx3090_uuid();
    let luid = [0x50, 0x70, 0x74, 0x69, 0, 0, 0, 0];

    let build_cuda_topology = |device_luid: Option<[u8; 8]>, with_dxgi_adapter: bool| {
        let mut reports = if with_dxgi_adapter {
            seismic::fixtures::windows_host(64 * GIB, seismic::fixtures::STRIX_HALO_WINDOWS_OS)
        } else {
            seismic::fixtures::linux_host(64 * GIB)
        };
        let mut cuda = seismic::fixtures::rtx3090_cuda(uuid);
        cuda.luid = device_luid;
        cuda.total = 16 * GIB;
        cuda.max_allocation = 16 * GIB;
        cuda.memory = seismic::fixtures::CudaMemory::Own { usable: Ok(16 * GIB) };
        reports.cuda.push(cuda);
        if let (true, Some(adapter_luid)) = (with_dxgi_adapter, device_luid) {
            reports.adapters.push(seismic::fixtures::AdapterReport {
                luid: adapter_luid,
                dedicated: 16 * GIB,
                shared: 32 * GIB,
            });
        }
        seismic::fixtures::topology(&reports)
    };

    let definition = qwen4exp_fixture_definition_of(2, 32);
    let manifest = streamed_experts_manifest(&definition);
    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        crate::ComponentSelection { head: false, vision: false },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cuda),
        crate::PlannedMethod::Plain,
        LIMITS,
    )
    .unwrap();

    let plan_bank_for = |topology: &seismic::DeviceTopology| -> (seismic::Executor, ModelLoadPlan) {
        let executor = topology
            .executors()
            .iter()
            .find(|e| e.backend() == seismic::BackendName::Cuda)
            .expect("CUDA executor");
        let host = crate::platform::host_tier(topology, executor);
        let substrate = crate::planning::bank_substrate(
            executor.backend(),
            executor.limits().allocations(),
            host,
            executor.has_side_queue(),
            executor.uses_wddm_scheduler(),
            &definition,
        )
        .expect("discrete CUDA streams experts");
        let load = resident
            .clone()
            .with_expert_bank_at_floor(&definition, substrate)
            .expect("bank plan at floor");
        (executor.clone(), load)
    };

    // 1. WSL2 CUDA (`/dev/dxg`: LUID present, no DXGI adapters):
    //    Fixed reserve (#986) + WDDM VidSch disables decode_dma (#1034).
    let wsl2_topo = build_cuda_topology(Some(luid), false);
    let (wsl2_exec, wsl2_load) = plan_bank_for(&wsl2_topo);
    let wsl2_bank = wsl2_load.expert_bank().unwrap();
    assert_eq!(wsl2_exec.wddm_mode(), seismic::WddmMode::Paravirtual);
    assert!(!wsl2_exec.is_wddm(), "WSL2 CUDA must keep !is_wddm() (#986)");
    assert!(wsl2_exec.uses_wddm_scheduler(), "WSL2 CUDA must report uses_wddm_scheduler() (#1034)");
    assert_eq!(
        DiscreteCacheReservePolicy::for_discrete_executor(&wsl2_exec),
        DiscreteCacheReservePolicy::Fixed,
        "WSL2 CUDA must keep Fixed reserve policy (no 1 GiB DXGI WddmLocal reserve, #986)"
    );
    assert!(wsl2_bank.substrate().wddm_scheduler);
    assert!(
        !wsl2_bank.decode_dma(seismic::BackendName::Cuda),
        "WSL2 CUDA must disable decode_dma under WDDM VidSch (#1034)"
    );
    assert!(
        wsl2_bank.tier_copy_dma(),
        "WSL2 CUDA must keep prefill tier_copy_dma enabled"
    );

    // 2. Native Linux CUDA (no LUID, no DXGI adapters):
    //    Fixed reserve + decode_dma enabled.
    let linux_topo = build_cuda_topology(None, false);
    let (linux_exec, linux_load) = plan_bank_for(&linux_topo);
    let linux_bank = linux_load.expert_bank().unwrap();
    assert_eq!(linux_exec.wddm_mode(), seismic::WddmMode::None);
    assert!(!linux_exec.is_wddm());
    assert!(!linux_exec.uses_wddm_scheduler());
    assert_eq!(
        DiscreteCacheReservePolicy::for_discrete_executor(&linux_exec),
        DiscreteCacheReservePolicy::Fixed,
    );
    assert!(linux_bank.decode_dma(seismic::BackendName::Cuda));
    assert!(linux_bank.tier_copy_dma());

    // 3. Native Windows WDDM CUDA (matched DXGI adapter):
    //    WddmLocal reserve + decode_dma disabled.
    let win_topo = build_cuda_topology(Some(luid), true);
    let (win_exec, win_load) = plan_bank_for(&win_topo);
    let win_bank = win_load.expert_bank().unwrap();
    assert_eq!(win_exec.wddm_mode(), seismic::WddmMode::Native);
    assert!(win_exec.is_wddm());
    assert!(win_exec.uses_wddm_scheduler());
    assert_eq!(
        DiscreteCacheReservePolicy::for_discrete_executor(&win_exec),
        DiscreteCacheReservePolicy::WddmLocal,
    );
    assert!(!win_bank.decode_dma(seismic::BackendName::Cuda));
    assert!(win_bank.tier_copy_dma());
}

/// Repricing a whole two-group mixed-quant bank from tied default residency
/// (`max_slots == 128`) to untied measured costs (`max_slots == 256`) via
/// `with_bank_residency` must keep `(slots, ceiling)` at `(256, 256)` (`whole()`)
/// rather than clamping stale coordinate `128` (`64/128` per group) in the
/// expanded schedule, and must reject partial banks.
#[test]
fn with_bank_residency_untied_schedule_preserves_whole_and_rejects_partial() {
    use crate::planning::fixtures::{LIMITS, RoutedShape, mixed_quant_moe_fixture_manifest, routed_fixture_definition};

    let definition = routed_fixture_definition(RoutedShape {
        layers: 2,
        experts: 128,
        selected: 4,
        hidden: 512,
        intermediate: 512,
    });
    let manifest = mixed_quant_moe_fixture_manifest(&definition);
    let backend = seismic::BackendName::Cuda;
    let base = ModelLoadPlan::derive(
        &manifest,
        &definition,
        crate::ComponentSelection { head: false, vision: false },
        crate::resident_layout(crate::ExecutionPath::Native, backend),
        crate::PlannedMethod::Plain,
        LIMITS,
    )
    .unwrap();
    let substrate = BankSubstrate {
        backend,
        allocations: seismic::NativeAllocations::EXACT,
        host: HostTier::Linked,
        has_side_queue: true,
        wddm_scheduler: false,
        site_workers: 1,
        mapped_bank: false,
        graph_cost: seismic::GraphCost::None,
    };

    let tied_whole = base
        .with_whole_expert_bank(&definition, None, 1, FlightDepth::PIPELINED, substrate)
        .unwrap();
    let tied_bank = tied_whole.expert_bank().unwrap();
    assert_eq!(tied_bank.groups().len(), 2);
    assert_eq!(tied_bank.max_slots(), 128);
    assert_eq!((tied_bank.slots, tied_bank.ceiling), (128, 128));
    assert!(tied_bank.whole());

    // Distinct per-layer miss costs break the lockstep tie so `max_slots` jumps
    // from 128 to 256.
    let repriced = tied_whole
        .with_bank_residency(&[1.0 / 50e9, 1.5 / 50e9])
        .unwrap();
    let bank = repriced.expert_bank().unwrap();
    assert_eq!(bank.max_slots(), 256);
    assert_eq!((bank.slots, bank.ceiling), (256, 256), "whole bank must translate to new max_slots");
    assert!(bank.whole() && bank.resident);
    for (idx, layer) in bank.layers().iter().enumerate() {
        assert_eq!(
            bank.layer_vram_slots(layer, bank.slots),
            128,
            "layer {idx} must hold 128/128 VRAM slots at whole coordinate {}",
            bank.slots,
        );
    }

    // Repricing a non-whole bank must be refused instead of reusing a stale coordinate.
    let (floor, ceiling) = (bank.floor(), bank.ceiling);
    let partial = repriced.with_bank_slots(floor, ceiling).unwrap();
    assert!(!partial.expert_bank().unwrap().whole());
    assert!(partial.with_bank_residency(&[1.0 / 50e9, 1.5 / 50e9]).is_err());
}

/// `ExpertBankPlan::streamed_layers` tags banked drafter layers (`draft: true`)
/// separately from target layers (`draft: false`) so `partition_draft` splits
/// target and drafter holdings accurately.
#[test]
fn bank_streamed_layers_tags_draft_layers_for_speculative_partition() {
    use magnitude_cost_model::ExpertLines;

    let plan = target_and_draft_bank(10, 3, BankPaths::Unpriced);
    let lines: std::sync::Arc<[ExpertLines]> =
        vec![ExpertLines::reference(1_000_000); plan.layers().len()].into();
    let streamed = plan.streamed_layers(lines);
    assert!(streamed.has_draft(), "bank with draft layers must set has_draft()");
    assert_eq!(streamed.layers(), 13);

    let held = plan.held_slots(plan.floor(), 0);
    let part = streamed.partition_draft(&held);
    let (target_layers, target_held) = part.target.expect("target layers present");
    let (draft_layers, draft_held) = part.draft.expect("draft layers present");
    assert_eq!(target_layers.layers(), 10);
    assert_eq!(draft_layers.layers(), 3);
    assert!(!target_layers.has_draft());
    assert!(draft_layers.has_draft());
    assert!(!target_layers.whole(&target_held));
    assert!(!draft_layers.whole(&draft_held));
}

/// On a multi-group unified (`Placer::Bank`) expert bank with `paths.records().reserve > 1`,
/// `ExpertBankPlan::floor_with_paths` must divide the global reserve by `groups.len()`
/// via `group_tier_reserve_for` (matching `records_at_with_paths` and `floor()`), so
/// binary search finds the true positive floor rather than `0` and materializing the
/// bank at `floor_with_paths(paths)` succeeds.
#[test]
fn floor_with_paths_uses_per_group_tier_reserve_on_multi_group_unified_bank() {
    use crate::planning::fixtures::{LIMITS, RoutedShape, mixed_quant_moe_fixture_manifest, routed_fixture_definition};

    let definition = routed_fixture_definition(RoutedShape {
        layers: 2,
        experts: 128,
        selected: 4,
        hidden: 512,
        intermediate: 512,
    });
    let manifest = mixed_quant_moe_fixture_manifest(&definition);
    let backend = seismic::BackendName::Metal;
    let base = ModelLoadPlan::derive(
        &manifest,
        &definition,
        crate::ComponentSelection { head: false, vision: false },
        crate::resident_layout(crate::ExecutionPath::Native, backend),
        crate::PlannedMethod::Plain,
        LIMITS,
    )
    .unwrap();
    let substrate = BankSubstrate {
        backend,
        allocations: seismic::NativeAllocations::EXACT,
        host: HostTier::Unified(Parking::InKernels),
        has_side_queue: false,
        wddm_scheduler: false,
        site_workers: 1,
        mapped_bank: true,
        graph_cost: seismic::GraphCost::None,
    };
    let load = base
        .with_whole_expert_bank(&definition, None, 1, FlightDepth::PIPELINED, substrate)
        .unwrap();
    let bank_plan = load.expert_bank().unwrap();
    assert_eq!(bank_plan.placer(), Placer::Bank);
    assert!(bank_plan.groups().len() > 1, "expected multi-group bank");

    for reserve in [16u64, 17] {
        let paths = BankPaths::Priced {
            line: LINE,
            records: magnitude_cost_model::PathRecords { ahead: 16, reserve },
        };
        let floor = bank_plan.floor_with_paths(paths);
        let priced_load = load.clone().with_bank_paths(paths).unwrap();
        let (priced_floor, priced_ceiling) = {
            let priced_bank = priced_load.expert_bank().unwrap();
            (priced_bank.floor(), priced_bank.ceiling)
        };
        assert!(floor > 0, "reserve={reserve}: floor_with_paths must be > 0");
        assert_eq!(
            floor,
            priced_floor,
            "reserve={reserve}: floor_with_paths must match materialized bank.floor()",
        );
        let at_floor = priced_load
            .with_bank_slots(floor, priced_ceiling)
            .expect("materializing bank at floor_with_paths(paths) must succeed");
        assert_eq!(at_floor.expert_bank().unwrap().slots, floor);
    }

    // Also cover a 3-group unified bank directly.
    let three_group = beside(bank(&[3, 2, 1], 64), HostTier::Unified(Parking::InKernels));
    assert_eq!(three_group.placer(), Placer::Bank);
    assert_eq!(three_group.groups().len(), 3);
    for reserve in [16u64, 23] {
        let paths = BankPaths::Priced {
            line: LINE,
            records: magnitude_cost_model::PathRecords { ahead: 8, reserve },
        };
        let floor = three_group.floor_with_paths(paths);
        let materialized = ExpertBankPlan { paths, ..three_group.clone() };
        assert!(floor > 0, "3-group reserve={reserve}: floor_with_paths must be > 0");
        assert_eq!(floor, materialized.floor(), "3-group reserve={reserve}");
    }
}

/// Issue #382 regression: `layer_host_slots` is inclusive (`host_slots.min(layer.experts)`)
/// so a full host tier holds all `E` experts. `host_only_bytes()` must exclude experts
/// already resident in VRAM (`layer.experts - vram`) so `weight_placement()` and
/// `ModelPlacement::of_bank()` never report 0 GPU expert bytes when RAM backs all experts.
#[test]
fn host_only_bytes_excludes_vram_resident_experts_when_host_tier_is_complete() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition_of, streamed_experts_manifest};

    let experts = 128u64;
    let vram_slots = 48u64;
    let definition = qwen4exp_fixture_definition_of(3, experts);
    let manifest = streamed_experts_manifest(&definition);
    let selection = crate::ComponentSelection { head: false, vision: false };
    let resident = crate::ModelLoadPlan::derive(
        &manifest,
        &definition,
        selection,
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Cuda),
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();
    let substrate = cuda(HostTier::Linked);
    let mut partial = resident
        .with_expert_bank(&definition, vram_slots, None, 1, FlightDepth::PIPELINED, substrate)
        .unwrap();
    partial.bank.as_mut().unwrap().host_slots = experts;
    let bank = partial.expert_bank().unwrap();
    let expert_stored = bank.stacks().try_fold(0u64, |acc, layer| {
        let per_expert = bank.groups()[layer.group]
            .record
            .iter()
            .try_fold(0u64, |b, (_, t)| b.checked_add(t.stored_bytes().unwrap()))?;
        acc.checked_add(per_expert)
    }).unwrap();

    // Full host cover (`host_slots == 128`) beside `vram_slots == 48`:
    // 48 experts/layer are in GPU VRAM, only 80 experts/layer are host-only, 0 unheld.
    assert_eq!(bank.host_only_bytes().unwrap(), (experts - vram_slots) * expert_stored);
    assert_eq!(bank.unheld_bytes().unwrap(), 0);
    let placement = partial.weight_placement().unwrap();
    assert_eq!(placement.host, (experts - vram_slots) * expert_stored);
    assert_eq!(placement.streamed, 0);
    assert!(
        placement.held >= vram_slots * expert_stored,
        "GPU held bytes ({}) must include all {vram_slots} VRAM expert slots ({} bytes)",
        placement.held,
        vram_slots * expert_stored,
    );

    // Partial host tier (`host_slots == 50` beside `vram_slots == 48`):
    // 48 in VRAM, 50 host-only, 30 unheld -> 48 + 50 + 30 = 128.
    let partial_host = partial.with_load_slots(vram_slots, 50).unwrap();
    let bank2 = partial_host.expert_bank().unwrap();
    assert_eq!(bank2.host_only_bytes().unwrap(), 50 * expert_stored);
    assert_eq!(bank2.unheld_bytes().unwrap(), (experts - vram_slots - 50) * expert_stored);
}

/// Regression for #458: Windows 11 Radeon 780M 3-heap iGPU (12.64 GB unmapped
/// `DL` heap 0, 6.32 GB mapped shared heap 1, 256 MiB BAR heap 2) keeps
/// `HostTier::Unified(Parking::AtBoundaries)` (`Placer::Bank`), places
/// `bank_stores` under `Contract::DeviceOnly` (`[heap 0, heap 1]`, hitting the
/// 12.64 GB device-local carve-out first), keeps `Lent` (`Conveyor`) under
/// `Contract::Upload` (`[heap 1]`), and skips `BankTable` (`stored_in_slots`).
#[test]
fn radeon_780m_3heap_unmapped_carveout_uses_device_only_bank_and_upload_conveyor() {
    use crate::planning::fixtures::{LIMITS, qwen4exp_fixture_definition_of, streamed_experts_manifest};

    let topology = seismic::fixtures::recorded::radeon_780m_windows();
    let gpu = seismic::PhysicalIdentity::Uuid(seismic::fixtures::uuid(
        seismic::fixtures::RADEON_780M_WINDOWS_UUID,
    ));
    let vulkan = seismic::fixtures::executor(&topology, seismic::BackendName::Vulkan, &gpu);
    assert!(topology.shared_ranges_lie_in_device_memory(vulkan));
    assert!(!topology.upload_covers_device_memory(vulkan));
    assert_eq!(BankTier::Bank.contract(&topology, vulkan), seismic::Contract::DeviceOnly);

    let host = crate::platform::host_tier(&topology, vulkan).unwrap();
    assert_eq!(host, HostTier::Unified(Parking::AtBoundaries));
    let substrate = BankSubstrate::new(seismic::BackendName::Vulkan, vulkan.limits().allocations(), host)
        .with_mapped_bank(topology.upload_covers_device_memory(vulkan));
    assert_eq!(substrate.bank_contract(), seismic::Contract::DeviceOnly);

    let definition = qwen4exp_fixture_definition_of(2, 32);
    let manifest = streamed_experts_manifest(&definition);
    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        crate::ComponentSelection { head: false, vision: false },
        crate::resident_layout(crate::ExecutionPath::Native, seismic::BackendName::Vulkan),
        crate::PlannedMethod::Plain,
        LIMITS,
    )
    .unwrap();
    let load = resident.with_expert_bank_at_floor(&definition, substrate).unwrap();
    let bank = load.expert_bank().unwrap();
    assert_eq!(bank.placer(), Placer::Bank);
    assert!(!bank.mapped_bank);
    assert_eq!(bank.bank_contract(), seismic::Contract::DeviceOnly);
    assert_eq!(bank.lent_contract(BankTier::Bank), seismic::Contract::Upload);
    assert!(bank.tables.is_empty());
}

/// Regression for Issue #355: single-owner `ExpertBankPlan::launches_routed_round`
/// and `prefill_gpu_rounds` must match runtime dispatch:
/// - Discrete Vulkan with `tier_copy_dma` never launches `routed_round` (host
///   repacks into `HostTier` + async DMA; `OnceStage::Fill` is skipped).
/// - Discrete CUDA with `tier_copy_dma` launches non-spinning GPU `routed_round`
///   (`PrefillConverter`) while `!whole()`.
/// - Whole banks never launch `routed_round`.
/// - Non-`tier_copy_dma` streamed banks (unified / single-queue) launch
///   `routed_round` via `OnceStage::Fill` (`prefill_gpu_rounds == false`).
#[test]
fn launches_routed_round_matches_runtime_dispatch_single_owner() {
    use crate::planning::fixtures::{qwen4exp_fixture_definition, streamed_experts_manifest};
    let definition = qwen4exp_fixture_definition();
    let manifest = streamed_experts_manifest(&definition);
    let selection = crate::ComponentSelection { head: false, vision: false };
    let resident = ModelLoadPlan::derive(
        &manifest,
        &definition,
        selection,
        Layout::Rows32,
        crate::PlannedMethod::Plain,
        crate::planning::fixtures::LIMITS,
    )
    .unwrap();

    let discrete_vulkan = resident
        .clone()
        .with_expert_bank_at_floor(
            &definition,
            BankSubstrate {
                backend: seismic::BackendName::Vulkan,
                allocations: seismic::NativeAllocations::EXACT,
                host: HostTier::Linked,
                has_side_queue: true,
                wddm_scheduler: true,
                site_workers: 1,
                mapped_bank: false,
                graph_cost: seismic::GraphCost::None,
            },
        )
        .unwrap();
    let bank = discrete_vulkan.expert_bank().unwrap();
    assert!(bank.tier_copy_dma() && !bank.whole());
    assert!(!bank.launches_routed_round(), "discrete Vulkan tier_copy_dma must never launch routed_round");
    assert!(!bank.prefill_gpu_rounds());

    let discrete_cuda = resident
        .clone()
        .with_expert_bank_at_floor(
            &definition,
            BankSubstrate {
                backend: seismic::BackendName::Cuda,
                allocations: seismic::NativeAllocations::EXACT,
                host: HostTier::Linked,
                has_side_queue: true,
                wddm_scheduler: false,
                site_workers: 1,
                mapped_bank: false,
                graph_cost: seismic::GraphCost::None,
            },
        )
        .unwrap();
    let bank = discrete_cuda.expert_bank().unwrap();
    assert!(bank.tier_copy_dma() && !bank.whole());
    assert!(bank.launches_routed_round(), "discrete CUDA tier_copy_dma must launch routed_round");
    assert!(bank.prefill_gpu_rounds());

    let whole_slots = bank.layers()[0].experts;
    let whole_cuda = resident
        .clone()
        .with_expert_bank(
            &definition,
            whole_slots,
            None,
            1,
            FlightDepth::PIPELINED,
            BankSubstrate {
                backend: seismic::BackendName::Cuda,
                allocations: seismic::NativeAllocations::EXACT,
                host: HostTier::Linked,
                has_side_queue: true,
                wddm_scheduler: false,
                site_workers: 1,
                mapped_bank: false,
                graph_cost: seismic::GraphCost::None,
            },
        )
        .unwrap();
    let bank = whole_cuda.expert_bank().unwrap();
    assert!(bank.whole());
    assert!(!bank.launches_routed_round(), "whole bank must never launch routed_round");
    assert!(!bank.prefill_gpu_rounds());

    let single_queue_vulkan = resident
        .with_expert_bank_at_floor(
            &definition,
            BankSubstrate {
                backend: seismic::BackendName::Vulkan,
                allocations: seismic::NativeAllocations::EXACT,
                host: HostTier::Linked,
                has_side_queue: false,
                wddm_scheduler: true,
                site_workers: 1,
                mapped_bank: false,
                graph_cost: seismic::GraphCost::None,
            },
        )
        .unwrap();
    let bank = single_queue_vulkan.expert_bank().unwrap();
    assert!(!bank.tier_copy_dma() && !bank.whole());
    assert!(bank.launches_routed_round(), "non-tier_copy_dma streamed bank launches OnceStage::Fill routed_round");
    assert!(!bank.prefill_gpu_rounds());
}

/// Closed-form `GraphCost::Chunked` conveyor round sizing:
/// (a) Small-expert MoEs (`qwen4-35b-a3b`, `qwen3.8-flash-next`, `deepseek-v4.1-flash`):
///     `plain_floor <= drafted_floor` (completely independent of `decode_rows`) and
///     eliminates >1 GiB of Vulkan Plain chunked recorded-graph overhead.
/// (b) Wide-expert MoE (`inkling-2-small` with large `record_bytes`): `R*` stays small
///     so `W_min` does not inflate 4–8× and unified `R* <= discrete R*`.
/// (c) Non-chunked backends (`GraphCost::None`, `GraphCost::Pooled`) retain `decode_rows`
///     sizing while clamping to `widest.div_ceil(u8::MAX)` so `BankPart::RoundList` u8
///     indexing never overflows.
#[test]
fn chunked_graph_closed_form_round_sizing_balances_small_and_wide_expert_moes() {
    use crate::assessment::AssessmentError;
    use crate::planning::execution_plan::{ExecutionPlanner, FloorForms};
    use crate::planning::fixtures::{LIMITS, RoutedShape, gemma_moe_fixture_manifest, routed_fixture_definition};
    use crate::platform::{GraphPricing, ReleaseRate};
    use crate::{ComponentSelection, ExecutionPath, PlannedMethod};
    use magnitude_state::KvCodec;
    use std::num::NonZeroUsize;

    const VULKAN_CHUNKED: seismic::GraphCost =
        seismic::GraphCost::Chunked { launch: 0, chunk: 256 << 10 };
    const CUDA_POOLED: seismic::GraphCost = seismic::GraphCost::Pooled {
        graph: 92_663,
        launch: 8_102,
        granule: 2 << 20,
    };

    let make_device = |backend: seismic::BackendName, grant_bytes: u64, cost: seismic::GraphCost| {
        let topology = seismic::fixtures::topology(&seismic::fixtures::rtx3090_granting(
            backend,
            grant_bytes,
        ));
        let info = topology
            .executors()
            .iter()
            .find(|e| e.backend() == backend)
            .unwrap()
            .clone();
        let status = seismic::Status {
            sample: seismic::Sample {
                taken: std::time::SystemTime::now(),
                host: crate::memory::ledger::tests::host_sample(u64::MAX, 64_u64 << 30),
                volumes: Vec::new(),
                executors: topology.executors().iter().map(|e| e.id()).collect(),
                grants: Vec::new(),
                memory_limits: seismic::MemoryLimits::default(),
            },
            runtime: Default::default(),
        };
        let release = ReleaseRate::of_machine(None);
        let device =
            crate::platform::selected(&topology, &status, &release, info, GraphPricing::Measured(cost));
        (topology, device)
    };

    // (a) Small-expert MoEs: Plain floor <= Drafted floor, >1 GiB saved vs decode_rows=1 sizing.
    let small_expert_cases = [
        (
            "qwen4-35b-a3b",
            8_u64 << 30,
            RoutedShape { layers: 40, experts: 256, selected: 8, hidden: 2048, intermediate: 512 },
        ),
        (
            "qwen3.8-flash-next",
            12_u64 << 30,
            RoutedShape { layers: 48, experts: 512, selected: 10, hidden: 2048, intermediate: 512 },
        ),
        (
            "deepseek-v4.1-flash",
            12_u64 << 30,
            RoutedShape { layers: 40, experts: 384, selected: 8, hidden: 2048, intermediate: 768 },
        ),
    ];

    for (label, grant_bytes, shape) in small_expert_cases {
        let (vk_topo, vk_dev) = make_device(seismic::BackendName::Vulkan, grant_bytes, VULKAN_CHUNKED);
        let (cu_topo, cu_dev) = make_device(seismic::BackendName::Cuda, grant_bytes, CUDA_POOLED);
        let mut definition = routed_fixture_definition(shape);
        definition.decoder.context_limit = 32_768;
        let manifest = gemma_moe_fixture_manifest(&definition);

        let measure = |topo: &seismic::DeviceTopology, dev: &crate::platform::SelectedDevice, decode_rows: usize| {
            let mut limits = LIMITS;
            limits.conversations = NonZeroUsize::new(decode_rows).unwrap();
            let draft = ExecutionPlanner::prepare(
                dev,
                &manifest,
                &definition,
                ComponentSelection { head: false, vision: false },
                ExecutionPath::Native,
                PlannedMethod::Plain,
                KvCodec::Dense,
                limits,
            )
            .unwrap();
            let FloorForms::Banked { bank: bank_form, .. } = draft
                .floor_forms(&definition, None, |d| {
                    Ok::<_, AssessmentError>((crate::assessment::StructuralCharge::of(&definition, d)?, ()))
                })
                .unwrap()
            else {
                panic!("{label}: expected banked floor form");
            };
            let floor_draft = bank_form.at_slots(bank_form.points[0]).unwrap();
            let bank = floor_draft.load().expert_bank().unwrap();
            assert_eq!(bank.decode_rows(), decode_rows as u64);
            let charge = bank_form.form.structure.charge(&definition, &floor_draft).unwrap();
            let alloc = charge.store_demands(topo, &dev.info).unwrap().allocation_bytes();
            let graph = charge.bounds.recorded_graph_bytes;
            (alloc, graph, bank.round_records(), bank.window_rounds())
        };

        let (vk_plain_alloc, vk_plain_graph, vk_plain_rr, vk_plain_rw) = measure(&vk_topo, &vk_dev, 1);
        let (vk_draft_alloc, vk_draft_graph, vk_draft_rr, vk_draft_rw) = measure(&vk_topo, &vk_dev, 8);
        let (cu_plain_alloc, _cu_plain_graph, _cu_plain_rr, _cu_plain_rw) = measure(&cu_topo, &cu_dev, 1);

        assert_eq!(vk_plain_rr, vk_draft_rr, "{label}: Chunked round_records must be independent of decode_rows");
        assert_eq!(vk_plain_rw, vk_draft_rw, "{label}: Chunked window_rounds must be independent of decode_rows");
        assert!(
            vk_plain_alloc <= vk_draft_alloc,
            "{label}: VK Plain ({vk_plain_alloc}) must not exceed VK Drafted ({vk_draft_alloc})"
        );
        assert!(
            vk_plain_graph <= vk_draft_graph,
            "{label}: VK Plain graph ({vk_plain_graph}) must not exceed VK Drafted graph ({vk_draft_graph})"
        );
        // Unfixed decode_rows=1 round_records=K/2 created 64–103 rounds/layer (>= 1.3–2.5 GiB of
        // round chunks alone). Closed-form R* saves >1 GiB on every small-expert MoE geometry.
        let unfixed_rounds = shape.experts.div_ceil(shape.selected.div_ceil(2));
        let saved_round_chunks = (unfixed_rounds.saturating_sub(vk_plain_rw)) * 2 * shape.layers as u64 * (256 << 10);
        assert!(
            saved_round_chunks > (1_u64 << 30),
            "{label}: expected >1 GiB chunked-graph savings, got {} MiB (rw={vk_plain_rw}, unfixed={unfixed_rounds})",
            saved_round_chunks >> 20,
        );
        assert!(
            vk_plain_alloc.saturating_sub(cu_plain_alloc) <= 768 << 20,
            "{label}: VK Plain vs CUDA Plain delta exceeded 768 MiB"
        );
    }

    // (b) Wide-expert MoE (`inkling-2-small`-scale large `record_bytes`):
    // R* stays small so W_min does not inflate 4–8x as a hardcoded `ceil(E/8)` cap would,
    // and unified (1 + is_unified = 2) picks strictly smaller-or-equal R* than discrete.
    let wide_shape = RoutedShape {
        layers: 48,
        experts: 128,
        selected: 8,
        hidden: 6144,
        intermediate: 4096,
    };
    let wide_def = routed_fixture_definition(wide_shape);
    let wide_manifest = gemma_moe_fixture_manifest(&wide_def);
    let wide_resident = ModelLoadPlan::derive(
        &wide_manifest,
        &wide_def,
        ComponentSelection { head: false, vision: false },
        crate::resident_layout(ExecutionPath::Native, seismic::BackendName::Vulkan),
        PlannedMethod::Plain,
        LIMITS,
    )
    .unwrap();
    let discrete_wide_sub = BankSubstrate::new(
        seismic::BackendName::Vulkan,
        seismic::NativeAllocations::EXACT,
        HostTier::Linked,
    )
    .with_graph_cost(VULKAN_CHUNKED);
    let unified_wide_sub = BankSubstrate::new(
        seismic::BackendName::Vulkan,
        seismic::NativeAllocations::EXACT,
        HostTier::Unified(Parking::AtBoundaries),
    )
    .with_graph_cost(VULKAN_CHUNKED);
    let discrete_wide = wide_resident
        .clone()
        .with_decode_rows(1)
        .with_expert_bank_at_floor(&wide_def, discrete_wide_sub)
        .unwrap();
    let discrete_wide_draft = wide_resident
        .clone()
        .with_decode_rows(8)
        .with_expert_bank_at_floor(&wide_def, discrete_wide_sub)
        .unwrap();
    let unified_wide = wide_resident
        .with_decode_rows(1)
        .with_expert_bank_at_floor(&wide_def, unified_wide_sub)
        .unwrap();
    let d_bank = discrete_wide.expert_bank().unwrap();
    let dd_bank = discrete_wide_draft.expert_bank().unwrap();
    let u_bank = unified_wide.expert_bank().unwrap();
    assert_eq!(d_bank.round_records(), dd_bank.round_records());
    // Hardcoded `ceil(128 / 8) = 16` would inflate W_min 4x over K/2 = 4 (~680 MiB discrete / ~1.36 GiB unified).
    // Closed-form R* keeps W_min compact (strictly < 16 on discrete and strictly smaller on unified).
    assert!(
        d_bank.round_records() < wide_shape.experts.div_ceil(8),
        "wide-expert discrete R* ({}) must stay strictly below hardcoded ceil(E/8) ({})",
        d_bank.round_records(),
        wide_shape.experts.div_ceil(8),
    );
    assert!(
        u_bank.round_records() <= d_bank.round_records(),
        "wide-expert unified R* ({}) must not exceed discrete R* ({})",
        u_bank.round_records(),
        d_bank.round_records(),
    );

    // (c) Non-chunked backend (`GraphCost::None`, `GraphCost::Pooled`) preserves decode_rows
    // sizing and enforces `widest.div_ceil(u8::MAX)` floor (so window_rounds <= 255).
    let huge_e = bank_of(&[4], 16, |_| 512, RecordForm::Gated);
    let (_, _, groups, layers) = huge_e.structured.clone().into_parts();
    for cost in [seismic::GraphCost::None, CUDA_POOLED] {
        let s_plain = conveyor::Structured::new(
            seismic::BackendName::Cuda,
            cost,
            1,
            HostTier::Linked,
            groups.clone(),
            layers.clone(),
            None,
            1,
        )
        .unwrap();
        let blocks = size_pool_blocks(s_plain.granules(), huge_e.allocations).unwrap();
        let plan_plain = ExpertBankPlan { structured: s_plain, blocks, ..huge_e.clone() };
        assert_eq!(plan_plain.round_records(), 512_u64.div_ceil(u64::from(u8::MAX)));
        assert!(plan_plain.window_rounds() <= u64::from(u8::MAX));

        let s_draft = conveyor::Structured::new(
            seismic::BackendName::Cuda,
            cost,
            1,
            HostTier::Linked,
            groups.clone(),
            layers.clone(),
            None,
            8,
        )
        .unwrap();
        let blocks = size_pool_blocks(s_draft.granules(), huge_e.allocations).unwrap();
        let plan_draft = ExpertBankPlan { structured: s_draft, blocks, ..huge_e.clone() };
        assert_eq!(plan_draft.round_records(), 4);
    }
}
