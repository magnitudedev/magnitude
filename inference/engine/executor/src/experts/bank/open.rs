use super::{ExpertBank, PoolConveyor, allocate_placed, homes, placed_words, slot_maps, write_blocks};
use crate::experts::conveyor::{Carrier, LentPool, Lending};
use crate::experts::source::{ExpertSource, Records};
use crate::experts::watcher::{Copier, Extents, Group, Layer, ListRecords, LoadWords, PlacedWords, Pool, Steps, StoredPart, StoredTensor, Watcher, WatcherParts};
use crate::experts::directory::{HostTier as TierStart, Placement};
use crate::experts::landing::{LandingList, TierTensor};
use crate::experts::map::{LandingMap, StampedMap};
use crate::experts::{ExchangeTable, Words};
use crate::planning::{BankAllocation, BankLayout, BankTier, ConveyorCarrier, ExpertBankPlan, Lender, PlacedAllocations, Placer, RecordTensors, StagingPool};
use magnitude_artifacts::gguf::GgufArtifact;
use seismic::{Device, SlabTensor, Tensor};
use std::sync::atomic::AtomicU64;
use std::sync::{Arc, Mutex};
use super::resize::{Commitment, HostTier, Stores};
use crate::storage_thread::StorageThread;
use crate::experts::site::site_lines;

/// A load's granule pools, each opened once for the load, each class at
/// its own granule (§4.7): its device store's state pool at the state's
/// granule (`StateStorePlan::granule`), which the target and head state
/// slabs claim from; where the load has a bank, one records pool per distinct
/// group granule (`ExpertBankPlan::granules`, 1 for uniform models) in the
/// bank's store, which its records and banked stored tables claim from; and
/// for a linked host tier, one records pool per distinct group granule in host
/// RAM (sized at host page granularity).
#[derive(Clone)]
pub struct LoadPools {
    pub state: seismic::Pool,
    pub recurrent: Option<seismic::Pool>,
    pub records: Option<Vec<seismic::Pool>>,
    pub host: Option<Vec<seismic::Pool>>,
    /// True when `state` / `recurrent` were opened via [`Self::open_sharded_at`]
    /// using growing `CommittedKind::StateTables` charges so `MeshStateStore`
    /// and `ShardedDrafterRuntime` can reuse them directly without opening
    /// duplicate pools.
    pub(crate) sharded_growing_state: bool,
}

impl LoadPools {
    /// The state pools as [`magnitude_state::StatePools`] for `StateStore::new`.
    pub fn state_pools(&self) -> magnitude_state::StatePools {
        magnitude_state::StatePools {
            history: self.state.clone(),
            recurrent: self.recurrent.clone(),
        }
    }

    /// The records pool holding banked stored tables (`ExpertBankPlan::table_pool`).
    pub fn table_pool(&self, plan: &ExpertBankPlan) -> Option<seismic::Pool> {
        self.records.as_ref().map(|pools| pools[plan.table_pool()].clone())
    }

    /// `execution`'s pools on `device`, charged to the pool entries of
    /// `ledgers`' stores (`DeviceLedgers::open_records_pools_at`).
    pub fn open(device: &Device, ledgers: &crate::memory::ledger::DeviceLedgers, execution: &crate::planning::ExecutionPlan) -> Result<Self, String> {
        Self::open_at(device, ledgers, None, execution).map_err(|error| error.to_string())
    }

    /// `execution`'s pools on `device`, claiming each pool's absent granule at
    /// `reading` (the load's reading when provided) before opening it.
    pub fn open_at(
        device: &Device,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        reading: Option<&crate::memory::ledger::DeviceReading>,
        execution: &crate::planning::ExecutionPlan,
    ) -> Result<Self, crate::memory::ledger::OpenPoolError> {
        let target_state = execution.resources().target_state();
        let (state, recurrent) = ledgers.open_state_pools_at(
            reading,
            device,
            seismic::Contract::DeviceOnly,
            target_state.granule,
            target_state.recurrent_granule,
        )?;
        let Some(plan) = execution.load().expert_bank() else {
            return Ok(Self { state, recurrent, records: None, host: None, sharded_growing_state: false });
        };
        let records = ledgers.open_records_pools_at(
            reading,
            device,
            plan.bank_contract(),
            plan.granules(),
        )?;
        let host = plan
            .tiered()
            .then(|| {
                ledgers.open_records_pools_at(
                    reading,
                    device,
                    plan.lent_contract(BankTier::Host),
                    plan.granules(),
                )
            })
            .transpose()?;
        Ok(Self { state, recurrent, records: Some(records), host, sharded_growing_state: false })
    }

    /// Open pools for a sharded multi-GPU rank (`ShardedMeshExecutor`):
    /// opens `state` and `recurrent` through `ledgers.growing_charges(...,
    /// CommittedKind::StateTables)` (shared directly by `MeshStateStore`,
    /// `ShardedDrafterRuntime`, and non-banked `StoredSlots::Whole` without
    /// opening duplicate `PoolClass::HistoryState` / `RecurrentState` pools)
    /// and opens banked `records` / `host` pools identically to [`Self::open_at`].
    pub fn open_sharded_at(
        device: &Device,
        ledgers: &crate::memory::ledger::DeviceLedgers,
        reading: Option<&crate::memory::ledger::DeviceReading>,
        execution: &crate::planning::ExecutionPlan,
    ) -> Result<Self, crate::memory::ledger::OpenPoolError> {
        use crate::memory::ledger::{CommittedKind, OpenPoolError};
        let target_state = execution.resources().target_state();
        let allocations = device.native_allocations();
        let state_charges = ledgers.growing_charges(device, CommittedKind::StateTables);
        let pool_charges = seismic::PoolCharges::one(&state_charges);
        let history_block = seismic::block_bytes(seismic::BlockSizing {
            granule: target_state.granule,
            allocations,
        })
        .map_err(|e| OpenPoolError::Internal(format!("size sharded KV pool block: {e:?}")))?;
        let state = seismic::Pool::open(
            &pool_charges,
            seismic::Contract::DeviceOnly,
            target_state.granule,
            history_block.bytes,
        )
        .map_err(|e| OpenPoolError::Internal(format!("open sharded KV pool: {e}")))?;
        let recurrent = match target_state.recurrent_granule {
            Some(rec_granule) => {
                let rec_block = seismic::block_bytes(seismic::BlockSizing {
                    granule: rec_granule,
                    allocations,
                })
                .map_err(|e| {
                    OpenPoolError::Internal(format!("size sharded recurrent pool block: {e:?}"))
                })?;
                Some(
                    seismic::Pool::open(
                        &pool_charges,
                        seismic::Contract::DeviceOnly,
                        rec_granule,
                        rec_block.bytes,
                    )
                    .map_err(|e| {
                        OpenPoolError::Internal(format!("open sharded recurrent pool: {e}"))
                    })?,
                )
            }
            None => None,
        };
        let Some(plan) = execution.load().expert_bank() else {
            return Ok(Self {
                state,
                recurrent,
                records: None,
                host: None,
                sharded_growing_state: true,
            });
        };
        let records = ledgers.open_records_pools_at(
            reading,
            device,
            plan.bank_contract(),
            plan.granules(),
        )?;
        let host = plan
            .tiered()
            .then(|| {
                ledgers.open_records_pools_at(
                    reading,
                    device,
                    plan.lent_contract(BankTier::Host),
                    plan.granules(),
                )
            })
            .transpose()?;
        Ok(Self {
            state,
            recurrent,
            records: Some(records),
            host,
            sharded_growing_state: true,
        })
    }
}

impl ExpertBank {
    /// Allocate `plan`'s bank on `device`, its records claimed from
    /// `pools` up to its committed slots, and start its watcher over the
    /// files `artifact` stores the expert stacks in; each streamed layer's
    /// admitted CPU site (`sites`) served by its host compute executor, its
    /// lines those the job stored (`cpu`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open(
        charges: &seismic::Charges,
        plan: &ExpertBankPlan,
        artifact: &GgufArtifact,
        draft: Option<&GgufArtifact>,
        sites: &[Option<crate::native::BankSite>],
        expert_output_norms: &[Option<Arc<[f32]>>],
        rounds: Option<&[seismic::NativeKernel<magnitude_kernels::routed_round::Entry>]>,
        lines: std::sync::Arc<[crate::assessment::BankLines]>,
        cpu: &crate::assessment::StoredCpuSite,
        pools: LoadPools,
        (changes, host_backing): (std::sync::Arc<crate::memory::ledger::Changes>, Option<crate::memory::ledger::Claim>),
    ) -> Result<Arc<Self>, crate::residency::WeightImportError> {
        Self::open_with_placement(
            charges,
            plan,
            artifact,
            draft,
            sites,
            expert_output_norms,
            rounds,
            lines,
            cpu,
            pools,
            (changes, host_backing),
            true,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_with_placement(
        charges: &seismic::Charges,
        plan: &ExpertBankPlan,
        artifact: &GgufArtifact,
        draft: Option<&GgufArtifact>,
        sites: &[Option<crate::native::BankSite>],
        expert_output_norms: &[Option<Arc<[f32]>>],
        rounds: Option<&[seismic::NativeKernel<magnitude_kernels::routed_round::Entry>]>,
        lines: std::sync::Arc<[crate::assessment::BankLines]>,
        cpu: &crate::assessment::StoredCpuSite,
        pools: LoadPools,
        (changes, host_backing): (std::sync::Arc<crate::memory::ledger::Changes>, Option<crate::memory::ledger::Claim>),
        place_process: bool,
        home_importer: Option<Arc<super::HomeImporter>>,
    ) -> Result<Arc<Self>, crate::residency::WeightImportError> {
        // A layer whose CPU site its qualification refused serves every miss
        // over the link: never silently, and with why.
        for (layer, reason) in plan.refused_sites() {
            tracing::warn!("streamed layer {layer}'s CPU site was refused, so it reads every miss over the link: {reason}");
        }
        let (served, awaiting) = sites.iter().flatten().fold((0, 0), |(served, awaiting), site| match site.admitted {
            Some(_) => (served + 1, awaiting),
            None => (served, awaiting + 1),
        });
        tracing::info!("{served} streamed layers' CPU sites admitted, {awaiting} awaiting their verdicts");
        use crate::residency::WeightImportError;
        let failed = |error: &dyn std::fmt::Display| format!("expert bank allocation failed: {error}");
        // Every allocation of the plan's layout but the records: words and
        // staging host-shared, each lender's lent records under its tier's
        // contract, the stacks' per-expert scales imported. The records are
        // their stores' regions, formed once the stores are.
        let planned = plan.layout()?;
        let allocated = planned.try_map(|allocation| {
            let held = |contract, tensor: Result<Tensor, seismic::TensorError>| {
                tensor.map(|tensor| (allocation.clone(), Some(tensor))).map_err(|error| WeightImportError::allocating(contract, &error))
            };
            match allocation {
                BankAllocation::Shared { element, extents } => held(seismic::Contract::Shared, Tensor::shared(charges, *element, extents)),
                BankAllocation::SharedRecords { element, extents, slot_bytes } => {
                    held(seismic::Contract::Shared, Tensor::shared_records(charges, *element, extents, *slot_bytes))
                }
                BankAllocation::Words { element, extents } => held(seismic::Contract::Words, Tensor::words(charges, *element, extents)),
                BankAllocation::Protocol { element, extents } => held(seismic::Contract::Words, Tensor::protocol_words(charges, *element, extents)),
                BankAllocation::Device { element, extents } => held(seismic::Contract::DeviceOnly, Tensor::zeros(charges, *element, extents)),
                BankAllocation::Lent { tier, element, extents, .. } => match plan.lent_contract(*tier) {
                    seismic::Contract::DeviceOnly => held(seismic::Contract::DeviceOnly, Tensor::zeros(charges, *element, extents)),
                    seismic::Contract::Upload => held(seismic::Contract::Upload, Tensor::upload(charges, *element, extents)),
                    contract => held(contract, Tensor::shared(charges, *element, extents)),
                },
                BankAllocation::Records { .. } => Ok((allocation.clone(), None)),
                BankAllocation::Imported(scale) => {
                    let probe_name = scale
                        .tensor
                        .as_deref()
                        .or(scale.row_tensor.as_deref())
                        .expect("WeightScalePlan carries at least one scale tensor");
                    let source = draft
                        .filter(|d| {
                            artifact.directory().tensor(probe_name).is_none()
                                && d.directory().tensor(probe_name).is_some()
                        })
                        .unwrap_or(artifact);
                    crate::residency::import_scale(charges, source, scale)
                        .map(|tensor| (allocation.clone(), Some(tensor)))
                }
            }
        })?;
        // Each lender's lent records, by the tier and group lending them.
        let lent = allocated
            .lent
            .iter()
            .map(|tensors| {
                let mut of = None;
                let tensors = tensors.as_ref().try_map(|_, (allocation, tensor)| {
                    let BankAllocation::Lent { tier, group, .. } = allocation else {
                        return Err("a lent allocation is not lent records".to_owned());
                    };
                    of = Some((*tier, *group));
                    tensor.clone().ok_or_else(|| "lent records allocate a tensor".to_owned())
                })?;
                Ok(((of.ok_or("lent records of no routed tensor")?), tensors))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let lent_of = |tier: BankTier, group: usize| lent.iter().find(|((of, at), _)| (*of, *at) == (tier, group)).map(|(_, tensors)| tensors);
        // Each tier's stores: a group's records a slab each of its own
        // granule pool, every expert of its layers (`ExpertBankPlan::records`,
        // `host_extent`), its leading records its lent ones.
        let stores = |tier: BankTier, pools: Vec<seismic::Pool>, blocks: &[seismic::BlockSize]| -> Result<Arc<Stores>, WeightImportError> {
            assert_eq!(pools.len(), blocks.len(), "invariant violated: records pools and blocks count mismatch");
            let groups = (0..plan.groups().len())
                .map(|group| {
                    let pool = &pools[plan.group_pool(group)];
                    let (extent, lent) = match tier {
                        BankTier::Bank => (plan.slab_records(group), plan.lent(group)),
                        BankTier::Host => (plan.host_extent(group), plan.host_lent(group)),
                    };
                    let record = &plan.groups()[group].record;
                    let (kinds, regions): (Vec<_>, Vec<_>) = plan.regions(group).into_iter().unzip();
                    let bytes = kinds
                        .iter()
                        .map(|&kind| record.get(kind).ok_or("a region of a tensor the record lacks")?.record_bytes())
                        .collect::<Result<Vec<_>, String>>()?;
                    let store = match lent {
                        0 => SlabTensor::in_pool(charges, pool, 1, extent, &regions),
                        _ => {
                            let tensors = lent_of(tier, group).ok_or("a group's lent records beside no lent allocation")?;
                            let views = kinds
                                .iter()
                                .map(|&kind| tensors.get(kind).cloned().ok_or("lent records of a tensor the record lacks"))
                                .collect::<Result<Vec<_>, _>>()?;
                            SlabTensor::in_pool_over(charges, pool, 1, extent, &regions, views)
                        }
                    };
                    let pool_contract = |t: BankTier| match t {
                        BankTier::Bank => plan.bank_contract(),
                        BankTier::Host => plan.lent_contract(t),
                    };
                    let store = store.map_err(|error| WeightImportError::allocating(pool_contract(tier), &error))?;
                    Ok((store, lent, bytes))
                })
                .collect::<Result<Vec<_>, WeightImportError>>()?;
            let paired = pools.into_iter().zip(blocks.iter().copied()).collect();
            Ok(Arc::new(Stores::new(paired, plan.group_pools().to_vec(), groups)))
        };
        let LoadPools { records, host: host_pools, .. } = pools;
        let bank_pools = records.expect("invariant violated: a banked load opens its records pools");
        let bank_stores = stores(BankTier::Bank, bank_pools, plan.blocks())?;
        let host_stores = match (plan.tiered(), host_pools) {
            (true, Some(pools)) => Some(stores(BankTier::Host, pools, plan.blocks())?),
            (false, None) => None,
            (tiered, _) => return Err(format!("a bank whose host tier is {tiered} opened with the other's pools").into()),
        };
        // Derived once here, so no resize derives them on the step's thread.
        let deriving = std::time::Instant::now();
        let counts = Arc::new(plan.counts()?);
        tracing::info!("derived the bank's counts up to {} slots in {:.1} ms", plan.ceiling, deriving.elapsed().as_secs_f64() * 1e3);
        // Each store's records at the load: the bank's at its planned slots,
        // a host tier's at no host slots (its backing to the plan's beside
        // the fill, `ExpertBank::back_host`), claimed lowest first, so each
        // group holds records 0 onward. The pool charges their granules,
        // so the claims are one change.
        let decode_stage_active = plan.decode_dma(charges.device().backend());
        let shared_tail_stage = if decode_stage_active {
            if let Some((stage_slots, slot_stride_bytes)) = plan.shared_decode_stage_spec() {
                let total_bytes = stage_slots
                    .checked_mul(slot_stride_bytes)
                    .ok_or("shared decode stage bytes overflow")?;
                assert_eq!(total_bytes % 4, 0, "invariant violated: shared decode stage bytes must be 4-byte aligned");
                // SAFETY: Every tail decode-stage slot is written by
                // `routed_stage_host` or `DecodeReactor` CE DMA before
                // `DecodeBack` reads it, and serialized across layers by the
                // compute stream + `land_gate`.
                let backing = unsafe { Tensor::uninitialized(charges, seismic::Element::u32(), &[total_bytes / 4]) }
                    .map_err(|error| WeightImportError::allocating(plan.bank_contract(), &error))?;
                Some((backing, slot_stride_bytes))
            } else {
                None
            }
        } else {
            None
        };
        // Hard load-phase invariant: streamed banks open strictly at
        // `plan.floor()` during `BankPhase::Loading` so elastic cache slots
        // can never allocate before `ExecutorDomain`, `bind_head`,
        // `measure_load`, and `warm_up` complete. Whole-resident banks open at
        // `plan.slots` (committed resident weights imported via `import_whole`).
        let initial_slots = if plan.whole() { plan.slots } else { plan.floor() };
        changes.change(|_| {
            (0..plan.groups().len()).try_for_each(|group| {
                let claimed = |tier: BankTier| {
                    let contract = match tier {
                        BankTier::Bank => plan.bank_contract(),
                        BankTier::Host => plan.lent_contract(tier),
                    };
                    move |error: seismic::TensorError| WeightImportError::allocating(contract, &error)
                };
                bank_stores.claim_to(group, counts.records_at(group, initial_slots)).map_err(claimed(BankTier::Bank))?;
                if let Some((ref backing, slot_stride_bytes)) = shared_tail_stage {
                    bank_stores
                        .alias_tail_stage(group, plan.records(group), plan.decode_stage_slots(group), backing, slot_stride_bytes)
                        .map_err(claimed(BankTier::Bank))?;
                }
                if let Some(host) = &host_stores {
                    host.claim_to(group, counts.host_records(group, 0)).map_err(claimed(BankTier::Host))?;
                }
                Ok::<_, WeightImportError>(())
            })
        })?;
        // The layout as kernels bind it: each records allocation its store's
        // region, through which every record held now or later is reached.
        let layout = allocated.try_map(|(allocation, tensor)| match (tensor, allocation) {
            (Some(tensor), _) => Ok(tensor.clone()),
            (None, BankAllocation::Records { tier, group, kind }) => {
                let stores = match tier {
                    BankTier::Bank => &bank_stores,
                    BankTier::Host => host_stores.as_ref().ok_or("host tier records beside no tier")?,
                };
                let region = plan.regions(*group).iter().position(|(of, _)| of == kind).ok_or("records of a tensor the group's regions lack")?;
                stores.region(*group, region).map_err(|error| failed(&error))
            }
            (None, _) => Err("an allocation allocated no tensor".to_owned()),
        })?;
        // Each list copy's blocks, its grid's first word (`routed_list_grid`
        // writes the rest): a list's whole grid, until a tier copy's over the
        // link are measured (`Self::tier_copy_blocks`).
        for grid in [&layout.load.tier_grid, &layout.load.seed_grid] {
            write_blocks(grid, magnitude_kernels::LIST_BLOCKS)
                .map_err(|error| WeightImportError::allocating(seismic::Contract::DeviceOnly, &error))?;
        }
        for (w, tensor) in layout.load.window.iter().enumerate() {
            let word = i32::try_from(w).map_err(|_| "window index exceeds i32")?.to_le_bytes();
            tensor
                .clone()
                .write_from_host(&word)
                .map_err(|error| WeightImportError::allocating(seismic::Contract::DeviceOnly, &error))?;
        }
        let (staging_pools, pool_of) = plan.staging_pools();
        let staging_views = if plan.placer() == Placer::Bank {
            let count = plan.unified_staging_records_with_paths(plan.paths);
            staging_pools
                .iter()
                .map(|pool| {
                    let slot_bytes = plan.unified_staging_slot_bytes(pool.kind)?;
                    layout
                        .staging
                        .get(pool.kind)
                        .ok_or("a staging pool of a tensor the record lacks")?
                        .carried_records(pool.source, &[count, pool.matrix[0], pool.matrix[1]], slot_bytes)
                        .map_err(|error| format!("staging view failed: {error}"))
                })
                .collect::<Result<Vec<_>, String>>()?
        } else {
            Vec::new()
        };
        let conveyor = plan.conveyor();
        // Each pool's conveyor: its view of the lender's lent records as the
        // conveyor's layout lays it there, plainly: the one store's on
        // unified memory, the host tier's beside a discrete device
        // (`ConveyorCarrier`).
        let carriers = match conveyor.carrier {
            ConveyorCarrier::Bank(lender) => lent_of(BankTier::Bank, lender.group),
            ConveyorCarrier::HostTier(lender) => lent_of(BankTier::Host, lender.group),
        }
        .ok_or("a conveyor beside no lent records")?;
        let conveyors = staging_pools
            .iter()
            .zip(&conveyor.conveyor.offsets)
            .map(|(pool, &offset)| {
                let view = carriers
                    .get(plan.form().carrier(pool.kind))
                    .ok_or("a staging pool of a tensor the records lack")?
                    .carried_region(pool.source, &[conveyor.conveyor.records, pool.matrix[0], pool.matrix[1]], offset)
                    .map_err(|error| format!("conveyor view failed: {error}"))?;
                Ok(PoolConveyor { conveyor: view })
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Each scratch form's view of the lender's lent bank records as the
        // scratch's layout lays it there, and each layer's view of its form
        // (`ExpertBankPlan::scratch`).
        let scratch_plan = plan.scratch();
        let lender = lent_of(BankTier::Bank, scratch_plan.lender.group).ok_or("a scratch beside no lent bank records")?;
        // On discrete CUDA (`tier_copy_dma`), `NativeQueue::Fill` writes
        // GPU-converted prefill experts into dynamic `ScratchRing` slots while
        // `NativeQueue::Compute` concurrently reads disjoint `ScratchRing`
        // (layer L-1) and `Bank` slots from the same lent `Allocation`.
        // Cross-queue ordering is enforced strictly by the generation protocol
        // (`PrefillReady.syncs` fences + `ScratchRing` slot leases +
        // `PassReaderEvent::Complete`), so opt out of coarse per-allocation
        // `queue_order` serialization between `Fill` and `Compute`.
        if plan.tier_copy_dma() && charges.device().backend().supports_async_tier_dma() && !plan.whole() {
            for (_, tensor) in lender.iter() {
                tensor.order_by_protocol();
            }
        }
        let forms = plan.layer_scratch_forms();
        let scratch = plan
            .layers()
            .iter()
            .zip(&forms)
            .enumerate()
            .map(|(index, (_, forms))| {
                let binding = plan.binding(index)?;
                let layer_window = plan.layer_window(index);
                binding.record.try_map(|kind, tensor| {
                    let form = *forms.get(kind).ok_or("a scratch form of a tensor the record lacks")?;
                    lender
                        .get(kind)
                        .ok_or("scratch of a tensor the lender lacks")?
                        .carried_region(tensor.resident, &[layer_window, tensor.matrix[0], tensor.matrix[1]], scratch_plan.layout.offsets[form])
                        .map_err(|error| format!("scratch view failed: {error}"))
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Small fixed-lifetime `BankLayout`-budgeted VRAM raw staging for
        // discrete CUDA CE DMA H2D -> VRAM-local `routed_round`: slice
        // `CONVERTER_SLOTS` (= 2) physically disjoint `[stage_records, ...]`
        // halves from `layout.vram_stage` (separate `Allocation` from
        // `lender`'s `ScratchRing`, sized to the H2D link plateau within one
        // settled expert slot's VRAM budget).
        let vram_stage: Option<(u64, Vec<[Tensor; 2]>)> = match (&layout.vram_stage, plan.vram_stage_half_bytes()?) {
            (Some(stage_bufs), Some((stage_records, halves))) => {
                let mut views: Vec<[Tensor; 2]> = Vec::with_capacity(staging_pools.len());
                let mut total_stage_bytes = 0u64;
                for (_, buf) in stage_bufs.iter() {
                    total_stage_bytes = total_stage_bytes.saturating_add(buf.byte_len());
                }
                for pool in &staging_pools {
                    let kind = plan.form().carrier(pool.kind);
                    let buf = stage_bufs
                        .get(kind)
                        .ok_or("vram stage buffer missing for carrier")?;
                    let half = *halves
                        .get(kind)
                        .ok_or("vram stage half bytes missing for carrier")?;
                    let (_, align) = seismic::Tensor::canonical_layout(
                        pool.source,
                        &[stage_records, pool.matrix[0], pool.matrix[1]],
                    )
                    .map_err(|error| format!("vram stage layout: {error}"))?;
                    let off0 = 0u64;
                    let off1 = half.next_multiple_of(align.max(1));
                    let v0 = buf
                        .carried_region(pool.source, &[stage_records, pool.matrix[0], pool.matrix[1]], off0)
                        .map_err(|error| format!("vram stage slot 0 view failed: {error}"))?;
                    let v1 = buf
                        .carried_region(pool.source, &[stage_records, pool.matrix[0], pool.matrix[1]], off1)
                        .map_err(|error| format!("vram stage slot 1 view failed: {error}"))?;
                    views.push([v0, v1]);
                }
                tracing::info!(
                    stage_records,
                    round_records = plan.round_records(),
                    total_stage_bytes,
                    pools = views.len(),
                    window_slots = plan.window_slots(),
                    "bound BankLayout VRAM raw stage for CE DMA H2D"
                );
                Some((stage_records, views))
            }
            _ => {
                if let Some(rates) = plan.prefill_stage {
                    tracing::info!(
                        slots = plan.slots,
                        ceiling = plan.ceiling,
                        whole = plan.whole(),
                        resident = plan.resident,
                        may_hold_homes = plan.may_hold_homes(),
                        host_slots = plan.host_slots,
                        h2d_gb_s = format_args!("{:.2}", 1e-9 / rates.h2d.seconds_per_byte().max(1e-18)),
                        sm_pull_gb_s = format_args!("{:.2}", 1e-9 / rates.sm_pull.seconds_per_byte().max(1e-18)),
                        vram_gb_s = format_args!("{:.1}", 1e-9 / rates.vram.seconds_per_byte().max(1e-18)),
                        "BankLayout VRAM raw stage not admitted: using 0 B SM-pull fallback"
                    );
                }
                None
            }
        };
        let homes = plan.may_hold_homes().then(|| homes(plan, &layout)).transpose()?;
        let slot_maps = slot_maps(plan, &layout)?;
        let layer_residents = layout
            .layers
            .iter()
            .map(|layer| {
                let whole = magnitude_kernels::constants::POLICY_WHOLE;
                layer
                    .policy
                    .slice_leading(whole, whole + 1)
                    .map_err(|error| format!("a layer's resident policy view failed: {error}"))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mirror = (charges.device().backend() == seismic::BackendName::Cuda && plan.tiered())
            .then(|| crate::experts::mirror::DeviceTableMirror::open(charges, plan, &layout))
            .transpose()?;
        let floor = allocate_placed(charges, plan, std::num::NonZeroU64::MIN)
            .map_err(|error| crate::residency::WeightImportError::of_allocation(seismic::Contract::Words, error))?;
        // The slots the bank and its host tier commit, which the watcher's telemetry reads.
        let slots = Arc::new(AtomicU64::new(initial_slots));
        let host_slots = Arc::new(AtomicU64::new(0));
        let landed = match plan.placer() {
            Placer::Tier => Some(host_stores.as_ref().ok_or("a bank the device places beside no host tier")?),
            Placer::Bank => plan.mapped_bank.then_some(&bank_stores),
        };
        let (watcher, lines, scratch_tables, transport) = watch(
            charges,
            plan,
            artifact,
            draft,
            &layout,
            (&bank_stores, landed),
            &slot_maps,
            &floor,
            &pool_of,
            &conveyors,
            &scratch,
            vram_stage.as_ref().map(|(r, v)| (*r, v.as_slice())),
            sites,
            expert_output_norms,
            rounds,
            lines,
            cpu,
            slots.clone(),
            host_slots.clone(),
            mirror.clone(),
            place_process,
        )?;
        let host_stores_direct = host_stores.clone();
        let host = host_stores
            .map(|stores| {
                let ceiling = plan.host_ceiling().ok_or("a host tier's records beside a plan without one")?;
                Ok::<_, String>(Mutex::new(HostTier {
                    stores,
                    commitment: Commitment::new(host_slots),
                    ceiling,
                    thread: StorageThread::start("expert-bank-host-tier")?,
                    last_resize: None,
                }))
            })
            .transpose()?;
        let decode_reactor = transport
            .has_decode_dma()
            .then(|| super::DecodeReactor::start(&charges.device(), transport.clone()))
            .transpose()?;
        debug_assert_eq!(decode_reactor.is_some(), plan.decode_dma(charges.device().backend()));
        let bank = Self {
            layout,
            floor,
            held: Mutex::new(None),
            device: charges.device(),
            pool_of,
            staging_views,
            conveyors,
            scratch,
            homes,
            #[cfg(test)]
            resident_decodes: std::sync::atomic::AtomicU64::new(0),
            stores: bank_stores,
            host_stores: host_stores_direct,
            host,
            host_backing_started: std::sync::atomic::AtomicBool::new(false),
            shared_host_ranks: std::sync::atomic::AtomicUsize::new(1),
            slot_maps,
            layer_residents,
            watcher,
            lines,
            scratch_tables,
            commitment: Mutex::new(Commitment::new(slots)),
            least_slots: std::sync::atomic::AtomicU64::new(plan.planned_slots),
            last_resize: Mutex::new(None),
            resize_thread: StorageThread::start("expert-bank-resize")?,
            rises: Arc::new(Mutex::new(())),
            plan: plan.clone(),
            counts,
            cache: Arc::new(super::cache::BankCache::new(changes)),
            transport,
            decode_reactor,
            mirror,
            home_importer,
            overflow_reclaimer: Mutex::new(None),
            phase: std::sync::atomic::AtomicU8::new(super::PHASE_LOADING),
        };
        let bank = Arc::new(bank);
        if let Some(reactor) = &bank.decode_reactor {
            reactor.attach_bank(Arc::downgrade(&bank));
        }
        bank.cache.set_reclaimer(BankTier::Bank, super::resize::BankReclaimer::new(&bank, BankTier::Bank));
        if bank.host.is_some() {
            bank.cache.set_reclaimer(BankTier::Host, super::resize::BankReclaimer::new(&bank, BankTier::Host));
        }
        // Register any pre-claimed host-tier backing now (`ResidencyStore::new`
        // and legacy paths). When deferred (`host_backing.is_none()`),
        // `ServedBank::begin_host_backing()` is the single owner that claims,
        // opens, and backs host-tier slots AFTER `bind_head()` releases
        // `head_upload_peak_bytes`.
        if host_backing.is_some() {
            bank.cache.open_host(plan.host_slots, host_backing);
        }
        Ok(bank)
    }
}

/// Start the watcher over the bank's words, those of an empty bank (every
/// map entry unmapped, every other word 0) or, of a whole one, each map
/// naming its layer's home records, and the files its experts are stored
/// in, beside an empty host tier where the bank has one, and the host
/// compute executor serving its landings and its CPU site: each sited
/// layer's CPU lines as `cpu` holds them into `lines` ([`site_lines`]); its
/// telemetry reads the bank's committed `slots` (`Commitment::slots`). The
/// bank's stores, which promotions copy into, and those the host lands
/// into (the host tier's, or where the host places the bank's own).
#[allow(clippy::too_many_arguments)]
fn watch(
    charges: &seismic::Charges,
    plan: &ExpertBankPlan,
    artifact: &GgufArtifact,
    draft: Option<&GgufArtifact>,
    layout: &BankLayout<Tensor>,
    (bank, landed): (&Arc<Stores>, Option<&Arc<Stores>>),
    slot_maps: &[Tensor],
    floor: &PlacedAllocations<Tensor>,
    pool_of: &[RecordTensors<usize>],
    conveyors: &[PoolConveyor],
    scratch: &[RecordTensors<Tensor>],
    vram_stage: Option<(u64, &[[Tensor; 2]])>,
    sites: &[Option<crate::native::BankSite>],
    expert_output_norms: &[Option<Arc<[f32]>>],
    rounds: Option<&[seismic::NativeKernel<magnitude_kernels::routed_round::Entry>]>,
    lines: std::sync::Arc<[crate::assessment::BankLines]>,
    cpu: &crate::assessment::StoredCpuSite,
    slots: Arc<AtomicU64>,
    host_slots: Arc<AtomicU64>,
    mirror: Option<Arc<crate::experts::mirror::DeviceTableMirror>>,
    place_process: bool,
) -> Result<
    (
        Watcher,
        std::sync::Arc<[crate::assessment::BankLines]>,
        Vec<ExchangeTable>,
        Arc<crate::experts::transport::ExpertTransport>,
    ),
    crate::residency::WeightImportError,
> {
    let words = |tensor: &Tensor, initial| Words::new(tensor.clone(), tensor.byte_len() / 4, initial);
    let binding = plan.binding(0)?;
    // The steps the watcher serves, under whose lock the host writes every
    // map entry (`experts::map`).
    let steps = Arc::new(Steps::new(
        plan.flights,
        plan.group_steps(),
        crate::experts::exchange::Pulse::of(layout.load.resident.device().backend()),
    ));
    // The floor's placed words, which the bank holds until a group holds
    // more places.
    let PlacedWords { flags, layers: group_reads } = placed_words(plan, floor)?;
    // Each group's tier tensors, which landings convert its stored experts
    // into: each routed tensor's records the landed stores hold at the load
    // (a growth's views replace them, `watcher::Join`; a shrink evicts
    // them, `Shared::shrink`).
    let tiers = landed
        .map(|landed| {
            plan.groups()
                .iter()
                .zip(landed.records()?)
                .map(|(planned, views)| {
                    planned
                        .record
                        .iter()
                        .zip(views)
                        .map(|((_, record), records)| TierTensor::new(records, record.source, record.resident, record.matrix, record.stored_bytes()?))
                        .collect::<Result<Vec<_>, String>>()
                })
                .collect::<Result<Vec<_>, String>>()
        })
        .transpose()?;
    // The host compute executor's threads, sized once for the load: the
    // executor lands every file miss into the tier and serves every sited
    // layer's CPU misses.
    let device = layout.load.resident.device();
    // A decode request reads at most a row's selected experts of one layer,
    // each a record stored as its routed tensors' ranges: the read engine
    // reads the files for it.
    let urgent = plan.urgent()?;
    let read_cores = seismic_io::read_cores(artifact.sources().map(|source| &**source), &urgent)
        .map_err(|error| format!("the read engine's cores: {error}"))?;
    let machine = super::Machine::discover(&device, read_cores)?;
    let (site_layers, lines, threads) = site_lines(plan, layout, tiers.as_deref(), sites, expert_output_norms, lines, &machine, cpu, steps.pulse())?;
    let mut files = Vec::<std::path::PathBuf>::new();
    let mut watched = Vec::with_capacity(layout.layers.len());
    let mut bank_maps = Vec::new();
    let mut landing_maps = Vec::new();
    let stacks = plan.stored_stacks(artifact, draft)?;
    let mut stack_stored: Vec<Arc<[StoredTensor]>> = Vec::with_capacity(stacks.len());
    let mut map_views = Vec::with_capacity(stacks.len());
    for (stack_id, stored_stack) in stacks.iter().enumerate() {
        let rep = plan.stack_representative(stack_id);
        let group = plan.layers()[rep].group;
        let stored = plan.groups()[group]
            .record
            .iter()
            .zip(stored_stack.iter())
            .zip(pool_of[rep].iter())
            .map(|(((_, _), (_, stack)), (_, &pool))| {
                let parts = stack
                    .parts
                    .iter()
                    .map(|part| {
                        let file = match files.iter().position(|path| *path == part.path) {
                            Some(file) => file,
                            None => {
                                files.push(part.path.clone());
                                files.len() - 1
                            }
                        };
                        StoredPart { file, base: part.offset + part.first, pitch: part.pitch, bytes: part.bytes }
                    })
                    .collect();
                Ok::<_, String>(StoredTensor { parts, pool })
            })
            .collect::<Result<Vec<_>, _>>()?;
        stack_stored.push(stored.into());
        // Every entry unmapped, its one writer the bank's records beside a
        // host tier (`experts::records`), where the host places the one
        // store's host records through their landing map
        // (`experts::host_records`), each the one writer of its tier map.
        // Keyed by physical stack so visits sharing a stack share one map.
        let map = match &mirror {
            Some(m) => StampedMap::new_mirrored(
                words(&slot_maps[rep], 0)?,
                crate::experts::mirror::MapMirror::new(m.clone(), group, plan.home(rep)),
                rep,
            ),
            None => StampedMap::new(words(&slot_maps[rep], 0)?),
        };
        let view = map.view().clone();
        let landing = match plan.placer() {
            Placer::Tier => {
                bank_maps.push(map);
                let tier = layout.layers[rep].tier.as_ref().ok_or("a layer beside a host tier has no tier map")?;
                // `tier` is mutated mid-step by `HostRecords` park reclamation
                // (`take_victim` / `release`), so GPU resolves read the live
                // host-shared table directly on VRAM misses (zero PCIe traffic
                // on VRAM hits, zero stale-mirror corruption).
                LandingMap::tier(words(tier, -1)?, steps.clone())
            }
            Placer::Bank => LandingMap::Bank { map: Arc::new(map), steps: steps.clone() },
        };
        landing_maps.push(landing);
        map_views.push(view);
    }
    let scratch_forms = plan.layer_scratch_forms();
    // Where the host addresses the scratch (the one store's on unified
    // memory, beside the conveyor), its slots carry experts too.
    let addressed = matches!(plan.conveyor().carrier, ConveyorCarrier::Bank(_));
    for (index, layer) in layout.layers.iter().enumerate() {
        let group = plan.layers()[index].group;
        let stack = plan.stack_of(index);
        let stored = stack_stored[stack].clone();
        let experts = plan.layers()[index].experts;
        let layer_window = plan.layer_window(index);
        let slots = addressed
            .then(|| {
                plan.groups()[group]
                    .record
                    .iter()
                    .map(|(kind, _)| {
                        let view = scratch[index].get(kind).ok_or("a scratch view of a tensor the record lacks")?;
                        Records::rows(view, view.byte_len() / layer_window, layer_window).map_err(|error| format!("the scratch: {error}"))
                    })
                    .collect::<Result<Vec<_>, String>>()
            })
            .transpose()?
            // A layer whose stored expert outgrows its slot lends none.
            .filter(|slots: &Vec<Records>| stored.iter().zip(slots).all(|(stored, records)| stored.bytes() <= records.bytes()));
        let scratch_form = scratch_forms[index].iter().map(|(_, &form)| form).collect();
        // A round converts conveyor records, or the scratch slots the
        // layer's experts were read into where the host addresses the
        // scratch, into the scratch slot of each expert.
        let lent = if slots.is_some() { layer_window } else { 0 };
        let bounds = crate::experts::ListBounds { from: plan.binding(index)?.conveyor, to: layer_window, lent };
        let rounds = layer.rounds.iter().map(|list| Ok(LandingList::new(words(list, 0)?, bounds))).collect::<Result<Vec<_>, String>>()?;
        let windows = layer
            .windows
            .iter()
            .enumerate()
            .map(|(w, table)| words(table, if w == 0 { -2 } else { -1 }))
            .collect::<Result<Vec<_>, String>>()?;
        watched.push(Layer {
            group,
            stack,
            next_visit: plan.next_visit_of(index),
            draft: plan.layers()[index].is_draft(),
            direct_tier: plan.direct_tier_for_group(group),
            experts: usize::try_from(experts).map_err(|_| "experts exceed the host")?,
            layer_window: usize::try_from(layer_window).map_err(|_| "layer window exceeds the host")?,
            map: map_views[stack].clone(),
            file: ExchangeTable::new(layer.file.clone(), plan.binding(index)?.words.file(), steps.pulse())?,
            scratch: ExchangeTable::new(layer.scratch.clone(), plan.binding(index)?.words.scratch(), steps.pulse())?,
            routing: words(&layer.routing, 0)?,
            keys: words(&layer.keys, 0)?,
            front: words(&layer.front, 0)?,
            policy: words(&layer.policy, 0)?,
            site: site_layers.iter().find(|site| site.layer() == index).map(|site| site.slots().clone()),
            stored,
            slots,
            scratch_tensors: plan.tier_copy_dma().then(|| {
                scratch[index].iter().map(|(_, tensor)| tensor.clone()).collect()
            }),
            scratch_form,
            landing: match plan.placer() {
                Placer::Tier => None,
                Placer::Bank => {
                    let binding = plan.binding(index)?;
                    let bounds = crate::experts::ListBounds { from: binding.staging, to: binding.records, lent: 0 };
                    Some(Arc::new(LandingList::new(words(&layer.landing, 0)?, bounds)))
                }
            },
            rounds,
            lists: {
                let binding = plan.binding(index)?;
                ListRecords { bank: binding.records, tier: binding.tier }
            },
            tiered: words(&layer.tiered, 0)?,
            seeds: words(&layer.seeds, 0)?,
            windows,
        });
    }
    // A staging or conveyor record is one contiguous range of its pool's,
    // one after another (a conveyor's in the lender's lent records), which
    // reads land in in place. All staging pools of the same routed tensor
    // share one unified byte-typed backing buffer (`layout.staging`).
    let (staging_pools, _) = plan.staging_pools();
    let pool_records = |pool: &StagingPool, name: &str, tensor: &Tensor, record_bytes: u64, records| {
        Records::rows(tensor, record_bytes, records)
            .map_err(|error| format!("the {} {name}: {error}", pool.source.name()))
    };
    let staging_count = plan.unified_staging_records_with_paths(plan.paths);
    let unified_staging = layout.staging.as_ref().try_map(|kind, tensor| {
        let slot_bytes = plan.unified_staging_slot_bytes(kind)?;
        Records::rows(tensor, slot_bytes, staging_count)
            .map_err(|error| format!("the {kind:?} unified staging: {error}"))
    })?;
    let pools = staging_pools
        .iter()
        .map(|pool| {
            let staging = unified_staging
                .get(pool.kind)
                .ok_or("a staging pool of a tensor the record lacks")?
                .clone();
            Ok(Pool { staging })
        })
        .collect::<Result<Vec<_>, String>>()?;
    // What carries the conveyor's experts: the records its lender lends it,
    // each pool's conveyor where it lies in them, which reads land in in
    // place.
    let conveyor = plan.conveyor();
    let scratch_plan = plan.scratch();
    let lending = |lender: &Lender| {
        let lent = &plan.groups()[lender.group].record;
        let scratch_pools = if plan.placer() == Placer::Bank {
            let mut seen = Vec::new();
            let mut pools = Vec::new();
            for (index, forms) in scratch_forms.iter().enumerate() {
                let layer_window = plan.layer_window(index);
                for (kind, _) in plan.groups()[lender.group].record.iter() {
                    let Some(&form) = forms.get(kind) else { continue };
                    let key = (kind, form);
                    if seen.contains(&key) {
                        continue;
                    }
                    seen.push(key);
                    let view = scratch[index].get(kind).ok_or("a scratch view of a tensor the record lacks")?;
                    let slot_bytes = view.byte_len() / layer_window;
                    let record = lent
                        .get(kind)
                        .ok_or("scratch of a tensor the lender's records lack")?
                        .record_bytes()?;
                    let offset = scratch_plan.layout.offsets[form];
                    pools.push(LentPool { record, offset, conveyor: slot_bytes });
                }
            }
            pools
        } else {
            Vec::new()
        };
        Ok::<_, String>(Lending {
            group: lender.group,
            pools: staging_pools
                .iter()
                .zip(&conveyor.conveyor.offsets)
                .map(|(pool, &offset)| {
                    Ok(LentPool {
                        record: lent
                            .get(plan.form().carrier(pool.kind))
                            .ok_or("a staging pool of a tensor the lender's records lack")?
                            .record_bytes()?,
                        offset,
                        conveyor: pool.record_bytes()?,
                    })
                })
                .collect::<Result<_, String>>()?,
            scratch: scratch_pools,
            seeded_from: (plan.placer() == Placer::Bank)
                .then(|| usize::try_from(plan.seeded_from(lender.group)).map_err(|_| "seeded_from exceeds the host".to_owned()))
                .transpose()?,
        })
    };
    let carrier = Carrier {
        records: usize::try_from(conveyor.conveyor.records).map_err(|_| "conveyor records exceed the host")?,
        slots: if addressed {
            usize::try_from(plan.window_slots()).map_err(|_| "scratch slots exceed the host")?
        } else {
            0
        },
        lending: lending(&conveyor.carrier.lender())?,
        pools: staging_pools
            .iter()
            .zip(conveyors)
            .map(|(pool, view)| pool_records(pool, "conveyor", &view.conveyor, pool.record_bytes()?, conveyor.conveyor.records))
            .collect::<Result<Vec<_>, String>>()?,
    };
    // The records the host lands into: a host tier's, each group's at its
    // floor (backed to the plan's size beside the load), or where the host
    // places, the bank's own.
    let host = {
        let landed_stores = landed.unwrap_or(bank);
        let records = (0..plan.groups().len())
            .map(|group| u32::try_from(landed_stores.present(group)).map_err(|_| "host records exceed u32".to_owned()))
            .collect::<Result<Vec<_>, String>>()?;
        let lender = conveyor.carrier.lender();
        let lent = (0..records.len())
            .map(|group| match group == lender.group {
                true => u32::try_from(lender.records).map_err(|_| "lent records exceed u32".to_owned()),
                false => Ok(0),
            })
            .collect::<Result<Vec<_>, String>>()?;
        // Beside a host tier the bank's records write its maps, and the
        // scratch lies in the lender's bank records, lent to a prompt group
        // beside the conveyor's tier records; on the one store its lent
        // records are both's.
        let placement = match plan.placer() {
            Placer::Tier => {
                let lender = plan.scratch().lender;
                let lent = usize::try_from(lender.records).map_err(|_| "lent records exceed the host")?;
                // Reserve a dedicated even/odd double-buffered DMA staging ring
                // on every partial discrete-GPU group, sized for the active
                // lookahead window (`HINT_LEADS + 1` simultaneous layers:
                // executing layer `l` plus lookahead layers `l+1..=l+HINT_LEADS`)
                // at verify burst width (`VERIFY_ROWS`) scaled by the group's
                // actual VRAM miss fraction, bounded to a small share of
                // available records so permanent residency is preserved.
                // Also reserve a disjoint per-group M7 on-demand decode DMA
                // landing slice (`lent + stage_slots .. lent + stage_slots + dma_slots`)
                // on CUDA partial banks so `DecodeFront -> DMA -> DecodeBack`
                // lands unpredicted misses at full PCIe line rate with zero
                // residency-lock contention.
                let k = plan.selected() as usize;
                let decode_rows = usize::try_from(plan.decode_rows()).map_err(|_| "decode rows exceed the host")?;
                let lookahead_layers = crate::experts::DECODE_LOOKAHEAD_LAYERS;
                let mut stage_slots = Vec::with_capacity(plan.groups().len());
                for group in 0..plan.groups().len() {
                    let is_draft_group = plan.groups()[group]
                        .layers
                        .iter()
                        .all(|&layer| plan.layers()[layer].is_draft());
                    if plan.whole() || is_draft_group {
                        stage_slots.push(0);
                        continue;
                    }
                    let present = bank.present(group) as usize;
                    let start = if group == lender.group { lent } else { 0 };
                    let group_layers = plan.groups()[group].layers.len();
                    let total_experts = plan.group_experts(group) as usize;
                    let floor_slots = usize::try_from(plan.least_records(group))
                        .map_err(|_| "floor records exceed the host")?;
                    let stage = stage_slot_count(
                        present,
                        start,
                        group_layers,
                        total_experts,
                        k,
                        decode_rows,
                        lookahead_layers,
                        floor_slots,
                    );
                    stage_slots.push(stage);
                }
                Placement::Tier { bank_maps, tier_maps: landing_maps, lent: (lender.group, lent), stage_slots }
            }
            Placer::Bank => Placement::Bank { landing_maps },
        };
        let global_reserve = usize::try_from(plan.tier_reserve()).map_err(|_| "the tier's reserve exceeds the host")?;
        let selected = usize::try_from(plan.selected()).map_err(|_| "selected experts exceed host")?;
        let reserve = group_tier_reserve(global_reserve, plan.groups().len(), selected);
        TierStart { records, lent, reserve, placement }
    };
    // Single hardware transfer queue shared across `Copies` (`LinkMover` +
    // `Scratch`) and `DecodeDmaState` (`land_decode_misses`) via one `IoPlane`.
    let shared_transfer = match plan.placer() {
        Placer::Tier => Some(
            seismic::Transfer::new(&device)
                .map_err(|error| format!("the device's transfers: {error}"))?,
        ),
        Placer::Bank => None,
    };
    // Single owner `ExpertTransport` shared across `LinkMover` (`Copies`),
    // `Scratch` (prefill DMA plans), and `ExpertBank` (M7 decode DMA + prefill DMA).
    let decode_dma = if plan.decode_dma(charges.device().backend()) {
        // Dedicated high-priority CUDA Copy stream & lock for latency-critical
        // `DecodeReactor` demand H2D + `signal_decode_gate`, isolated from
        // background `LinkMover` `Promote`/`Stage` traffic on `shared_transfer`.
        let transfer = seismic::Transfer::new_high_priority(&device)
            .map_err(|error| format!("the device's demand transfers: {error}"))?;
        let words_count = magnitude_kernels::constants::SOURCE_ROWS
            * magnitude_kernels::constants::VERIFY_ROWS
            * plan.selected();
        let ready_words_count = magnitude_kernels::constants::READY_RING_WORDS;
        let alloc_words = |count: u64| -> Result<(Tensor, Words), crate::residency::WeightImportError> {
            let tensor = Tensor::words(charges, seismic::Element::i32(), &[count]).map_err(|error| {
                crate::residency::WeightImportError::of_allocation(
                    seismic::Contract::Words,
                    crate::resources::AllocationError::Tensor(error),
                )
            })?;
            let words = Words::new(tensor.clone(), count, 0)?;
            Ok((tensor, words))
        };
        // Size source-table ring slots from model/plan geometry:
        // `max_in_flight_flights * streamed_layers`, bounded by
        // `MAX_HOST_GATED_DECODE_SLOTS` (64; `DirectBatch::replay` drains
        // `HostGatedFlightGuard` via pooled `cuEventQuery`).
        let source_slot_count =
            crate::experts::transport::decode_source_slots_for(watched.len(), plan.flights.groups());
        let front_sources_dev_pool = Tensor::zeros(
            charges,
            seismic::Element::i32(),
            &[(source_slot_count as u64) * words_count],
        )
        .map_err(|error| {
            crate::residency::WeightImportError::of_allocation(
                seismic::Contract::DeviceOnly,
                crate::resources::AllocationError::Tensor(error),
            )
        })?;
        let back_sources_dev_pool = Tensor::zeros(
            charges,
            seismic::Element::i32(),
            &[(source_slot_count as u64) * words_count],
        )
        .map_err(|error| {
            crate::residency::WeightImportError::of_allocation(
                seismic::Contract::DeviceOnly,
                crate::resources::AllocationError::Tensor(error),
            )
        })?;
        let file_sources_dev_pool = Tensor::zeros(
            charges,
            seismic::Element::i32(),
            &[(source_slot_count as u64) * words_count],
        )
        .map_err(|error| {
            crate::residency::WeightImportError::of_allocation(
                seismic::Contract::DeviceOnly,
                crate::resources::AllocationError::Tensor(error),
            )
        })?;
        let mut source_slots = Vec::with_capacity(source_slot_count);
        for slot_i in 0..source_slot_count {
            let (front_sources, front_sources_words) = alloc_words(words_count)?;
            let (back_sources, back_sources_words) = alloc_words(words_count)?;
            let (file_sources, file_sources_words) = alloc_words(words_count)?;
            let start = (slot_i as u64) * words_count;
            let front_sources_dev = front_sources_dev_pool
                .slice_leading(start, start + words_count)
                .map_err(|error| format!("decode front_sources_dev slice failed: {error}"))?;
            let back_sources_dev = back_sources_dev_pool
                .slice_leading(start, start + words_count)
                .map_err(|error| format!("decode back_sources_dev slice failed: {error}"))?;
            let file_sources_dev = file_sources_dev_pool
                .slice_leading(start, start + words_count)
                .map_err(|error| format!("decode file_sources_dev slice failed: {error}"))?;
            let (ready_slot, ready_slot_words) = alloc_words(ready_words_count)?;
            source_slots.push(crate::experts::transport::DecodeSourceSlot {
                front_sources,
                front_sources_words,
                front_sources_dev: Some(front_sources_dev),
                back_sources,
                back_sources_words,
                back_sources_dev: Some(back_sources_dev),
                file_sources,
                file_sources_words,
                file_sources_dev: Some(file_sources_dev),
                ready_slot,
                ready_slot_words,
            });
        }
        let stage_bases: Vec<u64> = (0..plan.groups().len()).map(|g| plan.records(g)).collect();
        let has_tail_stage = plan.shared_decode_stage_spec().is_some();
        let stage_slots_per_layer: Vec<u32> = plan
            .layers()
            .iter()
            .map(|layer| if has_tail_stage { plan.decode_stage_slots(layer.group) as u32 } else { 0 })
            .collect();
        let file_tables: Vec<ExchangeTable> = watched.iter().map(|layer| layer.file.clone()).collect();
        let draft_layers: Vec<bool> = watched.iter().map(|layer| layer.draft).collect();
        let layer_selected: Vec<usize> = (0..watched.len())
            .map(|index| {
                let binding = plan.binding(index)?;
                usize::try_from(binding.selected).map_err(|_| "selected experts exceed host".to_string())
            })
            .collect::<Result<Vec<_>, _>>()?;
        let stack_of: Vec<usize> = watched.iter().map(|layer| layer.stack).collect();
        let mut dma_state = crate::experts::transport::DecodeDmaState::new(
            transfer,
            landed
                .ok_or_else(|| "decode DMA requires a landed tier store".to_owned())?
                .clone(),
            bank.clone(),
            source_slots,
            stage_bases,
            stage_slots_per_layer,
            &layer_selected,
            &draft_layers,
            file_tables,
            steps.events().clone(),
        )
        .with_stacks(stack_of);
        if charges.device().backend() == seismic::BackendName::Cuda && plan.shared_decode_stage_spec().is_some() {
            let mut groups: Vec<Option<Vec<crate::experts::transport::GpuRepackRegion>>> =
                Vec::with_capacity(plan.groups().len());
            let mut any_repack = false;
            for g in 0..plan.groups().len() {
                let record = &plan.groups()[g].record;
                let stage_base = plan.records(g) as usize;
                let stage_count = plan.decode_stage_slots(g) as usize;
                let mut regions = Vec::new();
                let mut ok = stage_count > 0;
                for (r, (kind, _)) in plan.regions(g).iter().enumerate() {
                    if !ok {
                        break;
                    }
                    let Some(rt) = record.get(*kind) else {
                        ok = false;
                        break;
                    };
                    let (Ok(stored_bytes), Ok(resident_bytes)) = (rt.stored_bytes(), rt.record_bytes()) else {
                        ok = false;
                        break;
                    };
                    if stored_bytes > resident_bytes {
                        ok = false;
                        break;
                    }
                    let Ok(dst_logical) = bank.region(g, r) else {
                        ok = false;
                        break;
                    };
                    let extents = [1, rt.matrix[0], rt.matrix[1]];
                    let mut stage_views = Vec::with_capacity(stage_count);
                    let mut stage_raw_views = Vec::with_capacity(stage_count);
                    for s in 0..stage_count {
                        let Some(sv) = bank.view(g, r, stage_base + s) else {
                            ok = false;
                            break;
                        };
                        let Ok(raw_v) = sv.carried_records(rt.source, &extents, stored_bytes) else {
                            ok = false;
                            break;
                        };
                        stage_views.push(sv);
                        stage_raw_views.push(raw_v);
                    }
                    if !ok {
                        break;
                    }
                    let kernel = if rt.source == rt.resident {
                        None
                    } else {
                        match magnitude_kernels::repack_weight::native_for_device_with(
                            &charges.device(),
                            magnitude_kernels::repack_weight::Elements {
                                E: rt.source,
                                U: rt.resident,
                            },
                            &seismic::NativeSpecialization::new(),
                        ) {
                            Ok(k) => Some(k),
                            Err(err) => {
                                tracing::debug!(
                                    group = g,
                                    source = rt.source.name(),
                                    resident = rt.resident.name(),
                                    "GPU decode repack unavailable for region, falling back to host repack: {err}"
                                );
                                ok = false;
                                break;
                            }
                        }
                    };
                    regions.push(crate::experts::transport::GpuRepackRegion {
                        source: rt.source,
                        matrix: rt.matrix,
                        stored_bytes,
                        dst_logical,
                        stage_views,
                        stage_raw_views,
                        kernel,
                    });
                }
                if ok && !regions.is_empty() {
                    any_repack = true;
                    groups.push(Some(regions));
                } else {
                    groups.push(None);
                }
            }
            if any_repack {
                match seismic::Transfer::new(&charges.device()) {
                    Ok(d2h_transfer) => {
                        tracing::info!(
                            groups = groups.iter().filter(|g| g.is_some()).count(),
                            total_groups = groups.len(),
                            "enabled direct raw-GGUF H2D + GPU repack_weight + full-duplex D2H HostTier warming on CUDA"
                        );
                        dma_state = dma_state.with_gpu_repack(crate::experts::transport::GpuRepackPlan {
                            groups,
                            d2h_transfer,
                        });
                    }
                    Err(err) => {
                        tracing::warn!("failed to open dedicated CUDA D2H transfer stream for GPU repack, falling back to host repack: {err}");
                    }
                }
            }
        }
        Some(dma_state)
    } else {
        None
    };
    let transport = crate::experts::transport::ExpertTransport::new(decode_dma);
    // What promotions and opportunistic staging copy with, beside a host tier:
    // the device's transfer queue, wired to `transport` so decode demand joins
    // in-flight staging copies.
    let copier = match shared_transfer {
        Some(transfer) => {
            let copies = super::copies::Copies::with_transport(
                transfer,
                steps.events().clone(),
                Arc::downgrade(&transport),
            );
            transport.attach_copies(copies.clone());
            Some(Copier { copies })
        }
        None => None,
    };
    // A group's commits span its ceiling, as its entries bind them, so a
    // resize keeps them. For `Placer::Tier`, `Group::bank` resolves bank slab
    // views on demand (`Stores::records`) so idle bank slabs hold no view and
    // the pool can vacate their blocks on shrink or reclaim.
    let mut bank_records = match plan.placer() {
        Placer::Tier => bank.records()?.into_iter(),
        Placer::Bank => Vec::new().into_iter(),
    };
    let groups = layout
        .groups
        .iter()
        .enumerate()
        .map(|(index, group)| {
            Ok(Group {
                commits: Words::new(group.commits.clone(), plan.records(index), 0)?,
                tier: tiers.as_ref().map(|tiers| tiers[index].clone()),
                bank: bank_records.next().unwrap_or_default(),
                // The bank records the directory places into: none where
                // landings land into the bank itself (their records are the
                // landings'). Read directly from `bank.present(index)` (the
                // physically backed count at `initial_slots`, matching lines
                // 926 and 968) rather than `plan.committed_records(index)` so
                // `BankRecords` never claims unbacked records above `plan.floor()`
                // during `BankPhase::Loading` or panics on subsequent growth.
                records: match plan.placer() {
                    Placer::Tier => usize::try_from(bank.present(index))
                        .map_err(|_| "committed records exceed the host")?,
                    Placer::Bank => 0,
                },
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let prefill_converter: Option<Arc<dyn crate::experts::gpu_convert::PrefillConverter>> =
        if let Some(rounds) = rounds {
            let conveyor_tensors: Vec<Tensor> = conveyors.iter().map(|c| c.conveyor.clone()).collect();
            let converter = crate::experts::gpu_convert::CudaPrefillConverter::new(
                charges,
                plan,
                rounds,
                pool_of,
                &conveyor_tensors,
                vram_stage,
                scratch,
                steps.events().clone(),
            )?;
            Some(Arc::new(converter))
        } else {
            None
        };
    let compute = super::HostCompute::serving_with_placement(site_layers, &threads, place_process)?;
    let tables = watched.iter().map(|layer| layer.scratch.clone()).collect();
    if let Some(m) = &mirror {
        m.sync_initial()?;
    }
    Watcher::start(WatcherParts {
        layers: watched,
        footprints: plan.stack_record_bytes()?,
        group_reads,
        groups,
        load: LoadWords { flags },
        pools,
        extents: Extents {
            widest: usize::try_from(plan.widest().get()).map_err(|_| "experts exceed the host")?,
            windows: plan.windows(),
            window_rounds: plan.window_rounds(),
            pass_launches: plan.pass.get(),
            round_records: usize::try_from(binding.round_records)
                .map_err(|_| "round records exceed the host")?,
            words: binding.words,
            selected: usize::try_from(binding.selected).map_err(|_| "choices exceed the host")?,
            decode_rows: usize::try_from(plan.decode_rows()).map_err(|_| "decode rows exceed the host")?,
            demand: usize::try_from(plan.demand_records()).map_err(|_| "the demand reserve exceeds the host")?,
            placer: plan.placer(),
            tier_copy_dma: plan.tier_copy_dma(),
            recording: plan.recording,
        },
        slots,
        target_vram_slots: Some(plan.target_vram_slots_table()),
        host_slots,
        whole: plan.whole(),
        staging: u32::try_from(binding.staging).map_err(|_| "staging records exceed u32")?,
        host,
        carrier,
        source: match plan.host_covers() {
            true => ExpertSource::open(&files, &urgent)?.read_by_load(),
            false => ExpertSource::open(&files, &urgent)?,
        },
        compute,
        copier,
        steps,
        spans: device.backend().times_spans() && device.backend().parks_in_kernels(),
        trip: crate::experts::exchange::abort(),
        line: plan.paths.line(),
        transport: transport.clone(),
        prefill_converter,
        mirror,
    })
    .map(|watcher| (watcher, lines, tables, transport))
    .map_err(Into::into)
}

/// Compute `stage_slots` for one partial discrete-GPU bank group via the
/// single-owner [`crate::experts::directory::DecodeTransientBudget`].
///
/// The staging ring lives in `start .. start + stage_slots` (disjoint from
/// prompt scratch `0..lent`), bounded strictly by what fits after
/// `demand_floor + group_layers` without shrinking permanent capacity below
/// `floor_slots + demand_floor` (zero arbitrary `/ 2` or `/ 8` divisors).
#[allow(clippy::too_many_arguments)]
pub(crate) fn stage_slot_count(
    present: usize,
    start: usize,
    group_layers: usize,
    total_experts: usize,
    k: usize,
    decode_rows: usize,
    lookahead_layers: usize,
    floor_slots: usize,
) -> usize {
    let avail = present.saturating_sub(start);
    if avail <= 1 {
        return 0;
    }
    let e = total_experts / group_layers.max(1);
    let p_miss = (1.0 - (present as f64 / total_experts.max(1) as f64)).clamp(0.0, 1.0);
    crate::experts::directory::DecodeTransientBudget::compute(
        decode_rows,
        k,
        e,
        p_miss,
        present,
        avail,
        group_layers,
        lookahead_layers.min(group_layers),
        floor_slots,
    )
    .stage_slots
}

/// Per-group host-tier reserve derived from the global `plan.tier_reserve()`
/// (sized for one global ahead queue): single owner delegates to
/// [`ExpertBankPlan::group_tier_reserve_for`] (`ceil(global_reserve / groups)`,
/// `0` when `global_reserve == 0`). Demand misses at a park reclaim kept
/// records directly (`HostRecords::reclaims`), so no per-group `K` floor is
/// needed.
pub(in crate::experts) fn group_tier_reserve(global_reserve: usize, groups: usize, _selected: usize) -> usize {
    usize::try_from(ExpertBankPlan::group_tier_reserve_for(global_reserve as u64, groups))
        .expect("per-group tier reserve fits usize")
}

#[cfg(test)]
mod tests {
    use super::{group_tier_reserve, stage_slot_count};
    use crate::experts::Words;
    use crate::experts::map::StampedMap;
    use crate::experts::records::BankRecords;
    use magnitude_kernels::constants::MAP_WORDS;

    fn decode_permanent_capacity(
        slots_per_layer: usize,
        group_layers: &[usize],
        experts_per_layer: usize,
        lender_group: usize,
        lent: usize,
        k: usize,
        decode_rows: usize,
    ) -> (usize, usize, usize) {
        let lookahead_layers = 1;
        let present: Vec<usize> = group_layers.iter().map(|&n| n * slots_per_layer).collect();
        let mut stage_slots = Vec::with_capacity(group_layers.len());
        for (group, &layers) in group_layers.iter().enumerate() {
            let start = if group == lender_group { lent } else { 0 };
            let floor_slots = if group == lender_group { lent } else { layers };
            let stage = stage_slot_count(
                present[group],
                start,
                layers,
                layers * experts_per_layer,
                k,
                decode_rows,
                lookahead_layers,
                floor_slots,
            );
            stage_slots.push(stage);
        }
        let cpu = crate::test_support::open_backend(&seismic::Devices::discover(&[]).unwrap(), seismic::BackendName::Cpu).unwrap();
        let mut layers = Vec::new();
        let mut maps = Vec::new();
        for (group, &count) in group_layers.iter().enumerate() {
            for _ in 0..count {
                layers.push((group, experts_per_layer));
                let words = experts_per_layer as u64 * MAP_WORDS;
                let tensor = seismic::Tensor::shared(
                    &seismic::Charges::tally(&cpu),
                    seismic::Element::i32(),
                    &[experts_per_layer as u64, MAP_WORDS],
                )
                .unwrap();
                maps.push(StampedMap::new(Words::new(tensor, words, 0).unwrap()));
            }
        }
        let bank = BankRecords::new(
            &present,
            &layers,
            Some((maps, (lender_group, lent), stage_slots.clone())),
        );
        let total: usize = present.iter().sum();
        let permanent: usize = (0..group_layers.len()).map(|g| bank.capacity(g)).sum();
        let total_stage: usize = stage_slots.iter().sum();
        (total, permanent, total_stage)
    }

    #[test]
    fn deepseek_like_bank_sizes_transient_ring_to_actual_decode_width() {
        // 40 layers across 8 mixed-quant groups, 41 slots/layer = 1,640 records,
        // lender group 0 lending 480 records for prefill scratch.
        // Plain M=1 decode avoids speculative verify staging bloat.
        let (total, permanent_m1, stage_m1) =
            decode_permanent_capacity(41, &[20, 4, 4, 4, 2, 2, 2, 2], 384, 0, 480, 8, 1);
        assert_eq!(total, 1_640);
        // Under single-owner BankPool, zero static stage_rings VRAM is carved out of
        // permanent capacity (`bank.capacity(g) == present[g]`); `stage_m1`/`stage_m6`
        // represent dynamic concurrent staging bounds only.
        assert_eq!(permanent_m1, total);
        assert!(
            permanent_m1 as f64 / total as f64 >= 0.80,
            "expected >= 80% permanent VRAM on M=1 decode, got {permanent_m1}/{total} (stage={stage_m1})"
        );
        // Speculative M=6 verify sizes a wider staging bound without stealing permanent VRAM.
        let (_, permanent_m6, stage_m6) =
            decode_permanent_capacity(41, &[20, 4, 4, 4, 2, 2, 2, 2], 384, 0, 480, 8, 6);
        assert_eq!(permanent_m6, total);
        assert!(stage_m6 > stage_m1, "M=6 verify must allow a wider staging bound than M=1 plain decode");
    }

    #[test]
    fn glm_like_bank_exposes_at_least_90_percent_vram_on_plain_decode() {
        // 42 layers across 3 mixed-quant groups, 58 slots/layer = 2,436 records,
        // lender group 0 lending 360 records for prefill scratch.
        let (total, permanent, stage) =
            decode_permanent_capacity(58, &[30, 8, 4], 288, 0, 360, 8, 1);
        assert_eq!(total, 2_436);
        assert_eq!(permanent, total);
        let pct = permanent as f64 / total as f64;
        assert!(
            pct >= 0.90,
            "expected >= 90% permanent VRAM during M=1 decode, got {permanent}/{total} ({:.1}%, stage={stage})",
            pct * 100.0
        );
    }

    #[test]
    fn multi_group_host_tier_reserve_divides_global_ahead_queue_across_groups() {
        // DeepSeek-V4.1: global tier_reserve = 71, 8 mixed-quant groups, K = 8.
        // Dividing across 8 groups yields ceil(71 / 8) = 9 slots/group (72 total)
        // instead of 71 * 8 = 568 total, reclaiming 496 (~500) RAM slots.
        let per_group = group_tier_reserve(71, 8, 8);
        assert_eq!(per_group, 9);
        assert_eq!(71 * 8 - per_group * 8, 496);
        // Single-group bank retains the full global reserve unchanged.
        assert_eq!(group_tier_reserve(71, 1, 8), 71);
        // Unpriced bank (global_reserve = 0) stays 0.
        assert_eq!(group_tier_reserve(0, 8, 8), 0);
        // Small per-group slice divides evenly without a K-slot floor,
        // reclaiming wasted empty records on multi-group UMA banks (e.g.
        // global_reserve = 11 across 9 groups -> 2/group = 18 >= 11 total).
        assert_eq!(group_tier_reserve(24, 8, 8), 3);
        assert_eq!(group_tier_reserve(11, 9, 8), 2);
        assert_eq!(group_tier_reserve(4, 8, 8), 1);
    }

    #[test]
    fn deepseek_8_target_plus_1_draft_group_keeps_over_90_pct_permanent_vram_and_protects_draft() {
        // 8 target groups (40 layers × 41 slots = 1,640) + 1 DSpark draft group
        // (3 layers × 41 slots = 123, full per-layer share without DRAFT_MAX_SLOTS cap)
        // -> total 1,763 slots, K = 6, decode_rows = 4..=16.
        let target_layers = [20usize, 4, 4, 4, 2, 2, 2, 2];
        let lookahead_layers = 1;
        for decode_rows in [4usize, 6, 16] {
            let mut present: Vec<usize> = target_layers.iter().map(|&n| n * 41).collect();
            present.push(3 * 41); // group 8: DSpark draft group (3 layers × 41 slots = 123)
            let mut stage_slots = Vec::with_capacity(9);
            for (group, &layers) in target_layers.iter().enumerate() {
                let start = if group == 0 { 480 } else { 0 };
                let floor_slots = if group == 0 { 480 } else { layers };
                stage_slots.push(stage_slot_count(
                    present[group],
                    start,
                    layers,
                    layers * 384,
                    6,
                    decode_rows,
                    lookahead_layers,
                    floor_slots,
                ));
            }
            // Draft group 8 always gets stage_slots == 0.
            stage_slots.push(0);

            let total: usize = present.iter().sum();
            let sum_stage: usize = stage_slots.iter().sum();
            let sum_capacity: usize = present.iter().zip(&stage_slots).map(|(p, s)| p - s).sum();
            assert_eq!(stage_slots[8], 0, "draft group 8 must have stage_slots == 0");
            assert_eq!(present[8] - stage_slots[8], 3 * 41, "draft group 8 must keep full per-layer permanent capacity (41/layer = 123)");
            assert!(
                (sum_stage as f64) <= 0.05 * (total as f64),
                "decode_rows={decode_rows}: sum(stage_slots)={sum_stage} must be <= 5% of total={total}"
            );
            assert!(
                (sum_capacity as f64) >= 0.90 * (total as f64) && sum_capacity >= 1_680,
                "decode_rows={decode_rows}: sum(capacity)={sum_capacity} must be >= 90% of {total} and >= 1,680"
            );
        }
    }
}
