//! state lifecycle for the executor domain.

use super::*;
use crate::planning::graph_demand;
use magnitude_state::{GrowthChoice, RowDemand, StateStore, StoreCopy};

/// Map a tensor allocation failure in [`ExecutorDomain::ensure_head_features`]
/// so ledger/device capacity refusals (such as `AllocationCapacity` when a
/// newly claimed cache yield has not yet released, or `RefusalReading::Host` on
/// a discrete device) surface as retryable [`DomainError::Capacity`] targeting
/// the refusing store rather than a permanent [`DomainError::Input`].
fn feature_allocation_error(error: seismic::TensorError, split_host: bool) -> DomainError {
    match error {
        seismic::TensorError::Execution(ref execution) => {
            if let Some(capacity) = DomainError::execution_capacity_refusal(execution, split_host, 0, 0) {
                DomainError::Capacity(capacity)
            } else {
                DomainError::Input(error.to_string())
            }
        }
        other => DomainError::Input(other.to_string()),
    }
}

/// The storage of `kind` this executor places first: its store.
pub(super) fn storage_store(topology: &seismic::DeviceTopology, executor: &seismic::Executor, kind: seismic::Contract) -> Option<seismic::StoreId> {
    executor.paths(kind).first().and_then(|path| topology.access_path(*path)).map(|path| path.store())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UnreadPrompt {
    pub request: RequestId,
    pub prompt_rows: usize,
}

/// What a yield of the state's spare slabs came to
/// ([`ExecutorDomain::yield_state`]): the bytes of the granules the stores
/// released, and the bytes the state's pool returned to the OS for them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateYield {
    pub released: u64,
    pub returned: u64,
}

/// What a shrink of the state's surplus came to ([`ExecutorDomain::shrink_state`]):
/// the state's yield, and the idle graph slots' release off the submitting
/// thread, which a later boundary finishes
/// (`ExecutorDomain::advance_slot_release`).
#[cfg(any(test, feature = "fixtures"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateShrink {
    pub state: StateYield,
    pub slots: SlotRelease,
}

/// Where the idle graph slots' release stands after a shrink of the state's
/// surplus.
#[cfg(any(test, feature = "fixtures"))]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotRelease {
    /// No slot was idle.
    None,
    /// This shrink began releasing them.
    Began,
    /// One begun before still runs: this shrink released nothing more.
    Running,
}

/// What one state store commits and what its holders occupy of it, read
/// from the store's own record of its claims.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StoreStateBytes {
    pub committed: u64,
    pub occupied: u64,
}

impl StoreStateBytes {
    fn of(store: &StateStore) -> Self {
        Self { committed: store.committed_bytes(), occupied: store.occupied_bytes() }
    }
}

/// The state stores' bytes: the target's and, where the drafter keeps its
/// own history, the drafter's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateBytes {
    pub target: StoreStateBytes,
    pub head: Option<StoreStateBytes>,
}

impl StateBytes {
    pub fn committed(self) -> u64 {
        self.target.committed + self.head.map_or(0, |head| head.committed)
    }

    pub fn occupied(self) -> u64 {
        self.target.occupied + self.head.map_or(0, |head| head.occupied)
    }
}

/// What a load holds as it ends, by the plan's terms beside what the
/// device's ledgers hold allocated (`allocated`, the one count of the
/// process's memory): the load's memory record. The terms describe the
/// allocation and are never summed against it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadCharge {
    pub allocated: u64,
    pub state: StateBytes,
    pub graph_pools: u64,
    pub owned_features: u64,
    pub target_weights: u64,
    pub optional_weights: u64,
    pub prepared_programs: u64,
    pub bound_constants: u64,
}

/// One store's allocation by class (integration spec §9.2), its ledger's
/// ([`crate::memory::ledger::Ledger::charge_classes`]).
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StoreAllocation {
    pub store: seismic::StoreIdentity,
    /// The load's weights and the expert bank's records, their pool's
    /// spare included.
    pub model_bytes: u64,
    /// Sequences' state, the state floor and retained prefixes: the
    /// state's pool, its spare included.
    pub context_bytes: u64,
    /// Everything no other class holds: the arena, graph slots, group
    /// classes, scratch, outputs and the device's own memory.
    pub compute_bytes: u64,
    /// Optional components (MTP head, vision), resident or dormant.
    pub auxiliary_bytes: u64,
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    pub(super) fn allocate_boundary(&mut self) -> Result<FeatureRef, DomainError> {
        let head = self.definition.head.as_ref();
        let decoder = &self.definition.decoder;
        let width = head.map_or(decoder.hidden, |head| head.conditioning_width(decoder));
        let element = if head.is_some_and(|head| head.residual_conditioning()) {
            seismic::Element::f32()
        } else {
            seismic::Element::dense(crate::planning::activation_dtype(decoder.activation_dtype))
        };
        let bytes = self.head_conditioning_bytes() as u64;
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|keeping| {
            let mut held = self.claim_growth(
                &keeping.claims(),
                crate::memory::ledger::CommittedKind::Component,
                crate::memory::ClaimDemand { device: bytes, ..Default::default() },
            )?;
            let device = self.domain.device();
            let split_host = self.resources.ledgers().has_separate_host();
            let tensor = held
                .allocate(device, |charges| Tensor::zeros(charges, element, &[1, width]))
                .map_err(|error| feature_allocation_error(error, split_host))?;
            self.domain
                .publish_features(tensor, held.into_claims())
                .map_err(|error| DomainError::Input(error.to_string()))
        })
    }

    /// Whether no request is open: only then may the drafter head component,
    /// which open requests' steps draft with, be released.
    pub(super) fn optional_idle(&self) -> bool {
        self.requests.is_empty()
    }

    /// Whether no resident request still has unencoded images ahead of its
    /// current position: vision weights are only needed to run
    /// `Operation::Encode`, so text-only requests and requests whose images
    /// have already been encoded into `image_features` leave an imported vision
    /// encoder idle as evictable `CacheKind::Vision` instead of pinning it in
    /// VRAM while target prefill, drafter decode, or expert bank growth need
    /// the room.
    pub(super) fn vision_idle(&self) -> bool {
        !self.requests.values().any(super::RequestEntry::has_pending_encodes)
    }

    /// Value each resident request's reservation by what its replay costs
    /// per byte it holds (`Reservation::value`): the seconds one launch of
    /// its written rows takes resident from an empty history, on the load's
    /// measured prices (`LoadCosts::prices`), over the reservation's bytes. A
    /// shortage's relief preempts the request worth least first. None is
    /// valued before the load's step is measured; one that wrote no rows
    /// replays nothing and keeps no value.
    pub fn value_state(&self) -> Result<(), DomainError> {
        let Some(prices) = self.launch_prices() else {
            return Ok(());
        };
        for (sequence, resident) in self.resident_requests() {
            let state = &resident.claim;
            let Some(bytes) = std::num::NonZeroU64::new(state.bytes()).filter(|_| state.through() > 0) else {
                continue;
            };
            let rows = u32::try_from(state.through()).unwrap_or_else(|_| panic!("invariant violated: {sequence:?} writes rows past a launch's count"));
            let replay = prices.launch(rows, 0).map_err(|error| DomainError::invariant(format!("the replay of {sequence:?}: {error}")))?.resident;
            state.value(crate::memory::ledger::Value::per_byte(replay, bytes));
        }
        Ok(())
    }

    /// A test's release of the bound optional `components` once no request
    /// is resident, as the ledger's taking them makes it
    /// (`ExecutorDomain::release_yielded`): each idles as cache and is
    /// unloaded whole. What the device's ledger holds less is the
    /// released-byte credit; shared target tensors remain cached by the head loader.
    #[cfg(any(test, feature = "fixtures"))]
    pub fn release_idle_optional_components(
        &mut self,
        _bindings: &mut StateBindings,
        components: &[super::OptionalComponent],
    ) -> Result<u64, String> {
        if !self.optional_idle() || components.is_empty() {
            return Ok(0);
        }
        let before = self.held_bytes();
        self.idle_optional();
        if components.contains(&super::OptionalComponent::Drafter) {
            if let Some(cache) = self.head_component.take_idle_if(|_| true) {
                self.unload_component(super::OptionalComponent::Drafter, cache);
            }
        }
        if components.contains(&super::OptionalComponent::Vision) {
            if let Some(cache) = self.vision_component.take_idle_if(|_| true) {
                self.unload_component(super::OptionalComponent::Vision, cache);
            }
        }
        before
            .checked_sub(self.held_bytes())
            .ok_or_else(|| "optional component release increased what the process holds".to_owned())
    }

    /// The state stores' bytes, each read from its own record.
    pub fn state_bytes(&self) -> StateBytes {
        StateBytes {
            target: StoreStateBytes::of(&self.target_store),
            head: self.head_store.as_deref().map(StoreStateBytes::of),
        }
    }

    /// What each store's ledger holds allocated, by class
    /// ([`crate::memory::ledger::Ledger::charge_classes`]), each read in one
    /// hold: the classes sum to what the store has allocated.
    pub fn store_allocations(&self) -> Vec<StoreAllocation> {
        self.store_ledgers()
            .map(|ledger| {
                let classes = ledger.charge_classes();
                StoreAllocation {
                    store: ledger.store(),
                    model_bytes: classes.model,
                    context_bytes: classes.context,
                    compute_bytes: classes.compute,
                    auxiliary_bytes: classes.auxiliary,
                }
            })
            .collect()
    }

    /// Each store's ledger, the device's first.
    fn store_ledgers(&self) -> impl Iterator<Item = &crate::memory::ledger::Ledger> {
        let ledgers = self.resources.ledgers();
        let device = ledgers.device();
        std::iter::once(device).chain((ledgers.host().store() != device.store()).then(|| ledgers.host()))
    }

    /// What the load holds as it ends, by the plan's terms
    /// ([`LoadCharge`]).
    pub fn load_charge(&self) -> Result<LoadCharge, String> {
        // The graph pools' storage, and what the device's graph budget
        // costs, which its slots' holds charge to the ledger.
        let device = self.domain.device();
        let graph_holds = device.graph_cost().bytes(device.graph_budget()).ok_or("graph budget charge overflows")?;
        let graph_pools = self
            .resources
            .committed_bytes()?
            .checked_add(graph_holds.device)
            .and_then(|bytes| bytes.checked_add(graph_holds.upload))
            .ok_or("graph charge sum overflows")?;
        let owned_features = self
            .domain
            .owned_feature_bytes()
            .map_err(|error| error.to_string())?;
        let target_weights = self.family.target_weight_bytes()?;
        // Vision has its own cache; the head shares the target's.
        let head_weights = self.head_weight_bytes()?;
        let vision_weights = self.vision_component.own_bytes()?;
        let optional_weights = head_weights
            .checked_add(vision_weights)
            .ok_or("optional resident charge overflows")?;
        let prepared_programs = self.family.prepared_program_bytes();
        let bound_constants = self.family.bound_constant_bytes()?;
        let allocated = self.store_ledgers().map(|ledger| ledger.charge_classes().allocated()).sum::<u64>();
        Ok(LoadCharge {
            allocated,
            state: self.state_bytes(),
            graph_pools,
            owned_features,
            target_weights,
            optional_weights,
            prepared_programs,
            bound_constants,
        })
    }

    /// Commit state backing for a launch before its capacity check: the rows
    /// and successor banks its operations will claim, placed so histories
    /// keep growing in place. A refused minimum grant returns a byte deficit.
    /// Histories at the segment limit are repacked first. With a `ceiling`,
    /// growth that would take the stores' committed state past it grows
    /// nothing and returns [`DomainError::StateCeiling`]. A request's rows
    /// draw within its reservation, extended here, at the group's boundary,
    /// where the group reaches past it, so none waits on memory mid-launch;
    /// an extension short of memory is a capacity refusal the owner
    /// relieves, preempting others, or waits on. Every other
    /// allocation the group needs is made here too, where a refusal parks
    /// or refuses its requests alone: the optional components it binds,
    /// after the state's backing, and its priming boundary, kept for its
    /// reservation ([`Self::reserve`]), which then allocates nothing.
    pub fn provision(
        &mut self,
        bindings: &mut StateBindings,
        operations: &[Operation],
        ceiling: Option<u64>,
    ) -> Result<(), DomainError> {
        self.provision_capped(bindings, operations, ceiling, None)
    }

    /// Like [`Self::provision`], optionally capping the opened prompt-group
    /// class to at most `max_places` places (for example `Some(1)` after a
    /// mid-submit capacity refusal stepped down a wide `places > 1` class so
    /// the retry never re-allocates a wide `GroupClass` in a livelock).
    pub fn provision_capped(
        &mut self,
        bindings: &mut StateBindings,
        operations: &[Operation],
        ceiling: Option<u64>,
        max_places: Option<usize>,
    ) -> Result<(), DomainError> {
        // A group claiming the front queued step needs no rows of its own.
        // The step it queues next is optional and is queued only into space
        // already bound: growing now would change bindings under the claimed
        // step. Any other group resolves the queue first: its tentative rows
        // would otherwise read as another history's in every layout
        // question below (blocked tails, in-place rows, growth).
        if self.claim_slots(operations).is_some() {
            return Ok(());
        }
        // Any other group resolves the queue: a chain under way concludes,
        // its holder's state the one its reconciled chunks reached, from
        // which a group of its holder's that is not its queued chunk
        // (lowered at other rows than the chain planned) runs.
        self.conclude_chain()?;
        // Bind any optional component (drafter head or vision projector) that
        // this group needs BEFORE opening `group_class` or growing state, so
        // transient component import staging (`head_upload_peak_bytes` /
        // `vision_upload_peak_bytes`) never stacks on top of an active
        // prompt-group prefill arena (`group_class`), and a parked drafter
        // restore releases `IdleClass` before `open_group` opens the new class.
        let Some(lane) = operations.first().map(ReservationLane::of) else {
            return Ok(());
        };
        let requires_head = lane == ReservationLane::Head || super::operations_require_head(operations);
        if requires_head && self.drafter_is_runtime_yielded() {
            let need = self.head_component.own_bytes().unwrap_or(1).max(1);
            return Err(DomainError::Capacity(CapacityError::new(
                ResourceKind::DeviceMemory,
                need,
                0,
            )));
        }
        self.bind_component(lane)?;
        // A primed chunk's drafter entry and a chained forward's front head
        // launch both run on the head. When restoring a parked drafter head
        // from host RAM (zero `head_upload_peak_bytes` staging) for a prefill
        // whose warm `IdleClass` is already held at the exact needed size,
        // promote `IdleClass` into `group_class` FIRST so restoring the drafter
        // reclaims elastic `Bank` (~50 ms) instead of evicting `IdleClass` only
        // for `open_group()` to rebuild it synchronously moments later (1-5 s).
        let needs_head = lane != ReservationLane::Head && super::operations_require_head(operations);
        if needs_head
            && self.head_component.is_parked()
            && self.idle_class.held_places().is_some()
            && self.operations_need_prefill_arena(operations)
        {
            self.open_group_capped(bindings, operations, max_places)?;
            if let Err(error) = self.bind_component_preserving_group(ReservationLane::Head) {
                let _ = self.close_group();
                if matches!(error, DomainError::Capacity(_)) {
                    // Tight device where warm `IdleClass` + restored drafter
                    // cannot coexist: fall back to releasing `IdleClass` first.
                    self.bind_component(ReservationLane::Head)?;
                    self.open_group_capped(bindings, operations, max_places)?;
                } else {
                    return Err(error);
                }
            }
        } else {
            if needs_head {
                self.bind_component(ReservationLane::Head)?;
            }
            self.open_group_capped(bindings, operations, max_places)?;
        }
        let requires_head = lane == ReservationLane::Head || super::operations_require_head(operations);
        let mut outcome = self.provision_after_open(bindings, operations, ceiling, lane);
        // Priority ladder on a device capacity shortfall in `provision_after_open`:
        // 1. Reclaim shrinkable elastic `CacheKind::Bank` slots above `floor`
        //    first so both the 2-3x drafter and warm `GroupClass` stay intact.
        if let Err(DomainError::Capacity(cap)) = &outcome {
            if cap.resource == ResourceKind::DeviceMemory {
                let reclaimed = self.reclaim_elastic_bank_before_drafter_yield(
                    super::serving_heap::BankReclaimNeed::Exact(cap.required.max(1)),
                    crate::memory::ledger::ReliefBoundary::Idle,
                )?;
                if reclaimed > 0 {
                    outcome = self.provision_after_open(bindings, operations, ceiling, lane);
                }
            }
        }
        // 2. If `open_group` held an optional multi-place class (`places > 1`
        //    or warm `buffer_places > 1`), step down to 1 place BEFORE touching
        //    any resident decode drafter.
        if matches!(outcome, Err(DomainError::Capacity(_)))
            && self
                .group_class
                .as_ref()
                .is_some_and(|class| class.places.get() > 1 || class.buffer_places.get() > 1)
        {
            let _ = self.close_group();
            let _ = self.release_idle_class_now();
            let dev_est = self.resources.ledgers().device().estimate();
            self.multi_place_stepdown_at = Some((dev_est.committed(), dev_est.budget()));
            outcome = self
                .open_group_capped(bindings, operations, Some(1))
                .and_then(|()| self.provision_after_open(bindings, operations, ceiling, lane));
        }
        // 3. Only if genuine device capacity pressure persists after elastic
        //    bank shrink and stepping down to 1 place, temporarily park the
        //    drafter for non-head prefill (`ParkReason::Prefill`) when
        //    permitted, or yield it (`ParkReason::RuntimeYield`) as last resort.
        if matches!(
            outcome,
            Err(DomainError::Capacity(ref cap)) if cap.resource == ResourceKind::DeviceMemory
        ) && self.drafter_is_runtime_yieldable()
        {
            let parked_for_prefill =
                if !requires_head && self.can_park_drafter_for_prefill(operations) {
                    let changes = self.resources.ledgers().changes().clone();
                    changes.change(|keeping| self.park_drafter_for_prefill(&keeping.claims()))?
                } else {
                    false
                };
            if parked_for_prefill {
                outcome = self.provision_after_open(bindings, operations, ceiling, lane);
            } else {
                match self.yield_drafter_for_pressure_or_abort_head(
                    bindings,
                    "provision step_down",
                    requires_head,
                ) {
                    Ok(freed) if freed > 0 => {
                        outcome = self.provision_after_open(bindings, operations, ceiling, lane);
                    }
                    Ok(_) => {}
                    Err(error) => {
                        outcome = Err(error);
                    }
                }
            }
        }
        if outcome.is_err() {
            // Roll back any unchained `GroupClass` opened above into `IdleClass`
            // (`CacheKind::GraphSlots`) so a failed `provision()` can never leak
            // permanent `CommittedKind::GroupClass` ("Overhead").
            let _ = self.close_group();
        } else {
            debug_assert!(
                !(lane == ReservationLane::Head || super::operations_require_head(operations))
                    || self.family.head_is_bound(),
                "invariant violated: provision succeeded without binding required head"
            );
            debug_assert!(
                lane != ReservationLane::Vision || self.family.vision_is_bound(),
                "invariant violated: provision succeeded without binding required vision"
            );
        }
        outcome
    }

    fn provision_after_open(
        &mut self,
        bindings: &mut StateBindings,
        operations: &[Operation],
        ceiling: Option<u64>,
        lane: ReservationLane,
    ) -> Result<(), DomainError> {
        fn primed(operation: &Operation) -> Option<&Priming> {
            match operation {
                Operation::Forward { prime, .. } => prime.as_ref(),
                _ => None,
            }
        }
        for operation in operations {
            if let Operation::Forward { request, .. } | Operation::Head { request, .. } = operation
            {
                self.relocate_tails(bindings, *request)?;
            }
        }
        let (mut target, mut target_queued) = (Vec::new(), Vec::new());
        let (mut head, mut head_queued) = (Vec::new(), Vec::new());
        // The steps queued behind the group (`behind`, within the arena's
        // places) each follow the one before by their rows. A step takes a
        // successor bank, and the steps behind it one more: a pipelined
        // successor its own, a chain's chunks the two they alternate
        // (`OwnedChainedAdvance`).
        let behind = self.behind(operations);
        // The rows each request reaches through this group
        // (`claimed_through`), within its reservation.
        let method = self.execution.policy().method();
        let mut state_rows = Vec::new();
        let mut target_banks = 0usize;
        let mut head_banks = 0usize;
        for operation in operations {
            let rows = operation.row_count();
            match operation {
                Operation::Forward { request, prime, .. } => {
                    let queued = behind.of(*request).collect::<Vec<_>>();
                    // A primed chunk's drafter entry, and the entries of the
                    // chunks queued behind it. Queued rows are backed now and
                    // admitted by their own steps' successors.
                    let entry = prime.as_ref().map_or(0, |prime| prime.tokens.len());
                    let entries = std::iter::once(prime.as_ref())
                        .chain(queued.iter().copied().map(primed))
                        .flatten()
                        .map(|prime| prime.tokens.len())
                        .filter(|&rows| rows > 0)
                        .collect::<Vec<_>>();
                    // The front head launch behind each chained forward
                    // (`crate::two_row`) advances the head its entry rows
                    // (`Operation::entry_rows`), right past the forward's
                    // drafter entry: its own and its queued steps' each an
                    // advance of its own.
                    let fronts = std::iter::once(operation)
                        .chain(queued.iter().copied())
                        .filter(|operation| operation.chain().is_some())
                        .count();
                    if let (false, Some(state)) = (entries.is_empty() && fronts == 0, self.head_state(*request)) {
                        let own = entry + operation.entry_rows();
                        let ahead = entries.iter().sum::<usize>() - entry
                            + queued.iter().copied().map(Operation::entry_rows).sum::<usize>();
                        head.extend(state.demands(own));
                        head_queued.extend(state.queued_demands(own, ahead));
                        head_banks += entries.len() + fronts;
                    }
                    if let Some(state) = self.target_state(*request) {
                        let ahead = queued.iter().copied().map(Operation::row_count).sum::<usize>();
                        state_rows.push((*request, claimed_through(state.position(), rows + ahead, method)));
                        target.extend(state.demands(rows));
                        target_queued.extend(state.queued_demands(rows, ahead));
                        target_banks += 1 + queued.len().min(1);
                    }
                }
                Operation::Head { request, .. } => {
                    if let Some(state) = self.head_state(*request) {
                        head.extend(state.demands(rows));
                        head_banks += 1;
                    }
                }
                _ => {}
            }
        }
        if let Some(ceiling) = ceiling {
            let mut growth = 0u64;
            if target_banks != 0 {
                growth = bindings
                    .store(false)
                    .growth_claim(&target, &target_queued, target_banks)?
                    .minimum_bytes;
            }
            if head_banks != 0 && self.head_store.is_some() {
                growth = growth
                    .checked_add(
                        bindings
                            .store(true)
                            .growth_claim(&head, &head_queued, head_banks)?
                            .minimum_bytes,
                    )
                    .expect("invariant violated: state growth overflows");
            }
            let committed = self.committed_state_bytes();
            if growth != 0 && committed.saturating_add(growth) > ceiling {
                return Err(DomainError::StateCeiling {
                    committed,
                    growth,
                    ceiling,
                });
            }
        }
        // Guard every slab required by live requests AND this group's upcoming
        // launch (`target`/`target_queued`/`target_banks` and
        // `head`/`head_queued`/`head_banks`) across all ledger-claiming steps
        // below (`extend`, `back_reservation`, `grant_state_growth` for target
        // and head, `allocate_boundary`, `provision_vision`, `provision_output`)
        // so synchronous `CacheKind::Spare` / `CacheKind::Prefix` reclaim in a
        // later step can never unback slabs just provisioned earlier in this
        // call.
        let _provisioning_guard = self.guard_provisioning_steps(
            operations,
            &target,
            &target_queued,
            target_banks,
            &head,
            &head_queued,
            head_banks,
        );
        // A request whose group reaches past its reservation extends it
        // first, a launch's rows ahead (`RequestRows::reach`), and backs
        // the rows it added: short, the group is refused for memory here,
        // at its boundary, before any of its rows is written.
        // The extension settles the slabs in the same change, so the room it
        // reserved is committed room the backing draws on, never held anew.
        let rule = crate::memory::ledger::RequestRows::of(&self.execution);
        for &(sequence, through) in &state_rows {
            let held = self
                .resident(sequence)
                .expect("invariant violated: a resident request is missing")
                .claim
                .rows();
            if through > held {
                self.change_state(|this, keeping| {
                    let reservation = &mut this
                        .requests
                        .get_mut(&sequence)
                        .and_then(RequestEntry::resident_mut)
                        .expect("a resident request's reservation, read above")
                        .claim;
                    this.resources.ledgers().device().extend(&keeping.claims(), &this.request_slot, reservation, rule.reach(through))
                })
                .map_err(DomainError::request_short)?;
                self.back_reservation(bindings, sequence)?;
            }
        }
        // Stores without history domains still grow banks.
        if target_banks != 0 {
            self.grant_state_growth(bindings, false, &target, &target_queued, target_banks)?;
        }
        // If target state growth yielded a runtime-yieldable optional drafter
        // under memory pressure while this group still carries head work,
        // abort before head provisioning so the scheduler re-selects plain work
        // without evicting `IdleClass` or `Prefix`.
        let requires_head = lane == ReservationLane::Head || super::operations_require_head(operations);
        if requires_head && self.drafter_is_runtime_yielded() && !self.family.head_is_bound() {
            let need = self.head_component.own_bytes().unwrap_or(1).max(1);
            return Err(DomainError::Capacity(CapacityError::new(
                ResourceKind::DeviceMemory,
                need,
                0,
            )));
        }
        if head_banks != 0 && self.head_store.is_some() {
            self.grant_state_growth(bindings, true, &head, &head_queued, head_banks)?;
        }
        let bounded = operations.iter().any(|operation| matches!(operation, Operation::Forward { prime: Some(Priming { boundary: true, .. }), .. }));
        match (bounded, self.boundary.is_some()) {
            (false, _) => self.boundary = None,
            (true, false) => self.boundary = Some(self.allocate_boundary()?),
            (true, true) => {}
        }
        match operations.first() {
            Some(Operation::Encode { image, .. }) => {
                let class = self
                    .image_class(image.grid(), image.patches())
                    .map_err(DomainError::Input)?;
                self.provision_vision(class as u64)?;
            }
            _ => self.provision_output(lane, super::projected_rows(operations))?,
        }
        // Advance each request's reservation reach only after every fallible
        // provisioning step succeeds, so a refused launch never inflates
        // `Reservation::through()`.
        if !state_rows.is_empty() {
            self.change_state(|this, _| {
                for (sequence, through) in state_rows {
                    this.resident_mut(sequence)
                        .expect("invariant violated: a resident request is missing")
                        .claim
                        .grow(through);
                }
            });
        }
        Ok(())
    }

    /// The state the stores commit: every history and bank slab they back,
    /// whether a holder references it or not.
    pub fn committed_state_bytes(&self) -> u64 {
        self.target_store.committed_bytes()
            + self
                .head_store
                .as_ref()
                .map_or(0, |store| store.committed_bytes())
    }

    /// Grow the vision storage of `patch_rows`'s class by an activation and
    /// an output slot when none is free: an encode claims both of its image's
    /// class, an activation with the memory its encode's graph takes once
    /// recorded ([`graph_demand`]). Each slot is claimed first like any
    /// growth ([`Self::claim_growth`]) and keeps its claim until released;
    /// a refusal is a demand deficit for the owner's release order.
    pub(super) fn provision_vision(&mut self, patch_rows: u64) -> Result<(), DomainError> {
        // Vision encodes are serial (at most one image in flight), so idle
        // workspace/output slots from other patch classes can be freed
        // immediately before provisioning `patch_rows`, and any cached idle
        // slots for `patch_rows` itself are kept committed (or drained if
        // logically taken) before availability is checked.
        self.resources.release_idle_vision_slots_except(patch_rows);
        self.resources.keep_vision_class_slots(patch_rows);
        let pool = self
            .resources
            .vision_graph()
            .expect("invariant violated: a vision provision on a load without a vision graph");
        let device = self.domain.device();
        let activation = (pool.available_workspace(patch_rows) == 0)
            .then(|| {
                let graphs = graph_demand(device.graph_cost(), device.graph_budget(), pool.activation_graphs(patch_rows)?).map_err(DomainError::invariant)?;
                let demand = pool
                    .activation_demand(patch_rows)?
                    .checked_plus(graphs)
                    .expect("invariant violated: a vision activation's demand overflows");
                Ok::<_, DomainError>(demand)
            })
            .transpose()?;
        let output = (pool.available_output(patch_rows) == 0)
            .then(|| pool.output_bytes(patch_rows))
            .transpose()?
            .map(|bytes| crate::memory::ClaimDemand { device: bytes, ..Default::default() });
        if let Some(demand) = activation {
            self.grow_vision(demand, |pool, device, held| pool.grow_activation(device, patch_rows, held))?;
        }
        if let Some(demand) = output {
            self.grow_vision(demand, |pool, device, held| pool.grow_output(device, patch_rows, held))?;
        }
        Ok(())
    }

    fn grow_vision(
        &mut self,
        demand: crate::memory::ClaimDemand,
        mut grow: impl FnMut(&crate::VisionGraphPool, &seismic::Device, crate::memory::ledger::Held) -> Result<(), crate::resources::VisionGrowth>,
    ) -> Result<(), DomainError> {
        let ledgers = self.resources.ledgers();
        let split_host = ledgers.has_separate_host();
        let (on_device, on_host) = ledgers.placed(self.domain.device(), demand);
        let changes = ledgers.changes().clone();
        let grown = changes.change(|keeping| {
            let claiming = &keeping.claims();
            let held = match self.claim_growth(claiming, crate::memory::ledger::CommittedKind::Component, demand) {
                Ok(held) => held,
                // Idle `Drafter` is already reclaimed synchronously inside
                // `claim_growth`. Only an actively `Bound` drafter
                // (`CommittedKind::Component`) needs a mutually-exclusive
                // Encode phase-switch park.
                Err(DomainError::Capacity(capacity))
                    if capacity.resource == ResourceKind::DeviceMemory
                        && self.head_component.is_bound()
                        && self.evict_optional_component(
                            claiming,
                            super::OptionalComponent::Drafter,
                            super::ParkPolicy::PreferPark,
                        )? =>
                {
                    self.claim_growth(claiming, crate::memory::ledger::CommittedKind::Component, demand)?
                }
                Err(error) => return Err(error),
            };
            Ok::<_, DomainError>(grow(
                self.resources
                    .vision_graph()
                    .expect("the vision graph was found above"),
                self.domain.device(),
                held,
            ))
        })?;
        grown.map_err(|growth| match growth {
            crate::resources::VisionGrowth::Class(error) => {
                DomainError::invariant(format!("vision class was not prepared: {error}"))
            }
            crate::resources::VisionGrowth::Device(error) => {
                growth_failure(error, split_host, on_device, on_host, "vision growth")
            }
        })
    }

    /// Grow `lane`'s retained-output pool by one slot when none is free, so
    /// the launch finds its output: a request keeps its last published
    /// output after its launch completes, so the pool follows the live
    /// requests. A target launch's pool is of the readout class that holds
    /// its `projected` rows (`AllocatedResources::retained_outputs`).
    /// The slot is claimed first like any growth ([`Self::claim_growth`])
    /// and keeps its claim until released; a refusal is a demand deficit
    /// for the owner's release order.
    pub(super) fn provision_output(&mut self, lane: ReservationLane, projected: usize) -> Result<(), DomainError> {
        let Some(pool) = self.resources.retained_outputs(lane, projected) else {
            return Ok(());
        };
        if pool.available_output() > 0 {
            return Ok(());
        }
        let bytes = pool.output_slot_bytes();
        let split_host = self.resources.ledgers().has_separate_host();
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|keeping| {
            let held = self.claim_growth(
                &keeping.claims(),
                crate::memory::ledger::CommittedKind::Outputs,
                crate::memory::ClaimDemand { device: bytes, ..Default::default() },
            )?;
            self.resources
                .retained_outputs(lane, projected)
                .expect("the pool was found above")
                .grow_claimed_output(self.domain.device(), held)
                .map_err(|error| growth_failure(error, split_host, bytes, 0, "graph output growth"))
        })
    }

    /// Let go of `sequence`'s reservation, as it closes or is evicted.
    /// Back every row `request`'s reservation holds past its position with
    /// slabs now, in both stores: rows backed and admitted by no step, as
    /// queued rows are. So the OS holds every row the request has reserved,
    /// as it opens and as it extends, within the room its reservation
    /// committed, and no row it writes allocates mid-launch.
    pub(super) fn back_reservation(&mut self, bindings: &mut StateBindings, request: RequestId) -> Result<(), DomainError> {
        let resident = self
            .resident(request)
            .expect("invariant violated: a reserved request is not resident");
        let unwritten = resident.unwritten_rows();
        let target = resident
            .target
            .as_ref()
            .expect("invariant violated: a reserved request holds no target state")
            .reservation_demands(unwritten);
        let head = self
            .head_store
            .is_some()
            .then(|| resident.head.as_ref().map(|head| head.reservation_demands(unwritten)))
            .flatten();
        self.grant_state_growth(bindings, false, &[], &target, 0)?;
        if let Some(head) = head {
            self.grant_state_growth(bindings, true, &[], &head, 0)?;
        }
        Ok(())
    }

    /// Whether a request other than `own` holds state on the device's
    /// ledger: resident, in a flight or not, so its end or eviction frees
    /// memory.
    pub fn holds_state_beside(&self, own: &std::collections::BTreeSet<RequestId>) -> bool {
        self.resident_requests().any(|(request, _)| !own.contains(&request))
    }

    /// Grant elastic state growth of the target or `head` store from a fresh
    /// domain observation. Growth changes bindings, so the queued steps are
    /// orphaned first; its release may itself free what the growth needed.
    /// Seismic's charge ledger remains authoritative: its limit enforces the
    /// grant on each added slab allocation. The slabs draw on the committed
    /// room the request slot and the reservations hold, and only what they
    /// add past it is held anew ([`StateSlabs`]). `queued` are the rows of the
    /// steps queued behind the group's, backed now and admitted by their own
    /// steps.
    pub(super) fn grant_state_growth(
        &mut self,
        bindings: &mut StateBindings,
        head: bool,
        demands: &[RowDemand],
        queued: &[RowDemand],
        banks: usize,
    ) -> Result<(), DomainError> {
        // No backing changes when neither plan adds a slab: the group's
        // demands only admit slabs already backed, so the charge stands as
        // last read.
        let claim = bindings.store(head).growth_claim(demands, queued, banks)?;
        if claim.minimum_bytes == 0 && claim.preferred_bytes == 0 {
            let store = bindings.store(head);
            self.change_state(|_, _| store.provision_with_growth(demands, queued, banks, GrowthChoice::Minimum))?;
            return Ok(());
        }
        let granularity = self.domain.device().native_allocations().granularity.max(1);
        for choice in [GrowthChoice::Preferred, GrowthChoice::Minimum] {
            // Ensure both logical pooled coverage (`lacks == 0`) and physical
            // allocatable room (`allocatable >= alloc_bytes`) hold for each
            // state pool before the store allocates its new pool block(s);
            // preferred growth falls back to minimum where it does not.
            //
            // Re-check `store_growth_alloc_bytes` across synchronous state
            // cache reclaim (`make_spare_reclaimer` / `make_prefix_reclaimer`):
            // - A failed `reserve` may have evicted retained prefixes whose
            //   rows freed pages inside existing slabs, reducing the required
            //   block growth (possibly to zero) without returning a whole block.
            // - A succeeded `reserve` may have shrunk spare slabs or returned
            //   free pool granules via `shrink_by_pool` / `return_freed_sync`,
            //   increasing the blocks `provision_with_growth` must allocate.
            let mut reserved = false;
            for _ in 0..3 {
                let (history_alloc, recurrent_alloc) =
                    store_growth_alloc_bytes(bindings.store(head), granularity, demands, queued, banks, choice)?;
                if history_alloc == 0 && recurrent_alloc == 0 {
                    reserved = true;
                    break;
                }
                if choice == GrowthChoice::Preferred
                    && self.whole_bank_resident()
                    && history_alloc.saturating_add(recurrent_alloc) > self.state_growth_room()
                {
                    break;
                }
                // Before `state_slabs.reserve` synchronously reclaims warm
                // `IdleClass` (`GraphSlots`) or retained KV `Prefix` cache:
                // 1. Shrink elastic `CacheKind::Bank` slots above `floor` first
                //    so a 2-3x drafter stays resident whenever bank headroom
                //    covers the state growth.
                // 2. Never yield the drafter for optional `GrowthChoice::Preferred`
                //    over-allocation (fall back to `GrowthChoice::Minimum`).
                // 3. Only if genuine pressure persists on `GrowthChoice::Minimum`
                //    after shrinking elastic `Bank` to `floor`, yield the
                //    optional drafter before evicting `GraphSlots` or `Prefix`.
                if !head && self.drafter_is_runtime_yieldable() {
                    let would_evict = |device: &crate::memory::ledger::Ledger| {
                        device.pool_alloc_would_evict_graph_slots_or_prefix(
                            crate::memory::ledger::PoolClass::HistoryState,
                            history_alloc,
                        ) || device.pool_alloc_would_evict_graph_slots_or_prefix(
                            crate::memory::ledger::PoolClass::RecurrentState,
                            recurrent_alloc,
                        )
                    };
                    if would_evict(self.resources.ledgers().device()) {
                        let _ = self.reclaim_elastic_bank_before_drafter_yield(
                            super::serving_heap::BankReclaimNeed::ForClaim(
                                history_alloc.saturating_add(recurrent_alloc),
                            ),
                            crate::memory::ledger::ReliefBoundary::Idle,
                        )?;
                        if would_evict(self.resources.ledgers().device()) {
                            if choice == GrowthChoice::Preferred {
                                break;
                            }
                            let _ = self.yield_drafter_under_pressure(bindings, "state growth")?;
                        }
                    }
                }
                let changes = self.resources.ledgers().changes().clone();
                let ledger = self.resources.ledgers().device();
                if let Err(short) = changes.change(|keeping| {
                    self.state_slabs
                        .reserve(&keeping.claims(), ledger, history_alloc, recurrent_alloc)
                }) {
                    let (mut after_h, mut after_r) =
                        store_growth_alloc_bytes(bindings.store(head), granularity, demands, queued, banks, choice)?;
                    if after_h < history_alloc || after_r < recurrent_alloc {
                        continue;
                    }
                    if choice == GrowthChoice::Preferred {
                        break;
                    }
                    // Shrink any remaining elastic `CacheKind::Bank` above `floor`
                    // first; only yield a runtime-yieldable optional drafter
                    // BEFORE falling back to direct retained-prefix eviction.
                    if !head && self.drafter_is_runtime_yieldable() {
                        let alloc_total = history_alloc.saturating_add(recurrent_alloc);
                        if self.reclaim_elastic_bank_before_drafter_yield(
                            super::serving_heap::BankReclaimNeed::Exact(alloc_total.max(1)),
                            crate::memory::ledger::ReliefBoundary::Idle,
                        )? > 0
                        {
                            continue;
                        }
                        if self.yield_drafter_under_pressure(bindings, "state growth prefix fallback")? > 0 {
                            continue;
                        }
                    }
                    // When `PrefixCache` holds slabs covered by committed
                    // `RequestSlot` / `Request` room while `bank_free == 0`,
                    // `CacheKind::Prefix` can read 0 so `reserve_pool_backing`
                    // could not invoke `make_prefix_reclaimer`. Evict retained
                    // prefix(es) directly and shrink/return state pools before
                    // refusing state growth.
                    let mut evicted_any = false;
                    let evict_one = self.prefix_evictor.borrow().clone();
                    if let Some(evict_one) = evict_one {
                        while after_h >= history_alloc && after_r >= recurrent_alloc {
                            if !(evict_one)() {
                                break;
                            }
                            evicted_any = true;
                            let (target_next, head_next) = self.state_slabs.protected_steps();
                            let freed = self.change_state(|this, _| -> Result<u64, DomainError> {
                                let mut rel = this.target_store.shrink_by_pool(&target_next)?;
                                if let Some(head) = &this.head_store {
                                    let h = head.shrink_by_pool(&head_next)?;
                                    rel.history += h.history;
                                    rel.recurrent += h.recurrent;
                                }
                                let mut returned = if rel.history > 0 {
                                    this.target_store
                                        .pool()
                                        .return_freed_sync(rel.history)
                                        .map_err(|error| DomainError::invariant(error.to_string()))?
                                } else {
                                    0
                                };
                                if rel.recurrent > 0 {
                                    if let Some(r_pool) = this.target_store.recurrent_pool() {
                                        returned = returned.saturating_add(
                                            r_pool
                                                .return_freed_sync(rel.recurrent)
                                                .map_err(|error| DomainError::invariant(error.to_string()))?,
                                        );
                                    }
                                }
                                Ok(returned)
                            })?;
                            (after_h, after_r) =
                                store_growth_alloc_bytes(bindings.store(head), granularity, demands, queued, banks, choice)?;
                            if freed > 0 || after_h < history_alloc || after_r < recurrent_alloc {
                                break;
                            }
                        }
                    }
                    if evicted_any {
                        continue;
                    }
                    if choice == GrowthChoice::Preferred {
                        break;
                    }
                    // State growth draws on request-slot/request-state room (`Frees::RequestState`),
                    // so capacity refusals must report `ResourceKind::RequestState` so the scheduler
                    // withdraws and preempts competing round members instead of deadlocking on
                    // `WaitsOn::Memory` under tight VRAM (e.g. sharded hybrid VLM concurrent bursts).
                    return Err(DomainError::request_short(short));
                }
                let (after_h, after_r) =
                    store_growth_alloc_bytes(bindings.store(head), granularity, demands, queued, banks, choice)?;
                if after_h <= history_alloc && after_r <= recurrent_alloc {
                    reserved = true;
                    break;
                }
                changes.change(|_| self.state_slabs.discard_pending());
            }
            if !reserved {
                if choice == GrowthChoice::Preferred {
                    continue;
                }
                let (history_alloc, recurrent_alloc) =
                    store_growth_alloc_bytes(bindings.store(head), granularity, demands, queued, banks, choice)?;
                if history_alloc > 0 || recurrent_alloc > 0 {
                    let changes = self.resources.ledgers().changes().clone();
                    let ledger = self.resources.ledgers().device();
                    changes
                        .change(|keeping| {
                            self.state_slabs
                                .reserve(&keeping.claims(), ledger, history_alloc, recurrent_alloc)
                        })
                        .map_err(DomainError::request_short)?;
                }
            }
            let store = bindings.store(head);
            let grown = self.change_state(|_, _| store.provision_with_growth(demands, queued, banks, choice));
            match grown {
                Ok(()) => return Ok(()),
                Err(error)
                    if choice == GrowthChoice::Preferred
                        && matches!(
                            &error,
                            magnitude_state::Error::Tensor(seismic::TensorError::Execution(execution))
                                if execution.capacity_refusal().is_some()
                                    || matches!(execution, seismic::ExecutionError::AllocationFailed(_))
                        ) =>
                {
                    continue;
                }
                Err(error) => {
                    let mut domain_error = DomainError::from(error);
                    if let DomainError::Capacity(ref mut capacity) = domain_error {
                        if capacity.resource == ResourceKind::DeviceMemory {
                            capacity.resource = ResourceKind::RequestState;
                        }
                    }
                    return Err(domain_error);
                }
            }
        }
        unreachable!("minimum state growth either succeeds or returns a deficit")
    }

    /// Claim `demand`, the new charge of one allocation of `kind`, by the
    /// device's ledgers as they read last
    /// (`memory::ledger::DeviceLedgers::claim`), in `claiming`, before the
    /// allocation is made in the same change; its holder marks it allocated
    /// once made and keeps it until the allocation is freed. Refused as a
    /// capacity deficit of the store short of it, for the owner's release
    /// order, or as blind where that store's reading failed.
    pub(super) fn claim_growth(
        &self,
        claiming: &crate::memory::ledger::Claiming,
        kind: crate::memory::ledger::CommittedKind,
        demand: crate::memory::ClaimDemand,
    ) -> Result<crate::memory::ledger::Held, DomainError> {
        let ledgers = self.resources.ledgers();
        ledgers.claim(claiming, self.domain.device(), kind, demand).map_err(|short| DomainError::short(short, ledgers))
    }

    /// Hold a head just bound for the class held, what it demands beyond
    /// the floor charged with its weights
    /// (`ProgramFamily::bound_head_demand`) claimed first
    /// ([`Self::claim_growth`]) in `claiming`, the binding's change, and
    /// kept with its binding. A refused claim unbinds the head.
    pub(super) fn hold_bound_head(&mut self, claiming: &crate::memory::ledger::Claiming) -> Result<(), DomainError> {
        let places = self.group_places().get();
        let demand = match self.family.bound_head_demand(places) {
            Ok(demand) => demand,
            Err(error) => {
                self.unbind(super::OptionalComponent::Drafter);
                return Err(DomainError::Input(error));
            }
        };
        if demand == crate::memory::ClaimDemand::default() {
            return Ok(());
        }
        let mut held = match self.claim_growth(claiming, crate::memory::ledger::CommittedKind::Component, demand) {
            Ok(held) => held,
            Err(refused) => {
                self.unbind(super::OptionalComponent::Drafter);
                return Err(refused);
            }
        };
        let device = self.domain.device().clone();
        let ledgers = self.resources.ledgers();
        let split_host = ledgers.has_separate_host();
        let (on_device, on_host) = ledgers.placed(&device, demand);
        let bound = held.allocate(&device, |charges| self.family.hold_bound_head(charges, places));
        if let Err(error) = bound {
            self.unbind(super::OptionalComponent::Drafter);
            return Err(match error {
                crate::resources::AllocationError::Tensor(error)
                | crate::resources::AllocationError::Workflow(seismic::WorkflowError::TensorView(error)) => {
                    growth_failure(error, split_host, on_device, on_host, "a bound head's stagings")
                }
                error => DomainError::invariant(error.to_string()),
            });
        }
        self.head_component.extend_binding(held.into_claims());
        Ok(())
    }

    /// Unbind `component`, releasing what its binding claimed.
    pub(super) fn unbind(&mut self, component: super::OptionalComponent) {
        // The binding's free and its claims' are one change.
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|_| {
            self.family.unbind_optional(component);
            match component {
                super::OptionalComponent::Drafter => self.head_component.clear_binding(),
                super::OptionalComponent::Vision => self.vision_component.clear_binding(),
            }
        });
    }


    /// Before a request's next launch reserves rows, relocate the partial
    /// last page of each of its target and head histories that a sibling
    /// fork continued (`magnitude_state::OwnedTailRelocation`), so every
    /// history keeps growing within its span limit. A relocation copies
    /// less than one page into one free page; without memory for that page
    /// the request fails with a capacity error before any launch.
    /// Moving rows changes bindings: the queued steps are orphaned before
    /// the first relocation.
    pub(super) fn relocate_tails(
        &mut self,
        bindings: &mut StateBindings,
        request: RequestId,
    ) -> Result<(), DomainError> {
        if !self.family.state_is_bound() {
            return Ok(());
        }
        self.relocate_store_tails(bindings, request, false)?;
        self.relocate_store_tails(bindings, request, true)
    }

    fn relocate_store_tails(
        &mut self,
        bindings: &mut StateBindings,
        request: RequestId,
        head: bool,
    ) -> Result<(), DomainError> {
        let store = if head {
            match self.head_store.clone() {
                Some(store) => store,
                None => return Ok(()),
            }
        } else {
            self.target_store.clone()
        };
        // `provision` resolved the queued steps: only another history can
        // block.
        loop {
            let Some(state) = self.resident(request).and_then(|resident| resident.lane(head)) else {
                return Ok(());
            };
            let demands = state.relocation_demands();
            if demands.is_empty() {
                return Ok(());
            }
            if let Err(error) = self.grant_state_growth(bindings, head, &demands, &[], 0) {
                // Synchronous `CacheKind::Prefix` reclaim during growth can
                // evict the retained checkpoint blocking a partial last page
                // (unblocking it even if no whole pool block returned to the
                // OS). Re-check `blocked_tails()` before propagating a
                // capacity refusal.
                if matches!(error, DomainError::Capacity(_))
                    && self
                        .resident(request)
                        .and_then(|resident| resident.lane(head))
                        .is_some_and(|state| state.blocked_tails().len() < demands.len())
                {
                    continue;
                }
                return Err(error);
            }
            // Re-read `blocked_tails()` after `grant_state_growth`: synchronous
            // `CacheKind::Prefix` reclaim inside growth may have evicted the
            // retained checkpoint blocking a partial last page, leaving it free
            // to grow in place. `OwnedTailRelocation::prepare` rejects an
            // unblocked page.
            let blocked = self
                .resident(request)
                .and_then(|resident| resident.lane(head))
                .expect("state checked above")
                .blocked_tails();
            for domain in blocked {
                let state = self
                    .resident_mut(request)
                    .and_then(|resident| resident.lane_mut(head).take())
                    .expect("state checked above");
                let relocation = match OwnedTailRelocation::prepare(state, domain) {
                    Ok(relocation) => relocation,
                    Err((state, error)) => {
                        *self.resident_mut(request).expect("state checked above").lane_mut(head) = Some(state);
                        return Err(error.into());
                    }
                };
                if let Err(error) = self.submit_store_copy(&store, relocation.copy()) {
                    *self.resident_mut(request).expect("state checked above").lane_mut(head) = Some(relocation.abort());
                    return Err(error);
                }
                *self.resident_mut(request).expect("state checked above").lane_mut(head) = Some(relocation.commit());
            }
            return Ok(());
        }
    }

    /// Commit the successor banks a newly opened request needs. Free banks
    /// change no bindings and leave the queued steps running.
    pub fn provision_open(&mut self, unchained: &mut Unchained<'_>) -> Result<(), DomainError> {
        self.conclude_chain()?;
        let requirements = self.open_requirements();
        self.grant_state_growth(unchained.bindings(), false, &[], &[], requirements.target_banks())?;
        if self.head_store.is_some() {
            self.grant_state_growth(unchained.bindings(), true, &[], &[], requirements.head_banks())?;
        }
        Ok(())
    }

    /// A test's shrink of the state's surplus apart from the ledger: the
    /// load frees its spare slabs and idle slots only as the ledger takes
    /// them (`ExecutorDomain::release_yielded`). The state yields its slabs
    /// beyond the live requests' next steps ([`Self::yield_state`]), and
    /// idle graph slots are released off this thread, `wake` completed once
    /// they are ([`Self::release_idle_graph_slots`]): the state's yield, and
    /// where the slots' release stands, which a later boundary finishes
    /// ([`Self::advance_slot_release`]).
    #[cfg(any(test, feature = "fixtures"))]
    pub fn shrink_state(
        &mut self,
        bindings: &mut StateBindings,
        wake: crate::CompletionWake,
    ) -> Result<StateShrink, DomainError> {
        self.conclude_chain()?;
        let mut unchained = self.unchained(bindings).expect("invariant violated: a test shrinks the state beside a chain");
        let state = self.yield_state(&mut unchained)?;
        let slots = self.release_idle_graph_slots(wake);
        Ok(StateShrink { state, slots })
    }

    /// The history granule pool backing the domain's state stores.
    pub(super) fn state_pool(&self) -> &seismic::Pool {
        self.target_store.pool()
    }

    /// All granule pools backing the domain's state stores: history pool, plus
    /// the dedicated recurrent pool when present.
    pub(super) fn state_pools(&self) -> impl Iterator<Item = &seismic::Pool> {
        std::iter::once(self.target_store.pool()).chain(self.target_store.recurrent_pool())
    }

    /// Release both stores' slabs beyond the live requests' next steps
    /// ([`Self::shrink_store`]), moving no row or bank, and return what
    /// they freed to the OS through each state pool, which empties its
    /// emptiest blocks where whole blocks fall short of it
    /// (`seismic::Pool::return_freed`): the one copy. Any queued steps are
    /// orphaned first so their launch bindings do not pin slab placement,
    /// without closing an active prompt group's class into `IdleClass`
    /// (which during `owner.provision() -> relieve()` would turn the current
    /// group's own mandatory `GroupClass` into evictable `CacheKind::GraphSlots`
    /// and livelock allocate -> close -> async-free -> retry).
    pub(super) fn yield_state(&mut self, unchained: &mut Unchained<'_>) -> Result<StateYield, DomainError> {
        let target_next = self.shrink_next_steps(false);
        let head_next = self.head_store.is_some().then(|| self.shrink_next_steps(true));
        let has_shrink = unchained.bindings().store(false).has_shrinkable(&target_next)?
            || head_next
                .as_ref()
                .map_or(Ok(false), |next| unchained.bindings().store(true).has_shrinkable(next))?;
        let has_pool = self.state_pools().any(seismic::Pool::can_return_freed);
        if !has_shrink && !has_pool {
            return Ok(StateYield { released: 0, returned: 0 });
        }
        let experts = self.measures.as_ref().and_then(|measures| measures.experts.as_ref());
        self.queue.conclude(&mut self.requests, experts, self.family.expert_bank())?;
        self.sync_queue_pinned();
        let bindings = unchained.bindings();
        let history_pool = self.target_store.pool().clone();
        let recurrent_pool = self.target_store.recurrent_pool().cloned();
        self.change_state(|this, _| {
            let mut freed = this.shrink_store(bindings, false)?;
            if this.head_store.is_some() {
                let head = this.shrink_store(bindings, true)?;
                freed.history += head.history;
                freed.recurrent += head.recurrent;
            }
            let mut returned = history_pool
                .return_freed_sync(freed.history)
                .map_err(|error| DomainError::invariant(format!("the state's history pool could not return its slabs' blocks: {error}")))?;
            if let Some(rpool) = &recurrent_pool {
                returned += rpool
                    .return_freed_sync(freed.recurrent)
                    .map_err(|error| DomainError::invariant(format!("the state's recurrent pool could not return its slabs' blocks: {error}")))?;
            }
            Ok(StateYield { released: freed.total(), returned })
        })
    }

    /// Register a one-shot completion watch for an in-flight asynchronous
    /// state-pool release, reusing any uncompleted watch already registered.
    pub(super) fn watch_state_pool_release(&mut self, wake: crate::CompletionWake) {
        if self
            .state_pool_release
            .as_ref()
            .is_some_and(|done| !done.load(std::sync::atomic::Ordering::Acquire))
        {
            return;
        }
        let done = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        self.state_pool_release = Some(done.clone());
        let pool = self
            .state_pools()
            .find(|pool| pool.releasing())
            .cloned()
            .unwrap_or_else(|| self.state_pool().clone());
        pool.wake_on_release(move || {
            done.store(true, std::sync::atomic::Ordering::Release);
            wake.complete();
        });
    }

    /// Consume a finished asynchronous state-pool release watch, if any.
    pub(super) fn take_finished_state_pool_release(&mut self) -> bool {
        if self
            .state_pool_release
            .as_ref()
            .is_some_and(|done| done.load(std::sync::atomic::Ordering::Acquire))
        {
            self.state_pool_release = None;
            true
        } else {
            false
        }
    }

    /// Whether an asynchronous memory release is under way on this domain
    /// (idle graph slots on the release thread, or state-pool blocks awaiting
    /// flight fences): a change under way whose end frees memory and advances
    /// the owner's availability epoch.
    pub fn releasing_slots(&self) -> bool {
        self.resources.releasing_slots() || self.state_pool_release.is_some()
    }

    /// At a flight boundary: consume any finished async state-pool release
    /// watch and drain settled owed blocks from the state pool(s) (so fenced
    /// granules from an earlier state shrink or rollback vacate on the next
    /// boundary once their flight ends). Returns `true` when a watched async
    /// release finished or settled blocks returned synchronously, signalling
    /// waiters on memory to retry.
    pub fn advance_state_pool_release(&mut self) -> bool {
        let mut completed = self.take_finished_state_pool_release();
        let changes = self.resources.ledgers().changes().clone();
        let owed_pools: Vec<_> = self.state_pools().filter(|pool| pool.owed() > 0).cloned().collect();
        for pool in owed_pools {
            match changes.change(|_| pool.return_freed(0)) {
                Ok(returned) if returned > 0 && !pool.releasing() => completed = true,
                Ok(_) => {}
                Err(error) => {
                    tracing::error!(%error, "state pool could not drain settled owed blocks");
                }
            }
        }
        if completed && self.chain_holder().is_none() && self.state_pool_release.is_none() {
            let ledger = self.resources.ledgers().device();
            if self.state_slabs.history_spare_owed() == 0
                && self.state_slabs.history_prefix_owed() == 0
                && !self.target_store.pool().releasing()
            {
                ledger.reconcile_pool_releasing(crate::memory::ledger::PoolClass::HistoryState);
            }
            if self.state_slabs.recurrent_spare_owed() == 0
                && self.state_slabs.recurrent_prefix_owed() == 0
                && self.target_store.recurrent_pool().is_none_or(|pool| !pool.releasing())
            {
                ledger.reconcile_pool_releasing(crate::memory::ledger::PoolClass::RecurrentState);
            }
        }
        completed
    }

    /// At a flight boundary: poll the idle graph slots' release
    /// (`AllocatedResources::released_slots`).
    pub fn advance_slot_release(&mut self) -> Option<crate::resources::SlotsReleased> {
        self.resources.released_slots()
    }

    /// Claim the prompt-group class of the group opening with `operations`:
    /// a lone prompt chunk with planned chunks behind it takes a place for
    /// each, within the load's chain capacity (a chain runs over as many
    /// passes as it needs), as many as yield at once. Each
    /// count from the most down is claimed whole or not at all
    /// ([`crate::memory::ledger::Ledger::claim_units`]): its device-side
    /// bytes on the device's ledger and its host bytes on host RAM's,
    /// never preempting a sequence and never refused; with none, the group
    /// runs with one place. Its pools' slots and the family's group buffers
    /// are then held; a device that refuses them leaves one place. Held
    /// until the group closes ([`Self::close_group`]); one still held, its
    /// close waiting for a gap, serves the group as it stands. Nothing is claimed
    /// while the measurement job's claim stands, nor while a step of the
    /// bank runs (it takes a group's places only between flights).
    /// Total target forward row count across `operations` when it exceeds
    /// `VERIFY_ROWS` (the decode-only startup arena ceiling), or `None` when
    /// every launched target graph fits in the decode floor arena.
    ///
    /// Target launches sum `op.row_count()` across all `Operation::Forward`
    /// items in the batch, so concurrent multi-request batches (e.g. 4×
    /// streaming requests totaling `> VERIFY_ROWS` rows even when each
    /// individual request is `<= VERIFY_ROWS`) must size the elastic
    /// `prefill_arena` to the summed batch rows rather than per-op `.max()`.
    fn batch_prefill_rows(operations: &[Operation]) -> Option<u64> {
        let total_rows = operations
            .iter()
            .filter_map(|op| match op {
                Operation::Forward { .. } => Some(u64::try_from(op.row_count()).unwrap_or(u64::MAX)),
                _ => None,
            })
            .fold(0u64, u64::saturating_add);
        (total_rows > magnitude_kernels::constants::VERIFY_ROWS).then_some(total_rows)
    }

    /// Whether `operations` requires a 1-place prompt prefill arena (`min_places == 1`).
    pub(super) fn operations_need_prefill_arena(&self, operations: &[Operation]) -> bool {
        let Some(total_rows) = Self::batch_prefill_rows(operations) else {
            return false;
        };
        self.family
            .group_demand_for(1, Some(total_rows))
            .is_ok_and(|d| d.device > 0)
    }

    /// Whether the currently committed `group_class` already covers any
    /// 1-place elastic prefill arena required by `operations`.
    pub(super) fn committed_group_covers_prefill_arena(&self, operations: &[Operation]) -> bool {
        let Some(total_rows) = Self::batch_prefill_rows(operations) else {
            return true;
        };
        let needed = self.family.prefill_arena_bytes_for(1, Some(total_rows));
        if needed > 0 {
            self.group_class
                .as_ref()
                .is_some_and(|class| class.arena_bytes >= needed)
        } else if self.operations_need_prefill_arena(operations) {
            self.group_class.is_some()
        } else {
            true
        }
    }

    /// Whether the currently held `IdleClass` (`CacheKind::GraphSlots`) is no
    /// wider than the mandatory 1-place prefill arena required by `operations`,
    /// so evicting it during relief would only force an identical reallocation
    /// on retry.
    pub fn idle_class_required_by(&self, operations: &[Operation]) -> bool {
        let total_rows = Self::batch_prefill_rows(operations);
        self.operations_need_prefill_arena(operations)
            && self
                .idle_class
                .held_places()
                .is_some_and(|held| held.get() <= 1)
            && self.idle_class.held_arena_bytes()
                <= self.family.prefill_arena_bytes_for(1, total_rows)
    }

    fn group_class_device_bytes(&self) -> u64 {
        let device_store = self.resources.ledgers().device().store();
        self.group_class.as_ref().map_or(0, |class| {
            class
                .claims
                .iter()
                .chain(class.idle.iter())
                .filter(|claim| claim.store() == device_store)
                .map(crate::memory::ledger::Claim::bytes)
                .sum()
        })
    }

    fn extended_reach(&self, request: RequestId, rows: usize) -> Option<u64> {
        let resident = self.resident(request)?;
        let through = claimed_through(resident.target.as_ref()?.position(), rows, self.execution.policy().method());
        (through > resident.claim.rows()).then(|| crate::memory::ledger::RequestRows::of(&self.execution).reach(through))
    }

    fn backed_demands(
        state: &SequenceState,
        own: usize,
        ahead: usize,
        reach: Option<u64>,
    ) -> (Vec<RowDemand>, Vec<RowDemand>) {
        let demands = state.demands(own);
        let mut behind = state.queued_demands(own, ahead);
        if let Some(reach) = reach {
            let unwritten = usize::try_from(reach)
                .expect("invariant violated: a reservation's rows exceed the host's")
                .saturating_sub(state.position());
            for ((behind, own), reserved) in behind.iter_mut().zip(&demands).zip(state.reservation_demands(unwritten)) {
                behind.rows = behind.rows.max(reserved.rows.saturating_sub(own.rows));
            }
        }
        (demands, behind)
    }

    fn prompt_growth_bytes(
        &self,
        bindings: &mut StateBindings,
        reads: &[UnreadPrompt],
        rows: usize,
    ) -> Result<u64, DomainError> {
        let ledger = self.resources.ledgers().device();
        let granularity = self.domain.device().native_allocations().granularity.max(1);
        let (mut launched, mut queued) = (rows, rows);
        let mut reserved = 0u64;
        let (mut demands, mut queued_demands, mut head_demands) = (Vec::new(), Vec::new(), Vec::new());
        for read in reads {
            let (Some(state), Some(resident)) = (self.target_state(read.request), self.resident(read.request)) else {
                continue;
            };
            let unread = read.prompt_rows.saturating_sub(state.position());
            let own = unread.min(launched);
            if own == 0 {
                continue;
            }
            let ahead = (unread - own).min(queued);
            launched -= own;
            queued -= ahead;
            let reach = self.extended_reach(read.request, own + ahead);
            if let Some(reach) = reach {
                reserved = reserved.saturating_add(ledger.extend_demand_bytes(&self.request_slot, &resident.claim, reach));
                if let Some(head) = &resident.head {
                    head_demands.extend(Self::backed_demands(head, 0, 0, Some(reach)).1);
                }
            }
            let (launch, behind) = Self::backed_demands(state, own, ahead, reach);
            demands.extend(launch);
            queued_demands.extend(behind);
        }
        if demands.is_empty() {
            return Ok(0);
        }
        let (history, recurrent) = store_growth_alloc_bytes(
            bindings.store(false),
            granularity,
            &demands,
            &queued_demands,
            1 + usize::from(queued < rows),
            GrowthChoice::Minimum,
        )?;
        let (head_history, head_recurrent) = if self.head_store.is_some() && !head_demands.is_empty() {
            store_growth_alloc_bytes(bindings.store(true), granularity, &[], &head_demands, 0, GrowthChoice::Minimum)?
        } else {
            (0, 0)
        };
        let est = ledger.estimate();
        let (held, physical) = (est.held_now(), est.physical_resident());
        let allocated = [history, recurrent, head_history, head_recurrent]
            .into_iter()
            .fold(0, u64::saturating_add);
        let held_after = held.saturating_add(allocated.max(reserved.saturating_sub(est.releasable_spare())));
        let physical_after = physical.saturating_add(allocated);
        Ok(held_after.max(physical_after).saturating_sub(held.max(physical)))
    }

    /// Largest sealed prefill row count `<= max_rows` whose mandatory 1-place
    /// prompt-group class (`places == 1`) fits in `device_room` bytes (or in
    /// the already-held `group_class` / `idle_class` arena).
    ///
    /// Returns `(VERIFY_ROWS as usize).min(max_rows)` when even the smallest
    /// prefill bucket above `VERIFY_ROWS` exceeds `device_room`, because
    /// batches of `<= VERIFY_ROWS` rows execute inside the startup decode floor
    /// workspace with zero elastic `prefill_arena`.
    pub(super) fn fitting_prefill_rows_for_room(
        &self,
        max_rows: usize,
        device_room: u64,
        state_growth: &mut dyn FnMut(usize) -> Result<u64, DomainError>,
    ) -> usize {
        let floor_rows = (magnitude_kernels::constants::VERIFY_ROWS as usize).min(max_rows);
        if max_rows <= floor_rows {
            return max_rows;
        }
        let device = self.domain.device();
        let max_allocation = device.info().limits().max_allocation.bytes();
        let ledgers = self.resources.ledgers();
        let held = self
            .group_class
            .as_ref()
            .map(|class| (class.arena_bytes, self.group_class_device_bytes()))
            .or_else(|| {
                self.idle_class.held_places().map(|_| {
                    let cached = ledgers.device().estimate().cache_of(crate::memory::ledger::CacheKind::GraphSlots);
                    (self.idle_class.held_arena_bytes(), cached)
                })
            });
        let mut fits = |rows: usize| -> bool {
            if rows <= floor_rows {
                return true;
            }
            let r = rows as u64;
            let arena = self.family.prefill_arena_bytes_for(1, Some(r));
            if arena > max_allocation {
                return false;
            }
            let Ok(growth) = state_growth(rows) else {
                return false;
            };
            if held.is_some_and(|(held_arena, held_bytes)| {
                held_arena >= arena && (growth == 0 || held_bytes.saturating_add(growth) <= device_room)
            }) {
                return true;
            }
            let Ok(demand) = class_demand(
                &self.execution,
                &self.resources,
                &*self.family,
                device,
                1,
                Some(r),
            ) else {
                return false;
            };
            let (on_device, _) = ledgers.placed(device, demand);
            on_device.saturating_add(growth) <= device_room
        };
        if fits(max_rows) {
            return max_rows;
        }
        for rows in crate::batching::row_classes(max_rows).into_iter().rev() {
            if rows >= max_rows {
                continue;
            }
            if rows <= floor_rows {
                return floor_rows;
            }
            if fits(rows) {
                return rows;
            }
        }
        floor_rows
    }

    /// Whether this load has an elastic expert bank whose experts are all
    /// currently resident in home slots (`all_whole_published`,
    /// `RunStage::Resident`), where evicting even one bank slot drops the
    /// model out of resident execution into SSD streaming.
    pub(crate) fn whole_bank_resident(&self) -> bool {
        self.family
            .expert_bank()
            .is_some_and(super::ElasticBank::all_whole_published)
    }

    /// Largest sealed prefill row budget `<= max_rows` expected to fit within
    /// the device's free room plus physically reclaimable caches (and any
    /// parkable drafter head on a discrete GPU). Preserves full `max_rows`
    /// throughput whenever the `max_rows` prefill arena can fit after cache
    /// reclaim, and steps down cleanly to a smaller sealed prefill row bucket
    /// (down to the zero-arena `VERIFY_ROWS` decode floor) when committed state
    /// leaves less device room than `max_rows` requires.
    ///
    /// Uses the ledger's block-accurate `releasable_spare()`,
    /// `releasable_prefix()`, `prefix_unlocked_spare()`, and `yielding_prefix()`
    /// rather than raw `CacheKind::Spare` so un-reclaimable fragmented
    /// `bank_spare` and live-request-pinned state-pool block tails never
    /// over-commit prefill rows into reactive `ShrinkPrefill` cliffs.
    ///
    /// Preserves non-yielding hot `CacheKind::Prefix` entries whenever a real
    /// prefill bucket (`> VERIFY_ROWS`) fits without evicting them, falling back
    /// to full block-accurate prefix reclaim only when needed to avoid dropping
    /// to the `VERIFY_ROWS` floor.
    ///
    /// When an elastic expert bank is 100% resident (`whole_bank_resident()`),
    /// `CacheKind::Bank` is excluded from reclaimable cache and room is bounded
    /// by `admission_reserve_ceiling()` (`bank_hold_ceiling()` on discrete
    /// GPUs) so prefill rows step down instead of evicting the resident bank.
    pub fn fitting_prefill_rows(&self, max_rows: usize) -> usize {
        let spare = self.resources.ledgers().device().estimate().releasable_spare();
        self.fitting_rows(max_rows, spare, &mut |_| Ok(0))
    }

    pub fn fitting_prompt_rows(
        &self,
        bindings: &mut StateBindings,
        max_rows: usize,
        reads: &[UnreadPrompt],
    ) -> usize {
        if !self.whole_bank_resident() || reads.is_empty() {
            return self.fitting_prefill_rows(max_rows);
        }
        let spare_the_growth_fills = 0;
        self.fitting_rows(max_rows, spare_the_growth_fills, &mut |rows| self.prompt_growth_bytes(bindings, reads, rows))
    }

    fn fitting_rows(
        &self,
        max_rows: usize,
        spare: u64,
        state_growth: &mut dyn FnMut(usize) -> Result<u64, DomainError>,
    ) -> usize {
        use crate::memory::ledger::CacheKind;
        let est = self.resources.ledgers().device().estimate();
        let mut base_reclaimable = est
            .cache_of(CacheKind::GraphSlots)
            .saturating_add(est.cache_of(CacheKind::Table))
            .saturating_add(est.cache_of(CacheKind::Drafter))
            .saturating_add(est.cache_of(CacheKind::Vision))
            .saturating_add(spare);
        if !self.whole_bank_resident() {
            base_reclaimable = base_reclaimable.saturating_add(est.cache_of(CacheKind::Bank));
        }
        base_reclaimable = base_reclaimable.saturating_add(self.group_class_device_bytes());
        if self.parks_drafter_for_prefill()
            && self.head_component.is_bound()
            && self.requests.len() <= 1
            && self.resources.ledgers().has_separate_host()
        {
            base_reclaimable =
                base_reclaimable.saturating_add(self.head_component.own_bytes().unwrap_or(0));
        }
        let room_for = |reclaimable: u64| -> u64 {
            if self.whole_bank_resident() {
                let ceiling = est.admission_reserve_ceiling();
                let base = est.held_now().max(est.physical_resident());
                ceiling.saturating_sub(base.saturating_sub(reclaimable))
            } else {
                est.free().min(est.allocatable()).saturating_add(reclaimable)
            }
        };
        let floor_rows = (magnitude_kernels::constants::VERIFY_ROWS as usize).min(max_rows);
        let preserving_hot_prefix = base_reclaimable.saturating_add(est.yielding_prefix());
        let rows = self.fitting_prefill_rows_for_room(max_rows, room_for(preserving_hot_prefix), state_growth);
        if rows > floor_rows || rows >= max_rows {
            return rows;
        }
        let all_reclaimable = base_reclaimable
            .saturating_add(est.releasable_prefix())
            .saturating_add(est.prefix_unlocked_spare());
        self.fitting_prefill_rows_for_room(max_rows, room_for(all_reclaimable), state_growth)
    }

    /// When `operations` is a single prefill forward requiring a mandatory
    /// 1-place elastic `prefill_arena` that was refused for device memory,
    /// returns the largest sealed row budget strictly smaller than its current
    /// row count that fits within currently available physical device room
    /// (down to `VERIFY_ROWS`, where `prefill_arena` is 0 bytes).
    pub fn smaller_prefill_rows(
        &self,
        operations: &[Operation],
        available_device_bytes: u64,
    ) -> Option<usize> {
        let [Operation::Forward {
            kind: WorkKind::Prefill,
            tokens,
            ..
        }] = operations
        else {
            return None;
        };
        if !self.operations_need_prefill_arena(operations) {
            return None;
        }
        let current_rows = tokens.len();
        let floor_rows = magnitude_kernels::constants::VERIFY_ROWS as usize;
        if current_rows <= floor_rows {
            return None;
        }
        let est = self.resources.ledgers().device().estimate();
        let est_room = if self.whole_bank_resident() {
            est.admission_reserve_ceiling()
                .saturating_sub(est.held_now().max(est.physical_resident()))
        } else {
            est.free()
        };
        let room = est_room.min(available_device_bytes);
        let smaller = self.fitting_prefill_rows_for_room(current_rows - 1, room, &mut |_| Ok(0));
        (smaller < current_rows).then_some(smaller.max(1))
    }

    /// Close any open prompt-group class (`group_class`) when no chain is
    /// active (`Queue::Chain` / `Queue::Opening`), moving its claims to
    /// `IdleClass` (`CacheKind::GraphSlots`). Safe to call after any refused,
    /// parked, split, or failed submission so unchained `GroupClass` bytes
    /// never leak as permanent `CommittedKind::GroupClass`.
    pub fn close_unchained_group(&mut self) -> Result<(), DomainError> {
        self.close_group()
    }

    /// Close any open unchained `group_class`; if it (or a warm `idle_class`)
    /// held more than one place (`places > 1 || buffer_places > 1`), also
    /// synchronously release the wide `IdleClass` so a mid-submit capacity
    /// retry capped at `max_places = Some(1)` recovers its VRAM immediately and
    /// never livelocks re-allocating a wide `GroupClass`. Returns `true` when
    /// a wide class was released.
    pub fn step_down_unchained_group(&mut self) -> Result<bool, DomainError> {
        let wide = self
            .group_class
            .as_ref()
            .is_some_and(|class| class.places.get() > 1 || class.buffer_places.get() > 1)
            || self
                .idle_class
                .held_places()
                .is_some_and(|places| places.get() > 1);
        self.close_group()?;
        if wide {
            self.release_idle_class_now()?;
        }
        Ok(wide)
    }

    /// Pool block unit of the ledger store governing `resource`, used to floor
    /// escalated and unsized mid-submit byte capacity relief asks.
    pub fn relief_block_unit(&self, resource: ResourceKind) -> u64 {
        match resource {
            ResourceKind::HostStaging => self.resources.ledgers().host().estimate().block_unit(),
            _ => self.resources.ledgers().device().estimate().block_unit(),
        }
    }

    /// Minimum device pool-block bytes that `grant_state_growth` will require
    /// for `operations` chained up to `places` launches (`behind_within`).
    pub(super) fn min_chained_state_alloc_bytes(
        &self,
        bindings: &mut StateBindings,
        operations: &[Operation],
        places: usize,
    ) -> Result<u64, DomainError> {
        let [operation @ Operation::Forward { request, prime, .. }] = operations else {
            return Ok(0);
        };
        let behind = self.behind_within(operations, places);
        let queued = behind.of(*request).collect::<Vec<_>>();
        let rows = operation.row_count();
        let granularity = self.domain.device().native_allocations().granularity.max(1);
        let mut total = 0u64;
        if let Some(state) = self.target_state(*request) {
            let ahead = queued.iter().copied().map(Operation::row_count).sum::<usize>();
            let reach = self.extended_reach(*request, rows + ahead);
            let (target, target_queued) = Self::backed_demands(state, rows, ahead, reach);
            let target_banks = 1 + queued.len().min(1);
            let (history_bytes, recurrent_bytes) = store_growth_alloc_bytes(
                bindings.store(false),
                granularity,
                &target,
                &target_queued,
                target_banks,
                GrowthChoice::Minimum,
            )?;
            total = total.saturating_add(history_bytes.saturating_add(recurrent_bytes));
        }
        if self.head_store.is_some() {
            let entry = prime.as_ref().map_or(0, |prime| prime.tokens.len());
            let entries = std::iter::once(prime.as_ref())
                .chain(queued.iter().copied().map(|op| match op {
                    Operation::Forward { prime, .. } => prime.as_ref(),
                    _ => None,
                }))
                .flatten()
                .map(|prime| prime.tokens.len())
                .filter(|&rows| rows > 0)
                .collect::<Vec<_>>();
            let fronts = std::iter::once(operation)
                .chain(queued.iter().copied())
                .filter(|operation| operation.chain().is_some())
                .count();
            if let (false, Some(state)) = (entries.is_empty() && fronts == 0, self.head_state(*request)) {
                let own = entry + operation.entry_rows();
                let ahead = entries.iter().sum::<usize>() - entry
                    + queued.iter().copied().map(Operation::entry_rows).sum::<usize>();
                let head = state.demands(own);
                let head_queued = state.queued_demands(own, ahead);
                let head_banks = entries.len() + fronts;
                let (history_bytes, recurrent_bytes) = store_growth_alloc_bytes(
                    bindings.store(true),
                    granularity,
                    &head,
                    &head_queued,
                    head_banks,
                    GrowthChoice::Minimum,
                )?;
                total = total.saturating_add(history_bytes.saturating_add(recurrent_bytes));
            }
        }
        Ok(total)
    }

    /// Physically reclaimable device room available to an optional multi-place
    /// `GroupClass` (`places > 1`) via `Ledger::claim_units` /
    /// `Ledger::claim_units_excluding_bank`: excludes `guarantee`,
    /// un-reclaimable `bank_spare` / pinned state-pool tails, non-yielding hot
    /// `Prefix` (bank-gated in `admit_units`), and `CacheKind::Drafter` (except
    /// when `allow_park_drafter` can park it). When an elastic expert bank is
    /// 100% resident (`whole_bank_resident()`), excludes `CacheKind::Bank` and
    /// bounds room by `admission_reserve_ceiling()` (`bank_hold_ceiling()` on
    /// discrete GPUs and live-budget `UnwiredUnified` Vulkan APUs) so optional
    /// multi-place width never crosses into resident-bank eviction.
    ///
    /// Single authority shared by `open_group_capped` (to avoid detaching a
    /// warm `IdleClass` for an upgrade that cannot fit) and `claim_group_class`.
    pub(super) fn multi_place_device_room(&self, allow_park_drafter: bool, parked_drafter: bool) -> u64 {
        use crate::memory::ledger::CacheKind;
        let est = self.resources.ledgers().device().estimate();
        let mut reclaimable = est
            .cache_of(CacheKind::GraphSlots)
            .saturating_add(est.cache_of(CacheKind::Table))
            .saturating_add(est.cache_of(CacheKind::Vision))
            .saturating_add(est.releasable_spare())
            .saturating_add(est.yielding_prefix());
        if !self.whole_bank_resident() {
            reclaimable = reclaimable.saturating_add(est.cache_of(CacheKind::Bank));
        }
        let parkable = if allow_park_drafter && !parked_drafter {
            self.head_component.own_bytes().unwrap_or(0)
        } else {
            0
        };
        let reclaimable_with_park = reclaimable.saturating_add(parkable);
        let free = est.free().saturating_sub(est.guarantee()).min(est.allocatable());
        let held_overhang = est.held_now().saturating_sub(est.budget());
        let hard_room = free
            .saturating_add(reclaimable_with_park)
            .saturating_sub(held_overhang);
        if self.whole_bank_resident() {
            let ceiling = est.admission_reserve_ceiling().saturating_sub(est.guarantee());
            let base = est.held_now().max(est.physical_resident());
            let reserve_room = ceiling.saturating_sub(base.saturating_sub(reclaimable_with_park));
            return reserve_room.min(hard_room);
        }
        hard_room
    }

    fn state_growth_room(&self) -> u64 {
        let spare_the_growth_fills = self.resources.ledgers().device().estimate().releasable_spare();
        self.multi_place_device_room(false, false).saturating_sub(spare_the_growth_fills)
    }

    /// Physically reclaimable host-store room available to an optional
    /// multi-place `GroupClass` (`places > 1`) via `Ledger::claim_units`.
    /// On split-store discrete GPUs with a live host-aperture reading
    /// (`device.host_tier_headroom()`), bounds `HostRam` room by live aperture
    /// headroom plus aperture-backed reclaimable caches (explicitly excluding
    /// pageable non-GPU-mapped `CacheKind::Table` / `HostOverflow`).
    fn multi_place_host_room(&self) -> u64 {
        let ledgers = self.resources.ledgers();
        let est = ledgers.host().estimate();
        let aperture = ledgers
            .has_separate_host()
            .then(|| self.domain.device().host_tier_headroom())
            .flatten();
        multi_place_host_room_with_aperture(&est, aperture)
    }

    /// Minimum device bytes `provision_after_open` will require for state
    /// reservation extension (`extend`) and state pool-block growth
    /// (`grant_state_growth`) across `operations` chained up to `places`
    /// launches: max of logical reservation growth beyond `request_slot` and
    /// physical pool-block allocation so neither is double-counted.
    fn min_chained_state_demand_bytes(
        &self,
        bindings: &mut StateBindings,
        operations: &[Operation],
        places: usize,
    ) -> Result<u64, DomainError> {
        let alloc = self.min_chained_state_alloc_bytes(bindings, operations, places)?;
        let [operation @ Operation::Forward { request, .. }] = operations else {
            return Ok(alloc);
        };
        let behind = self.behind_within(operations, places);
        let ahead: usize = behind.of(*request).map(Operation::row_count).sum();
        let extend = match (self.resident(*request), self.extended_reach(*request, operation.row_count() + ahead)) {
            (Some(resident), Some(reach)) => {
                self.resources
                    .ledgers()
                    .device()
                    .extend_demand_bytes(&self.request_slot, &resident.claim, reach)
            }
            _ => 0,
        };
        Ok(alloc.max(extend))
    }

    pub(super) fn open_group(&mut self, bindings: &mut StateBindings, operations: &[Operation]) -> Result<(), DomainError> {
        self.open_group_capped(bindings, operations, None)
    }

    fn open_group_capped(
        &mut self,
        bindings: &mut StateBindings,
        operations: &[Operation],
        max_places: Option<usize>,
    ) -> Result<(), DomainError> {
        let batch_prefill_rows = Self::batch_prefill_rows(operations);
        let needs_prefill_arena = self.operations_need_prefill_arena(operations);
        let needed_1place_arena = batch_prefill_rows
            .map_or(0, |rows| self.family.prefill_arena_bytes_for(1, Some(rows)));
        // A class whose close waited for a gap between flights serves this
        // group as it stands ONLY when its held prefill arena already covers
        // this batch's required workspace bytes; otherwise close and upgrade it.
        if let Some(arena_bytes) = self.group_class.as_ref().map(|class| class.arena_bytes) {
            let costs_a_bank_slot = needs_prefill_arena
                && arena_bytes > needed_1place_arena
                && self.whole_bank_resident()
                && self.min_chained_state_demand_bytes(bindings, operations, 1)? > self.state_growth_room();
            if !needs_prefill_arena || arena_bytes >= needed_1place_arena && !costs_a_bank_slot {
                return Ok(());
            }
            self.close_group()?;
            if self.group_class.is_some() {
                let need = self
                    .family
                    .group_demand_for(1, batch_prefill_rows)
                    .map_or(needed_1place_arena, |d| d.device.max(needed_1place_arena));
                return Err(DomainError::Capacity(CapacityError::new(
                    ResourceKind::DeviceMemory,
                    need,
                    0,
                )));
            }
        }
        let mut capacity = self.prompt_group_places().get();
        if let Some((wm_committed, wm_budget)) = self.multi_place_stepdown_at {
            let dev_est = self.resources.ledgers().device().estimate();
            if dev_est.committed() < wm_committed || dev_est.budget() > wm_budget {
                self.multi_place_stepdown_at = None;
            } else {
                capacity = 1;
            }
        }
        if let Some(cap) = max_places {
            capacity = capacity.min(cap.max(1));
        }
        let (chunks, min_places) = match (operations, self.behind_within(operations, capacity)) {
            ([_], super::queue::Behind::Chain { chunks }) => (chunks.len() + 1, if needs_prefill_arena { 1 } else { 2 }),
            _ if needs_prefill_arena => (1, 1),
            _ => return Ok(()),
        };
        let mandatory_need = if min_places == 1 {
            self.family
                .group_demand_for(1, batch_prefill_rows)
                .map_or(needed_1place_arena, |d| d.device.max(needed_1place_arena))
        } else {
            0
        };
        if self.measurement_claim.is_some() {
            if min_places == 1 {
                return Err(DomainError::Capacity(CapacityError::new(
                    ResourceKind::DeviceMemory,
                    mandatory_need,
                    0,
                )));
            }
            return Ok(());
        }
        // Conclude any speculative `Queue::Successor` before checking `quiet()`
        // or opening `group_class`: otherwise a pipelined lookahead step keeps
        // `queue_pinned` set and `steps_idle()` false, forcing synchronous
        // `GroupClass` `Prefix` / `Spare` / `Table` reclaim inside
        // `admit_units` to return `ReclaimOutcome::Pending` and fall through
        // into shrinking live `CacheKind::Bank` slots.
        if matches!(self.queue, super::queue::Queue::Successor(_)) {
            self.conclude_chain()?;
        }
        let Some(quiet) = self.quiet() else {
            if min_places == 1 {
                return Err(DomainError::Capacity(CapacityError::new(
                    ResourceKind::DeviceMemory,
                    mandatory_need,
                    0,
                )));
            }
            return Ok(());
        };
        // Determine the highest feasible `target_places` in `min_places..=chunks`
        // BEFORE releasing a warm `IdleClass`. Releasing `IdleClass` when the
        // multi-place upgrade (`places > held_places`) cannot actually fit
        // destroys the warm 1-place (or 2-place) arena only for
        // `claim_group_class` to step back down and re-allocate the exact same
        // class (detaching `IdleClass` and firing reclaim storms on every chunk).
        let device = self.domain.device().clone();
        let split_host = self.resources.ledgers().has_separate_host();
        let requires_head = super::operations_require_head(operations);
        let mut allow_park_drafter = self.can_park_drafter_for_prefill(operations);
        let idle_places_now = self.idle_class.held_places();
        let idle_arena_now = self.idle_class.held_arena_bytes();
        let mut target_places;
        let mut target_row_cap;
        let mut needed_target_arena;
        let mut needs_upgrade = false;
        let mut oversized_under_pressure = false;
        {
            let idle_device_bytes_now = self
                .resources
                .ledgers()
                .device()
                .estimate()
                .cache_of(crate::memory::ledger::CacheKind::GraphSlots)
                .min(self.idle_class.bytes());
            let dev_room_with_idle = self.multi_place_device_room(allow_park_drafter, false);
            let dev_room_keeping_idle = dev_room_with_idle.saturating_sub(idle_device_bytes_now);
            let host_room = if split_host { self.multi_place_host_room() } else { u64::MAX };
            target_places = chunks;
            while target_places > 1 && target_places >= min_places {
                let state_demand =
                    self.min_chained_state_demand_bytes(bindings, operations, target_places)?;
                let needed_arena = self.family.prefill_arena_bytes_for(target_places, None);
                let can_reuse_idle = idle_places_now
                    .is_some_and(|held| held.get() >= target_places && idle_arena_now >= needed_arena);
                if can_reuse_idle {
                    if state_demand <= dev_room_keeping_idle {
                        break;
                    }
                } else {
                    let demand = class_demand(
                        &self.execution,
                        &self.resources,
                        &*self.family,
                        &device,
                        target_places,
                        None,
                    )?;
                    let (on_device, on_host) = self.resources.ledgers().placed(&device, demand);
                    if on_device.saturating_add(state_demand) <= dev_room_with_idle
                        && (!split_host || on_host <= host_room)
                    {
                        break;
                    }
                }
                target_places -= 1;
            }
            if target_places < min_places {
                // Optional multi-place chain (`min_places == 2`) does not fit:
                // keep any warm `IdleClass` intact and run with 1 place.
                return Ok(());
            }
            target_row_cap = (target_places == 1).then_some(batch_prefill_rows).flatten();
            needed_target_arena = self
                .family
                .prefill_arena_bytes_for(target_places, target_row_cap);
            if let Some(held_places) = idle_places_now {
                needs_upgrade =
                    held_places.get() < target_places || idle_arena_now < needed_target_arena;
                let oversized =
                    held_places.get() > target_places || idle_arena_now > needed_target_arena;
                // Never permanently yield a 2-3x decode drafter just to keep an
                // oversized multi-place prefill `IdleClass`: resize `IdleClass`
                // down cleanly to `target_places` / `needed_target_arena`.
                let state_room_keeping_idle = if self.whole_bank_resident() {
                    self.state_growth_room().saturating_sub(idle_device_bytes_now)
                } else {
                    dev_room_keeping_idle
                };
                oversized_under_pressure = oversized
                    && (target_places < chunks
                        || self.min_chained_state_demand_bytes(bindings, operations, target_places)?
                            > state_room_keeping_idle);
            }
        }
        // Release a warm `IdleClass` when:
        // 1. The feasible `target_places` / `needed_target_arena` upgrades past
        //    what `IdleClass` holds, so old and new classes are never
        //    double-counted on the ledger or in VRAM; OR
        // 2. `IdleClass` is oversized (`held_places > target_places` or
        //    `idle_arena_now > needed_target_arena`) under VRAM pressure —
        //    either `target_places` stepped down from `chunks` because the
        //    oversized class did not fit, or keeping it leaves less than the
        //    target chain's state demand — so an oversized 2-place buffer never
        //    stays pinned while executing 1-place chunks and starving state/prefix.
        if let Some(held_places) = idle_places_now {
            if needs_upgrade || oversized_under_pressure {
                let t_idle = std::time::Instant::now();
                let idle_bytes = self.idle_class.bytes();
                let _ = self.release_idle_class_now();
                tracing::debug!(
                    idle_bytes,
                    held_places = held_places.get(),
                    chunks,
                    target_places,
                    needed_target_arena,
                    needs_upgrade,
                    oversized_under_pressure,
                    ms = format_args!("{:.1}", t_idle.elapsed().as_secs_f64() * 1000.0),
                    "released idle_class before group_class resize"
                );
            }
        }
        // Before entering `changes.change` -> `claim_group_class`, if
        // allocating the new `GroupClass` would synchronously reclaim
        // `CacheKind::GraphSlots` (`IdleClass`) or retained `CacheKind::Prefix`:
        // 1. Shrink elastic `CacheKind::Bank` slots above `floor` first when
        //    `allow_bank` permits it, keeping the 2-3x drafter resident.
        // 2. For an optional multi-place class (`!mandatory_single_place`),
        //    step down `target_places` instead of permanently killing the
        //    decode drafter.
        // 3. For a mandatory 1-place prefill arena on a discrete GPU where
        //    temporary prefill parking is permitted (`allow_park_drafter`),
        //    park with `ParkReason::Prefill` (zero 512..4096-step lockout,
        //    immediate restore at decode).
        // 4. Only as last resort on a mandatory 1-place arena after elastic
        //    bank shrink and when `ParkReason::Prefill` is unavailable, yield
        //    the runtime-yieldable drafter before evicting `GraphSlots`/`Prefix`.
        if self.drafter_is_runtime_yieldable() {
            loop {
                let can_reuse_idle_now = self.idle_class.held_places().is_some_and(|held| {
                    held.get() >= target_places
                        && self.idle_class.held_arena_bytes() >= needed_target_arena
                });
                if can_reuse_idle_now {
                    break;
                }
                let demand = class_demand(
                    &self.execution,
                    &self.resources,
                    &*self.family,
                    &device,
                    target_places,
                    target_row_cap,
                )?;
                let (on_device, _) = self.resources.ledgers().placed(&device, demand);
                if on_device == 0 {
                    break;
                }
                let mandatory_single_place = target_places == 1 && min_places == 1;
                let can_shrink_or_split = operations.len() > 1
                    || matches!(
                        operations,
                        [Operation::Forward {
                            kind: WorkKind::Prefill,
                            tokens,
                            ..
                        }] if tokens.len() > magnitude_kernels::constants::VERIFY_ROWS as usize
                    );
                let protect_whole_bank = self.whole_bank_resident() && can_shrink_or_split;
                let allow_bank = if mandatory_single_place {
                    !protect_whole_bank
                } else {
                    !self.whole_bank_resident()
                };
                let would_evict = |device: &crate::memory::ledger::Ledger| {
                    device.claim_would_evict_graph_slots_or_prefix(
                        crate::memory::ledger::CommittedKind::GroupClass,
                        on_device,
                        allow_bank,
                        !mandatory_single_place,
                    )
                };
                if !would_evict(self.resources.ledgers().device()) {
                    break;
                }
                if allow_bank {
                    let _ = self.reclaim_elastic_bank_before_drafter_yield(
                        super::serving_heap::BankReclaimNeed::ForClaim(on_device),
                        crate::memory::ledger::ReliefBoundary::Idle,
                    )?;
                    if !would_evict(self.resources.ledgers().device()) {
                        break;
                    }
                }
                if !mandatory_single_place {
                    if target_places > min_places {
                        target_places -= 1;
                        target_row_cap =
                            (target_places == 1).then_some(batch_prefill_rows).flatten();
                        needed_target_arena = self
                            .family
                            .prefill_arena_bytes_for(target_places, target_row_cap);
                        continue;
                    }
                    return Ok(());
                }
                let parked = if allow_park_drafter {
                    let changes = self.resources.ledgers().changes().clone();
                    changes.change(|keeping| self.park_drafter_for_prefill(&keeping.claims()))?
                } else {
                    false
                };
                if !parked {
                    let _ = self.yield_drafter_for_pressure_or_abort_head(
                        bindings,
                        "open_group claim",
                        requires_head,
                    )?;
                }
                allow_park_drafter = false;
                break;
            }
        }
        // A closed group's idle slots, which this group's class takes up
        // again, are kept in the change's keep phase, their allocation kept
        // (`IdleClass::reclaim`): the class's claims then hold only what it
        // grows (`class_demand` counts only slots not yet allocated). Idle
        // slots an earlier claim took are released first
        // (`follow_cache_targets`): their memory is that claim's once freed,
        // so the group runs with one place until then. Opened with none, the
        // slots idle as cache again. One change: no reading sees them free.
        let changes = self.resources.ledgers().changes().clone();
        let result = changes.change(|keeping| {
            let Some((idle_places, idle_arena_bytes, mut idle)) = self.idle_class.reclaim(&keeping) else {
                if min_places == 1 {
                    return Err(DomainError::Capacity(CapacityError::new(
                        ResourceKind::DeviceMemory,
                        mandatory_need,
                        0,
                    )));
                }
                return Ok(());
            };
            let opened = self.claim_group_class(
                &keeping.claims(),
                bindings,
                operations,
                target_places,
                min_places,
                idle_places,
                idle_arena_bytes,
                quiet,
                allow_park_drafter,
            );
            match &mut self.group_class {
                Some(class) => {
                    // Any replaced `prefill_arena` or `GroupBuffers` dropped by
                    // `hold_group_for` already freed its allocation on `idle`;
                    // trim each claim to its remaining live allocation so
                    // upgraded arenas never leave ghost bytes on the ledger.
                    for claim in &mut idle {
                        claim.fit_allocated();
                    }
                    idle.retain(|claim| claim.bytes() > 0);
                    class.idle.extend(idle);
                }
                None => self.idle_class.idle_with_arena(idle_places, idle_arena_bytes, idle),
            }
            opened
        });
        if result.is_ok() && self.group_class.is_some() {
            // Immediately refresh bank marginal valuation once `open_group`
            // commits `GroupClass` bytes so a bank at `ceiling` whose
            // `hold_without` just crossed `bank_budget()` never faces a stale
            // `Some(Value::NONE)` marginal price and shrinks instead of
            // evicting yielding caches (`Prefix` / `GraphSlots`).
            let _ = self.value_cache(None);
        }
        result
    }

    /// Whether the drafter head can safely be parked in host RAM to free device
    /// VRAM for wide single-stream target prefill: requires the settled plan to
    /// authorize parking (`parks_drafter_for_prefill`), exclusive single-request
    /// occupancy, an imported `Bound`/`Idle` drafter, a separate host store
    /// (discrete GPU), and no operation in `operations` that runs on the head.
    fn can_park_drafter_for_prefill(&self, operations: &[Operation]) -> bool {
        if !self.parks_drafter_for_prefill()
            || !self.head_component.is_bound_or_idle()
            || self.requests.len() > 1
        {
            return false;
        }
        let ledgers = self.resources.ledgers();
        if ledgers.host().store() == ledgers.device().store() {
            return false;
        }
        !super::operations_require_head(operations)
    }

    /// Park the drafter head's own `ResidentTable::Whole` weights into host RAM
    /// under a `CommittedKind::Component` host claim, unbinding its device
    /// replays and freeing its device VRAM atomically. Returns `Ok(true)` if
    /// device VRAM was freed, `Ok(false)` if host RAM could not admit the park
    /// or the drafter was not parkable.
    fn park_drafter_for_prefill(
        &mut self,
        claiming: &crate::memory::ledger::Claiming,
    ) -> Result<bool, DomainError> {
        let own_bytes = self.head_component.own_bytes()?;
        let Some(unit) = std::num::NonZeroU64::new(own_bytes) else {
            return Ok(false);
        };
        if self.vision_component.is_parked()
            && self.resources.ledgers().host().estimate().free() < own_bytes
        {
            self.vision_component.unload();
        }
        let (host_claim, units) = self.resources.ledgers().host().claim_units(
            claiming,
            crate::memory::ledger::CommittedKind::Component,
            unit,
            1,
        );
        if units != 1 {
            return Ok(false);
        }
        let began = std::time::Instant::now();
        self.family.unbind_optional(super::OptionalComponent::Drafter);
        match self.head_component.park_to_host(Some(host_claim), super::serving_heap::ParkReason::Prefill) {
            Ok(Some(bytes)) => {
                tracing::info!(
                    bytes,
                    park_ms = began.elapsed().as_secs_f64() * 1000.0,
                    "parked drafter head to host RAM for target prefill"
                );
                Ok(true)
            }
            Ok(None) => {
                self.head_component.clear_binding();
                Ok(false)
            }
            Err(error) => {
                self.head_component.clear_binding();
                Err(self.import_error(&error))
            }
        }
    }

    /// The class of `chunks` places or fewer, the most whose claims yield
    /// at once ([`Self::open_group`]): reuses any warm `idle_places` class
    /// already held in `IdleClass` without re-allocating, claims incremental
    /// growth on the device's and host RAM's ledgers apart, parks an idle/unused
    /// drafter to host RAM on discrete GPUs when wide single-stream prefill
    /// needs the VRAM, and on a physical device capacity refusal synchronously
    /// reclaims backed bank cache and retries before stepping down `places`.
    #[allow(clippy::too_many_arguments)]
    fn claim_group_class(
        &mut self,
        claiming: &crate::memory::ledger::Claiming,
        bindings: &mut StateBindings,
        operations: &[Operation],
        chunks: usize,
        min_places: usize,
        idle_places: Option<std::num::NonZeroUsize>,
        idle_arena_bytes: u64,
        quiet: super::Quiet,
        allow_park_drafter: bool,
    ) -> Result<(), DomainError> {
        let device = self.domain.device().clone();
        let limits = self.execution.policy().limits();
        let fronts = self.execution.load().chains_front();
        let split_host = self.resources.ledgers().has_separate_host();
        let batch_prefill_rows = Self::batch_prefill_rows(operations);
        // Protect a 100%-resident whole expert bank (`RunStage::Resident`) from
        // eviction when this batch can safely shrink prefill rows (`ShrinkPrefill`
        // down to the zero-arena `VERIFY_ROWS` floor) or split across requests.
        let can_shrink_or_split = operations.len() > 1
            || matches!(
                operations,
                [Operation::Forward {
                    kind: WorkKind::Prefill,
                    tokens,
                    ..
                }] if tokens.len() > magnitude_kernels::constants::VERIFY_ROWS as usize
            );
        let protect_whole_bank = self.whole_bank_resident() && can_shrink_or_split;
        let mut reclaimed_device_on_capacity = false;
        let mut reclaimed_host_on_capacity = false;
        let mut parked_drafter = false;
        let mut places = chunks;
        let mut last_refused: Option<(ResourceKind, u64, u64)> = None;
        let mut partial_idle: Vec<crate::memory::ledger::Claim> = Vec::new();
        let outcome = 'try_places: {
            while places >= min_places {
                let grown = std::num::NonZeroUsize::new(places).expect("a class of one place or more");
                let row_cap = (places == 1).then_some(batch_prefill_rows).flatten();
                let needed_arena_bytes = self.family.prefill_arena_bytes_for(places, row_cap);
                let state_alloc = if places > 1 {
                    match self.min_chained_state_demand_bytes(bindings, operations, places) {
                        Ok(bytes) => bytes,
                        Err(error) => break 'try_places Err(error),
                    }
                } else {
                    0
                };
                // Reuse the warm class already allocated in `IdleClass` with zero
                // allocations and zero frees when its held buffers, graph pools,
                // and elastic prefill arena already cover `(places, row_cap)`,
                // provided the chain's tentative state demand (`state_alloc`)
                // can also fit in multi-place reclaimable device room.
                if let Some(held_places) = idle_places
                    .filter(|held| held.get() >= places && idle_arena_bytes >= needed_arena_bytes)
                {
                    if state_alloc > 0
                        && state_alloc > self.multi_place_device_room(allow_park_drafter, parked_drafter)
                    {
                        places -= 1;
                        continue;
                    }
                    if self.resources.rehold_class(limits.class_slots(places, fronts)) {
                        self.served.borrow_mut().prompt_groups += 1;
                        self.group_class = Some(GroupClass {
                            places: grown,
                            buffer_places: held_places,
                            arena_bytes: idle_arena_bytes,
                            claims: Vec::new(),
                            idle: std::mem::take(&mut partial_idle),
                            record_seconds_at_open: self.domain.device().graph_record_seconds(),
                        });
                        break 'try_places Ok(());
                    }
                }
                let demand = match class_demand(&self.execution, &self.resources, &*self.family, &device, places, row_cap) {
                    Ok(demand) => demand,
                    Err(error) => break 'try_places Err(error),
                };
                let ledgers = self.resources.ledgers();
                // Each store's part of the class, as its allocations lie: a
                // discrete GPU's slots hold their upload regions in host RAM.
                // Short-circuit so a device refusal never reclaims host cache.
                let (on_device, on_host) = ledgers.placed(&device, demand);
                // Never allocate an oversized multi-place `GroupClass` that
                // exceeds multi-place reclaimable device/host room (or leaves
                // insufficient room for its own chained state extension/growth).
                if places > 1
                    && (on_device.saturating_add(state_alloc)
                        > self.multi_place_device_room(allow_park_drafter, parked_drafter)
                        || (split_host && on_host > self.multi_place_host_room()))
                {
                    places -= 1;
                    continue;
                }
                let mut yielded = true;
                let mut device_refused = false;
                let mut claims = Vec::with_capacity(2);
                // A 1-place prefill arena (`places == min_places == 1`) is
                // mandatory to serve the batch (refusing it fails the request
                // with HTTP 503): admit through `claim_at`, which reclaims ALL
                // caches in `Value` order (including `Prefix` and idle
                // `Drafter`) and spends guarantee room once cache is gone —
                // EXCEPT when an elastic expert bank is 100% resident
                // (`protect_whole_bank`), where we enforce
                // `admission_reserve_ceiling()` and exclude `CacheKind::Bank`
                // so any overshoot triggers `ShrinkPrefill` / `Split` instead
                // of kicking the model out of `RunStage::Resident` into SSD
                // streaming.
                // Optional multi-place width (`places > min_places` or
                // `min_places > 1`) keeps `claim_units` so it steps down
                // cleanly instead of evicting hot prefixes or spending the
                // guarantee.
                let mandatory_single_place = places == 1 && min_places == 1;
                for (index, (ledger, bytes)) in [(ledgers.device(), on_device), (ledgers.host(), on_host)].into_iter().enumerate() {
                    let Some(unit) = std::num::NonZeroU64::new(bytes) else {
                        continue;
                    };
                    if mandatory_single_place {
                        let claimed = if index == 0 && protect_whole_bank {
                            ledger.claim_within_reserve_excluding_bank(
                                claiming,
                                crate::memory::ledger::CommittedKind::GroupClass,
                                bytes,
                            )
                        } else {
                            ledger.claim_at(
                                claiming,
                                None,
                                crate::memory::ledger::CommittedKind::GroupClass,
                                bytes,
                            )
                        };
                        match claimed {
                            Ok(claim) => claims.push(claim),
                            Err(_) => {
                                yielded = false;
                                device_refused = index == 0;
                                break;
                            }
                        }
                    } else {
                        let (claim, units) = if index == 0 && self.whole_bank_resident() {
                            ledger.claim_units_excluding_bank(
                                claiming,
                                crate::memory::ledger::CommittedKind::GroupClass,
                                unit,
                                1,
                            )
                        } else {
                            ledger.claim_units(
                                claiming,
                                crate::memory::ledger::CommittedKind::GroupClass,
                                unit,
                                1,
                            )
                        };
                        claims.push(claim);
                        if units != 1 {
                            yielded = false;
                            device_refused = index == 0;
                            break;
                        }
                    }
                }
                if !yielded {
                    drop(claims);
                    // Idle `Vision` is already reclaimed synchronously inside
                    // `claim_units` (`admit_units`). Only an actively `Bound`
                    // drafter (`CommittedKind::Component`) requires a
                    // mutually-exclusive prefill phase-switch park.
                    if device_refused && allow_park_drafter && !parked_drafter {
                        parked_drafter = true;
                        match self.park_drafter_for_prefill(claiming) {
                            Ok(true) => continue,
                            Ok(false) => {}
                            Err(error) => break 'try_places Err(error),
                        }
                    }
                    let ledgers = self.resources.ledgers();
                    let dev_est = ledgers.device().estimate();
                    let host_est = ledgers.host().estimate();
                    if mandatory_single_place {
                        tracing::warn!(
                            places,
                            mandatory_single_place,
                            device_refused,
                            on_device,
                            on_host,
                            dev_free = dev_est.free(),
                            dev_guarantee = dev_est.guarantee(),
                            dev_committed = dev_est.committed(),
                            dev_bank_cache = dev_est.cache_of(crate::memory::ledger::CacheKind::Bank),
                            dev_spare_cache = dev_est.cache_of(crate::memory::ledger::CacheKind::Spare),
                            dev_prefix_cache = dev_est.cache_of(crate::memory::ledger::CacheKind::Prefix),
                            dev_graph_cache = dev_est.cache_of(crate::memory::ledger::CacheKind::GraphSlots),
                            dev_vision_cache = dev_est.cache_of(crate::memory::ledger::CacheKind::Vision),
                            dev_drafter_cache = dev_est.cache_of(crate::memory::ledger::CacheKind::Drafter),
                            dev_allocated = dev_est.allocated(),
                            dev_budget = dev_est.budget(),
                            host_free = host_est.free(),
                            host_bank_cache = host_est.cache_of(crate::memory::ledger::CacheKind::Bank),
                            "claim_group_class ledger admission refused"
                        );
                    } else {
                        tracing::debug!(
                            places,
                            device_refused,
                            on_device,
                            on_host,
                            dev_free = dev_est.free(),
                            dev_budget = dev_est.budget(),
                            "claim_group_class optional multi-place admission stepped down"
                        );
                    }
                    let dev_available = if protect_whole_bank {
                        dev_est
                            .admission_reserve_ceiling()
                            .saturating_sub(dev_est.held_now().max(dev_est.physical_resident()))
                    } else {
                        dev_est.free()
                    };
                    last_refused = Some(if device_refused || !split_host {
                        (ResourceKind::DeviceMemory, on_device, dev_available)
                    } else {
                        (ResourceKind::HostStaging, on_host, host_est.free())
                    });
                    places -= 1;
                    continue;
                }
                // Proactively reclaim aperture-backed host caches (`HostTier` /
                // `GraphSlots` / `Spare`, skipping pageable `HostOverflow`) BEFORE
                // calling `class.allocate()` when live GPU host aperture (e.g.
                // Vulkan `heap[1]`) is below `on_host + slab_margin`. If the
                // aperture remains `< on_host` after reclaim and `places > min_places`,
                // fast-forward `places` in pure arithmetic without calling doomed
                // `class.allocate()`.
                if let Err((next_places, fresh_avail)) = proactive_host_aperture_prepare(
                    ledgers.host(),
                    split_host,
                    places,
                    min_places,
                    on_host,
                    || device.host_tier_headroom(),
                ) {
                    drop(claims);
                    last_refused = Some((ResourceKind::HostStaging, on_host, fresh_avail));
                    places = next_places;
                    continue;
                }
                // The class's allocations and their record are one change: the
                // pools' slots and the group's buffers are made, each charged to
                // the claim of its store. Time only the allocation itself so
                // synchronous bank-shrink latency or step-down retries inside
                // `claim_units` are never charged into `IdleClass` rebuild cost.
                let open_started = std::time::Instant::now();
                let mut class = ledgers.holding(crate::memory::ledger::CommittedKind::GroupClass, claims);
                let held = class.allocate(&device, |charges| {
                    self.resources
                        .grow_class(charges, limits.class_slots(places, fronts))
                        .and_then(|slots| self.family.hold_group_for(charges, grown, row_cap, quiet).map(|()| slots))
                        .map(|slots| self.resources.hold_class(slots))
                });
                match held {
                    Ok(()) => {
                        let open_elapsed = open_started.elapsed().as_secs_f64();
                        self.idle_class.record_rebuild(open_elapsed, idle_places.is_some());
                        {
                            let mut served = self.served.borrow_mut();
                            served.prompt_groups += 1;
                            served.idle_class_rebuilds += 1;
                            if served.idle_class_evictions > 0 {
                                served.record_idle_class_rebuild(open_elapsed);
                            }
                        }
                        // Claimed at the class's priced demand: each claim now
                        // holds what its allocations charged, so its graphs'
                        // price, which CUDA charges to the device's own entry,
                        // is not held twice, and the class turns cache whole
                        // as it closes.
                        let mut claims = class.into_claims();
                        claims.iter_mut().for_each(crate::memory::ledger::Claim::fit_allocated);
                        self.group_class = Some(GroupClass {
                            places: grown,
                            buffer_places: grown,
                            arena_bytes: idle_arena_bytes.max(needed_arena_bytes),
                            claims,
                            idle: std::mem::take(&mut partial_idle),
                            record_seconds_at_open: self.domain.device().graph_record_seconds(),
                        });
                        break 'try_places Ok(());
                    }
                    Err(
                        crate::resources::AllocationError::Tensor(error)
                        | crate::resources::AllocationError::Workflow(seismic::WorkflowError::TensorView(error)),
                    ) => match growth_failure(error, split_host, on_device, on_host, "a prompt group's class") {
                        // The device or host driver refused the bytes: keep any
                        // partially allocated claims committed in `partial_idle`
                        // until this open finishes (so a retry or smaller
                        // `places` attaches them to `GroupClass.idle` instead of
                        // stranding `CacheKind::GraphSlots` while a group is
                        // active), synchronously reclaim backed bank cache from
                        // the refusing store once, and retry `places` before
                        // stepping down.
                        DomainError::Capacity(capacity) => {
                            let mut claims = class.into_claims();
                            claims.iter_mut().for_each(crate::memory::ledger::Claim::fit_allocated);
                            let host_store = self.resources.ledgers().host().store();
                            let partial_host: u64 = claims
                                .iter()
                                .filter(|c| c.store() == host_store)
                                .map(crate::memory::ledger::Claim::bytes)
                                .sum();
                            partial_idle.extend(claims.into_iter().filter(|claim| claim.bytes() > 0));
                            let (reclaim_ledger, reclaimed_flag, required_for_reclaim) = match capacity.resource {
                                ResourceKind::HostStaging => (
                                    self.resources.ledgers().host(),
                                    &mut reclaimed_host_on_capacity,
                                    capacity.required.max(on_host.saturating_sub(partial_host)),
                                ),
                                _ => (
                                    self.resources.ledgers().device(),
                                    &mut reclaimed_device_on_capacity,
                                    capacity.required.max(on_device),
                                ),
                            };
                            if !*reclaimed_flag && required_for_reclaim > 0 {
                                *reclaimed_flag = true;
                                let freed = if capacity.resource == ResourceKind::HostStaging {
                                    let aperture =
                                        split_host.then(|| device.host_tier_headroom()).flatten();
                                    let deficit = match aperture {
                                        Some(a) if a.available < required_for_reclaim => {
                                            required_for_reclaim.saturating_sub(a.available)
                                        }
                                        _ => required_for_reclaim,
                                    };
                                    reclaim_host_for_aperture(
                                        reclaim_ledger,
                                        split_host,
                                        aperture,
                                        required_for_reclaim,
                                        deficit,
                                        crate::memory::ledger::ReliefBoundary::Idle,
                                    )
                                } else if protect_whole_bank {
                                    reclaim_ledger.reclaim_kinds(
                                        required_for_reclaim,
                                        crate::memory::ledger::ReliefBoundary::Idle,
                                        |ck| ck != crate::memory::ledger::CacheKind::Bank,
                                    )
                                } else {
                                    reclaim_ledger.reclaim(
                                        required_for_reclaim,
                                        crate::memory::ledger::ReliefBoundary::Idle,
                                    )
                                };
                                if freed > 0 {
                                    continue;
                                }
                            }
                            // Release stranded oversized partial slots when no
                            // pre-existing warm `IdleClass` is held so they do
                            // not pin aperture/VRAM across step-down retries.
                            if idle_places.is_none() && !partial_idle.is_empty() {
                                self.resources.release_idle_slots_now(Vec::new(), None);
                                partial_idle.clear();
                            }
                            let fresh_avail = if capacity.resource == ResourceKind::HostStaging && split_host {
                                device
                                    .host_tier_headroom()
                                    .map_or(capacity.available, |r| r.available)
                            } else {
                                capacity.available
                            };
                            last_refused = Some((capacity.resource, required_for_reclaim, fresh_avail));
                            if places == min_places {
                                places -= 1;
                            } else if capacity.resource == ResourceKind::HostStaging && on_host > 0 {
                                places = fast_forward_places(places, min_places, on_host, fresh_avail);
                            } else {
                                places -= 1;
                            }
                        }
                        error => break 'try_places Err(error),
                    },
                    Err(error) => break 'try_places Err(DomainError::invariant(error.to_string())),
                }
            }
            if min_places == 1 {
                Err(DomainError::Capacity(match last_refused {
                    Some((resource, required, available)) => CapacityError::new(resource, required, available),
                    None => CapacityError::unspecified(ResourceKind::DeviceMemory),
                }))
            } else {
                Ok(())
            }
        };
        if !partial_idle.is_empty() {
            self.idle_class.idle(None, partial_idle);
        }
        outcome
    }

    /// Close the group whose class is held, once no chain of it is under
    /// way: its pools mark slots beyond one place idle (`release_class`),
    /// and both its graph slots and warm group buffers stay allocated in
    /// `IdleClass` (`CacheKind::GraphSlots`) until either the next
    /// [`Self::open_group`] reclaims them in place (zero alloc/free thrash)
    /// or real memory pressure takes `CacheKind::GraphSlots` and
    /// [`Self::release_yielded`] frees them whole. Only between flights
    /// ([`Self::quiet`]); otherwise the next close does it.
    pub(super) fn close_group(&mut self) -> Result<(), DomainError> {
        if matches!(self.queue, super::queue::Queue::Chain(_) | super::queue::Queue::Opening(_)) {
            return Ok(());
        }
        // The held class, its claims with it, is the one record that a
        // group holds more than one place: the pools hold its places from
        // its open to its close alone.
        let (GroupClass { buffer_places, arena_bytes, claims, idle, record_seconds_at_open, .. }, _quiet) = match (self.group_class.take(), self.quiet()) {
            (Some(class), Some(quiet)) => (class, quiet),
            (class, _) => {
                self.group_class = class;
                return Ok(());
            }
        };
        let graph_record_s = (self.domain.device().graph_record_seconds() - record_seconds_at_open).max(0.0);
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|_| {
            self.resources.release_class();
            self.idle_class.idle_with_arena(Some(buffer_places), arena_bytes, claims);
            self.idle_class.idle(None, idle);
            // On backends that update graphs in-flight (CUDA), first-time cold
            // graph capture before any `IdleClass` eviction (`idle_class_evictions == 0`)
            // is one-time compilation, not an eviction rebuild cost; only charge
            // `graph_record_s` into `IdleClass` valuation once an eviction has
            // occurred (matching `ownership.rs`) or on backends where each slot
            // records its own command buffers.
            let attribute_record_s = !self.execution.device().backend().graphs_update_in_flight()
                || self.served.borrow().idle_class_evictions > 0;
            if attribute_record_s && graph_record_s > 0.0 {
                self.idle_class.record_rebuild(graph_record_s, true);
                let total_rebuild = self.idle_class.rebuild_seconds();
                self.served.borrow_mut().record_idle_class_rebuild(total_rebuild);
            }
            self.value_idle_class();
            Ok::<(), DomainError>(())
        })?;
        // Immediately refresh bank marginal valuation once `IdleClass` enters
        // `CacheKind::GraphSlots` so an over-budget `IdleClass` cannot face a
        // stale `Value::NONE` bank marginal price and trigger a bank shrink
        // before the next valuation boundary.
        let _ = self.value_cache(None);
        Ok(())
    }

    /// The relief that covers `lacks` bytes of `resource`, the memory of
    /// the store a claim was refused in, taking what `allow` admits
    /// (`memory::ledger::Ledger::plan_relief`); none where nothing covers it
    /// or the resource is no store's.
    pub fn plan_relief(&self, resource: ResourceKind, lacks: u64, allow: crate::memory::ledger::Relief) -> Option<crate::memory::ledger::ReliefPlan> {
        self.plan_relief_excluding(resource, lacks, allow, &std::collections::BTreeSet::new())
    }

    pub fn plan_relief_excluding(
        &self,
        resource: ResourceKind,
        lacks: u64,
        allow: crate::memory::ledger::Relief,
        exhausted: &std::collections::BTreeSet<crate::memory::ledger::EntryId>,
    ) -> Option<crate::memory::ledger::ReliefPlan> {
        use crate::memory::ledger::Frees;
        let ledgers = self.resources.ledgers();
        let (ledger, frees) = match resource {
            ResourceKind::RequestState => (ledgers.device(), Frees::RequestState),
            ResourceKind::DeviceMemory => (ledgers.device(), Frees::Room),
            ResourceKind::HostStaging => (ledgers.host(), Frees::Room),
            _ => return None,
        };
        let aperture = (resource == ResourceKind::HostStaging && ledgers.has_separate_host())
            .then(|| self.domain.device().host_tier_headroom())
            .flatten();
        plan_relief_excluding_with_aperture(ledger, resource, lacks, allow, frees, exhausted, aperture)
    }

    /// Carry out `plan` whole in its store (`memory::ledger::Ledger::execute`):
    /// its cache yields now, each holder freeing it at its next release; its
    /// requests are the owner's to evict.
    pub fn execute_relief(&self, plan: crate::memory::ledger::ReliefPlan) -> crate::memory::ledger::Owed {
        let ledgers = self.resources.ledgers();
        match ledgers.keeping(&plan.store()) {
            Some(ledger) => ledger.change(|keeping| {
                ledger.execute(&keeping.claims(), plan, crate::memory::ledger::ReliefBoundary::Idle)
            }),
            None => panic!("invariant violated: a relief plan of a store the load does not reach"),
        }
    }

    /// Hold `bytes` of device memory for the service's measurement job
    /// beside the model, in place of any grant before, which is dropped
    /// first: a grant on the device's ledger
    /// (`memory::ledger::GrantRole::Measurement`), taken of free room beside
    /// the guarantee and reclaimable cache (synchronously reclaiming bank
    /// cache in rank order before admitting the grant);
    /// the job's footprint is credited against it once its process is named
    /// ([`Self::attach_measurement_process`]), so the job's growth is never
    /// read as others'. The bank's own traffic is held
    /// (`ElasticBank::hold_traffic`), so the job measures beside none of the
    /// load's copies or reads. A growth or the host tier's backing running
    /// ends at its next slot (`ElasticBank::stop_growths`): held, its slots
    /// would wait for the grant's release, which waits for the job's end.
    /// Short (`memory::ledger::Short`), nothing is held, and the job waits
    /// for the next quiet period.
    pub fn claim_measurement_room(&mut self, bytes: u64) -> Result<(), crate::memory::ledger::Short> {
        self.measurement_claim = None;
        let ledger = self.resources.ledgers().device();
        let grant = ledger.change(|keeping| ledger.grant(&keeping.claims(), crate::memory::ledger::GrantRole::Measurement, bytes))?;
        if let Some(bank) = self.family.expert_bank() {
            bank.stop_growths();
        }
        let traffic = self.hold_expert_traffic();
        self.measurement_claim = Some(MeasurementClaim { grant, _traffic: traffic });
        Ok(())
    }

    /// The measurement job holding the room runs as `process`: its
    /// footprint is credited against its grant from now until the room is
    /// released. Nothing where no grant is held (it was released first).
    pub fn attach_measurement_process(&mut self, process: seismic::ProcessId) {
        if let Some(claim) = &self.measurement_claim {
            claim.grant.attach(process);
        }
    }

    /// Hold the expert bank's own traffic until the returned hold drops
    /// (`ElasticBank::hold_traffic`): what a measurement beside the load,
    /// the job's or a tool's in its own process, holds while it runs. None
    /// without a bank, which has no traffic.
    pub fn hold_expert_traffic(&self) -> Option<TrafficHold> {
        self.family.expert_bank().map(|bank| bank.hold_traffic())
    }

    /// Whether the expert bank's traffic is held and none of it runs; a
    /// load without a bank has none.
    pub fn expert_traffic_quiet(&self) -> bool {
        self.family.expert_bank().is_none_or(|bank| bank.traffic_quiet())
    }

    /// Wait until the expert bank's traffic, held, is quiet
    /// (`ElasticBank::wait_traffic_quiet`); at once without a bank.
    pub fn wait_expert_traffic_quiet(&self) -> Result<(), DomainError> {
        self.family.expert_bank().map_or(Ok(()), |bank| bank.wait_traffic_quiet())
    }

    /// The measurement job ended: its committed claim is released, and the
    /// bank's traffic runs again.
    pub fn release_measurement_room(&mut self) {
        // Its claim and its hold of the bank's traffic drop with it.
        self.measurement_claim = None;
    }

    /// The store `kind` storage is placed in first; none where the
    /// executor places none.
    pub(super) fn store_of(&self, kind: seismic::Contract) -> Option<seismic::StoreId> {
        let device = self.domain.device();
        storage_store(device.topology(), device.info(), kind)
    }


    /// The places of the prompt-group class held now: one, or an open
    /// group's ([`Self::open_group`]), read from its held class alone: a
    /// chain runs at most that many launches.
    pub fn group_places(&self) -> std::num::NonZeroUsize {
        self.group_class.as_ref().map_or(std::num::NonZeroUsize::MIN, |class| class.places)
    }

    /// Maximum prompt chunks one uncontended prompt-group pass chains right
    /// now: `1` when an elastic expert bank already holds every expert in its
    /// home slots (`all_whole_published`, `RunStage::Resident`, where there
    /// are zero streaming misses to amortize across chained chunks), otherwise
    /// `min(chain_capacity, load.pass(limits))`. Single owner shared by
    /// `open_group_capped` and periodic prefix checkpoint stride alignment.
    pub fn prompt_group_places(&self) -> std::num::NonZeroUsize {
        if self.whole_bank_resident() {
            return std::num::NonZeroUsize::MIN;
        }
        let places = self
            .chain_capacity()
            .get()
            .min(self.execution.load().pass(self.execution.policy().limits()).get());
        std::num::NonZeroUsize::new(places).unwrap_or(std::num::NonZeroUsize::MIN)
    }

    /// Total prompt groups opened so far on this domain.
    pub fn served_prompt_groups(&self) -> u64 {
        self.served.borrow().prompt_groups
    }

    /// The slots the expert bank commits now; none without an elastic bank.
    pub fn expert_bank_slots(&self) -> Option<u64> {
        self.family.expert_bank().map(|bank| bank.slots())
    }

    /// Where the load's routed experts are now (`ElasticBank::residency`);
    /// none without an elastic bank.
    pub fn expert_residency(&self) -> Result<Option<super::ExpertResidency>, DomainError> {
        self.family.expert_bank().map(|bank| bank.residency()).transpose()
    }

    /// Starve the expert bank's host for `duration` from now
    /// (`ExpertBank::starve`): a test's way to end the waits of the steps
    /// it submits meanwhile before their answers.
    #[cfg(test)]
    pub(crate) fn starve_expert_host(&self, duration: std::time::Duration) {
        let starved = self.family.expert_bank().is_some_and(|bank| bank.starve(duration));
        assert!(starved, "a streamed load's host is starved");
    }

    /// At a flight boundary: advance the expert bank's running resize
    /// (`ElasticBank::advance`), `wake` completed as it progresses. A
    /// finished one is returned, its credit Seismic's measured change of the
    /// bank's charge, with what it held the submitting thread by source; a
    /// growth's heap claim is released and the static
    /// holding, which charges the bank, follows either.
    pub fn advance_expert_bank(
        &mut self,
        wake: crate::CompletionWake,
    ) -> Result<Option<(super::BankResized, super::ThreadHeld)>, DomainError> {
        let started = std::time::Instant::now();
        let Some(finished) = self.family.expert_bank().map(|bank| bank.advance(wake)).transpose()? else {
            return Ok(None);
        };
        // A cut asked beside a chain may be answered here, beginning.
        self.note_running_cut();
        let Some(finished) = finished else {
            self.resize_held.hold(started, super::HeldSource::Advance);
            return Ok(None);
        };
        let bank = self.family.expert_bank().expect("a resize finished of the load's expert bank");
        let holding = finished.holding();
        let tier = bank.holding_storage(holding)?;
        match &finished {
            super::BankResized::GrowthRefused { .. }
            | super::BankResized::Grown { refused: Some(_), .. }
            | super::BankResized::Stopped { .. } => {
                // Never poison `last_grow_pause` with a refused or stopped
                // growth's contention stall.
                self.pending_grow_seconds[tier.index()] = None;
                // Caller preemption (`preempted: true`, including synchronous
                // bank reclaim stopping an in-flight growth) is not a capacity
                // refusal and must not latch `growth_refused`.
                let preempted_stop = matches!(
                    &finished,
                    super::BankResized::Stopped { preempted: true, .. }
                );
                if preempted_stop {
                    self.growth_refused[tier.index()] = None;
                } else {
                    let ledger = self.resources.ledgers().of(tier);
                    let est = ledger.estimate();
                    let idle_bytes_in_store = self.idle_class.bytes_in(&ledger.store());
                    let slots = match tier {
                        crate::planning::BankTier::Host => bank.host_slots(),
                        crate::planning::BankTier::Bank => bank.slots(),
                    };
                    self.growth_refused[tier.index()] = Some(super::GrowthRefusal::record(
                        self.growth_refused[tier.index()],
                        &est,
                        tier,
                        slots,
                        idle_bytes_in_store,
                        std::time::Instant::now(),
                    ));
                }
            }
            super::BankResized::Grown { refused: None, to, .. } => {
                let now = std::time::Instant::now();
                if let Some(refusal) = self.growth_refused[tier.index()].as_mut() {
                    if *to > refusal.ceiling_slots {
                        self.growth_refused[tier.index()] = None;
                    } else {
                        let ledger = self.resources.ledgers().of(tier);
                        let est = ledger.estimate();
                        let idle_bytes_in_store = self.idle_class.bytes_in(&ledger.store());
                        refusal.note_partial_below_ceiling(&est, tier, idle_bytes_in_store, now);
                    }
                }
                if let Some(pause) = self.pending_grow_seconds[tier.index()].take() {
                    self.last_grow_pause[tier.index()] = Some((pause, now));
                }
            }
            super::BankResized::Shrunk { .. } => {
                self.pending_grow_seconds[tier.index()] = None;
                self.last_grow_pause[tier.index()] = None;
                if let Some(refusal) = self.growth_refused[tier.index()].as_mut() {
                    let est = self.resources.ledgers().of(tier).estimate();
                    refusal.note_shrink(&est, tier);
                }
            }
        }
        let held = self.resize_held.finish(started, tier, holding);
        Ok(Some((finished, held)))
    }

    /// Record `resize`, a finished resize of the expert bank's `holding`
    /// ([`Self::advance_expert_bank`]), as that holding's last
    /// (`ElasticBank::record_resize`).
    pub fn record_expert_resize(&self, holding: super::BankHolding, resize: super::BankResize) {
        self.family
            .expert_bank()
            .expect("a finished resize is of the load's expert bank")
            .record_resize(holding, resize);
    }

    /// Release graph activations and output slots grown beyond the arena's
    /// class that no request or launch holds, on the load's release thread
    /// (`AllocatedResources::release_idle_slots`), `wake` completed once
    /// they are released: whether a release began; while one runs nothing
    /// more is released until a boundary finishes it.
    #[cfg(any(test, feature = "fixtures"))]
    fn release_idle_graph_slots(&mut self, wake: crate::CompletionWake) -> SlotRelease {
        if self.resources.releasing_slots() {
            return SlotRelease::Running;
        }
        let retired = if self.idle_class.held_places().is_some() {
            if let Some(quiet) = self.quiet() {
                let changes = self.resources.ledgers().changes().clone();
                changes.change(|_| self.family.release_group(quiet)).ok().flatten()
            } else {
                None
            }
        } else {
            None
        };
        match self.resources.release_idle_slots(self.idle_class.release(), retired, wake) {
            true => SlotRelease::Began,
            false => SlotRelease::None,
        }
    }

    fn shrink_next_steps(&self, head: bool) -> magnitude_state::NextSteps {
        // A live request's steps in flight (its next, and the one queued
        // behind it where the load pipelines or chains) each append a row
        // and take a successor bank, and every row its reservation holds is
        // backed from its open ([`Self::back_reservation`]): room the
        // shrink keeps, as no surplus.
        let steps = self.execution.policy().limits().target_successor_banks();
        let mut rows = Vec::new();
        let mut count = 0usize;
        for (_, resident) in self.resident_requests() {
            if let Some(state) = resident.lane(head) {
                rows.extend(state.reservation_demands(resident.unwritten_rows().max(steps)));
                count += 1;
            }
        }
        magnitude_state::NextSteps { rows, banks: steps * count }
    }

    /// Release one store's slabs beyond the room its live requests'
    /// reservations and next steps claim
    /// (`magnitude_state::StoreBindings::shrink_by_pool`), moving no row or bank:
    /// the bytes of the granules released in each state pool.
    fn shrink_store(&mut self, bindings: &mut StateBindings, head: bool) -> Result<magnitude_state::ShrinkRelease, DomainError> {
        let next = self.shrink_next_steps(head);
        Ok(bindings.store(head).shrink_by_pool(&next)?)
    }

    fn submit_store_copy(
        &mut self,
        store: &Rc<StateStore>,
        copy: &StoreCopy,
    ) -> Result<(), DomainError> {
        let max_rows = self.execution.policy().limits().max_launch_rows;
        for start in (0..copy.rows()).step_by(max_rows) {
            let end = (start + max_rows).min(copy.rows());
            let chunk = copy.chunk(start, end);
            let workspace = self
                .resources
                .state_graph()
                .acquire_workspace()
                .map_err(DomainError::Capacity)?;
            let class_rows = crate::batching::row_class(chunk.rows())
                .expect("invariant violated: a store copy has no prepared row class");
            let batch = crate::batching::ValidatedStateBatch::copy(
                chunk.copies().to_vec(),
                chunk.row_capacity(),
                class_rows,
            )
            .map_err(|error| DomainError::invariant(error.to_string()))?;
            let inputs = StateLaunchInputs::new(batch, StateWork::StoreCopy(chunk), workspace);
            let launch = ValidatedStateLaunch::new(inputs, store, None, self.domain.id())
                .map_err(|(_, error)| DomainError::invariant(error.to_string()))?;
            let submission = self
                .family
                .submit_state(launch)
                .map_err(|(error, _)| DomainError::from(error))?;
            submission.finish().map_err(DomainError::Device)?;
        }
        Ok(())
    }
}

/// Physical device bytes of the `(history, recurrent)` pool blocks that `store`
/// must allocate for `(demands, queued, banks)` under `choice`, rounded to
/// `granularity`. When `store` has no separate recurrent pool, all block bytes
/// are returned in the history element and the recurrent element is `0`.
fn store_growth_alloc_bytes(
    store: &mut magnitude_state::StoreBindings,
    granularity: u64,
    demands: &[RowDemand],
    queued: &[RowDemand],
    banks: usize,
    choice: GrowthChoice,
) -> Result<(u64, u64), DomainError> {
    let history_block_held = store
        .pool()
        .block_bytes()
        .checked_next_multiple_of(granularity)
        .expect("invariant violated: history pool block size overflows");
    let recurrent_block_held = store
        .recurrent_pool()
        .map(|pool| {
            pool.block_bytes()
                .checked_next_multiple_of(granularity)
                .expect("invariant violated: recurrent pool block size overflows")
        })
        .unwrap_or(0);
    let (history_blocks, recurrent_blocks) =
        store.growth_pool_blocks(demands, queued, banks, choice)?;
    let history = history_blocks
        .checked_mul(history_block_held)
        .expect("invariant violated: history state pool block growth overflows");
    let recurrent = recurrent_blocks
        .checked_mul(recurrent_block_held)
        .expect("invariant violated: recurrent state pool block growth overflows");
    Ok((history, recurrent))
}

/// The bytes of the load `execution`'s request slot
/// (`CommittedKind::RequestSlot`): one request's opening reservation, of a
/// minimal 1-row request (`RequestRows::opening(1)`), by the page
/// rule its reservations are sized by (`LoadShape::state_bytes`); at least
/// the state stores' first slabs, which construction backs as granules
/// within it.
pub fn request_slot_bytes(execution: &ExecutionPlan) -> Result<u64, String> {
    Ok(execution.resources().request_slot_bytes())
}

/// The row a sequence's state claim reaches through a group that advances
/// it `rows` (its own and those queued behind it) from `position`: those
/// rows, and the most speculative rows its drafter adds past them
/// (`PlannedMethod::draft_rows`, none undrafted), so no row a step writes
/// is outside its claim.
pub(crate) fn claimed_through(position: usize, rows: usize, method: crate::PlannedMethod) -> u64 {
    (position + rows + method.draft_rows()) as u64
}

/// A closed group's class's idle graph slots and warm group buffers beyond one
/// place, until their pools and family release them: their one owner. Each is
/// cache (`CacheKind::GraphSlots`), its allocation kept, which any real
/// pressure claim or shortage may take in process (background bank growth
/// never cannibalizes it); the slots and buffers are then released whole,
/// never reused, as their memory is that claim's once freed
/// ([`ExecutorDomain::release_yielded`]). A class that opens again keeps them
/// in place with zero alloc/free thrash ([`Self::reclaim`]).
#[derive(Default)]
pub(super) struct IdleClassInner {
    /// Warm group buffers' places held by `family` (`hold_group`) while idle.
    pub(super) places: Option<std::num::NonZeroUsize>,
    /// Held elastic `prefill_arena` size (bytes) currently backed in `family`
    /// while idle (`0` when no elastic prefill arena is held).
    pub(super) arena_bytes: u64,
    pub(super) cached: Vec<crate::memory::ledger::Cached>,
    /// Measured wall-clock seconds to allocate and warm this group class from
    /// cold (`claim_group_class`), used to value `CacheKind::GraphSlots` on the
    /// ledger in the same seconds-per-byte units as `CacheKind::Bank`.
    /// `None` until measured at runtime.
    pub(super) rebuild_seconds: Option<f64>,
}

impl IdleClassInner {
    pub(super) fn bytes(&self) -> u64 {
        self.cached.iter().map(crate::memory::ledger::Cached::bytes).sum()
    }

    pub(super) fn detached_bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.cached
            .iter()
            .filter(|cached| cached.store() == *store)
            .map(crate::memory::ledger::Cached::total_bytes)
            .sum()
    }

    pub(super) fn release(&mut self) -> Vec<crate::memory::ledger::Cached> {
        self.places = None;
        self.arena_bytes = 0;
        self.rebuild_seconds = None;
        std::mem::take(&mut self.cached)
    }
}

/// A closed group's class's idle graph slots and warm group buffers beyond one
/// place, until their pools and family release them: their one owner. Each is
/// cache (`CacheKind::GraphSlots`), its allocation kept, backed by a
/// synchronous [`crate::memory::ledger::LocalReclaimer`] so admission and
/// relief reclaim it strictly by `Value`. A class that opens again keeps them
/// in place with zero alloc/free thrash ([`Self::reclaim`]).
#[derive(Default)]
pub(super) struct IdleClass {
    inner: Rc<RefCell<IdleClassInner>>,
    device_store: Option<seismic::StoreIdentity>,
    device_reclaimer: Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>,
    host_reclaimer: Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>,
}

impl IdleClass {
    pub(super) fn weak(&self) -> std::rc::Weak<RefCell<IdleClassInner>> {
        Rc::downgrade(&self.inner)
    }

    pub(super) fn attach_reclaimers(
        &mut self,
        device_store: seismic::StoreIdentity,
        device: std::sync::Arc<crate::memory::ledger::LocalReclaimer>,
        host: std::sync::Arc<crate::memory::ledger::LocalReclaimer>,
    ) {
        self.device_store = Some(device_store);
        self.device_reclaimer = Some(device);
        self.host_reclaimer = Some(host);
        #[cfg(any(test, feature = "fixtures"))]
        {
            for cached in &self.inner.borrow().cached {
                cached.set_reclaim(self.reclaim_policy_for(&cached.store()));
            }
        }
    }

    pub(super) fn revoke_reclaimers(&self) {
        if let Some(reclaimer) = &self.device_reclaimer {
            reclaimer.revoke();
        }
        if let Some(reclaimer) = &self.host_reclaimer {
            reclaimer.revoke();
        }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(super) fn detach_reclaimers(&mut self) {
        self.revoke_reclaimers();
        self.device_reclaimer = None;
        self.host_reclaimer = None;
    }

    fn reclaim_policy_for(&self, store: &seismic::StoreIdentity) -> crate::memory::ledger::Reclaim {
        let slot = match &self.device_store {
            Some(device) if device == store => &self.device_reclaimer,
            Some(_) => &self.host_reclaimer,
            None => &self.device_reclaimer,
        };
        match slot {
            Some(reclaimer) => crate::memory::ledger::Reclaim::Backed(
                std::sync::Arc::downgrade(reclaimer) as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
            ),
            None => crate::memory::ledger::Reclaim::Unbacked,
        }
    }

    pub(super) fn reclaim_policies(&self) -> (crate::memory::ledger::Reclaim, crate::memory::ledger::Reclaim) {
        let policy = |slot: &Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>| match slot {
            Some(reclaimer) => crate::memory::ledger::Reclaim::Backed(
                std::sync::Arc::downgrade(reclaimer) as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
            ),
            None => crate::memory::ledger::Reclaim::Unbacked,
        };
        (policy(&self.device_reclaimer), policy(&self.host_reclaimer))
    }

    pub(super) fn record_rebuild(&mut self, seconds: f64, incremental: bool) {
        if seconds.is_finite() && seconds >= 0.0 {
            let mut inner = self.inner.borrow_mut();
            if incremental {
                inner.rebuild_seconds = Some(inner.rebuild_seconds.unwrap_or(0.0) + seconds);
            } else {
                inner.rebuild_seconds = Some(seconds);
            }
        }
    }

    pub(super) fn record_rebuild_floor(&mut self, seconds: f64) {
        if seconds.is_finite() && seconds > 0.0 {
            let mut inner = self.inner.borrow_mut();
            inner.rebuild_seconds = Some(match inner.rebuild_seconds {
                Some(cur) => cur.max(seconds),
                None => seconds,
            });
        }
    }

    pub(super) fn measured_rebuild_seconds(&self) -> Option<f64> {
        self.inner.borrow().rebuild_seconds
    }

    pub(super) fn rebuild_seconds(&self) -> f64 {
        self.inner.borrow().rebuild_seconds.unwrap_or(0.0)
    }

    pub(super) fn bytes(&self) -> u64 {
        self.inner.borrow().bytes()
    }

    pub(super) fn bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.inner
            .borrow()
            .cached
            .iter()
            .filter(|cached| cached.store() == *store)
            .map(crate::memory::ledger::Cached::bytes)
            .sum()
    }

    /// Total device backing in `store` (`bytes + releasing`) owned by this
    /// idle class and detached when its prompt group retires, preserved even
    /// after ledger eviction moves part or all of `bytes` into `releasing`.
    pub(super) fn detached_bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.inner.borrow().detached_bytes_in(store)
    }

    pub(super) fn value(&self, value: crate::memory::ledger::Value) {
        for cached in &self.inner.borrow().cached {
            cached.value(value);
        }
    }

    pub(super) fn value_in(&self, store: &seismic::StoreIdentity, value: crate::memory::ledger::Value) {
        for cached in &self.inner.borrow().cached {
            if cached.store() == *store {
                cached.value(value);
            }
        }
    }
    /// Idle `claims`, a class's committed in place, as cache, recording
    /// `places` if the family holds warm group buffers for them.
    pub(super) fn idle(
        &mut self,
        places: Option<std::num::NonZeroUsize>,
        claims: impl IntoIterator<Item = crate::memory::ledger::Claim>,
    ) {
        self.idle_with_arena(places, 0, claims);
    }

    /// Like [`Self::idle`], also recording the held elastic `prefill_arena`
    /// size (`arena_bytes`) so a larger prompt transparently upgrades it.
    pub(super) fn idle_with_arena(
        &mut self,
        places: Option<std::num::NonZeroUsize>,
        arena_bytes: u64,
        claims: impl IntoIterator<Item = crate::memory::ledger::Claim>,
    ) {
        let mut inner = self.inner.borrow_mut();
        if let Some(places) = places {
            inner.places = Some(inner.places.map_or(places, |cur| cur.max(places)));
        }
        inner.arena_bytes = inner.arena_bytes.max(arena_bytes);
        inner.cached.extend(claims.into_iter().map(|claim| {
            let reclaim = self.reclaim_policy_for(&claim.store());
            claim.into_cache(crate::memory::ledger::CacheKind::GraphSlots, reclaim)
        }));
    }

    /// Warm group buffers' places currently held by `family` while idle.
    pub(super) fn held_places(&self) -> Option<std::num::NonZeroUsize> {
        self.inner.borrow().places
    }

    /// Held elastic `prefill_arena` size (bytes) currently backed by `family`
    /// while idle.
    pub(super) fn held_arena_bytes(&self) -> u64 {
        self.inner.borrow().arena_bytes
    }

    /// Whether a claim took any of the slots' cache in process: they then
    /// hold memory the ledger lent, and are released at once.
    pub(super) fn taken(&self) -> bool {
        self.inner.borrow().cached.iter().any(|cached| cached.releasing() > 0)
    }

    /// Every slot's cache, handed to their release
    /// (`AllocatedResources::release_idle_slots`).
    pub(super) fn release(&mut self) -> Vec<crate::memory::ledger::Cached> {
        self.inner.borrow_mut().release()
    }

    /// The slots and warm buffers kept whole for a class that takes them up
    /// again, in its change's keep phase
    /// ([`crate::memory::ledger::Keeping::keep`]): none, every slot left idle,
    /// where an earlier claim took any of them.
    fn reclaim(
        &mut self,
        keeping: &crate::memory::ledger::Keeping,
    ) -> Option<(Option<std::num::NonZeroUsize>, u64, Vec<crate::memory::ledger::Claim>)> {
        let mut inner = self.inner.borrow_mut();
        match keeping.keep(std::mem::take(&mut inner.cached), crate::memory::ledger::CommittedKind::GroupClass) {
            Ok(claims) => Some((inner.places.take(), std::mem::take(&mut inner.arena_bytes), claims)),
            Err(idle) => {
                inner.cached = idle;
                None
            }
        }
    }
}

/// A prompt group's class held beyond one place ([`ExecutorDomain::open_group`]):
/// its places, the one record of them, and its committed claims, of its
/// device-side bytes on the device's ledger and of its host bytes on host
/// RAM's (none of a store it takes nothing of).
pub(super) struct GroupClass {
    /// Its active places, two or more: the pools' slots and the group's buffers
    /// are held for them from its open to its close.
    pub(super) places: std::num::NonZeroUsize,
    /// The places the family's warm `GroupBuffers` are sized for (`>= places`),
    /// preserved across close/reopen so a smaller group never shrinks warm buffers.
    pub(super) buffer_places: std::num::NonZeroUsize,
    /// Held elastic `prefill_arena` size (bytes) currently backed in `family`.
    pub(super) arena_bytes: u64,
    /// Its claims, one in each store its allocations lie in.
    pub(super) claims: Vec<crate::memory::ledger::Claim>,
    /// The idle slots of a closed group the class took up again, committed
    /// in place.
    pub(super) idle: Vec<crate::memory::ledger::Claim>,
    /// Device cumulative graph recording time (seconds) when this group class
    /// opened, so `close_group` folds lazy CUDA graph instantiation cost into
    /// `IdleClass::rebuild_seconds`.
    pub(super) record_seconds_at_open: f64,
}

impl<F: ProgramFamily> ExecutorDomain<F> {
    /// `change`, a change to the state slabs or to the requests'
    /// reservations, handed the change in its keep phase, and the device's
    /// ledger settled with the slabs the stores hold after it
    /// ([`StateSlabs::settle`]), as one change
    /// (`memory::ledger::Changes::change`).
    /// Committed next-step demands that synchronous `Spare`/`Prefix` reclaim
    /// must preserve for live resident requests: only rows already committed
    /// in each request's reservation (`unwritten_rows()`) and the successor
    /// banks for requests with committed unwritten rows, matching the committed
    /// room `StateSlabs::settle` withholds from `CacheKind::Spare`.
    fn committed_protected_steps(&self, head: bool) -> magnitude_state::NextSteps {
        let steps = self.execution.policy().limits().target_successor_banks();
        let mut rows = Vec::new();
        let mut banks = 0usize;
        for (_, resident) in self.resident_requests() {
            let unwritten = resident.unwritten_rows();
            if unwritten == 0 {
                continue;
            }
            if let Some(state) = resident.lane(head) {
                rows.extend(state.reservation_demands(unwritten));
                banks += steps;
            }
        }
        magnitude_state::NextSteps { rows, banks }
    }

    pub(super) fn sync_protected_steps(&self) {
        let target = self.committed_protected_steps(false);
        let head = if self.head_store.is_some() {
            self.committed_protected_steps(true)
        } else {
            magnitude_state::NextSteps::default()
        };
        self.state_slabs.set_committed_steps(target, head);
    }

    #[allow(clippy::too_many_arguments)]
    fn guard_provisioning_steps(
        &self,
        operations: &[Operation],
        target: &[RowDemand],
        target_queued: &[RowDemand],
        target_banks: usize,
        head: &[RowDemand],
        head_queued: &[RowDemand],
        head_banks: usize,
    ) -> ProvisioningStepsGuard {
        let participating: std::collections::BTreeSet<RequestId> =
            operations.iter().map(Operation::request).collect();
        let build = |is_head: bool,
                     op_demands: &[RowDemand],
                     op_queued: &[RowDemand],
                     op_banks: usize|
         -> magnitude_state::NextSteps {
            if is_head && self.head_store.is_none() {
                return magnitude_state::NextSteps::default();
            }
            let steps = self.execution.policy().limits().target_successor_banks();
            let mut rows_by_domain = std::collections::BTreeMap::<magnitude_state::HistoryDomainId, usize>::new();
            let mut op_by_domain = std::collections::BTreeMap::<magnitude_state::HistoryDomainId, usize>::new();
            for demand in op_demands.iter().chain(op_queued) {
                *op_by_domain.entry(demand.domain).or_insert(0) += demand.rows;
            }
            let mut part_res_by_domain = std::collections::BTreeMap::<magnitude_state::HistoryDomainId, usize>::new();
            let mut other_banks = 0usize;
            let mut part_banks = 0usize;
            for (req_id, resident) in self.resident_requests() {
                let unwritten = resident.unwritten_rows();
                if unwritten == 0 {
                    continue;
                }
                if let Some(state) = resident.lane(is_head) {
                    let res_demands = state.reservation_demands(unwritten);
                    if participating.contains(&req_id) {
                        for demand in res_demands {
                            *part_res_by_domain.entry(demand.domain).or_insert(0) += demand.rows;
                        }
                        part_banks += steps;
                    } else {
                        for demand in res_demands {
                            *rows_by_domain.entry(demand.domain).or_insert(0) += demand.rows;
                        }
                        other_banks += steps;
                    }
                }
            }
            for (domain, rows) in part_res_by_domain {
                let op_rows = op_by_domain.remove(&domain).unwrap_or(0);
                *rows_by_domain.entry(domain).or_insert(0) += rows.max(op_rows);
            }
            for (domain, op_rows) in op_by_domain {
                *rows_by_domain.entry(domain).or_insert(0) += op_rows;
            }
            let rows = rows_by_domain
                .into_iter()
                .filter(|&(_, rows)| rows > 0)
                .map(|(domain, rows)| RowDemand { domain, rows })
                .collect();
            magnitude_state::NextSteps {
                rows,
                banks: other_banks + part_banks.max(op_banks),
            }
        };
        let target_steps = build(false, target, target_queued, target_banks);
        let head_steps = build(true, head, head_queued, head_banks);
        self.state_slabs.guard_provisioning(target_steps, head_steps)
    }

    pub(super) fn change_state<R>(&mut self, change: impl FnOnce(&mut Self, crate::memory::ledger::Keeping<'_>) -> R) -> R {
        let changes = self.resources.ledgers().changes().clone();
        changes.change(|keeping| {
            let changed = change(self, keeping);
            self.settle_state_slabs();
            changed
        })
    }

    /// Reconcile `StateSlabs` against live state stores and resident requests
    /// inside an active ledger change. When `CacheKind::Prefix` grows (e.g. on
    /// `close` or `open_state_at` rollback), immediately stamps live prefix
    /// valuation so newly created `Cached` entries never sit at `Value::NONE`.
    pub(super) fn settle_state_slabs(&mut self) {
        // The slabs alone: the stores' address tables are committed by
        // their own claim, never room the reservations' rows fill.
        // Both `backed` and `referenced` are counted in pool slab granules
        // per pool (`HistoryState` vs `RecurrentState`) so `written`,
        // `prefix`, and `spare` share one unit inside each pool.
        let (target_hist_backed, target_rec_backed) = self.target_store.backed_slab_bytes_by_pool();
        let (head_hist_backed, head_rec_backed) = self
            .head_store
            .as_ref()
            .map_or((0, 0), |store| store.backed_slab_bytes_by_pool());
        let (target_hist_ref, target_rec_ref) = self.target_store.referenced_slab_bytes_by_pool();
        let (head_hist_ref, head_rec_ref) = self
            .head_store
            .as_ref()
            .map_or((0, 0), |store| store.referenced_slab_bytes_by_pool());
        let ledger = self.resources.ledgers().device();
        let (mut history_written, mut recurrent_written) = (0u64, 0u64);
        let (mut history_committed, mut recurrent_committed) =
            (self.request_slot.history_bytes(), self.request_slot.recurrent_bytes());
        for (_, resident) in self.resident_requests() {
            let rows = resident.claim.through();
            history_written += ledger.history_pool_state_bytes(rows);
            recurrent_written += ledger.recurrent_pool_state_bytes(rows);
            history_committed += resident.claim.history_bytes();
            recurrent_committed += resident.claim.recurrent_bytes();
        }
        let prefix_before = self
            .state_slabs
            .history_prefix_held()
            .saturating_add(self.state_slabs.recurrent_prefix_held());
        self.sync_protected_steps();
        self.state_slabs.settle(
            ledger,
            (
                target_hist_backed + head_hist_backed,
                target_hist_ref + head_hist_ref,
                history_written,
                history_committed,
            ),
            (
                target_rec_backed + head_rec_backed,
                target_rec_ref + head_rec_ref,
                recurrent_written,
                recurrent_committed,
            ),
        );
        let prefix_after = self
            .state_slabs
            .history_prefix_held()
            .saturating_add(self.state_slabs.recurrent_prefix_held());
        if prefix_after > prefix_before {
            if let Some(valuer_fn) = self.prefix_valuer.borrow().clone() {
                let seconds_per_token = self.served.borrow().effective_prefill_seconds_per_token();
                let history_row_bytes = serving_heap::history_bytes_per_token(self.execution.resources());
                let retained_entry_bytes = self.retained_entry_bytes();
                if let Some(slabs_rc) = self.state_slabs.weak().upgrade() {
                    serving_heap::apply_prefix_valuation(
                        &slabs_rc.borrow(),
                        (valuer_fn)(),
                        seconds_per_token,
                        history_row_bytes,
                        retained_entry_bytes,
                    );
                }
            }
        }
    }
}

/// The state slabs the stores hold, against the committed room the load's
/// request slot and its requests' reservations hold on the device's ledger,
/// tracked independently per state pool class (`PoolClass::HistoryState` and
/// `PoolClass::RecurrentState`). Each pool's entry allocates every slab once
/// (`memory::ledger::Ledger::pool_block`); the holdings over its granules
/// move only what is held. Slabs the requests' written rows occupy, and
/// spare slabs within the committed room, are that room's; what holders
/// still reference beyond the written rows (retained prefixes) is
/// [`CacheKind::Prefix`](crate::memory::ledger::CacheKind::Prefix), and the
/// spare slabs past the committed room are spare granules. No slab byte is
/// held twice, and none reads as other programs' memory.
pub(super) struct StateSlabsInner {
    history: PoolSlabs,
    recurrent: PoolSlabs,
    /// Protected `NextSteps` for live resident requests' reservations & next
    /// steps, updated on every state transition so synchronous `Spare` /
    /// `Prefix` reclaimers never unback slabs belonging to live requests.
    committed_target: magnitude_state::NextSteps,
    committed_head: magnitude_state::NextSteps,
    /// Active `provision_after_open` protected `NextSteps` override (target,
    /// head), cleared on guard drop.
    provisioning: Option<(magnitude_state::NextSteps, magnitude_state::NextSteps)>,
}

impl StateSlabsInner {
    fn new() -> Self {
        use crate::memory::ledger::PoolClass;
        Self {
            history: PoolSlabs::new(PoolClass::HistoryState),
            recurrent: PoolSlabs::new(PoolClass::RecurrentState),
            committed_target: magnitude_state::NextSteps::default(),
            committed_head: magnitude_state::NextSteps::default(),
            provisioning: None,
        }
    }

    /// Protected `NextSteps` that synchronous reclaimers must preserve for the
    /// target (`head == false`) or head (`head == true`) store.
    pub(super) fn protected_steps(&self, head: bool) -> magnitude_state::NextSteps {
        if let Some((target, head_steps)) = &self.provisioning {
            if head { head_steps.clone() } else { target.clone() }
        } else if head {
            self.committed_head.clone()
        } else {
            self.committed_target.clone()
        }
    }

    /// Shrink held cache entries for `(pool, kind)` by up to `freed` bytes
    /// immediately after synchronous state-slab reclaim frees physical slabs.
    pub(super) fn shrink_cache(&mut self, pool: crate::memory::ledger::PoolClass, kind: crate::memory::ledger::CacheKind, freed: u64) {
        if freed == 0 {
            return;
        }
        let slabs = match pool {
            crate::memory::ledger::PoolClass::HistoryState => &mut self.history,
            crate::memory::ledger::PoolClass::RecurrentState => &mut self.recurrent,
            _ => return,
        };
        match kind {
            crate::memory::ledger::CacheKind::Spare => slabs.spare.shrink_by(freed),
            crate::memory::ledger::CacheKind::Prefix => {
                let prefix_held = slabs.prefix.held();
                slabs.prefix.shrink_by(freed);
                let overflow = freed.saturating_sub(prefix_held);
                if overflow > 0 {
                    slabs.spare.shrink_by(overflow);
                }
            }
            _ => {}
        }
    }

    pub(super) fn history_prefix_held(&self) -> u64 {
        self.history.prefix.held()
    }

    pub(super) fn recurrent_prefix_held(&self) -> u64 {
        self.recurrent.prefix.held()
    }

    pub(super) fn value_prefix_pools(
        &self,
        history: crate::memory::ledger::Value,
        recurrent: crate::memory::ledger::Value,
    ) {
        self.history.prefix.held.iter().for_each(|cached| cached.value(history));
        self.recurrent.prefix.held.iter().for_each(|cached| cached.value(recurrent));
    }
}

/// RAII guard keeping in-flight `provision_after_open` state demands protected
/// from synchronous `CacheKind::Spare` / `CacheKind::Prefix` reclaimers.
struct ProvisioningStepsGuard {
    inner: Rc<RefCell<StateSlabsInner>>,
}

impl Drop for ProvisioningStepsGuard {
    fn drop(&mut self) {
        self.inner.borrow_mut().provisioning = None;
    }
}

pub(super) struct StateSlabs {
    inner: Rc<RefCell<StateSlabsInner>>,
    spare_reclaimers: [Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>; 2],
    prefix_reclaimers: [Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>; 2],
}

/// Per-pool state slab tracker for one [`PoolClass`] (`HistoryState` or
/// `RecurrentState`).
struct PoolSlabs {
    pool: crate::memory::ledger::PoolClass,
    /// The spare slabs past the committed room in `pool`.
    spare: SlabCache,
    /// The slabs retained prefixes alone reference in `pool`.
    prefix: SlabCache,
    /// What a growth adds past `pool`'s pooled holdings, held before the
    /// stores allocate it in `pool`: spare once settled ([`Self::settle`]).
    pending: Option<crate::memory::ledger::Claim>,
}

/// One kind of the slabs' cache: its holdings over a pool's granules, in
/// the pieces they were held in, and what yields took of it that the slabs
/// still hold.
struct SlabCache {
    pool: crate::memory::ledger::PoolClass,
    kind: crate::memory::ledger::CacheKind,
    held: Vec<crate::memory::ledger::Cached>,
    /// What the pieces held after the last settle.
    settled: u64,
    /// What yields took that the slabs still hold.
    owed: u64,
}

impl SlabCache {
    fn new(pool: crate::memory::ledger::PoolClass, kind: crate::memory::ledger::CacheKind) -> Self {
        Self { pool, kind, held: Vec::new(), settled: 0, owed: 0 }
    }

    fn held(&self) -> u64 {
        self.held.iter().map(crate::memory::ledger::Cached::bytes).sum()
    }

    /// What yields took of its cache that the slabs still hold, before or
    /// after [`Self::settle`] folds the latest yield in.
    fn owed(&self) -> u64 {
        self.owed + self.settled.saturating_sub(self.held())
    }

    fn shrink_by(&mut self, freed: u64) {
        let mut left = freed;
        while left > 0 && !self.held.is_empty() {
            let at = self.held.len() - 1;
            let has = self.held[at].bytes();
            let cut = left.min(has);
            if cut == has {
                drop(self.held.remove(at));
            } else {
                drop(self.held[at].split(cut, self.kind));
            }
            left -= cut;
        }
        self.held.retain(|cached| cached.bytes() > 0);
        self.owed = self.owed.saturating_sub(freed);
        self.settled = self.held();
    }

    /// Shrink held cache down to `slabs` (paying owed yields first) and return
    /// the post-owe target byte count for [`Self::grow_to`].
    fn shrink_to(&mut self, slabs: u64) -> u64 {
        self.owed = self.owed().min(slabs);
        let bytes = slabs - self.owed;
        let mut held = self.held();
        while held > bytes {
            let at = self.held.len() - 1;
            let has = self.held[at].bytes();
            let cut = (held - bytes).min(has);
            match cut == has {
                true => drop(self.held.remove(at)),
                false => drop(self.held[at].split(cut, self.kind)),
            }
            held -= cut;
        }
        self.held.retain(|cached| cached.bytes() > 0);
        self.settled = self.held();
        bytes
    }

    /// Grow held cache toward `bytes` by admitting up to available pool spare
    /// plus bounded free room (`cache_up_to_in_pool`) so already-allocated pool
    /// bytes never strand in `Holding::Pool` without this cache's synchronous
    /// reclaimer.
    fn grow_to(
        &mut self,
        ledger: &crate::memory::ledger::Ledger,
        bytes: u64,
        reclaim: crate::memory::ledger::Reclaim,
    ) {
        let held = self.held();
        if bytes > held {
            if let Some(cached) = ledger.cache_up_to_in_pool(self.kind, self.pool, bytes - held, reclaim) {
                self.held.push(cached);
            }
        }
        self.held.retain(|cached| cached.bytes() > 0);
        self.settled = self.held();
    }
}

impl PoolSlabs {
    fn new(pool: crate::memory::ledger::PoolClass) -> Self {
        use crate::memory::ledger::CacheKind;
        Self {
            pool,
            spare: SlabCache::new(pool, CacheKind::Spare),
            prefix: SlabCache::new(pool, CacheKind::Prefix),
            pending: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn settle(
        &mut self,
        ledger: &crate::memory::ledger::Ledger,
        backed: u64,
        referenced: u64,
        written: u64,
        committed: u64,
        spare_reclaim: crate::memory::ledger::Reclaim,
        prefix_reclaim: crate::memory::ledger::Reclaim,
    ) {
        let written = written.min(backed);
        let prefix = referenced.saturating_sub(written).min(backed - written);
        let spare = backed - written - prefix;
        let room = committed.saturating_sub(written);
        let within = spare.min(room);
        if let Some(pending) = self.pending.take() {
            let cached = pending.into_backed_cache(crate::memory::ledger::CacheKind::Spare, spare_reclaim.clone());
            self.spare.held.push(cached);
        }
        // Shrink BOTH caches first so any bytes moving between `Spare` and
        // `Prefix` (or released from `pending`) return to `spare_of(pool)`
        // before either cache grows into it.
        let prefix_target = self.prefix.shrink_to(prefix);
        let spare_target = self.spare.shrink_to(spare - within);
        self.prefix.grow_to(ledger, prefix_target, prefix_reclaim);
        self.spare.grow_to(ledger, spare_target, spare_reclaim);
    }
}

impl Default for StateSlabs {
    fn default() -> Self {
        Self {
            inner: Rc::new(RefCell::new(StateSlabsInner::new())),
            spare_reclaimers: [None, None],
            prefix_reclaimers: [None, None],
        }
    }
}

impl StateSlabs {
    pub(super) fn weak(&self) -> std::rc::Weak<RefCell<StateSlabsInner>> {
        Rc::downgrade(&self.inner)
    }

    pub(super) fn protected_steps(&self) -> (magnitude_state::NextSteps, magnitude_state::NextSteps) {
        let inner = self.inner.borrow();
        (inner.protected_steps(false), inner.protected_steps(true))
    }

    pub(super) fn set_committed_steps(
        &self,
        target: magnitude_state::NextSteps,
        head: magnitude_state::NextSteps,
    ) {
        let mut inner = self.inner.borrow_mut();
        inner.committed_target = target;
        inner.committed_head = head;
    }

    fn guard_provisioning(
        &self,
        target: magnitude_state::NextSteps,
        head: magnitude_state::NextSteps,
    ) -> ProvisioningStepsGuard {
        self.inner.borrow_mut().provisioning = Some((target, head));
        ProvisioningStepsGuard {
            inner: self.inner.clone(),
        }
    }

    pub(super) fn attach_reclaimers(
        &mut self,
        spare: [std::sync::Arc<crate::memory::ledger::LocalReclaimer>; 2],
        prefix: [std::sync::Arc<crate::memory::ledger::LocalReclaimer>; 2],
    ) {
        self.spare_reclaimers = spare.map(Some);
        self.prefix_reclaimers = prefix.map(Some);
        #[cfg(any(test, feature = "fixtures"))]
        {
            let h_spare = Self::reclaim_for(&self.spare_reclaimers[0]);
            let r_spare = Self::reclaim_for(&self.spare_reclaimers[1]);
            let h_prefix = Self::reclaim_for(&self.prefix_reclaimers[0]);
            let r_prefix = Self::reclaim_for(&self.prefix_reclaimers[1]);
            let inner = self.inner.borrow();
            for cached in &inner.history.spare.held {
                cached.set_reclaim(h_spare.clone());
            }
            for cached in &inner.recurrent.spare.held {
                cached.set_reclaim(r_spare.clone());
            }
            for cached in &inner.history.prefix.held {
                cached.set_reclaim(h_prefix.clone());
            }
            for cached in &inner.recurrent.prefix.held {
                cached.set_reclaim(r_prefix.clone());
            }
        }
    }

    pub(super) fn revoke_reclaimers(&self) {
        for reclaimer in self.spare_reclaimers.iter().chain(&self.prefix_reclaimers).flatten() {
            reclaimer.revoke();
        }
    }

    #[cfg(any(test, feature = "fixtures"))]
    pub(super) fn detach_reclaimers(&mut self) {
        self.revoke_reclaimers();
        self.spare_reclaimers = [None, None];
        self.prefix_reclaimers = [None, None];
    }

    fn reclaim_for(slot: &Option<std::sync::Arc<crate::memory::ledger::LocalReclaimer>>) -> crate::memory::ledger::Reclaim {
        match slot {
            Some(reclaimer) => crate::memory::ledger::Reclaim::Backed(
                std::sync::Arc::downgrade(reclaimer) as std::sync::Weak<dyn crate::memory::ledger::CacheReclaimer>,
            ),
            None => crate::memory::ledger::Reclaim::Unbacked,
        }
    }

    /// Prepare the history and recurrent state pools before the stores
    /// allocate `(history_alloc, recurrent_alloc)` of new physical pool
    /// blocks: ensures both logical pooled coverage (holding any shortfall as
    /// a pooled `Backing` claim in `claiming`, which [`Self::settle`] turns
    /// spare) and physical `allocatable >= alloc_bytes` via synchronous cache
    /// reclaim. Calls `reserve_pool_backing` OUTSIDE any `inner` borrow so
    /// synchronous state-slab/prefix reclaimers never alias `inner`.
    pub(super) fn reserve(
        &mut self,
        claiming: &crate::memory::ledger::Claiming,
        ledger: &crate::memory::ledger::Ledger,
        history_alloc: u64,
        recurrent_alloc: u64,
    ) -> Result<(), crate::memory::ledger::Short> {
        use crate::memory::ledger::PoolClass;
        {
            let inner = self.inner.borrow();
            if history_alloc > 0 {
                assert!(
                    inner.history.pending.is_none(),
                    "invariant violated: a state growth is reserved while another waits to settle"
                );
            }
            if recurrent_alloc > 0 {
                assert!(
                    inner.recurrent.pending.is_none(),
                    "invariant violated: a state growth is reserved while another waits to settle"
                );
            }
        }
        let history_pending = if history_alloc > 0 {
            ledger.reserve_pool_backing(claiming, PoolClass::HistoryState, history_alloc)?
        } else {
            None
        };
        let recurrent_pending = if recurrent_alloc > 0 {
            match ledger.reserve_pool_backing(claiming, PoolClass::RecurrentState, recurrent_alloc) {
                Ok(claim) => claim,
                Err(short) => {
                    drop(history_pending);
                    return Err(short);
                }
            }
        } else {
            None
        };
        let mut inner = self.inner.borrow_mut();
        if history_alloc > 0 {
            inner.history.pending = history_pending;
        }
        if recurrent_alloc > 0 {
            inner.recurrent.pending = recurrent_pending;
        }
        Ok(())
    }

    /// Drop any unsettled pending backing claims (e.g. before re-reserving
    /// after synchronous spare/prefix reclaim changed the store's slab count).
    pub(super) fn discard_pending(&mut self) {
        let mut inner = self.inner.borrow_mut();
        inner.history.pending = None;
        inner.recurrent.pending = None;
    }

    /// What yields took of the retained prefixes' cache that the slabs
    /// still hold: what their holder evicts entries for.
    pub(super) fn prefix_owed(&self) -> u64 {
        let inner = self.inner.borrow();
        inner.history.prefix.owed() + inner.recurrent.prefix.owed()
    }

    pub(super) fn history_prefix_owed(&self) -> u64 {
        self.inner.borrow().history.prefix.owed()
    }

    pub(super) fn recurrent_prefix_owed(&self) -> u64 {
        self.inner.borrow().recurrent.prefix.owed()
    }

    /// Value the retained prefixes' cache (`Cached::value`): what the entry
    /// their holder evicts first saves ([`ExecutorDomain::value_cache`]).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(super) fn value_prefix(&mut self, value: crate::memory::ledger::Value) {
        self.inner.borrow().value_prefix_pools(value, value);
    }

    pub(super) fn value_prefix_pools(
        &self,
        history: crate::memory::ledger::Value,
        recurrent: crate::memory::ledger::Value,
    ) {
        self.inner.borrow().value_prefix_pools(history, recurrent);
    }

    pub(super) fn history_prefix_held(&self) -> u64 {
        self.inner.borrow().history_prefix_held()
    }

    pub(super) fn recurrent_prefix_held(&self) -> u64 {
        self.inner.borrow().recurrent_prefix_held()
    }

    /// What yields took of the spare slabs that the stores still hold:
    /// what releasing their empty slabs frees.
    pub(super) fn spare_owed(&self) -> u64 {
        let inner = self.inner.borrow();
        inner.history.spare.owed() + inner.recurrent.spare.owed()
    }

    pub(super) fn history_spare_owed(&self) -> u64 {
        self.inner.borrow().history.spare.owed()
    }

    pub(super) fn recurrent_spare_owed(&self) -> u64 {
        self.inner.borrow().recurrent.spare.owed()
    }

    /// Settle both the history and recurrent pools independently with each
    /// pool's `(backed, referenced, written, committed)` byte counts.
    pub(super) fn settle(
        &mut self,
        ledger: &crate::memory::ledger::Ledger,
        history: (u64, u64, u64, u64),
        recurrent: (u64, u64, u64, u64),
    ) {
        let h_spare = Self::reclaim_for(&self.spare_reclaimers[0]);
        let h_prefix = Self::reclaim_for(&self.prefix_reclaimers[0]);
        let r_spare = Self::reclaim_for(&self.spare_reclaimers[1]);
        let r_prefix = Self::reclaim_for(&self.prefix_reclaimers[1]);
        let mut inner = self.inner.borrow_mut();
        inner.history.settle(ledger, history.0, history.1, history.2, history.3, h_spare, h_prefix);
        inner.recurrent.settle(ledger, recurrent.0, recurrent.1, recurrent.2, recurrent.3, r_spare, r_prefix);
    }
}

/// What growing the prompt-group class from the floor's one place to
/// `places` claims: the target's group buffers and the bank's placed words
/// (`ProgramFamily::group_demand`), the pools' slots
/// (`AllocatedResources::class_bytes`), and the graphs those slots make
/// as they are allocated, priced by the device's graph cost beyond its
/// budget (`graph_demand`).
pub(super) fn class_demand<F: ProgramFamily>(
    execution: &ExecutionPlan,
    resources: &AllocatedResources,
    family: &F,
    device: &seismic::Device,
    places: usize,
    max_rows: Option<u64>,
) -> Result<crate::memory::ClaimDemand, DomainError> {
    let slots = execution.policy().limits().class_slots(places, execution.load().chains_front());
    let pools = resources.class_demand(slots).map_err(DomainError::invariant)?;
    let graphs = resources.class_graphs(slots).map_err(DomainError::invariant)?;
    let graphs = graph_demand(device.graph_cost(), device.graph_budget(), graphs).map_err(DomainError::invariant)?;
    let demand = family
        .group_demand_for(places, max_rows)
        .map_err(DomainError::Input)?
        .checked_plus(pools)
        .and_then(|demand| demand.checked_plus(graphs))
        .expect("invariant violated: a group's demand overflows");
    Ok(demand)
}

/// A failed slot allocation of `(device_bytes, host_bytes)`: a capacity deficit
/// on the refusing store (`HostStaging` when a split-store device's driver
/// reported `RefusalReading::Host`, else `DeviceMemory`), otherwise a device
/// failure.
fn growth_failure(
    error: seismic::TensorError,
    split_host: bool,
    device_bytes: u64,
    host_bytes: u64,
    growth: &str,
) -> DomainError {
    match error {
        seismic::TensorError::Execution(ref execution) => {
            if let Some(capacity) = DomainError::execution_capacity_refusal(execution, split_host, device_bytes, host_bytes) {
                tracing::warn!(
                    growth,
                    resource = ?capacity.resource,
                    required = capacity.required,
                    available = capacity.available,
                    device_bytes,
                    host_bytes,
                    error = %execution,
                    "growth allocation capacity refusal"
                );
                DomainError::Capacity(capacity)
            } else {
                DomainError::Device(crate::DeviceError::Execution(format!("{growth}: {error}")))
            }
        }
        other => DomainError::Device(crate::DeviceError::Execution(format!("{growth}: {other}"))),
    }
}

/// Single-owner host reclaim helper that distinguishes GPU host-aperture
/// exhaustion (e.g. Vulkan `heap[1]` pinned/host-visible aperture) from OS
/// `HostRam` exhaustion on split-store discrete GPUs.
///
/// - `required_aperture`: total host-aperture bytes the caller needs available
///   (used to test `aperture.available < required_aperture`).
/// - `reclaim_need`: bytes to actually reclaim from caches (e.g.
///   `target_aperture_bytes - aperture.available` or `need_bytes`).
///
/// When `split_host && aperture.is_some_and(|r| r.available < required_aperture)`:
/// reclaims ONLY aperture-backed caches first (`ck != CacheKind::Table`,
/// skipping pageable non-GPU-mapped `HostOverflow` so `BankReclaimer(Host)`
/// runs directly). Falls back to `CacheKind::Table` ONLY if aperture reclaim
/// returned `0` AND OS `host_ledger.estimate().free() < reclaim_need`.
pub(crate) fn reclaim_host_for_aperture(
    host_ledger: &crate::memory::ledger::Ledger,
    split_host: bool,
    aperture: Option<seismic::HostTierHeadroom>,
    required_aperture: u64,
    reclaim_need: u64,
    boundary: crate::memory::ledger::ReliefBoundary,
) -> u64 {
    if reclaim_need == 0 {
        return 0;
    }
    let aperture_short =
        split_host && aperture.is_some_and(|r| r.available < required_aperture);
    if aperture_short {
        let freed = host_ledger.reclaim_kinds(reclaim_need, boundary, |ck| {
            ck != crate::memory::ledger::CacheKind::Table
        });
        if freed > 0 || host_ledger.estimate().free() >= reclaim_need {
            return freed;
        }
        return host_ledger.reclaim_kinds(reclaim_need, boundary, |ck| {
            ck == crate::memory::ledger::CacheKind::Table
        });
    }
    host_ledger.reclaim(reclaim_need, boundary)
}

/// Aperture-aware `multi_place_host_room`: bounds OS `HostRam` room by live
/// `HostTierHeadroom` plus aperture-backed reclaimable caches (`Bank`,
/// `GraphSlots`, `releasable_spare`) when `aperture` is `Some`, explicitly
/// excluding pageable non-GPU-mapped `CacheKind::Table` (`HostOverflow`).
fn multi_place_host_room_with_aperture(
    est: &crate::memory::ledger::Estimate,
    aperture: Option<seismic::HostTierHeadroom>,
) -> u64 {
    use crate::memory::ledger::CacheKind;
    let reclaimable = est
        .cache_of(CacheKind::GraphSlots)
        .saturating_add(est.cache_of(CacheKind::Table))
        .saturating_add(est.cache_of(CacheKind::Bank))
        .saturating_add(est.cache_of(CacheKind::Vision))
        .saturating_add(est.releasable_spare())
        .saturating_add(est.yielding_prefix());
    let free = est.free().saturating_sub(est.guarantee()).min(est.allocatable());
    let held_overhang = est.held_now().saturating_sub(est.budget());
    let host_ram_room = free.saturating_add(reclaimable).saturating_sub(held_overhang);
    match aperture {
        Some(aperture) => {
            let aperture_reclaimable = est
                .cache_of(CacheKind::Bank)
                .saturating_add(est.cache_of(CacheKind::GraphSlots))
                .saturating_add(est.releasable_spare());
            let aperture_room = aperture
                .available
                .saturating_sub(aperture.excess)
                .saturating_add(aperture_reclaimable);
            host_ram_room.min(aperture_room)
        }
        None => host_ram_room,
    }
}

/// Plan relief on `ledger`, excluding pageable non-GPU-mapped `CacheKind::Table`
/// (`HostOverflow`) when `resource == ResourceKind::HostStaging`, the GPU host
/// aperture is short (`aperture.available < lacks`), and OS `HostRam` still has
/// free space (`ledger.estimate().free() >= lacks`).
fn plan_relief_excluding_with_aperture(
    ledger: &crate::memory::ledger::Ledger,
    resource: ResourceKind,
    lacks: u64,
    allow: crate::memory::ledger::Relief<'_>,
    frees: crate::memory::ledger::Frees,
    exhausted: &std::collections::BTreeSet<crate::memory::ledger::EntryId>,
    aperture: Option<seismic::HostTierHeadroom>,
) -> Option<crate::memory::ledger::ReliefPlan> {
    use crate::memory::ledger::{CacheKind, Relief};
    let exclude_table = resource == ResourceKind::HostStaging
        && aperture.is_some_and(|r| r.available < lacks)
        && ledger.estimate().free() >= lacks;
    if !exclude_table {
        return ledger.plan_relief_excluding(lacks, allow, frees, exhausted);
    }
    let mut excluded_buf: Vec<CacheKind>;
    let effective_allow = match allow {
        Relief::CacheOnly => Relief::CacheExcluding(&[CacheKind::Table]),
        Relief::CacheExcluding(kinds) => {
            excluded_buf = kinds.to_vec();
            if !excluded_buf.contains(&CacheKind::Table) {
                excluded_buf.push(CacheKind::Table);
            }
            Relief::CacheExcluding(&excluded_buf)
        }
        Relief::CacheAndRequests(requests) => Relief::CacheAndRequestsExcluding {
            requests,
            excluded: &[CacheKind::Table],
        },
        Relief::CacheAndRequestsExcluding { requests, excluded } => {
            excluded_buf = excluded.to_vec();
            if !excluded_buf.contains(&CacheKind::Table) {
                excluded_buf.push(CacheKind::Table);
            }
            Relief::CacheAndRequestsExcluding {
                requests,
                excluded: &excluded_buf,
            }
        }
    };
    ledger.plan_relief_excluding(lacks, effective_allow, frees, exhausted)
}

/// Fast-forward `places` in pure arithmetic when `on_host` exceeds live host
/// aperture `avail`, avoiding blind linear `places -= 1` refusal storms while
/// guaranteeing strict progress (`min_places <= next <= places - 1`).
fn fast_forward_places(places: usize, min_places: usize, on_host: u64, avail: u64) -> usize {
    debug_assert!(places > min_places);
    if on_host == 0 || avail == 0 {
        return min_places;
    }
    let scaled = ((places as u128).saturating_mul(avail as u128) / (on_host as u128)) as usize;
    scaled.clamp(min_places, places - 1)
}

/// Proactive host-aperture check & reclaim before `class.allocate()` on
/// split-store discrete GPUs (`split_host && on_host > 0`).
///
/// Includes a Vulkan pool-slab margin (`(on_host / 16).clamp(32 MiB, 128 MiB)`,
/// capped at `aperture_room`) so slab rounding never triggers a reactive
/// allocation refusal. Re-queries live `host_tier_headroom()` after reclaim:
/// if aperture is STILL `< on_host` and `places > min_places`, returns
/// `Err((next_places, fresh_avail))` to fast-forward `places` in pure
/// arithmetic without calling doomed `class.allocate()`.
fn proactive_host_aperture_prepare(
    host_ledger: &crate::memory::ledger::Ledger,
    split_host: bool,
    places: usize,
    min_places: usize,
    on_host: u64,
    query_headroom: impl Fn() -> Option<seismic::HostTierHeadroom>,
) -> Result<(), (usize, u64)> {
    if !split_host || on_host == 0 {
        return Ok(());
    }
    let Some(aperture) = query_headroom() else {
        return Ok(());
    };
    let host_est = host_ledger.estimate();
    let aperture_reclaimable = host_est
        .cache_of(crate::memory::ledger::CacheKind::Bank)
        .saturating_add(host_est.cache_of(crate::memory::ledger::CacheKind::GraphSlots))
        .saturating_add(host_est.releasable_spare());
    let aperture_room = aperture
        .available
        .saturating_sub(aperture.excess)
        .saturating_add(aperture_reclaimable);
    let slab_margin = (on_host / 16).clamp(32 << 20, 128 << 20);
    let target_aperture_bytes = on_host.saturating_add(slab_margin).min(aperture_room);
    if aperture.available < target_aperture_bytes {
        let deficit = target_aperture_bytes.saturating_sub(aperture.available);
        let _ = reclaim_host_for_aperture(
            host_ledger,
            split_host,
            Some(aperture),
            target_aperture_bytes,
            deficit,
            crate::memory::ledger::ReliefBoundary::Idle,
        );
    }
    let fresh = query_headroom().unwrap_or(aperture);
    if fresh.available < on_host && places > min_places {
        let next_places = fast_forward_places(places, min_places, on_host, fresh.available);
        return Err((next_places, fresh.available));
    }
    Ok(())
}

/// The measurement job's grant on the device's ledger, and its hold of the
/// bank's own traffic, which stands while the grant does and drops with it.
pub(super) struct MeasurementClaim {
    grant: crate::memory::ledger::Grant,
    _traffic: Option<TrafficHold>,
}

#[cfg(test)]
#[path = "claims_tests.rs"]
mod claims_tests;

#[cfg(test)]
mod group_demand_tests {
    use super::*;

    /// A class's graphs demand what the device's graph budget costs with
    /// them beyond what it costs now: on a pooled driver, the granules the
    /// class adds, none where the budget's last granule holds them; on
    /// Vulkan, command memory in device storage and argument chunks in
    /// upload storage; nothing where recording holds no device memory.
    #[test]
    fn a_class_demands_the_granules_its_graphs_add() {
        let pooled = seismic::GraphCost::Pooled { graph: 0, launch: 1000, granule: 1 << 20 };
        let launches = |count: u64| seismic::GraphCensus { graphs: 1, launches: count, arguments: 8 * count, largest: 8 };
        // 1,000 launches price at 1,000,000 bytes: one granule.
        let budget = launches(1000);
        let demand = graph_demand(pooled, budget, launches(40)).unwrap();
        assert_eq!(demand, crate::memory::ClaimDemand::default());
        let demand = graph_demand(pooled, budget, launches(1000)).unwrap();
        assert_eq!(demand, crate::memory::ClaimDemand { device: 1 << 20, ..Default::default() });
        let chunked = seismic::GraphCost::Chunked { launch: 64, chunk: 1024 };
        let demand = graph_demand(chunked, launches(0), launches(10)).unwrap();
        assert_eq!(demand, crate::memory::ClaimDemand { device: 640, upload: 2048, ..Default::default() });
        let demand = graph_demand(seismic::GraphCost::None, budget, launches(1000)).unwrap();
        assert_eq!(demand, crate::memory::ClaimDemand::default());
    }

    #[test]
    fn provision_failure_does_not_inflate_reservation_through() {
        let (mut domain, mut bindings) = super::super::fixtures::fixture(None);
        let request = RequestId(1);
        domain
            .install_input(request, PreparedModelInput::continuation_only())
            .unwrap();
        domain.open_served(&mut bindings, request, None).unwrap();
        assert_eq!(domain.resident(request).unwrap().claim.through(), 0);
        // Priming requires binding the head component, which is disabled on
        // this fixture, so `provision` fails after `grant_state_growth`.
        let op = Operation::Forward {
            request,
            kind: WorkKind::Prefill,
            tokens: vec![TokenId(1)],
            position: 0,
            conditioning: None,
            demand: Demand::NONE,
            select: Vec::new(),
            front: Vec::new(),
            chain: None,
            committed: 1,
            prime: Some(Priming {
                boundary: false,
                tokens: vec![TokenId(1)],
                position: 0,
                draft_from: 0,
            }),
        };
        let err = domain.provision(&mut bindings, &[op], None).unwrap_err();
        assert!(matches!(err, DomainError::Input(_)), "unexpected error: {err:?}");
        assert_eq!(
            domain.resident(request).unwrap().claim.through(),
            0,
            "a refused provision must not inflate Reservation::through()"
        );
    }

    #[test]
    fn ensure_head_features_capacity_refusal_maps_to_capacity_not_input() {
        let error = seismic::TensorError::Execution(seismic::ExecutionError::AllocationCapacity {
            required: 49152u64.into(),
            available: 49151,
        });
        let mapped = super::feature_allocation_error(error, false);
        assert!(
            matches!(
                mapped,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::DeviceMemory && cap.required == 49152 && cap.available == 49151
            ),
            "49152/49151 AllocationCapacity must map to DomainError::Capacity for relief, got {mapped:?}"
        );

        let host_oom = seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
            required: 64 << 20,
            reading: seismic::RefusalReading::Host,
        });
        let split_mapped = super::feature_allocation_error(host_oom.clone(), true);
        assert!(
            matches!(
                split_mapped,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::HostStaging && cap.required == (64 << 20) && cap.available == 0
            ),
            "split-store RefusalReading::Host must map to HostStaging, got {split_mapped:?}"
        );
        let unified_mapped = super::feature_allocation_error(host_oom, false);
        assert!(
            matches!(
                unified_mapped,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::DeviceMemory && cap.required == (64 << 20) && cap.available == 0
            ),
            "unified RefusalReading::Host must map to DeviceMemory, got {unified_mapped:?}"
        );
    }

    #[test]
    fn growth_failure_attributes_host_refusal_to_host_staging_not_device_memory() {
        let on_device = 661_787_396;
        let on_host = 256 << 20;
        let host_refusal = seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
            required: 128 << 20,
            reading: seismic::RefusalReading::Host,
        });
        let mapped = super::growth_failure(host_refusal.clone(), true, on_device, on_host, "a prompt group's class");
        assert!(
            matches!(
                mapped,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::HostStaging
                        && cap.required == on_host
                        && cap.available == 0
            ),
            "split-store RefusalReading::Host must report HostStaging with host demand (never DeviceMemory with on_device), got {mapped:?}"
        );

        // When the refused host allocation exceeds `on_host` (e.g. an
        // unclaimed shared allocation), report the actual refused host bytes.
        let oversized_host = seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
            required: 400 << 20,
            reading: seismic::RefusalReading::Host,
        });
        let mapped_oversized = super::growth_failure(oversized_host, true, on_device, on_host, "a prompt group's class");
        assert!(
            matches!(
                mapped_oversized,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::HostStaging
                        && cap.required == (400 << 20)
                        && cap.available == 0
            ),
            "oversized host refusal must preserve required bytes, got {mapped_oversized:?}"
        );

        // Unified memory has one store, so RefusalReading::Host targets DeviceMemory.
        let unified = super::growth_failure(host_refusal, false, on_device, 0, "a prompt group's class");
        assert!(
            matches!(
                unified,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::DeviceMemory
                        && cap.required == on_device
                        && cap.available == 0
            ),
            "unified RefusalReading::Host must target DeviceMemory, got {unified:?}"
        );

        // Real VRAM refusal still targets DeviceMemory with on_device.
        let vram_refusal = seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
            required: 64 << 20,
            reading: seismic::RefusalReading::DeviceFree { free: 16 << 20, total: 12 << 30 },
        });
        let mapped_vram = super::growth_failure(vram_refusal, true, on_device, on_host, "a prompt group's class");
        assert!(
            matches!(
                mapped_vram,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::DeviceMemory
                        && cap.required == on_device
                        && cap.available == (16 << 20)
            ),
            "VRAM DeviceFree refusal must target DeviceMemory, got {mapped_vram:?}"
        );

        // Issue #402: Vulkan non-device-local shared-heap (`HeapReserve`)
        // refusal on a split-store discrete GPU must attribute to HostStaging
        // with `on_host` (never DeviceMemory with `on_device`), while on a
        // unified 2-heap APU (`split_host == false`) it targets DeviceMemory.
        let heap_reserve_refusal = seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
            required: 5 << 20,
            reading: seismic::RefusalReading::HeapReserve {
                heap: 1,
                budget: 16 << 30,
                usage: (16 << 30) - (512 << 20),
                reserve: 512 << 20,
            },
        });
        let mapped_split_heap = super::growth_failure(
            heap_reserve_refusal.clone(),
            true,
            on_device,
            on_host,
            "a prompt group's class",
        );
        assert!(
            matches!(
                mapped_split_heap,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::HostStaging
                        && cap.required == on_host
                        && cap.available == 0
            ),
            "split-store RefusalReading::HeapReserve must target HostStaging with on_host, got {mapped_split_heap:?}"
        );
        let mapped_unified_heap = super::growth_failure(
            heap_reserve_refusal,
            false,
            on_device,
            0,
            "a prompt group's class",
        );
        assert!(
            matches!(
                mapped_unified_heap,
                DomainError::Capacity(ref cap)
                    if cap.resource == ResourceKind::DeviceMemory
                        && cap.required == on_device
                        && cap.available == 0
            ),
            "unified 2-heap APU RefusalReading::HeapReserve must target DeviceMemory, got {mapped_unified_heap:?}"
        );
    }

    #[test]
    fn split_store_vulkan_heap_reserve_refusal_reclaims_host_bank_not_device_bank() {
        use crate::memory::ledger::{CacheKind, CacheReclaimer, Reclaim, ReclaimError, ReclaimOutcome, ReliefBoundary};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        struct CountingReclaimer(Arc<AtomicU64>);
        impl CacheReclaimer for CountingReclaimer {
            fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
                self.0.fetch_add(need, Ordering::SeqCst);
                Ok(ReclaimOutcome::Reclaimed(need))
            }
        }

        let (mut domain, _bindings) = super::super::fixtures::fixture(None);
        let (split_ledgers, host_ledger) = domain.resources.ledgers().with_split_host_store(16 << 30, 16 << 30);
        let device_ledger = split_ledgers.device().clone();
        domain.set_test_ledgers(split_ledgers);

        let dev_reclaimed = Arc::new(AtomicU64::new(0));
        let host_reclaimed = Arc::new(AtomicU64::new(0));
        let dev_reclaimer: Arc<dyn CacheReclaimer> = Arc::new(CountingReclaimer(dev_reclaimed.clone()));
        let host_reclaimer: Arc<dyn CacheReclaimer> = Arc::new(CountingReclaimer(host_reclaimed.clone()));
        let _dev_bank = device_ledger
            .cache(CacheKind::Bank, 512 << 20, Reclaim::Backed(Arc::downgrade(&dev_reclaimer)))
            .expect("device bank cache");
        let _host_bank = host_ledger
            .cache(CacheKind::Bank, 4 << 30, Reclaim::Backed(Arc::downgrade(&host_reclaimer)))
            .expect("host bank cache");

        let on_device = 303_134_724;
        let on_host = 77_503_640;
        let err = super::growth_failure(
            seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
                required: 5 << 20,
                reading: seismic::RefusalReading::HeapReserve {
                    heap: 1,
                    budget: 16 << 30,
                    usage: (16 << 30) - (512 << 20),
                    reserve: 512 << 20,
                },
            }),
            domain.resources.ledgers().has_separate_host(),
            on_device,
            on_host,
            "a prompt group's class",
        );
        let DomainError::Capacity(cap) = err else {
            panic!("expected DomainError::Capacity, got {err:?}");
        };
        assert_eq!(cap.resource, ResourceKind::HostStaging);
        assert_eq!(cap.required, on_host);

        // Exercise the exact synchronous reclaim dispatch `claim_group_class` runs.
        let (reclaim_ledger, reclaim_need) = match cap.resource {
            ResourceKind::HostStaging => (domain.resources.ledgers().host(), cap.required.max(on_host)),
            _ => (domain.resources.ledgers().device(), cap.required.max(on_device)),
        };
        let freed = reclaim_ledger.reclaim(reclaim_need, ReliefBoundary::Idle);
        assert_eq!(freed, on_host);
        assert_eq!(
            host_reclaimed.load(Ordering::SeqCst),
            on_host,
            "Vulkan Heap 1 refusal must synchronously reclaim from the host bank"
        );
        assert_eq!(
            dev_reclaimed.load(Ordering::SeqCst),
            0,
            "Vulkan Heap 1 refusal must NEVER touch the device VRAM expert bank"
        );
    }

    #[test]
    fn split_store_host_staging_relief_reclaims_host_bank_not_device_bank() {
        use crate::memory::ledger::{CacheKind, CacheReclaimer, Reclaim, ReclaimError, ReclaimOutcome, Relief, ReliefBoundary};
        use std::sync::Arc;
        use std::sync::atomic::{AtomicU64, Ordering};

        struct CountingReclaimer(Arc<AtomicU64>);
        impl CacheReclaimer for CountingReclaimer {
            fn reclaim(&self, need: u64, _boundary: ReliefBoundary) -> Result<ReclaimOutcome, ReclaimError> {
                self.0.fetch_add(need, Ordering::SeqCst);
                Ok(ReclaimOutcome::Reclaimed(need))
            }
        }

        let (mut domain, _bindings) = super::super::fixtures::fixture(None);
        let (split_ledgers, host_ledger) = domain.resources.ledgers().with_split_host_store(4 << 30, 4 << 30);
        let device_ledger = split_ledgers.device().clone();
        domain.set_test_ledgers(split_ledgers);

        let dev_reclaimed = Arc::new(AtomicU64::new(0));
        let host_reclaimed = Arc::new(AtomicU64::new(0));
        let dev_reclaimer: Arc<dyn CacheReclaimer> = Arc::new(CountingReclaimer(dev_reclaimed.clone()));
        let host_reclaimer: Arc<dyn CacheReclaimer> = Arc::new(CountingReclaimer(host_reclaimed.clone()));
        let _dev_bank = device_ledger
            .cache(CacheKind::Bank, 512 << 20, Reclaim::Backed(Arc::downgrade(&dev_reclaimer)))
            .expect("device bank cache");
        let _host_bank = host_ledger
            .cache(CacheKind::Bank, 512 << 20, Reclaim::Backed(Arc::downgrade(&host_reclaimer)))
            .expect("host bank cache");

        // Simulate `growth_failure` mapping a `RefusalReading::Host` refusal on
        // a split-store device and passing it to `plan_relief_excluding` +
        // `execute_relief` (the exact path `scheduler::owner::relieve` runs).
        let err = super::growth_failure(
            seismic::TensorError::Execution(seismic::ExecutionError::DeviceRefused {
                required: 256 << 20,
                reading: seismic::RefusalReading::Host,
            }),
            domain.resources.ledgers().has_separate_host(),
            661_787_396,
            256 << 20,
            "a prompt group's class",
        );
        let DomainError::Capacity(cap) = err else {
            panic!("expected DomainError::Capacity, got {err:?}");
        };
        assert_eq!(cap.resource, ResourceKind::HostStaging);
        assert_eq!(cap.required, 256 << 20);
        let plan = domain
            .plan_relief(cap.resource, cap.lacks(), Relief::CacheOnly)
            .expect("host relief plan must cover HostStaging refusal");
        let owed = domain.execute_relief(plan);
        assert_eq!(owed.reclaimed, 256 << 20);
        assert_eq!(
            host_reclaimed.load(Ordering::SeqCst),
            256 << 20,
            "HostStaging relief must reclaim from the host bank"
        );
        assert_eq!(
            dev_reclaimed.load(Ordering::SeqCst),
            0,
            "HostStaging relief must NEVER drain the device expert bank"
        );
    }

    /// Regression for issue #378 (Bug C): if `provision()` fails at any step
    /// after `open_group()` opens `self.group_class` (for example `StateCeiling`
    /// or `grant_state_growth` capacity refusal), `provision()` MUST roll back
    /// `self.group_class` into `IdleClass` (`CacheKind::GraphSlots`) so permanent
    /// `CommittedKind::GroupClass` ("Overhead") never leaks and relief/bank
    /// growth can reclaim 100% of its bytes.
    #[test]
    fn provision_failure_after_open_group_closes_group_class_and_keeps_it_reclaimable() {
        use crate::memory::ledger::{CacheKind, Relief};

        let mut definition = super::super::fixtures::tiny_definition();
        definition.decoder.context_limit = 2048;
        let (mut domain, mut bindings) = super::super::fixtures::fixture_with_state_block_granules(
            definition,
            super::super::fixtures::limits(512, 4, false),
            crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
            16,
        );
        let request = RequestId(901);
        domain
            .install_input(request, PreparedModelInput::continuation_only())
            .unwrap();
        let unchained = domain.unchained(&mut bindings).expect("no chain is under way");
        domain.open_state(unchained, request, None, 1).unwrap();

        let make_chunk = |position: usize| Operation::Forward {
            request,
            kind: WorkKind::Prefill,
            tokens: vec![TokenId(1); 512],
            position,
            conditioning: None,
            demand: Demand::NONE,
            select: Vec::new(),
            committed: 512,
            prime: None,
            front: Vec::new(),
            chain: None,
        };
        domain.plan_successors(vec![make_chunk(512), make_chunk(1024)]);

        // 1. Fail `provision()` after `open_group()` via a tight `StateCeiling`:
        //    `group_class` MUST be rolled back to `None` (`IdleClass`).
        let err = domain
            .provision(&mut bindings, &[make_chunk(0)], Some(1))
            .unwrap_err();
        assert!(
            matches!(err, DomainError::StateCeiling { .. }),
            "expected StateCeiling after open_group, got {err:?}"
        );
        assert!(
            domain.group_class.is_none(),
            "failed provision() must close group_class instead of leaking CommittedKind::GroupClass"
        );
        assert_eq!(domain.group_places().get(), 1);
        let ledger = domain.resources.ledgers().device().clone();
        let idle_bytes = domain.idle_class.bytes();
        assert!(
            idle_bytes > 0 && ledger.estimate().cache_of(CacheKind::GraphSlots) >= idle_bytes,
            "rolled-back group_class must register as reclaimable CacheKind::GraphSlots (idle={idle_bytes})"
        );
        assert!(
            domain
                .plan_relief(ResourceKind::DeviceMemory, idle_bytes, Relief::CacheOnly)
                .is_some(),
            "relief must be able to reclaim 100% of rolled-back IdleClass bytes"
        );

        // 2. Directly opening an unchained `group_class` and calling
        //    `close_unchained_group()` (the path `owner.rs` takes on
        //    `can_reserve` / `submit_group` refusal) closes it cleanly.
        domain.open_group(&mut bindings, &[make_chunk(0)]).unwrap();
        assert!(domain.group_class.is_some());
        domain.close_unchained_group().unwrap();
        assert!(
            domain.group_class.is_none(),
            "close_unchained_group() must close unchained group_class"
        );

        // 3. Closing the last request also closes any residual unchained group_class.
        domain.open_group(&mut bindings, &[make_chunk(0)]).unwrap();
        assert!(domain.group_class.is_some());
        domain.close(request).unwrap();
        assert!(
            domain.group_class.is_none(),
            "closing the last request must not leave CommittedKind::GroupClass leaked"
        );
    }

    /// Regression for 4× concurrent streaming workspace-arena crash after
    /// `IdleClass` detach:
    /// 1. `batch_prefill_rows` must sum `row_count()` across all `Forward`
    ///    operations in the launch (not take per-op `.max()`), so 4 concurrent
    ///    requests of 5 rows each (`20 > VERIFY_ROWS`) require the elastic
    ///    prefill arena while 4 requests of 4 rows (`16 <= VERIFY_ROWS`) stay
    ///    on the decode floor arena.
    /// 2. `open_group()` must re-back `group_class` for such a batch after
    ///    `IdleClass` detaches, upgrade an undersized held `group_class`, and
    ///    never silently return `Ok(())` when `min_places == 1` and the bank
    ///    is not in a quiet gap.
    #[test]
    fn concurrent_batch_prefill_rows_sum_and_open_group_enforces_arena() {
        let make_forward = |id: u64, rows: usize| Operation::Forward {
            request: RequestId(id),
            kind: WorkKind::Prefill,
            tokens: vec![TokenId(1); rows],
            position: 0,
            conditioning: None,
            demand: Demand::NONE,
            select: Vec::new(),
            committed: rows,
            prime: None,
            front: Vec::new(),
            chain: None,
        };

        // 4 concurrent requests × 4 rows = 16 <= VERIFY_ROWS (16): decode floor suffices.
        let at_verify_ceiling: Vec<_> = (1..=4).map(|i| make_forward(i, 4)).collect();
        assert_eq!(
            ExecutorDomain::<super::super::NativeFamily>::batch_prefill_rows(&at_verify_ceiling),
            None
        );

        // 4 concurrent requests × 5 rows = 20 > VERIFY_ROWS (16), even though each op <= 16.
        let concurrent_over_verify: Vec<_> = (1..=4).map(|i| make_forward(i, 5)).collect();
        assert_eq!(
            ExecutorDomain::<super::super::NativeFamily>::batch_prefill_rows(&concurrent_over_verify),
            Some(20)
        );

        // 1 request of 64 rows + 3 decode requests of 1 row = 67 (bucket 128, not 64).
        let mixed_bucket = vec![
            make_forward(1, 64),
            make_forward(2, 1),
            make_forward(3, 1),
            make_forward(4, 1),
        ];
        assert_eq!(
            ExecutorDomain::<super::super::NativeFamily>::batch_prefill_rows(&mixed_bucket),
            Some(67)
        );

        // Verify `open_group` on a real fixture with elastic prefill arena:
        // after detaching `IdleClass`, a 4×5 concurrent batch MUST open
        // `group_class` and cover `committed_group_covers_prefill_arena`.
        let mut definition = super::super::fixtures::tiny_definition();
        definition.decoder.context_limit = 2048;
        let (mut domain, mut bindings) = super::super::fixtures::fixture_with_state_block_granules(
            definition,
            super::super::fixtures::limits(512, 4, false),
            crate::platform::DeviceRequest::Backend(seismic::BackendName::Cpu),
            16,
        );
        for i in 1..=4 {
            let req = RequestId(950 + i);
            domain
                .install_input(req, PreparedModelInput::continuation_only())
                .unwrap();
            let unchained = domain.unchained(&mut bindings).unwrap();
            domain.open_state(unchained, req, None, 1).unwrap();
        }
        let batch: Vec<_> = (1..=4).map(|i| make_forward(950 + i, 5)).collect();
        if domain.operations_need_prefill_arena(&batch) {
            assert!(
                !domain.committed_group_covers_prefill_arena(&batch),
                "detached/empty group_class must not claim to cover prefill arena"
            );
            domain.open_group(&mut bindings, &batch).unwrap();
            assert!(
                domain.committed_group_covers_prefill_arena(&batch),
                "open_group must commit group_class covering 4×5 concurrent batch"
            );
            // Close into IdleClass and detach it; next batch must re-open cleanly.
            domain.close_unchained_group().unwrap();
            domain.release_idle_class_now().unwrap();
            assert!(domain.group_class.is_none());
            assert_eq!(domain.idle_class.held_arena_bytes(), 0);
            domain.open_group(&mut bindings, &batch).unwrap();
            assert!(
                domain.committed_group_covers_prefill_arena(&batch),
                "open_group must re-back prefill arena after IdleClass detach"
            );
            domain.close_unchained_group().unwrap();
        }
        for i in 1..=4 {
            domain.close(RequestId(950 + i)).unwrap();
        }
    }
}

