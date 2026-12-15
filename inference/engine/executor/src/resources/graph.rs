//! Bounded per-flight storage. Each active launch owns private scratch
//! and upload memory. Output storage follows published results independently.

use crate::{CapacityError, GraphSlots, ResourceDomainId, ResourceKind, planning::class_bytes};
use seismic::{Element, Tensor, TensorError};
use std::{
    cell::{Cell, RefCell},
    rc::Rc,
};

/// Exact bytes of one typed launch. The program lays out its own tensor
/// views. Planning, allocation and growth all use this same description.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ProgramStorage {
    pub workspace: u64,
    pub upload: u64,
    pub output: u64,
}

impl ProgramStorage {
    pub fn most(self, other: Self) -> Self {
        Self {
            workspace: self.workspace.max(other.workspace),
            upload: self.upload.max(other.upload),
            output: self.output.max(other.output),
        }
    }

    /// Storage contracts of exactly the activations and retained outputs
    /// added by a class increase. Shared by admission and the allocator.
    pub(crate) fn growth_demand(
        self,
        allocated: GraphSlots,
        slots: GraphSlots,
        outputs: Outputs,
    ) -> Result<crate::memory::ClaimDemand, &'static str> {
        slots.added_demand(allocated, self.activation_demand(), self.output_demand(outputs))
    }

    pub(crate) fn output_demand(self, outputs: Outputs) -> crate::memory::ClaimDemand {
        let mut demand = crate::memory::ClaimDemand::default();
        match outputs {
            Outputs::Device => demand.device = self.output,
            Outputs::Host => demand.shared = self.output,
        }
        demand
    }

    pub(crate) fn activation_demand(self) -> crate::memory::ClaimDemand {
        crate::memory::ClaimDemand {
            device: self.workspace,
            upload: self.upload,
            ..Default::default()
        }
    }

    fn activation(self, charges: &seismic::Charges) -> Result<Workspace, TensorError> {
        Ok(Workspace {
            scratch: Storage::allocate(charges, self.workspace, Tensor::zeros)?,
            upload: Storage::allocate(charges, self.upload, Tensor::upload)?,
        })
    }

    fn output(self, charges: &seismic::Charges, outputs: Outputs) -> Result<Storage, TensorError> {
        Storage::allocate(
            charges,
            self.output,
            match outputs {
                Outputs::Host => Tensor::shared,
                Outputs::Device => Tensor::zeros,
            },
        )
    }
}

/// Byte-addressable allocation. The dense boolean representation is one
/// byte and permits regions of any element, including floating point.
/// Empty areas allocate nothing, including on devices with a minimum size.
struct Storage(Option<Tensor>);

impl Storage {
    fn allocate(
        charges: &seismic::Charges,
        bytes: u64,
        allocate: fn(&seismic::Charges, Element, &[u64]) -> Result<Tensor, TensorError>,
    ) -> Result<Self, TensorError> {
        Ok(Self(
            (bytes != 0)
                .then(|| allocate(charges, Element::bool(), &[bytes]))
                .transpose()?,
        ))
    }

    fn region(
        &self,
        element: Element,
        extents: &[u64],
        offset: u64,
    ) -> Result<Tensor, TensorError> {
        self.0
            .as_ref()
            .expect("a program using a slot region must reserve storage")
            .region(element, extents, offset)
    }

    fn release(self) -> u64 {
        Tensor::reclaimable_bytes(self.0.iter()).expect("a slot's storage fits u64")
    }
}

struct Workspace {
    scratch: Storage,
    upload: Storage,
}

impl Workspace {
    fn release(self) -> u64 {
        self.scratch.release() + self.upload.release()
    }
}

pub struct SlotPool {
    domain: ResourceDomainId,
    storage: ProgramStorage,
    outputs: Outputs,
    floor: GraphSlots,
    held: Cell<GraphSlots>,
    allocated: Cell<GraphSlots>,
    workspace: FreeSlots<Workspace>,
    output: FreeSlots<Storage>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outputs {
    Device,
    Host,
}

impl SlotPool {
    pub(crate) fn new(
        domain: ResourceDomainId,
        storage: ProgramStorage,
        floor: GraphSlots,
        charges: &seismic::Charges,
        outputs: Outputs,
    ) -> Result<Self, super::AllocationError> {
        let pool = Self {
            domain,
            storage,
            outputs,
            floor,
            held: Cell::new(floor),
            allocated: Cell::new(GraphSlots {
                activations: 0,
                output: 0,
            }),
            workspace: Rc::default(),
            output: Rc::default(),
        };
        pool.grow_with_floor(charges, floor, true)?;
        Ok(pool)
    }

    #[doc(hidden)]
    pub fn new_host_for_test(
        domain: ResourceDomainId,
        storage: ProgramStorage,
        charges: &seismic::Charges,
    ) -> Result<Self, super::AllocationError> {
        Self::new(
            domain,
            storage,
            GraphSlots {
                activations: 1,
                output: 1,
            },
            charges,
            Outputs::Host,
        )
    }

    pub(crate) fn single_tallied(
        domain: ResourceDomainId,
        storage: ProgramStorage,
        device: &seismic::Device,
        outputs: Outputs,
    ) -> Result<Self, super::AllocationError> {
        Self::new(
            domain,
            storage,
            GraphSlots {
                activations: 1,
                output: 1,
            },
            &seismic::Charges::tally(device),
            outputs,
        )
    }

    pub(crate) fn hold_demand(
        &self,
        slots: GraphSlots,
    ) -> Result<crate::memory::ClaimDemand, &'static str> {
        self.storage.growth_demand(self.allocated.get(), slots, self.outputs)
    }

    /// Allocate activations and output slots up to `slots`' counts, held
    /// only by [`Self::hold`]. The caller holds a heap claim for
    /// [`Self::hold_demand`] across this call. On a failure what was
    /// allocated idles until released.
    pub(crate) fn grow(
        &self,
        charges: &seismic::Charges,
        slots: GraphSlots,
    ) -> Result<(), super::AllocationError> {
        self.grow_with_floor(charges, slots, false)
    }

    fn grow_with_floor(
        &self,
        charges: &seismic::Charges,
        slots: GraphSlots,
        floor: bool,
    ) -> Result<(), super::AllocationError> {
        while self.allocated.get().activations < slots.activations {
            let slot = self
                .storage
                .activation(charges)
                .map_err(super::AllocationError::Tensor)?;
            let claimed = if floor {
                Claimed::floor(slot)
            } else {
                Claimed::under_class(slot)
            };
            self.workspace.borrow_mut().push(claimed);
            let mut allocated = self.allocated.get();
            allocated.activations += 1;
            self.allocated.set(allocated);
        }
        while self.allocated.get().output < slots.output {
            let slot = self
                .new_output(charges)
                .map_err(super::AllocationError::Tensor)?;
            let claimed = if floor {
                Claimed::floor(slot)
            } else {
                Claimed::under_class(slot)
            };
            self.push_output(claimed);
        }
        Ok(())
    }

    pub(crate) fn allocated_slots(&self) -> GraphSlots {
        self.allocated.get()
    }

    /// Whether the pool already holds at least `slots` allocated activations
    /// and output slots (so re-holding requires zero new allocations).
    pub(crate) fn has_allocated(&self, slots: GraphSlots) -> bool {
        let allocated = self.allocated.get();
        allocated.activations >= slots.activations && allocated.output >= slots.output
    }

    /// Hold `slots`' class, which [`Self::grow`] allocated: its slots are
    /// kept until Reclaim releases the class.
    pub(crate) fn hold(&self, slots: GraphSlots) {
        let held = self.held.get();
        self.held.set(GraphSlots {
            activations: held.activations.max(slots.activations),
            output: held.output.max(slots.output),
        });
    }

    /// Hold the floor's slots alone again: those beyond idle until
    /// released.
    pub(crate) fn hold_floor(&self) {
        self.held.set(self.floor);
    }

    pub fn domain(&self) -> &ResourceDomainId {
        &self.domain
    }

    /// Physical arenas owned by this pool, including slots currently lent
    /// to a submission or a published output view.
    pub fn committed_bytes(&self) -> Result<u64, &'static str> {
        let allocated = self.allocated.get();
        class_bytes(
            self.storage
                .workspace
                .checked_add(self.storage.upload)
                .ok_or(OVERFLOW)?,
            allocated.activations,
            self.storage.output,
            allocated.output,
        )
    }

    /// The charge of one more output slot.
    pub(crate) fn output_demand(&self) -> crate::memory::ClaimDemand {
        self.storage.output_demand(self.outputs)
    }

    pub fn available_workspace(&self) -> usize {
        self.workspace.borrow().len()
    }

    pub fn available_output(&self) -> usize {
        self.output.borrow().len()
    }

    /// Allocate one more output slot under `held`, the claim of its
    /// [`Self::output_demand`], kept until the slot is released.
    pub(crate) fn grow_claimed_output(
        &self,
        device: &seismic::Device,
        held: crate::memory::ledger::Held,
    ) -> Result<(), seismic::TensorError> {
        let slot = Claimed::allocate(device, held, |charges| self.new_output(charges))?;
        self.push_output(slot);
        Ok(())
    }

    fn new_output(&self, charges: &seismic::Charges) -> Result<Storage, TensorError> {
        self.storage.output(charges, self.outputs)
    }

    fn push_output(&self, slot: Claimed<Storage>) {
        self.output.borrow_mut().push(slot);
        let mut allocated = self.allocated.get();
        allocated.output += 1;
        self.allocated.set(allocated);
    }

    /// Take the free non-floor activations and output slots beyond the held
    /// class's counts into `idle`, which releases them where it drops. Floor
    /// slots (charged to `ArenaClaim`) are never dropped in place of class
    /// slots (charged to `GroupClass`/`CacheKind::GraphSlots`), even after
    /// acquisition/recycling reorders `free`. Lent slots stay until their last
    /// view drops.
    pub(crate) fn release_idle(&self, idle: &mut IdleSlots) {
        fn release<S>(
            free: &mut Vec<Claimed<S>>,
            allocated: &mut usize,
            kept: usize,
            into: &mut Vec<Claimed<S>>,
        ) {
            let mut releasable = allocated.saturating_sub(kept);
            let mut i = free.len();
            while releasable > 0 && i > 0 {
                i -= 1;
                if !free[i].floor {
                    into.push(free.swap_remove(i));
                    *allocated -= 1;
                    releasable -= 1;
                }
            }
        }
        let mut allocated = self.allocated.get();
        let held = self.held.get();
        release(
            &mut self.workspace.borrow_mut(),
            &mut allocated.activations,
            held.activations,
            &mut idle.activations,
        );
        release(
            &mut self.output.borrow_mut(),
            &mut allocated.output,
            held.output,
            &mut idle.outputs,
        );
        self.allocated.set(allocated);
    }

    pub fn acquire_workspace(&self) -> Result<WorkspaceLease, CapacityError> {
        Lease::take(&self.domain, &self.workspace, ResourceKind::Workspace).map(WorkspaceLease)
    }

    pub fn acquire_output(&self) -> Result<OutputLease, CapacityError> {
        Lease::take(&self.domain, &self.output, ResourceKind::Output)
            .map(|lease| OutputLease(Rc::new(lease)))
    }
}

/// Vision storage, one family per class: an encode's workspace and its
/// image's output slot are of its image's class, so a small image never holds
/// the largest class's storage. Vision holds nothing until an image arrives;
/// an encode claims an activation and an output slot of its class under the
/// heap, the image holds its slot until its features are released, and free
/// slots are released when idle.
pub struct VisionPool {
    domain: ResourceDomainId,
    classes: Vec<VisionClass>,
}

struct VisionClass {
    patch_rows: u64,
    storage: ProgramStorage,
    activations: Cell<usize>,
    outputs: Cell<usize>,
    workspace: FreeSlots<Workspace>,
    output: FreeSlots<Storage>,
}

impl VisionClass {
    fn activation_bytes(&self) -> u64 {
        self.storage
            .activation_demand()
            .checked_bytes()
            .expect("vision activation bytes fit u64")
    }
}

impl VisionPool {
    pub(crate) fn new(
        domain: ResourceDomainId,
        classes: impl IntoIterator<Item = (u64, ProgramStorage)>,
    ) -> Self {
        Self {
            domain,
            classes: classes
                .into_iter()
                .map(|(patch_rows, storage)| VisionClass {
                    patch_rows,
                    storage,
                    activations: Cell::new(0),
                    outputs: Cell::new(0),
                    workspace: Rc::new(RefCell::new(Vec::new())),
                    output: Rc::new(RefCell::new(Vec::new())),
                })
                .collect(),
        }
    }

    fn class(&self, patch_rows: u64) -> Result<&VisionClass, CapacityError> {
        self.classes
            .iter()
            .find(|class| class.patch_rows == patch_rows)
            .ok_or_else(|| CapacityError::new(ResourceKind::Workspace, 1, 0))
    }

    /// Per-contract claim demand of one activation of the class of `patch_rows`:
    /// its own workspace and upload storage.
    pub fn activation_demand(
        &self,
        patch_rows: u64,
    ) -> Result<crate::memory::ClaimDemand, CapacityError> {
        Ok(self.class(patch_rows)?.storage.activation_demand())
    }

    /// The charge of one activation of the class of `patch_rows`: its own
    /// workspace and upload storage.
    pub fn activation_bytes(&self, patch_rows: u64) -> Result<u64, CapacityError> {
        Ok(self.class(patch_rows)?.activation_bytes())
    }

    /// The charge of one output slot of the class of `patch_rows`.
    pub fn output_bytes(&self, patch_rows: u64) -> Result<u64, CapacityError> {
        Ok(self.class(patch_rows)?.storage.output)
    }

    pub fn available_workspace(&self, patch_rows: u64) -> usize {
        self.class(patch_rows)
            .map_or(0, |class| class.workspace.borrow().len())
    }

    pub fn available_output(&self, patch_rows: u64) -> usize {
        self.class(patch_rows)
            .map_or(0, |class| class.output.borrow().len())
    }

    /// Allocate one more activation of the class of `patch_rows` under
    /// `held`, the claim of its [`Self::activation_bytes`], kept
    /// until the activation is released.
    pub(crate) fn grow_activation(
        &self,
        device: &seismic::Device,
        patch_rows: u64,
        held: crate::memory::ledger::Held,
    ) -> Result<(), VisionGrowth> {
        let class = self.class(patch_rows).map_err(VisionGrowth::Class)?;
        let slot = Claimed::allocate(device, held, |charges| {
            class
                .storage
                .activation(charges)
                .map_err(VisionGrowth::Device)
        })?;
        class.workspace.borrow_mut().push(slot);
        class.activations.set(class.activations.get() + 1);
        Ok(())
    }

    /// Allocate one more output slot of the class of `patch_rows` under
    /// `held`, the claim of its [`Self::output_bytes`], kept until the slot
    /// is released.
    pub(crate) fn grow_output(
        &self,
        device: &seismic::Device,
        patch_rows: u64,
        held: crate::memory::ledger::Held,
    ) -> Result<(), VisionGrowth> {
        let class = self.class(patch_rows).map_err(VisionGrowth::Class)?;
        let slot = Claimed::allocate(device, held, |charges| {
            class
                .storage
                .output(charges, Outputs::Device)
                .map_err(VisionGrowth::Device)
        })?;
        class.output.borrow_mut().push(slot);
        class.outputs.set(class.outputs.get() + 1);
        Ok(())
    }

    /// Allocate one more activation slot of the class of `patch_rows` directly
    /// under `charges` (for sharded rank-0 vision runtime without a host ledger).
    pub(crate) fn grow_activation_tallied(
        &self,
        charges: &seismic::Charges,
        patch_rows: u64,
    ) -> Result<(), VisionGrowth> {
        let class = self.class(patch_rows).map_err(VisionGrowth::Class)?;
        let slot = class
            .storage
            .activation(charges)
            .map_err(VisionGrowth::Device)?;
        class
            .workspace
            .borrow_mut()
            .push(Claimed::under_class(slot));
        class.activations.set(class.activations.get() + 1);
        Ok(())
    }

    /// Allocate one more output slot of the class of `patch_rows` directly
    /// under `charges` (for sharded rank-0 vision runtime without a host ledger).
    pub(crate) fn grow_output_tallied(
        &self,
        charges: &seismic::Charges,
        patch_rows: u64,
    ) -> Result<(), VisionGrowth> {
        let class = self.class(patch_rows).map_err(VisionGrowth::Class)?;
        let slot = class
            .storage
            .output(charges, Outputs::Device)
            .map_err(VisionGrowth::Device)?;
        class.output.borrow_mut().push(Claimed::under_class(slot));
        class.outputs.set(class.outputs.get() + 1);
        Ok(())
    }

    pub fn acquire_workspace(&self, patch_rows: u64) -> Result<WorkspaceLease, CapacityError> {
        let class = self.class(patch_rows)?;
        Lease::take(&self.domain, &class.workspace, ResourceKind::Workspace).map(WorkspaceLease)
    }

    pub fn acquire_output(&self, patch_rows: u64) -> Result<OutputLease, CapacityError> {
        let class = self.class(patch_rows)?;
        Lease::take(&self.domain, &class.output, ResourceKind::Output)
            .map(|lease| OutputLease(Rc::new(lease)))
    }

    /// Whether any class holds a free (unlent) activation or output slot.
    pub(crate) fn has_idle_slots(&self) -> bool {
        self.classes
            .iter()
            .any(|class| !class.workspace.borrow().is_empty() || !class.output.borrow().is_empty())
    }

    /// Bytes currently held by free (unlent) activation and output slots in `store`.
    pub(crate) fn idle_bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        self.classes
            .iter()
            .map(|class| {
                let ws: u64 = class
                    .workspace
                    .borrow()
                    .iter()
                    .map(|slot| slot.claims.bytes_in(store))
                    .sum();
                let out: u64 = class
                    .output
                    .borrow()
                    .iter()
                    .map(|slot| slot.claims.bytes_in(store))
                    .sum();
                ws.saturating_add(out)
            })
            .sum()
    }

    /// Whether any free (unlent) cached slot has bytes logically taken by an
    /// in-flight relief pass (`Cached::releasing() > 0`).
    pub(crate) fn has_taken_idle_slots(&self) -> bool {
        self.classes.iter().any(|class| {
            class
                .workspace
                .borrow()
                .iter()
                .any(|slot| slot.claims.is_taken())
                || class
                    .output
                    .borrow()
                    .iter()
                    .any(|slot| slot.claims.is_taken())
        })
    }

    /// Transition every free (unlent) committed activation and output slot's
    /// claims into evictable `CacheKind::GraphSlots` backed by the given
    /// reclaimers so ledger admission and relief can reclaim idle vision slots
    /// synchronously without leaking `CommittedKind::Component`.
    pub(crate) fn idle_free_slots(
        &self,
        device_store: &seismic::StoreIdentity,
        device_reclaim: &crate::memory::ledger::Reclaim,
        host_reclaim: &crate::memory::ledger::Reclaim,
    ) {
        for class in &self.classes {
            for slot in class.workspace.borrow_mut().iter_mut() {
                slot.claims.idle_as_cache(
                    crate::memory::ledger::CacheKind::GraphSlots,
                    device_store,
                    device_reclaim,
                    host_reclaim,
                );
            }
            for slot in class.output.borrow_mut().iter_mut() {
                slot.claims.idle_as_cache(
                    crate::memory::ledger::CacheKind::GraphSlots,
                    device_store,
                    device_reclaim,
                    host_reclaim,
                );
            }
        }
    }

    /// Re-commit free cached slots for `patch_rows` in a change's keep phase
    /// before `provision_vision` checks availability and `reserve` acquires
    /// them. Any slot whose cached claim was logically taken by an earlier
    /// in-flight yield is moved into `taken` for immediate release.
    pub(crate) fn keep_class_slots(
        &self,
        patch_rows: u64,
        keeping: &crate::memory::ledger::Keeping,
        taken: &mut IdleSlots,
    ) {
        let Ok(class) = self.class(patch_rows) else {
            return;
        };
        fn keep_top<S>(
            free: &mut Vec<Claimed<S>>,
            allocated: &Cell<usize>,
            keeping: &crate::memory::ledger::Keeping,
            out: &mut Vec<Claimed<S>>,
        ) {
            while let Some(slot) = free.last_mut() {
                if slot
                    .claims
                    .keep(keeping, crate::memory::ledger::CommittedKind::Component)
                {
                    break;
                }
                if let Some(discarded) = free.pop() {
                    out.push(discarded);
                    allocated.set(allocated.get().saturating_sub(1));
                }
            }
        }
        keep_top(
            &mut class.workspace.borrow_mut(),
            &class.activations,
            keeping,
            &mut taken.activations,
        );
        keep_top(
            &mut class.output.borrow_mut(),
            &class.outputs,
            keeping,
            &mut taken.outputs,
        );
    }

    /// Take every free activation and output slot of every class *other* than
    /// `keep_patch_rows` into `idle` so switching image resolutions never
    /// accumulates idle slots across multiple classes (vision encodes are
    /// serial: at most one image encodes at a time).
    pub(crate) fn release_idle_except(&self, keep_patch_rows: u64, idle: &mut IdleSlots) {
        for class in &self.classes {
            if class.patch_rows == keep_patch_rows {
                continue;
            }
            let (activations, outputs) = (idle.activations.len(), idle.outputs.len());
            idle.activations
                .extend(class.workspace.borrow_mut().drain(..));
            idle.outputs.extend(class.output.borrow_mut().drain(..));
            class
                .activations
                .set(class.activations.get() - (idle.activations.len() - activations));
            class
                .outputs
                .set(class.outputs.get() - (idle.outputs.len() - outputs));
        }
    }

    /// Take every free activation and output slot into `idle`, which
    /// releases them where it drops. A lent activation stays until its
    /// encode completes, a lent output slot until its image's features are
    /// released.
    pub(crate) fn release_idle(&self, idle: &mut IdleSlots) {
        for class in &self.classes {
            let (activations, outputs) = (idle.activations.len(), idle.outputs.len());
            idle.activations
                .extend(class.workspace.borrow_mut().drain(..));
            idle.outputs.extend(class.output.borrow_mut().drain(..));
            class
                .activations
                .set(class.activations.get() - (idle.activations.len() - activations));
            class
                .outputs
                .set(class.outputs.get() - (idle.outputs.len() - outputs));
        }
    }

    /// Storage allocated now, lent or free.
    pub fn committed_bytes(&self) -> Result<u64, &'static str> {
        self.classes.iter().try_fold(0u64, |bytes, class| {
            class_bytes(
                class.activation_bytes(),
                class.activations.get(),
                class.storage.output,
                class.outputs.get(),
            )?
            .checked_add(bytes)
            .ok_or(OVERFLOW)
        })
    }
}

const OVERFLOW: &str = "a slot pool's bytes overflow";

/// Retired slots. The release worker drops backing storage before
/// returning the corresponding ledger claims.
#[derive(Default)]
pub(crate) struct IdleSlots {
    activations: Vec<Claimed<Workspace>>,
    outputs: Vec<Claimed<Storage>>,
}

impl IdleSlots {
    pub(crate) fn len(&self) -> usize {
        self.activations.len() + self.outputs.len()
    }

    /// Release every slot: the bytes the device is no longer charged.
    pub(crate) fn release(self) -> u64 {
        let activations = self
            .activations
            .into_iter()
            .map(|slot| slot.release(Workspace::release));
        activations
            .chain(
                self.outputs
                    .into_iter()
                    .map(|slot| slot.release(Storage::release)),
            )
            .sum()
    }
}

/// A pool's free slots.
type FreeSlots<S> = Rc<RefCell<Vec<Claimed<S>>>>;

/// Ledger holdings attached to a pooled graph slot: committed while lent or
/// freshly provisioned, or turned in place into evictable cache while idle in
/// `VisionPool`.
enum SlotClaims {
    Committed(Vec<crate::memory::ledger::Claim>),
    Cached(Vec<crate::memory::ledger::Cached>),
}

impl SlotClaims {
    fn is_committed(&self) -> bool {
        matches!(self, Self::Committed(_))
    }

    fn bytes_in(&self, store: &seismic::StoreIdentity) -> u64 {
        match self {
            Self::Committed(claims) => claims
                .iter()
                .filter(|claim| claim.store() == *store)
                .map(crate::memory::ledger::Claim::bytes)
                .sum(),
            Self::Cached(cached) => cached
                .iter()
                .filter(|cached| cached.store() == *store)
                .map(|cached| cached.bytes().saturating_add(cached.releasing()))
                .sum(),
        }
    }

    fn is_taken(&self) -> bool {
        match self {
            Self::Committed(_) => false,
            Self::Cached(cached) => cached.iter().any(|c| c.releasing() > 0),
        }
    }

    fn idle_as_cache(
        &mut self,
        kind: crate::memory::ledger::CacheKind,
        device_store: &seismic::StoreIdentity,
        device_reclaim: &crate::memory::ledger::Reclaim,
        host_reclaim: &crate::memory::ledger::Reclaim,
    ) {
        let Self::Committed(claims) = self else {
            return;
        };
        if claims.is_empty() {
            return;
        }
        let has_unbacked_allocated = claims.iter().any(|claim| {
            let reclaim = if claim.store() == *device_store {
                device_reclaim
            } else {
                host_reclaim
            };
            matches!(reclaim, crate::memory::ledger::Reclaim::Unbacked)
                && claim.allocated_bytes() > 0
        });
        if has_unbacked_allocated {
            return;
        }
        let claims = std::mem::take(claims);
        let cached = claims
            .into_iter()
            .filter_map(|mut claim| {
                claim.fit_allocated();
                if claim.bytes() == 0 {
                    drop(claim);
                    return None;
                }
                let reclaim = if claim.store() == *device_store {
                    device_reclaim.clone()
                } else {
                    host_reclaim.clone()
                };
                Some(claim.into_cache(kind, reclaim))
            })
            .collect();
        *self = Self::Cached(cached);
    }

    fn keep(
        &mut self,
        keeping: &crate::memory::ledger::Keeping,
        kind: crate::memory::ledger::CommittedKind,
    ) -> bool {
        let Self::Cached(cached) = self else {
            return true;
        };
        let cached = std::mem::take(cached);
        match crate::memory::ledger::keep_cached(keeping, cached, kind) {
            Ok(claims) => {
                *self = Self::Committed(claims);
                true
            }
            Err(taken) => {
                *self = Self::Cached(taken);
                false
            }
        }
    }
}

/// A slot and the claims of its storage, which go where it goes and are
/// released with it: a slot grown one at a time holds its own; one of a
/// held class holds none, its class's claim paying for it.
pub(crate) struct Claimed<S> {
    slot: S,
    claims: SlotClaims,
    /// Floor slot charged to `ArenaClaim`: never released by `release_idle`.
    floor: bool,
}

impl<S> Claimed<S> {
    /// A slot allocated by `make` under `held`, as one change with its
    /// record (`memory::ledger::Held::allocate`).
    fn allocate<E>(
        device: &seismic::Device,
        mut held: crate::memory::ledger::Held,
        make: impl FnOnce(&seismic::Charges) -> Result<S, E>,
    ) -> Result<Self, E> {
        let slot = held.allocate(device, make)?;
        Ok(Self {
            slot,
            claims: SlotClaims::Committed(held.into_claims()),
            floor: false,
        })
    }

    /// A permanent floor slot charged to `ArenaClaim`.
    fn floor(slot: S) -> Self {
        Self {
            slot,
            claims: SlotClaims::Committed(Vec::new()),
            floor: true,
        }
    }

    /// A slot of a held class, under its class's claim.
    fn under_class(slot: S) -> Self {
        Self {
            slot,
            claims: SlotClaims::Committed(Vec::new()),
            floor: false,
        }
    }

    /// Release the slot's storage by `release`, then its claims, within
    /// the change its release runs in (`AllocatedResources::release_idle_slots`).
    fn release(self, release: impl FnOnce(S) -> u64) -> u64 {
        let Self {
            slot,
            claims,
            floor: _,
        } = self;
        let released = release(slot);
        drop(claims);
        released
    }
}

/// A failed vision slot growth: a class the load did not prepare, or the
/// device's refusal.
pub(crate) enum VisionGrowth {
    Class(CapacityError),
    Device(seismic::TensorError),
}

/// An activation returns at submission retirement. An output returns
/// after both retirement and the last published tensor view.
struct Lease<S> {
    domain: ResourceDomainId,
    slot: Option<Claimed<S>>,
    free: FreeSlots<S>,
}

impl<S> Lease<S> {
    fn take(
        domain: &ResourceDomainId,
        free: &FreeSlots<S>,
        kind: ResourceKind,
    ) -> Result<Self, CapacityError> {
        let slot = free
            .borrow_mut()
            .pop()
            .ok_or_else(|| CapacityError::new(kind, 1, 0))?;
        assert!(
            slot.claims.is_committed(),
            "a cached slot must be committed before use"
        );
        Ok(Self {
            domain: domain.clone(),
            slot: Some(slot),
            free: free.clone(),
        })
    }

    fn storage(&self) -> &S {
        &self.slot.as_ref().expect("lease is live").slot
    }
}

impl<S> Drop for Lease<S> {
    fn drop(&mut self) {
        self.free
            .borrow_mut()
            .push(self.slot.take().expect("each lease returns exactly once"));
    }
}

pub struct WorkspaceLease(Lease<Workspace>);

impl WorkspaceLease {
    pub fn domain(&self) -> &ResourceDomainId {
        &self.0.domain
    }

    pub(crate) fn region(
        &self,
        element: Element,
        extents: &[u64],
        byte_offset: u64,
    ) -> Result<Tensor, TensorError> {
        self.0
            .storage()
            .scratch
            .region(element, extents, byte_offset)
    }

    pub(crate) fn upload(
        &self,
        element: Element,
        extents: &[u64],
        byte_offset: u64,
    ) -> Result<Tensor, TensorError> {
        self.0
            .storage()
            .upload
            .region(element, extents, byte_offset)
    }
}

#[derive(Clone)]
pub struct OutputLease(Rc<Lease<Storage>>);

impl OutputLease {
    pub fn domain(&self) -> &ResourceDomainId {
        &self.0.domain
    }

    pub(crate) fn region(
        &self,
        element: Element,
        extents: &[u64],
        byte_offset: u64,
    ) -> Result<Tensor, TensorError> {
        self.0.storage().region(element, extents, byte_offset)
    }

    pub(crate) fn publish(&self, tensor: Tensor) -> GraphOutputTensor {
        GraphOutputTensor::with_lease_guard(tensor, self.0.clone())
    }

    pub(crate) fn publish_selection(
        &self,
        packed: Tensor,
        tokens: Tensor,
        status: Option<Tensor>,
    ) -> GraphOutputTensor {
        let mut result = self.publish(packed);
        result.selection = Some(DeviceSelection::new(tokens, Column::Status(status)));
        result
    }

    pub(crate) fn publish_guesses(
        &self,
        packed: Tensor,
        tokens: Tensor,
        kinds: Tensor,
    ) -> GraphOutputTensor {
        let mut result = self.publish(packed);
        result.selection = Some(DeviceSelection::new(tokens, Column::GuessKind(kinds)));
        result
    }
}

#[derive(Clone)]
enum Column {
    Status(Option<Tensor>),
    GuessKind(Tensor),
}

#[derive(Clone)]
struct DeviceSelection {
    tokens: Tensor,
    column: Column,
    packed_ready: Rc<Cell<bool>>,
}

impl DeviceSelection {
    fn new(tokens: Tensor, column: Column) -> Self {
        assert_eq!(tokens.element(), Element::i32(), "optional tokens use signed indices");
        if let Column::Status(Some(values)) | Column::GuessKind(values) = &column {
            assert_eq!(values.element(), Element::u32(), "selection metadata uses u32");
        }
        Self {
            tokens,
            column,
            packed_ready: Rc::default(),
        }
    }

    fn packed(&self) -> Result<Vec<u8>, TensorError> {
        let &[rows] = self.tokens.extents() else {
            return Err(TensorError::HostIo(
                "selection tokens must be one-dimensional".into(),
            ));
        };
        let tokens = self.tokens.read_to_host()?;
        let column = match &self.column {
            Column::Status(None) => vec![0; tokens.len()],
            Column::Status(Some(values)) | Column::GuessKind(values) => {
                if values.extents() != [rows] {
                    return Err(TensorError::HostIo(
                        "selection column shape differs from tokens".into(),
                    ));
                }
                values.read_to_host()?
            }
        };
        pack_device_selection_from_slices(rows as usize, &tokens, &column)
    }
}

fn pack_device_selection_from_slices(
    rows: usize,
    tok_bytes: &[u8],
    status_bytes: &[u8],
) -> Result<Vec<u8>, seismic::TensorError> {
    let expected = (rows as u64).checked_mul(4).ok_or_else(|| {
        seismic::TensorError::HostIo(format!("selection row count overflow: {rows}"))
    })?;
    if tok_bytes.len() as u64 != expected {
        return Err(seismic::TensorError::HostByteLength {
            expected,
            actual: tok_bytes.len() as u64,
        });
    }
    if status_bytes.len() as u64 != expected {
        return Err(seismic::TensorError::HostByteLength {
            expected,
            actual: status_bytes.len() as u64,
        });
    }
    let bytes = rows.checked_mul(8).ok_or_else(|| {
        seismic::TensorError::HostIo(format!("packed selection size overflows for {rows} rows"))
    })?;
    let mut packed = Vec::with_capacity(bytes);
    for (tc, sc) in tok_bytes.chunks_exact(4).zip(status_bytes.chunks_exact(4)) {
        let tok_i32 = i32::from_le_bytes([tc[0], tc[1], tc[2], tc[3]]);
        if tok_i32 < -1 {
            return Err(TensorError::HostIo(format!("invalid device-selected token {tok_i32}")));
        }
        let status_raw = u32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
        let status_i32 = i32::try_from(status_raw).map_err(|_| {
            seismic::TensorError::HostIo(format!(
                "device-selected status {status_raw} exceeds i32::MAX"
            ))
        })?;
        packed.extend_from_slice(&tok_i32.to_le_bytes());
        packed.extend_from_slice(&status_i32.to_le_bytes());
    }
    Ok(packed)
}

#[derive(Clone)]
pub struct GraphOutputTensor {
    // Rust drops fields in declaration order. Release tensor handles
    // before the final claim attempts to recycle the output arena.
    tensor: Tensor,
    selection: Option<DeviceSelection>,
    claim: Option<Rc<dyn std::any::Any>>,
}

impl GraphOutputTensor {
    /// Pure metadata accessor for the logical tensor extents (never triggers
    /// host transfer or packed-selection materialization).
    pub fn extents(&self) -> &[u64] {
        self.tensor.extents()
    }

    /// Pure metadata accessor for the logical tensor element type (never
    /// triggers host transfer or packed-selection materialization).
    pub fn element(&self) -> seismic::Element {
        self.tensor.element()
    }

    /// Pure device tensor accessor for non-lazy outputs (or already-materialized
    /// packed selections). Fails closed on unmaterialized split device
    /// selections so callers can never silently observe a stale/uninitialized
    /// pooled packed buffer.
    pub fn tensor(&self) -> &Tensor {
        assert!(
            self.selection
                .as_ref()
                .is_none_or(|sel| sel.packed_ready.get()),
            "invariant violated: GraphOutputTensor::tensor() called on unmaterialized device selection; use read_selected_to_host(), device_selection_tokens(), extents(), element(), or packed_tensor()"
        );
        &self.tensor
    }

    /// Fallibly materialize the `[rows, 2] i32` packed selection tensor on
    /// device for consumers of the interleaved layout.
    /// Propagates any host transfer, length mismatch, or upload error without
    /// ever marking the packed buffer ready or exposing stale pooled bytes.
    pub fn packed_tensor(&self) -> Result<&Tensor, seismic::TensorError> {
        if let Some(sel) = &self.selection {
            if !sel.packed_ready.get() {
                let packed = sel.packed()?;
                let mut dst = self.tensor.clone();
                dst.write_from_host(&packed)?;
                sel.packed_ready.set(true);
            }
        }
        Ok(&self.tensor)
    }

    /// Device-resident `Option<Index<V>>` (`[rows] i32`, `-1` = absent)
    /// produced directly by `sample_rows`, avoiding any host round-trip when
    /// consumed by a subsequent whole-resident device step.
    pub(crate) fn device_selection_tokens(&self) -> Option<&Tensor> {
        self.selection.as_ref().map(|sel| &sel.tokens)
    }

    pub(crate) fn read_guesses_to_host(&self) -> Result<Vec<u8>, TensorError> {
        assert!(!matches!(self.selection.as_ref().map(|s| &s.column), Some(Column::Status(_))),
            "selection status is not a guess kind");
        self.read_selected_to_host()
    }

    /// Read packed `[rows, 2] i32` `(token, status)` selection bytes directly
    /// to host without writing a packed mirror back to the device.
    pub fn read_selected_to_host(&self) -> Result<Vec<u8>, seismic::TensorError> {
        if let Some(sel) = &self.selection {
            if !sel.packed_ready.get() {
                return sel.packed();
            }
        }
        self.tensor.read_to_host()
    }

    /// Whether a split device selection has been materialized onto the packed
    /// device tensor via host packing (always `false` on whole-resident device
    /// chains and direct host reads).
    pub fn is_selection_host_packed(&self) -> bool {
        self.selection
            .as_ref()
            .is_some_and(|sel| sel.packed_ready.get())
    }

    #[doc(hidden)]
    pub fn from_device_selection_for_test(packed: Tensor, tokens: Tensor, status: Tensor) -> Self {
        let mut result = Self::standalone(packed);
        result.selection = Some(DeviceSelection::new(tokens, Column::Status(Some(status))));
        result
    }

    pub(crate) fn standalone(tensor: Tensor) -> Self {
        Self {
            tensor,
            selection: None,
            claim: None,
        }
    }

    pub(crate) fn with_lease_guard(tensor: Tensor, guard: Rc<dyn std::any::Any>) -> Self {
        Self {
            tensor,
            selection: None,
            claim: Some(guard),
        }
    }

    pub(crate) fn with_device_selection(
        packed: Tensor,
        tokens: Tensor,
        status: Tensor,
        guard: Rc<dyn std::any::Any>,
    ) -> Self {
        let mut result = Self::with_lease_guard(packed, guard);
        result.selection = Some(DeviceSelection::new(tokens, Column::Status(Some(status))));
        result
    }

    #[cfg(test)]
    pub(crate) fn from_test_tensor(tensor: Tensor) -> Self {
        Self::standalone(tensor)
    }

    pub fn slice_leading(&self, start: u64, end: u64) -> Result<Self, seismic::TensorError> {
        let selection = match &self.selection {
            Some(sel) => Some(DeviceSelection {
                tokens: sel.tokens.slice_leading(start, end)?,
                column: match &sel.column {
                    Column::Status(status) => Column::Status(
                        status
                            .as_ref()
                            .map(|values| values.slice_leading(start, end))
                            .transpose()?,
                    ),
                    Column::GuessKind(kinds) => Column::GuessKind(kinds.slice_leading(start, end)?),
                },
                packed_ready: if sel.packed_ready.get() {
                    Rc::clone(&sel.packed_ready)
                } else {
                    Rc::new(std::cell::Cell::new(false))
                },
            }),
            None => None,
        };
        Ok(Self {
            tensor: self.tensor.slice_leading(start, end)?,
            selection,
            claim: self.claim.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    /// A class's bytes are its slots' bytes, and refused where either
    /// product or their sum leaves `u64`.
    #[test]
    fn a_class_refuses_bytes_beyond_u64() {
        assert_eq!(super::class_bytes(3, 2, 5, 4), Ok(26));
        assert!(super::class_bytes(u64::MAX, 2, 0, 0).is_err());
        assert!(super::class_bytes(0, 0, u64::MAX / 2 + 1, 2).is_err());
        assert!(super::class_bytes(u64::MAX, 1, 1, 1).is_err());
    }

    /// A slot a pool frees keeps its claim until the slot's storage is
    /// released, and gives it back then: a freed vision slot leaves nothing
    /// held on the ledger.
    #[test]
    fn a_freed_slots_claim_is_released_with_it() {
        use crate::memory::{
            ClaimDemand,
            ledger::{CommittedKind, DeviceLedgers, Ledgers},
        };
        let catalog = seismic::Devices::discover(&[]).expect("devices are discovered");
        let device = crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu)
            .expect("the CPU backend opens");
        let shape = std::sync::Arc::new(crate::memory::ledger::LoadShape { stores: Vec::new() });
        let (ledgers, _) = DeviceLedgers::open_in(&Ledgers::new(), &device, shape).read_scripted(
            crate::memory::supply::Reading::device(
                8 << 30,
                8 << 30,
                crate::domain::fixtures::NO_LAG,
            ),
        );
        let held = ledgers
            .changes()
            .change(|keeping| {
                ledgers.claim(
                    &keeping.claims(),
                    &device,
                    CommittedKind::GroupClass,
                    ClaimDemand {
                        device: 1 << 20,
                        ..Default::default()
                    },
                )
            })
            .expect("room");
        let slot = super::Claimed::allocate(&device, held, |_| Ok::<_, ()>(())).expect("made");
        assert_eq!(
            ledgers.device().estimate().committed(),
            1 << 20,
            "the freed slot's claim is held until its release"
        );
        assert_eq!(slot.release(|()| 0), 0);
        assert_eq!(
            ledgers.device().estimate().committed(),
            0,
            "the released slot's claim is gone"
        );
    }

    #[test]
    fn views_and_submissions_retain_their_output_until_both_retire() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device =
            crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        let pool = super::SlotPool::new_host_for_test(
            crate::ResourceDomainId::new("output").unwrap(),
            super::ProgramStorage {
                workspace: 16,
                upload: 16,
                output: 32,
            },
            &charges,
        )
        .unwrap();
        let workspace = pool.acquire_workspace().unwrap();
        let map = workspace.upload(seismic::Element::i32(), &[3], 4).unwrap();
        let scratch = workspace.region(seismic::Element::i32(), &[4], 0).unwrap();
        assert!(!map.shares_allocation(&scratch));
        assert!(workspace.upload(seismic::Element::i32(), &[4], 4).is_err());
        drop((map, scratch, workspace));
        assert_eq!(pool.available_workspace(), 1);

        let submitted = pool.acquire_output().unwrap();
        let result = submitted.publish(
            submitted
                .region(seismic::Element::i32(), &[4, 2], 0)
                .unwrap(),
        );
        let view = result.slice_leading(1, 3).unwrap();
        drop(result);
        drop(submitted);
        assert!(pool.acquire_output().is_err());
        drop(view);
        assert_eq!(pool.available_output(), 1);

        let submitted = pool.acquire_output().unwrap();
        let result = submitted.publish(
            submitted
                .region(seismic::Element::i32(), &[4, 2], 0)
                .unwrap(),
        );
        drop(result);
        assert!(pool.acquire_output().is_err());
        drop(submitted);
        assert_eq!(pool.available_output(), 1);
    }

    #[test]
    fn planned_growth_matches_ordinary_and_vision_slot_storage() {
        use crate::memory::{
            ClaimDemand,
            ledger::{CommittedKind, DeviceLedgers, Ledgers, LoadShape},
        };
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device =
            crate::test_support::open_backend(&catalog, seismic::BackendName::Cpu).unwrap();
        let charges = seismic::Charges::tally(&device);
        const M: u64 = 262_144;
        let storage = super::ProgramStorage {
            workspace: M,
            upload: M * 8,
            output: M * 4,
        };
        let floor = crate::GraphSlots {
            activations: 1,
            output: 1,
        };
        let grown = crate::GraphSlots {
            activations: 3,
            output: 3,
        };
        let base_charge = crate::SlotCharge::serial(storage, Default::default(), floor).unwrap();
        assert!(base_charge.admits(storage, super::Outputs::Device));
        for different in [
            super::ProgramStorage {
                workspace: storage.workspace + 4,
                ..storage
            },
            super::ProgramStorage {
                output: storage.output + 4,
                ..storage
            },
            super::ProgramStorage {
                upload: storage.upload + 4,
                ..storage
            },
        ] {
            assert!(!base_charge.admits(different, super::Outputs::Device));
        }
        let pool = super::SlotPool::new(
            crate::ResourceDomainId::new("test").unwrap(),
            storage,
            floor,
            &charges,
            super::Outputs::Device,
        )
        .unwrap();
        let pool_growth_demand = pool.hold_demand(grown).unwrap();
        let (planner_growth_demand, _) = base_charge.growth_demand(floor, grown).unwrap();
        assert_eq!(pool_growth_demand, planner_growth_demand);
        assert_eq!(
            pool_growth_demand,
            ClaimDemand {
                device: 2 * (storage.workspace + storage.output),
                upload: 2 * storage.upload,
                ..Default::default()
            }
        );

        // Near-cap runtime `DeviceLedgers` admission for UMA:
        // passes at exact cap, refuses 1 byte short, and matches `pool.committed_bytes()`.
        let pre_pool_committed = pool.committed_bytes().unwrap();
        let cap = pool_growth_demand.checked_bytes().unwrap();
        let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
        let (tight_ledgers, _) = DeviceLedgers::open_in(&Ledgers::new(), &device, shape.clone())
            .read_scripted(crate::memory::supply::Reading::device(
                cap - 1,
                cap - 1,
                crate::domain::fixtures::NO_LAG,
            ));
        assert!(
            tight_ledgers
                .changes()
                .change(|keeping| {
                    tight_ledgers.claim(
                        &keeping.claims(),
                        &device,
                        CommittedKind::GroupClass,
                        pool_growth_demand,
                    )
                })
                .is_err(),
            "near-cap ledger must refuse 1 byte below UMA activation growth"
        );
        let (exact_ledgers, _) =
            DeviceLedgers::open_in(&Ledgers::new(), &device, shape).read_scripted(
                crate::memory::supply::Reading::device(cap, cap, crate::domain::fixtures::NO_LAG),
            );
        let held_growth = exact_ledgers
            .changes()
            .change(|keeping| {
                exact_ledgers.claim(
                    &keeping.claims(),
                    &device,
                    CommittedKind::GroupClass,
                    pool_growth_demand,
                )
            })
            .expect("exact UMA cap must admit activation growth");
        assert_eq!(exact_ledgers.device().estimate().committed(), cap);
        pool.grow(&charges, grown).expect("pool.grow succeeds");
        assert_eq!(pool.committed_bytes().unwrap() - pre_pool_committed, cap);
        drop(held_growth);
        assert_eq!(exact_ledgers.device().estimate().committed(), 0);

        let vision_pool = super::VisionPool::new(
            crate::ResourceDomainId::new("vision").unwrap(),
            [(M, storage)],
        );
        let vision_uma_demand = vision_pool.activation_demand(M).unwrap();
        assert_eq!(vision_uma_demand, base_charge.activation);
        let vision_cap = vision_uma_demand.checked_bytes().unwrap();
        let shape = std::sync::Arc::new(LoadShape { stores: Vec::new() });
        let (vision_tight, _) = DeviceLedgers::open_in(&Ledgers::new(), &device, shape.clone())
            .read_scripted(crate::memory::supply::Reading::device(
                vision_cap - 1,
                vision_cap - 1,
                crate::domain::fixtures::NO_LAG,
            ));
        assert!(
            vision_tight
                .changes()
                .change(|keeping| {
                    vision_tight.claim(
                        &keeping.claims(),
                        &device,
                        CommittedKind::Component,
                        vision_uma_demand,
                    )
                })
                .is_err(),
            "near-cap ledger must refuse 1 byte below vision slot growth"
        );
        let (vision_exact, _) = DeviceLedgers::open_in(&Ledgers::new(), &device, shape)
            .read_scripted(crate::memory::supply::Reading::device(
                vision_cap,
                vision_cap,
                crate::domain::fixtures::NO_LAG,
            ));
        let held_vision = vision_exact
            .changes()
            .change(|keeping| {
                vision_exact.claim(
                    &keeping.claims(),
                    &device,
                    CommittedKind::Component,
                    vision_uma_demand,
                )
            })
            .expect("exact UMA cap must admit vision slot growth");
        assert_eq!(vision_exact.device().estimate().committed(), vision_cap);
        match vision_pool.grow_activation(&device, M, held_vision) {
            Ok(()) => {}
            Err(super::VisionGrowth::Class(e)) => {
                panic!("vision_pool.grow_activation Class error: {e}")
            }
            Err(super::VisionGrowth::Device(e)) => {
                panic!("vision_pool.grow_activation Device error: {e}")
            }
        }
        assert_eq!(vision_pool.committed_bytes().unwrap(), vision_cap);

        let head = crate::SlotCharge::head(storage, Default::default(), floor).unwrap();
        assert!(head.admits(storage, super::Outputs::Host));
        assert!(!head.admits(storage, super::Outputs::Device));
        let (growth, _) = head.growth_demand(floor, grown).unwrap();
        assert_eq!(
            growth,
            ClaimDemand {
                device: 2 * storage.workspace,
                upload: 2 * storage.upload,
                shared: 2 * storage.output,
                ..Default::default()
            }
        );
    }
}
