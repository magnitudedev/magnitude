//! Exact state relocation within the pinned history and recurrent slabs.

use super::{ReadySubmission, StateProgram};
use crate::{
    InvariantError, ProgramStorage, StateLaunchCore, StateStorePlan, StateWork, SubmitError,
    ValidatedStateLaunch, WorkspaceLease,
};
use magnitude_kernels::entries::copy_rows;
use seismic::{
    Device, Element, PrecisionContract, Tensor,
    kernel::{CertifiedTensor, CompiledKernel, record_host_tensor_shadow},
};
use std::{
    mem::{size_of, size_of_val},
    sync::Arc,
};

fn invalid(detail: impl Into<String>) -> SubmitError {
    SubmitError::Invariant(InvariantError {
        context: "state copy",
        detail: detail.into(),
    })
}

pub struct NativeStateProgram {
    copies: Arc<PreparedStateCopies>,
    unallocating: seismic::Charges,
}

/// The map row classes a store copy of a plane holding `plane_rows` rows or
/// banks launches: each chunk of at most the launch row limit runs at the
/// row class of its moves (`magnitude_batching::row_class`), and a copy
/// moves distinct rows of one plane, so every launch row class up to the
/// first covering the plane.
fn plane_copy_row_classes(row_classes: &[u64], plane_rows: u64) -> &[u64] {
    let covered = row_classes
        .iter()
        .position(|&rows| rows >= plane_rows)
        .map_or(row_classes.len(), |index| index + 1);
    &row_classes[..covered]
}

/// The exact state-copy classes prepared for the target and optional head
/// state planes, history rows and recurrent banks alike, at every row class
/// a store copy of the plane launches. Assessment uses this list before
/// opening a device.
pub(crate) fn state_copy_classes(
    target: &StateStorePlan,
    head: Option<&StateStorePlan>,
    row_classes: &[u64],
) -> Result<Vec<StateCopyClass>, String> {
    let mut classes = Vec::new();
    for state in std::iter::once(target).chain(head) {
        // Every stored history domain's planes, over its own rows and slabs.
        let planes = state.domains.iter().flat_map(|domain| {
            domain
                .components
                .iter()
                .flat_map(|component| component.planes())
                .map(move |plane| (domain, plane))
        });
        for (domain, plane) in planes {
            let width =
                u64::try_from(plane.row_elements).map_err(|_| "state plane width exceeds u64")?;
            let history_rows =
                u64::try_from(domain.rows).map_err(|_| "state history rows exceed u64")?;
            for &rows in plane_copy_row_classes(row_classes, history_rows) {
                let class = StateCopyClass {
                    element: Element::dense(plane.dtype),
                    plane: [history_rows, 1, width],
                    map_rows: rows,
                    slab_rows: domain.slab_rows,
                };
                if !classes.contains(&class) {
                    classes.push(class);
                }
            }
        }
        if !state.recurrent_components.is_empty() {
            let banks = u64::try_from(
                state
                    .bank_capacity
                    .storage_total()
                    .map_err(|error| error.to_string())?,
            )
            .map_err(|_| "state bank count exceeds u64")?;
            let slab_rows = state.bank_slab_banks()?;
            for component in &state.recurrent_components {
                let width = component
                    .shape
                    .iter()
                    .try_fold(1u64, |size, &extent| {
                        size.checked_mul(u64::try_from(extent).ok()?)
                    })
                    .ok_or("state bank component width exceeds u64")?;
                for &rows in plane_copy_row_classes(row_classes, banks) {
                    let class = StateCopyClass {
                        element: Element::dense(component.dtype),
                        plane: [banks, 1, width],
                        map_rows: rows,
                        slab_rows,
                    };
                    if !classes.contains(&class) {
                        classes.push(class);
                    }
                }
            }
        }
    }
    Ok(classes)
}

impl NativeStateProgram {
    pub(crate) fn new(copies: Arc<PreparedStateCopies>, device: &Device) -> Self {
        Self {
            copies,
            unallocating: seismic::Charges::none(device),
        }
    }

    fn execute(&self, work: &StateWork, workspace: &WorkspaceLease) -> Result<(), SubmitError> {
        match work {
            StateWork::StoreCopy(copy) => {
                let maps =
                    workspace.upload(Element::i32(), &[self.copies.storage.upload / 4], 0)?;
                self.copies.run_batched(
                    &self.unallocating,
                    &maps,
                    copy.planes(),
                    copy.slab_rows(),
                    copy.copies(),
                )?;
                Ok(())
            }
            StateWork::CodecConversion(_) => Err(invalid(
                "codec conversion has no defined native numerical implementation",
            )),
        }
    }
}

/// One in-place plane. The same geometry applies to both sides of the move.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StateCopyClass {
    pub element: Element,
    pub plane: [u64; 3],
    pub map_rows: u64,
    pub slab_rows: u32,
}

pub(crate) fn state_copy_spec(element: Element) -> copy_rows::Spec {
    copy_rows::Spec {
        a: element,
        precision: PrecisionContract::Exact,
    }
}

/// Two contiguous i32 index vectors. All other operands are already pinned
/// by the store, and the kernel updates its plane in place.
pub(crate) fn state_copy_storage(classes: &[StateCopyClass]) -> Result<ProgramStorage, String> {
    let mut max_rows = 0;
    for class in classes {
        if class.map_rows == 0 || class.plane.contains(&0) || class.slab_rows == 0 {
            return Err("state copies require nonempty maps, planes and slabs".into());
        }
        max_rows = max_rows.max(class.map_rows);
    }
    if max_rows == 0 {
        return Err("state copy has no classes".into());
    }
    Ok(ProgramStorage {
        workspace: 0,
        upload: max_rows
            .checked_mul(8)
            .ok_or("state copy map bytes overflow")?,
        output: 0,
    })
}

type StateCopyKernel = (Element, CompiledKernel<copy_rows::Entry>);

/// Plane and map extents are dispatch dimensions. Each element type needs
/// one prepared contract. Each selected image still depends on both extents.
pub(crate) fn copy_elements(classes: &[StateCopyClass]) -> impl Iterator<Item = Element> + '_ {
    classes.iter().enumerate().filter_map(|(i, class)| {
        (!classes[..i]
            .iter()
            .any(|prev| prev.element == class.element))
        .then_some(class.element)
    })
}

/// State qualification retains each declared representation, including those
/// a particular allocation later leaves idle.
pub(crate) fn state_copy_heap(elements: impl Iterator<Item = Element>) -> u64 {
    (elements.count() * size_of::<StateCopyKernel>()) as u64
}

/// The device and element types are known at qualification, before the
/// allocator has selected slab counts and the active row classes.
pub(crate) struct StateKernels {
    kernels: Box<[StateCopyKernel]>,
}

pub struct PreparedStateCopies {
    kernels: Box<[StateCopyKernel]>,
    storage: ProgramStorage,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct StateCopyBatchStats {
    planes_copied: usize,
    unique_maps: usize,
    waves: usize,
}

/// Every map class and actual slab view is bound before checking the
/// in-place budget. Enqueue the very image inspected here.
fn enqueue_copy<R>(
    batch: &mut seismic::kernel::DispatchBatch,
    kernel: &CompiledKernel<copy_rows::Entry>,
    rows: &mut Tensor,
    from: &Tensor,
    to: &Tensor,
    slab_rows: u32,
    inspect: impl FnOnce(
        &Device,
        &seismic::kernel::FormedCompiledKernel,
        &seismic::kernel::DispatchEncoder<'_>,
    ) -> Result<R, SubmitError>,
) -> Result<R, SubmitError> {
    let args = copy_rows::Args {
        rows,
        from: CertifiedTensor::host(from),
        to: CertifiedTensor::host(to),
        slab_rows,
    };
    let outputs = Default::default();
    let (device, formed, encoded) = kernel.encode(&args, Some(&outputs), &[])?;
    crate::native::require_scratch_free(&formed)?;
    let result = inspect(device, &formed, &encoded)?;
    batch.enqueue_encoded(&formed, &encoded)?;
    Ok(result)
}

pub(crate) struct StateCopyFixture {
    pub(crate) rows: Tensor,
    pub(crate) from: Tensor,
    pub(crate) to: Tensor,
    source: Vec<u8>,
    _store: seismic::SlabTensor,
}

impl StateCopyFixture {
    pub(crate) fn new(charges: &seismic::Charges, element: Element) -> Result<Self, SubmitError> {
        let width = element.dtype().expect("state planes are dense").bytes() as usize;
        let source = (0..4 * width).map(|byte| byte as u8).collect::<Vec<_>>();
        let store = crate::experts::pooled_slabs(
            charges,
            seismic::Contract::DeviceOnly,
            1,
            2,
            &[seismic::SlabRegion {
                element,
                row_shape: vec![1, 2],
            }],
            2,
        )?;
        store.add_slabs(2, seismic::SlabFill::Zeroed)?;
        let mut rows = store.logical_region(0)?;
        rows.write_from_host(&source)?;
        let map = |index: i32| -> Result<Tensor, SubmitError> {
            let bytes = [index.to_le_bytes(), (-1_i32).to_le_bytes()].concat();
            let words = Tensor::from_host(charges, Element::i32(), &[2], &bytes)?;
            record_host_tensor_shadow(&words, &bytes);
            Ok(words)
        };
        let from = map(1)?;
        let to = map(0)?;
        Ok(Self { rows, from, to, source, _store: store })
    }
}

impl StateKernels {
    pub(crate) fn prepare(
        device: &Device,
        elements: impl Iterator<Item = Element>,
    ) -> Result<Self, SubmitError> {
        let kernels = elements
            .map(|element| {
                let kernel = device
                    .prepare_kernel::<copy_rows::Entry>(&state_copy_spec(element))
                    .map_err(|error| {
                        SubmitError::execution(format!("copy_rows<{}>: {error}", element.name()))
                    })?;
                Ok::<_, SubmitError>((element, kernel))
            })
            .collect::<Result<Box<[_]>, _>>()?;
        Ok(Self { kernels })
    }

    pub(crate) fn bind(
        &mut self,
        classes: &[StateCopyClass],
    ) -> Result<PreparedStateCopies, SubmitError> {
        let storage = state_copy_storage(classes).map_err(invalid)?;
        for element in copy_elements(classes) {
            if !self
                .kernels
                .iter()
                .any(|(prepared, _)| *prepared == element)
            {
                return Err(invalid(format!(
                    "unqualified state representation {element:?}"
                )));
            }
        }
        Ok(PreparedStateCopies {
            kernels: std::mem::take(&mut self.kernels),
            storage,
        })
    }

    /// Exercise each representation with an inter-slab move and
    /// an absent map entry. The untouched source must survive bit for bit.
    pub(crate) fn qualify(
        &self, charges: &seismic::Charges,
    ) -> Result<Vec<(crate::KernelSpecialization, [u8; 32])>, SubmitError> {
        let mut probes = Vec::with_capacity(self.kernels.len());
        for (element, kernel) in &self.kernels {
            let StateCopyFixture { mut rows, from, to, source, _store } =
                StateCopyFixture::new(charges, *element)?;
            let mut batch = charges.device().batch();
            let probe = enqueue_copy(&mut batch, kernel, &mut rows, &from, &to, 1,
                |device, formed, encoded| {
                    Ok(crate::KernelSpecialization::observation::<copy_rows::Entry>(
                        device, formed, encoded, seismic::kernel::RowRegime::General,
                    )?)
                },
            )?;
            batch.submit_with_charges(charges)?.wait()?;
            let actual = rows.read_to_host()?;
            let row_bytes = source.len() / 2;
            let row = &source[row_bytes..];
            if &actual[..row_bytes] != row || &actual[row_bytes..] != row {
                return Err(invalid(format!(
                    "copy_rows<{}> changed slab contents",
                    element.name()
                )));
            }
            probes.push(probe);
        }
        Ok(probes)
    }
}

impl PreparedStateCopies {
    pub fn storage(&self) -> ProgramStorage {
        self.storage
    }

    pub fn host_heap(&self) -> u64 {
        size_of_val(&*self.kernels) as u64
    }

    /// Pack identical row maps once. A wave shares one upload and one dispatch
    /// batch across planes, even when their row counts differ. Waiting for that
    /// batch retires its plane pins before the next write to the upload region.
    fn run_batched(
        &self,
        charges: &seismic::Charges,
        upload: &Tensor,
        planes: &[Tensor],
        slab_rows: u32,
        copies: &[magnitude_state::PlaneCopy],
    ) -> Result<StateCopyBatchStats, SubmitError> {
        struct Moves<'a> {
            from: &'a [usize],
            to: &'a [usize],
            planes: Vec<(&'a CompiledKernel<copy_rows::Entry>, Tensor)>,
        }

        if copies.is_empty() {
            return Err(invalid("empty copy mapping"));
        }
        let capacity = usize::try_from(self.storage.upload / 8)
            .map_err(|_| invalid("copy map capacity exceeds usize"))?;
        let mut maps: Vec<Moves<'_>> = Vec::new();
        for copy in copies {
            let plane = planes
                .get(copy.plane_index)
                .ok_or_else(|| invalid("copy plane is outside pinned state"))?;
            if copy.from.len() != copy.to.len() || copy.from.len() > capacity {
                return Err(invalid(
                    "copy map lengths differ or exceed the planned class",
                ));
            }
            if copy.from.is_empty() {
                continue;
            }
            let (_, kernel) = self
                .kernels
                .iter()
                .find(|(e, _)| *e == plane.element())
                .ok_or_else(|| invalid("state copy kernel specialization is absent"))?;
            let shape = plane.extents();
            let width = crate::planning::elements(&shape[1..])
                .ok_or_else(|| invalid("state plane width overflow"))?;
            let view = plane.reshape(&[shape[0], 1, width])?;
            let group = match maps
                .iter_mut()
                .find(|map| map.from == copy.from && map.to == copy.to)
            {
                Some(group) => group,
                None => {
                    maps.push(Moves {
                        from: &copy.from,
                        to: &copy.to,
                        planes: Vec::new(),
                    });
                    maps.last_mut().unwrap()
                }
            };
            group.planes.push((kernel, view));
        }

        let mut stats = StateCopyBatchStats {
            unique_maps: maps.len(),
            ..Default::default()
        };
        let mut encoded = Vec::new();
        let mut rest = maps.as_mut_slice();
        while !rest.is_empty() {
            encoded.clear();
            let mut count = 0;
            for map in rest.iter() {
                if map.from.len() > capacity - encoded.len() / 8 {
                    break;
                }
                for &row in map.from.iter().chain(map.to) {
                    let word = i32::try_from(row).map_err(|_| invalid("state row exceeds i32"))?;
                    encoded.extend_from_slice(&word.to_le_bytes());
                }
                count += 1;
            }
            let (wave, pending) = rest.split_at_mut(count);
            let mut words = upload.slice_leading(0, (encoded.len() / 4) as u64)?;
            words.write_from_host(&encoded)?;
            // All views share an allocation and therefore one write generation.
            // Publish the shadows only after the complete upload has committed.
            let mut offset = 0usize;
            let mut vector = |len: usize| -> Result<Tensor, SubmitError> {
                let end = offset + 4 * len;
                let view = words.slice_leading((offset / 4) as u64, (end / 4) as u64)?;
                record_host_tensor_shadow(&view, &encoded[offset..end]);
                offset = end;
                Ok(view)
            };
            let mut batch = charges.device().batch();
            for map in wave {
                let from = vector(map.from.len())?;
                let to = vector(map.to.len())?;
                for (kernel, rows) in &mut map.planes {
                    enqueue_copy(&mut batch, kernel, rows, &from, &to, slab_rows, |_, _, _| Ok(()))?;
                    stats.planes_copied += 1;
                }
            }
            batch.submit_with_charges(charges)?.wait()?;
            stats.waves += 1;
            rest = pending;
        }
        Ok(stats)
    }
}

impl StateProgram for NativeStateProgram {
    type Submission = ReadySubmission<StateLaunchCore, WorkspaceLease, ()>;
    fn submit(
        &mut self,
        mut launch: ValidatedStateLaunch,
    ) -> Result<Self::Submission, (SubmitError, ValidatedStateLaunch)> {
        let result = {
            let (_, work, workspace) = launch.execution_parts_mut();
            self.execute(work, workspace)
        };
        if let Err(error) = result {
            return Err((error, launch));
        }
        let (core, workspace) = launch.into_submission_parts();
        Ok(ReadySubmission::new(core, workspace, ()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use magnitude_state::{BankCapacity, ComponentSpec};
    use seismic::BackendName;

    #[test]
    fn prepared_copy_moves_rows_within_held_slabs() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu)
            .expect("the CPU backend opens");
        let element = Element::f32();
        let class = StateCopyClass {
            element,
            plane: [4, 1, 4],
            map_rows: 2,
            slab_rows: 2,
        };
        let other = StateCopyClass {
            map_rows: 1,
            ..class
        };
        let classes = [other, class];
        let mut kernels = StateKernels::prepare(&device, copy_elements(&classes)).unwrap();
        let charges = seismic::Charges::tally(&device);
        let probes = kernels.qualify(&charges).unwrap();
        assert_eq!(probes.len(), kernels.kernels.len());
        for (probe, _) in probes {
            let dims = &probe.bindings().known_dims;
            assert_eq!([dims["N"], dims["T"], dims["KV"], dims["W"]], [2, 2, 1, 2]);
        }
        let copies = kernels.bind(&classes).unwrap();
        assert_eq!(copies.storage(), state_copy_storage(&classes).unwrap());
        assert_eq!(copies.host_heap(), state_copy_heap(copy_elements(&classes)));

        let slabs = crate::experts::pooled_slabs(
            &charges,
            seismic::Contract::DeviceOnly,
            2,
            4,
            &[seismic::SlabRegion {
                element,
                row_shape: vec![1, 4],
            }],
            2,
        )
        .unwrap();
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        let source = [5.0f32, 6.0, 7.0, 8.0]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect::<Vec<_>>();
        slabs
            .region_rows(0, 3, 1)
            .unwrap()
            .write_from_host(&source)
            .unwrap();
        let view = slabs.logical_region(0).unwrap();
        let upload = Tensor::upload(&charges, Element::i32(), &[4]).unwrap();
        let moves = magnitude_state::PlaneCopy {
            plane_index: 0,
            from: vec![3],
            to: vec![0],
        };
        copies
            .run_batched(
                &seismic::Charges::none(&device),
                &upload,
                &[view],
                2,
                &[moves],
            )
            .unwrap();
        assert_eq!(
            slabs.region_rows(0, 0, 1).unwrap().read_to_host().unwrap(),
            source
        );
    }

    /// The granule of these plans' state pool: 64 MiB, a slab of which
    /// holds every one of their banks.
    const BANK_GRANULE: u64 = 64 << 20;

    #[test]
    fn state_copy_classes_include_recurrent_banks() {
        let plan = StateStorePlan {
            context_rows: 8,
            max_advance: 8,
            history: Vec::new(),
            domains: Vec::new(),
            recurrent_components: vec![ComponentSpec {
                shape: vec![4],
                dtype: seismic::DType::F32,
            }],
            bank_capacity: BankCapacity {
                active: 2,
                in_flight: 1,
                retained: 0,
            },
            recurrent_bank_bytes: 16,
            zero_seed_bytes: 16,
            recurrent_pool_bytes: 48,
            granule: BANK_GRANULE,
            block: seismic::BlockSize {
                bytes: BANK_GRANULE,
                held: BANK_GRANULE,
                absent: BANK_GRANULE,
            },
            recurrent_granule: Some(BANK_GRANULE),
            recurrent_block: Some(seismic::BlockSize {
                bytes: BANK_GRANULE,
                held: BANK_GRANULE,
                absent: BANK_GRANULE,
            }),
            cached_bank_slab: Default::default(),
        };
        let classes = state_copy_classes(&plan, None, &[1, 2, 4, 8]).unwrap();
        assert_eq!(
            classes
                .iter()
                .map(|class| class.map_rows)
                .collect::<Vec<_>>(),
            vec![1, 2, 4]
        );
        for class in &classes {
            assert_eq!(class.element, Element::f32());
            assert_eq!(class.plane, [4, 1, 4]);
            assert_eq!(class.slab_rows, plan.bank_slab_banks().unwrap());
        }
    }

    /// Reclaim moves every claimed bank outside the kept slabs in one store
    /// copy, which the domain launches in chunks at the row class of their
    /// moves. Each such class must be prepared, not only the single-bank one.
    #[test]
    fn every_store_copy_launch_of_banks_has_a_prepared_class() {
        let plan = StateStorePlan {
            context_rows: 8,
            max_advance: 8,
            history: Vec::new(),
            domains: Vec::new(),
            recurrent_components: vec![ComponentSpec {
                shape: vec![4],
                dtype: seismic::DType::F32,
            }],
            bank_capacity: BankCapacity {
                active: 3,
                in_flight: 3,
                retained: 3,
            },
            recurrent_bank_bytes: 16,
            zero_seed_bytes: 16,
            recurrent_pool_bytes: 160,
            granule: BANK_GRANULE,
            block: seismic::BlockSize {
                bytes: BANK_GRANULE,
                held: BANK_GRANULE,
                absent: BANK_GRANULE,
            },
            recurrent_granule: Some(BANK_GRANULE),
            recurrent_block: Some(seismic::BlockSize {
                bytes: BANK_GRANULE,
                held: BANK_GRANULE,
                absent: BANK_GRANULE,
            }),
            cached_bank_slab: Default::default(),
        };
        let banks = plan.bank_capacity.storage_total().unwrap();
        let max_launch_rows = 64;
        let row_classes = crate::batching::row_classes(max_launch_rows)
            .into_iter()
            .map(|rows| rows as u64)
            .collect::<Vec<_>>();
        let classes = state_copy_classes(&plan, None, &row_classes).unwrap();
        for moves in 1..=banks.min(max_launch_rows) {
            let class = StateCopyClass {
                element: Element::f32(),
                plane: [banks as u64, 1, 4],
                map_rows: crate::batching::row_class(moves).unwrap() as u64,
                slab_rows: plan.bank_slab_banks().unwrap(),
            };
            assert!(
                classes.contains(&class),
                "a copy of {moves} banks launches an unprepared class {class:?}"
            );
        }
    }

    #[test]
    fn copy_storage_counts_the_largest_map_and_no_plane_outputs() {
        let small = StateCopyClass {
            element: Element::f32(),
            plane: [8, 1, 4],
            map_rows: 1,
            slab_rows: 8,
        };
        let large = StateCopyClass {
            map_rows: 2,
            ..small
        };
        let family = state_copy_storage(&[small, large]).unwrap();
        let one = state_copy_storage(&[small]).unwrap();
        let two = state_copy_storage(&[large]).unwrap();
        assert_eq!(family.workspace, 0);
        assert_eq!(family.output, 0);
        assert_eq!(family.upload, one.upload.max(two.upload));
        assert_eq!(one.upload, 8);
        assert_eq!(two.upload, 16);
        assert!(
            state_copy_storage(&[StateCopyClass {
                map_rows: u64::MAX,
                ..small
            }])
            .is_err()
        );
    }

    #[test]
    fn batched_state_copy_handles_multi_plane_unequal_ranges_and_leases() {
        let catalog = seismic::Devices::discover(&[]).unwrap();
        let device = crate::test_support::open_backend(&catalog, BackendName::Cpu)
            .expect("CPU backend opens");
        let element = Element::f32();
        let class = StateCopyClass {
            element,
            plane: [4, 1, 4],
            map_rows: 4,
            slab_rows: 2,
        };
        let prepared = StateKernels::prepare(&device, [class.element].into_iter())
            .unwrap()
            .bind(&[class])
            .unwrap();
        let charges = seismic::Charges::tally(&device);
        let slabs = crate::experts::pooled_slabs(
            &charges,
            seismic::Contract::DeviceOnly,
            2,
            4,
            &[
                seismic::SlabRegion {
                    element,
                    row_shape: vec![1, 4],
                },
                seismic::SlabRegion {
                    element,
                    row_shape: vec![1, 4],
                },
                seismic::SlabRegion {
                    element,
                    row_shape: vec![1, 4],
                },
                seismic::SlabRegion {
                    element,
                    row_shape: vec![1, 4],
                },
            ],
            2,
        )
        .unwrap();
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();
        slabs.add_slab(seismic::SlabFill::Zeroed).unwrap();

        let encode =
            |vals: [f32; 4]| -> Vec<u8> { vals.into_iter().flat_map(f32::to_le_bytes).collect() };
        let p0_r2 = encode([1.0, 2.0, 3.0, 4.0]);
        let p0_r3 = encode([5.0, 6.0, 7.0, 8.0]);
        let p1_r3 = encode([9.0, 10.0, 11.0, 12.0]);
        let p2_r2 = encode([13.0, 14.0, 15.0, 16.0]);
        let p2_r3 = encode([17.0, 18.0, 19.0, 20.0]);
        slabs
            .region_rows(0, 2, 1)
            .unwrap()
            .write_from_host(&p0_r2)
            .unwrap();
        slabs
            .region_rows(0, 3, 1)
            .unwrap()
            .write_from_host(&p0_r3)
            .unwrap();
        slabs
            .region_rows(1, 3, 1)
            .unwrap()
            .write_from_host(&p1_r3)
            .unwrap();
        slabs
            .region_rows(2, 2, 1)
            .unwrap()
            .write_from_host(&p2_r2)
            .unwrap();
        slabs
            .region_rows(2, 3, 1)
            .unwrap()
            .write_from_host(&p2_r3)
            .unwrap();

        let region_tensors: Vec<Tensor> =
            (0..4).map(|i| slabs.logical_region(i).unwrap()).collect();
        let upload =
            Tensor::upload(&charges, Element::i32(), &[prepared.storage().upload / 4]).unwrap();
        let trace = device
            .trace_submissions(seismic::TraceDetail::Submissions)
            .unwrap();

        // Unequal ranges across 4 planes:
        // - plane 0: 2 rows (2 -> 0, 3 -> 1)
        // - plane 1: 1 row  (3 -> 0)
        // - plane 2: 2 rows (2 -> 0, 3 -> 1) — shares map with plane 0
        // - plane 3: 0 rows (empty no-op)
        let copies = vec![
            magnitude_state::PlaneCopy {
                plane_index: 0,
                from: vec![2, 3],
                to: vec![0, 1],
            },
            magnitude_state::PlaneCopy {
                plane_index: 1,
                from: vec![3],
                to: vec![0],
            },
            magnitude_state::PlaneCopy {
                plane_index: 2,
                from: vec![2, 3],
                to: vec![0, 1],
            },
            magnitude_state::PlaneCopy {
                plane_index: 3,
                from: vec![],
                to: vec![],
            },
        ];
        let readbacks = seismic::kernel::thread_host_readback_count();
        let unallocating = seismic::Charges::none(&device);
        let stats = prepared
            .run_batched(&unallocating, &upload, &region_tensors, 2, &copies)
            .unwrap();
        assert_eq!(stats.planes_copied, 3);
        assert_eq!(stats.unique_maps, 2);
        assert_eq!(stats.waves, 1);
        assert_eq!(trace.collect().unwrap().len(), 1);

        assert_eq!(
            slabs.region_rows(0, 0, 1).unwrap().read_to_host().unwrap(),
            p0_r2
        );
        assert_eq!(
            slabs.region_rows(0, 1, 1).unwrap().read_to_host().unwrap(),
            p0_r3
        );
        assert_eq!(
            slabs.region_rows(1, 0, 1).unwrap().read_to_host().unwrap(),
            p1_r3
        );
        assert_eq!(
            slabs.region_rows(1, 1, 1).unwrap().read_to_host().unwrap(),
            encode([0.0; 4])
        );
        assert_eq!(
            slabs.region_rows(2, 0, 1).unwrap().read_to_host().unwrap(),
            p2_r2
        );
        assert_eq!(
            slabs.region_rows(2, 1, 1).unwrap().read_to_host().unwrap(),
            p2_r3
        );
        assert_eq!(
            slabs.region_rows(3, 0, 1).unwrap().read_to_host().unwrap(),
            encode([0.0; 4])
        );

        // Consecutive batched copy on the same slot verifies lease release and
        // upload-region reuse.
        let second = vec![
            magnitude_state::PlaneCopy {
                plane_index: 0,
                from: vec![0],
                to: vec![3],
            },
            magnitude_state::PlaneCopy {
                plane_index: 1,
                from: vec![0],
                to: vec![2],
            },
        ];
        let stats2 = prepared
            .run_batched(&unallocating, &upload, &region_tensors, 2, &second)
            .unwrap();
        assert_eq!(stats2.planes_copied, 2);
        assert_eq!(stats2.unique_maps, 2);
        assert_eq!(trace.collect().unwrap().len(), 1);
        assert_eq!(
            slabs.region_rows(0, 3, 1).unwrap().read_to_host().unwrap(),
            p0_r2
        );
        assert_eq!(
            slabs.region_rows(1, 2, 1).unwrap().read_to_host().unwrap(),
            p1_r3
        );

        // Five distinct map pairs exceed the four-row upload. The second wave
        // overwrites the first's metadata with a different permutation.
        let third = [
            magnitude_state::PlaneCopy {
                plane_index: 0,
                from: vec![0, 1],
                to: vec![2, 3],
            },
            magnitude_state::PlaneCopy {
                plane_index: 1,
                from: vec![0],
                to: vec![1],
            },
            magnitude_state::PlaneCopy {
                plane_index: 2,
                from: vec![1, 0],
                to: vec![2, 3],
            },
        ];
        let stats = prepared
            .run_batched(&unallocating, &upload, &region_tensors, 2, &third)
            .unwrap();
        assert_eq!(stats.waves, 2);
        assert_eq!(trace.collect().unwrap().len(), 2);
        assert_eq!(seismic::kernel::thread_host_readback_count(), readbacks);
        assert_eq!(
            slabs.region_rows(1, 1, 1).unwrap().read_to_host().unwrap(),
            p1_r3
        );
        assert_eq!(
            slabs.region_rows(2, 2, 1).unwrap().read_to_host().unwrap(),
            p2_r3
        );
        assert_eq!(
            slabs.region_rows(2, 3, 1).unwrap().read_to_host().unwrap(),
            p2_r2
        );
    }
}
