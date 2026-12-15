//! Private snapshots of a set of write-capable tensor views.
//!
//! Preserve physical intersections across logical slots, slices and padded
//! records. Read each covered byte once through its owner's permit. Verify
//! write epochs after the last copy instead of holding an earlier permit
//! while waiting for a later one.

use super::{
    layout, Allocation, Arc, Charges, SlabView, Slots, TensorBacking, TensorError, TensorInner,
};
use std::collections::BTreeMap;
use std::ops::Range;

struct Source {
    storage: Arc<Allocation>,
    alignment: u64,
    spans: Vec<Range<u64>>,
}

struct Table {
    slots: Arc<Slots>,
    generation: u64,
    // Slot then region, in the original store's coordinates. The handles
    // keep the backing slabs from moving until their bytes are captured.
    rows: BTreeMap<usize, BTreeMap<usize, Arc<TensorInner>>>,
}

struct Copy {
    storage: Arc<Allocation>,
    origin: u64,
    generation: u64,
}

fn refused(reason: &str) -> TensorError {
    TensorError::HostRegion(format!("private tensor snapshot: {reason}"))
}

impl Source {
    fn capture(&mut self, charges: &Charges, bytes: &mut [u8]) -> Result<Copy, TensorError> {
        self.spans.sort_unstable_by_key(|span| span.start);
        let origin = self.spans[0].start / self.alignment * self.alignment;
        let end = self.spans.iter().map(|s| s.end).max().unwrap();
        let storage = charges.allocate_zeroed((end - origin).max(1), self.alignment)?;
        let permit = self.storage.acquire(false)?;
        let generation = self
            .storage
            .effective_write_generation()
            .ok_or_else(|| refused("an external host writer can bypass the storage epoch"))?;
        let mut cursor = origin;
        for span in &self.spans {
            cursor = cursor.max(span.start);
            while cursor < span.end {
                let n = (span.end - cursor).min(bytes.len() as u64) as usize;
                permit.read(&self.storage, cursor, &mut bytes[..n])?;
                storage.storage().write(cursor - origin, &bytes[..n])?;
                cursor += n as u64;
            }
        }
        Ok(Copy {
            storage,
            origin,
            generation,
        })
    }
}

impl TensorInner {
    pub fn isolated_views(charges: &Charges, views: &[&Self]) -> Result<Vec<Self>, TensorError> {
        let mut sources = BTreeMap::<u64, Source>::new();
        let mut tables = BTreeMap::<u64, Table>::new();
        for tensor in views {
            if !Arc::ptr_eq(charges.device(), &tensor.device) {
                return Err(refused("state belongs to a different device"));
            }
            let mut include = |view: &Self, alignment: u64| -> Result<(), TensorError> {
                if view.is_read_only() {
                    return Err(refused(
                        "read-only or mirrored storage is not mutable state",
                    ));
                }
                view.wait_adopted()?;
                let layout = layout::canonical(view.representation, &view.extents)?;
                let source = sources
                    .entry(view.allocation.identity())
                    .or_insert_with(|| Source {
                        storage: view.allocation.clone(),
                        alignment: layout.alignment,
                        spans: Vec::new(),
                    });
                // Rebasing at an earlier plain subview must not misalign
                // a slab that shares its allocation.
                source.alignment = source.alignment.max(layout.alignment).max(alignment);
                let end = view
                    .byte_offset
                    .checked_add(view.byte_len)
                    .filter(|end| *end <= source.storage.bytes())
                    .ok_or_else(|| refused("view exceeds physical storage"))?;
                source.spans.push(view.byte_offset..end);
                Ok(())
            };
            match &tensor.backing {
                TensorBacking::Plain { .. } => include(tensor, 1)?,
                TensorBacking::Slabs { view, .. } => {
                    let table = tables
                        .entry(view.slots.table().identity())
                        .or_insert_with(|| Table {
                            slots: view.slots.clone(),
                            generation: view.slots.generation(),
                            rows: BTreeMap::new(),
                        });
                    for (index, part) in
                        view.regions(tensor.representation)?.into_iter().enumerate()
                    {
                        let Some(part) = part else { continue };
                        let row = table.rows.entry(view.first + index).or_default();
                        if let std::collections::btree_map::Entry::Vacant(cell) =
                            row.entry(view.region)
                        {
                            include(&part, view.slots.slab_alignment())?;
                            cell.insert(part);
                        }
                    }
                }
            }
        }
        if tables.keys().any(|id| sources.contains_key(id)) {
            return Err(refused(
                "a bound address table cannot also be mutable tensor data",
            ));
        }
        let mut copies = BTreeMap::new();
        let mut bytes = vec![
            0u8;
            sources
                .values()
                .map(|s| s.storage.bytes())
                .max()
                .unwrap_or(0)
                .min(65536) as usize
        ];
        for (&id, source) in &mut sources {
            copies.insert(id, source.capture(charges, &mut bytes)?);
        }
        if sources.iter().any(|(id, src)| {
            src.storage.effective_write_generation() != Some(copies[id].generation)
        }) || tables
            .values()
            .any(|table| table.slots.generation() != table.generation)
        {
            return Err(refused("state changed during snapshot"));
        }
        let physical = |view: &Self| {
            let copy = &copies[&view.allocation.identity()];
            (copy.storage.clone(), view.byte_offset - copy.origin)
        };
        let mut private = BTreeMap::new();
        for (id, table) in tables {
            let rows = table
                .rows
                .into_iter()
                .map(|(slot, regions)| {
                    let copies = regions
                        .into_iter()
                        .map(|(region, part)| (region, physical(&part)))
                        .collect();
                    (slot, copies)
                })
                .collect();
            private.insert(id, table.slots.isolated(charges, rows)?);
        }
        // Dispatch tests both table geometry and logical alias identity.
        // A slice changes the former but inherits the latter, exactly as
        // slab_subview does for the live views.
        let mut aliases = BTreeMap::new();
        views
            .iter()
            .map(|tensor| {
                let (allocation, byte_offset, backing) = match &tensor.backing {
                    TensorBacking::Plain { .. } => {
                        let (allocation, start) = physical(tensor);
                        (
                            allocation,
                            start,
                            TensorBacking::Plain {
                                hold: None,
                                host_mirror: None,
                            },
                        )
                    }
                    TensorBacking::Slabs {
                        view,
                        alias_identity,
                    } => {
                        let slots = &private[&view.slots.table().identity()];
                        (
                            slots.table().clone(),
                            slots.entry(view.region, view.first),
                            TensorBacking::Slabs {
                                view: SlabView::new(
                                    slots.clone(),
                                    view.region,
                                    view.first,
                                    view.count,
                                    view.rows_per_slab,
                                    view.slab_extents.clone(),
                                    view.slab_bytes,
                                ),
                                alias_identity: *aliases
                                    .entry(*alias_identity)
                                    .or_insert_with(crate::storage::fresh_allocation_identity),
                            },
                        )
                    }
                };
                Ok(Self {
                    device: tensor.device.clone(),
                    allocation,
                    byte_offset,
                    backing,
                    byte_len: tensor.byte_len,
                    representation: tensor.representation,
                    extents: tensor.extents.clone(),
                    strides: tensor.strides.clone(),
                    record_stride: tensor.record_stride,
                })
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use seismic_lang::registry;
    use seismic_lang::types::DType;

    #[test]
    fn private_views_preserve_overlaps_across_sparse_slabs_and_slices() {
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(registry::BackendName::Cpu)
            .unwrap();
        let charges = Charges::tally(&device);
        let repr = registry::dense(DType::U32);
        let bytes = (0u8..32).collect::<Vec<_>>();
        let raw = TensorInner::from_host(&charges, repr, &[8], &bytes).unwrap();
        let other = TensorInner::from_host(&charges, repr, &[8], &bytes).unwrap();
        let slots = Slots::isolated_table(
            &charges,
            4,
            16,
            4,
            vec![0, 8],
            [(0, 12), (2, 4), (3, 12)]
                .into_iter()
                .map(|(slot, offset)| {
                    (
                        slot,
                        BTreeMap::from([
                            (0, (raw.allocation.clone(), offset)),
                            (1, (other.allocation.clone(), offset)),
                        ]),
                    )
                })
                .collect(),
        )
        .unwrap();
        let logical = TensorInner::slabbed(
            &slots,
            0,
            repr,
            2,
            8,
            &[],
            crate::storage::fresh_allocation_identity(),
        )
        .unwrap();
        let separate = TensorInner::slabbed(
            &slots,
            1,
            repr,
            2,
            8,
            &[],
            crate::storage::fresh_allocation_identity(),
        )
        .unwrap();
        let sub = logical.slice_leading(4, 8).unwrap();
        let intersecting = raw.slice_leading(2, 5).unwrap();
        let before = logical.read_to_host().unwrap();
        let copy =
            TensorInner::isolated_views(&charges, &[&logical, &sub, &intersecting, &separate])
                .unwrap();
        assert_eq!(logical.alias_identity(), sub.alias_identity());
        assert_ne!(copy[0].alias_identity(), logical.alias_identity());
        assert_eq!(copy[0].alias_identity(), copy[1].alias_identity());
        assert_ne!(copy[0].alias_identity(), copy[3].alias_identity());
        assert!(copy[0].shares_allocation(&copy[1]));
        assert!(copy[0].shares_allocation(&copy[3]));
        assert_eq!(copy[1].byte_offset(), sub.byte_offset());
        assert_eq!(copy[3].byte_offset(), separate.byte_offset());
        let full = super::super::Reaching::new(&copy[0]);
        let slice = super::super::Reaching::new(&copy[1]);
        assert!(full.meets(0..4, &slice, 8..12));
        assert!(!full.meets(0..4, &slice, 0..4));
        assert!(full.meets(0..4, &super::super::Reaching::new(&copy[2]), 4..8));
        assert!(!full.meets(0..32, &super::super::Reaching::new(&copy[3]), 0..32));
        assert!(!full.meets(0..32, &super::super::Reaching::new(&logical), 0..32));
        assert!(copy[0]
            .bound_allocations()
            .any(|allocation| Arc::ptr_eq(&allocation, copy[2].allocation())));
        assert_eq!(copy[0].read_to_host().unwrap(), before);
        assert!(!copy[0].shares_allocation(&logical));
        assert!(!copy[2].shares_allocation(&raw));
        assert!(copy[0].physical_slab_slice(2, 4).is_err());
        copy[2].write_from_host(&[0xaa; 12]).unwrap();
        let after = copy[0].read_to_host().unwrap();
        assert_eq!(&after[0..8], &[0xaa; 8]);
        assert_eq!(&after[8..16], &[0; 8]);
        assert_eq!(&after[16..20], &bytes[4..8]);
        assert_eq!(&after[20..32], &[0xaa; 12]);
        assert_eq!(copy[1].read_to_host().unwrap(), after[16..]);
        assert_eq!(raw.read_to_host().unwrap(), bytes);
        assert_eq!(logical.read_to_host().unwrap(), before);
        assert_eq!(copy[3].read_to_host().unwrap(), before);
    }

    #[test]
    fn private_views_retain_padded_record_strides_and_shared_input_bytes() {
        let device = crate::devices::Devices::discover(&[])
            .unwrap()
            .open_backend(registry::BackendName::Cpu)
            .unwrap();
        let charges = Charges::tally(&device);
        let source =
            TensorInner::shared_records(&charges, registry::dense(DType::U32), &[3, 2], 16)
                .unwrap();
        let bytes = (0u8..24).collect::<Vec<_>>();
        source.write_from_host(&bytes).unwrap();
        let row = source.record_region(1, 2).unwrap();
        let copies = TensorInner::isolated_views(&charges, &[&row, &source]).unwrap();
        assert!(copies[0].shares_allocation(&copies[1]));
        assert_eq!(copies[1].record_region(1, 2).unwrap().byte_offset(), 16);
        copies[0].write_from_host(&[0x7f; 8]).unwrap();
        assert_eq!(&copies[1].read_to_host().unwrap()[8..16], &[0x7f; 8]);
        assert_eq!(source.read_to_host().unwrap(), bytes);
    }
}
