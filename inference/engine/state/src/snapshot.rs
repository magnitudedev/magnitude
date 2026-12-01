//! Serializable state checkpoint export and import.
//!
//! Exports a frozen [`StateCheckpoint`]'s logical history rows (across every
//! stored domain and plane) and recurrent bank (when non-seed) into a
//! slab-placement-independent host payload, and imports it back into any
//! compatible [`StateStore`] with fresh arena row claims and bank handle.

use crate::{
    Claims, ComponentDescriptor, ComponentRole, DomainHistory, Error, HistoryDomainId,
    HistoryDomainKind, HistorySnapshot, LayerRef, LayoutError, PlaneName, RowDemand,
    StateCheckpoint, StateStore, StoreBindings, VectorKind, ZERO_SEED_BANK,
};
use seismic::DType;
use sha2::{Digest, Sha256};
use std::io::{self, Read, Write};
use std::rc::Rc;

const LAYOUT_FINGERPRINT_TAG: &[u8] = b"magnitude-state-layout-v1";
const SNAPSHOT_WIRE_MAGIC: &[u8; 8] = b"MAGSTCK1";

/// Exported logical rows of one stored history domain.
///
/// Each entry in `planes` stores `row_count * plane.row_bytes` contiguous bytes
/// in logical row order `[start, start + row_count)` (or block order for
/// [`HistoryDomainKind::Block`]), independent of physical slab addresses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedHistoryDomain {
    pub start: usize,
    pub row_count: usize,
    pub planes: Vec<Vec<u8>>,
}

/// Slab-independent host snapshot of a [`StateCheckpoint`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExportedCheckpoint {
    pub layout_fingerprint: [u8; 32],
    pub position: usize,
    pub history_start: usize,
    pub tape: usize,
    pub domains: Vec<ExportedHistoryDomain>,
    /// Raw component bytes of the checkpoint's recurrent bank, or `None` when
    /// the store has no recurrent components or the checkpoint sits on
    /// [`ZERO_SEED_BANK`].
    pub bank: Option<Vec<Vec<u8>>>,
}

impl ExportedCheckpoint {
    /// Total raw tensor payload bytes carried by this snapshot.
    pub fn payload_bytes(&self) -> u64 {
        let history: u64 = self
            .domains
            .iter()
            .flat_map(|domain| domain.planes.iter())
            .map(|plane| plane.len() as u64)
            .sum();
        let bank: u64 = self
            .bank
            .iter()
            .flat_map(|planes| planes.iter())
            .map(|plane| plane.len() as u64)
            .sum();
        history.saturating_add(bank)
    }

    /// Encode this snapshot into a compact binary stream with length-prefixed
    /// raw tensor payloads (no per-byte serialization overhead).
    pub fn write_to<W: Write>(&self, writer: &mut W) -> io::Result<()> {
        writer.write_all(SNAPSHOT_WIRE_MAGIC)?;
        writer.write_all(&self.layout_fingerprint)?;
        write_u64(writer, self.position as u64)?;
        write_u64(writer, self.history_start as u64)?;
        write_u64(writer, self.tape as u64)?;
        write_u32(writer, u32::try_from(self.domains.len()).map_err(overflow_io)?)?;
        for domain in &self.domains {
            write_u64(writer, domain.start as u64)?;
            write_u64(writer, domain.row_count as u64)?;
            write_u32(writer, u32::try_from(domain.planes.len()).map_err(overflow_io)?)?;
            for plane in &domain.planes {
                write_u64(writer, plane.len() as u64)?;
                writer.write_all(plane)?;
            }
        }
        match &self.bank {
            None => writer.write_all(&[0u8])?,
            Some(components) => {
                writer.write_all(&[1u8])?;
                write_u32(writer, u32::try_from(components.len()).map_err(overflow_io)?)?;
                for component in components {
                    write_u64(writer, component.len() as u64)?;
                    writer.write_all(component)?;
                }
            }
        }
        Ok(())
    }

    /// Decode a snapshot previously written by [`Self::write_to`].
    /// `max_payload_bytes` bounds allocations against corrupt or hostile files.
    pub fn read_from<R: Read>(reader: &mut R, max_payload_bytes: u64) -> io::Result<Self> {
        let mut magic = [0u8; 8];
        reader.read_exact(&mut magic)?;
        if &magic != SNAPSHOT_WIRE_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid state snapshot magic",
            ));
        }
        let mut layout_fingerprint = [0u8; 32];
        reader.read_exact(&mut layout_fingerprint)?;
        let position = read_usize(reader)?;
        let history_start = read_usize(reader)?;
        let tape = read_usize(reader)?;
        let domain_count = read_u32(reader)? as usize;
        let mut remaining = max_payload_bytes;
        let mut domains = Vec::with_capacity(domain_count.min(64));
        for _ in 0..domain_count {
            let start = read_usize(reader)?;
            let row_count = read_usize(reader)?;
            let plane_count = read_u32(reader)? as usize;
            let mut planes = Vec::with_capacity(plane_count.min(256));
            for _ in 0..plane_count {
                planes.push(read_bytes_bounded(reader, &mut remaining)?);
            }
            domains.push(ExportedHistoryDomain {
                start,
                row_count,
                planes,
            });
        }
        let mut has_bank = [0u8; 1];
        reader.read_exact(&mut has_bank)?;
        let bank = match has_bank[0] {
            0 => None,
            1 => {
                let comp_count = read_u32(reader)? as usize;
                let mut components = Vec::with_capacity(comp_count.min(256));
                for _ in 0..comp_count {
                    components.push(read_bytes_bounded(reader, &mut remaining)?);
                }
                Some(components)
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "invalid recurrent bank flag in state snapshot",
                ));
            }
        };
        Ok(Self {
            layout_fingerprint,
            position,
            history_start,
            tape,
            domains,
            bank,
        })
    }
}

fn overflow_io<E>(_: E) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "integer overflow in state snapshot")
}

fn write_u32<W: Write>(writer: &mut W, value: u32) -> io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

fn write_u64<W: Write>(writer: &mut W, value: u64) -> io::Result<()> {
    writer.write_all(&value.to_le_bytes())
}

fn read_u32<R: Read>(reader: &mut R) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

fn read_u64<R: Read>(reader: &mut R) -> io::Result<u64> {
    let mut buf = [0u8; 8];
    reader.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf))
}

fn read_usize<R: Read>(reader: &mut R) -> io::Result<usize> {
    usize::try_from(read_u64(reader)?).map_err(overflow_io)
}

fn read_bytes_bounded<R: Read>(reader: &mut R, remaining: &mut u64) -> io::Result<Vec<u8>> {
    let len = read_u64(reader)?;
    if len > *remaining {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "state snapshot payload exceeds allowed byte limit",
        ));
    }
    *remaining -= len;
    let len = usize::try_from(len).map_err(overflow_io)?;
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    Ok(buf)
}

fn expected_domain_rows(
    kind: HistoryDomainKind,
    position: usize,
    start: usize,
) -> Result<usize, Error> {
    let end = match kind {
        HistoryDomainKind::Block { rate } => position / rate,
        HistoryDomainKind::Token
        | HistoryDomainKind::Window { .. }
        | HistoryDomainKind::Shared { .. } => position,
    };
    end.checked_sub(start).ok_or_else(|| {
        Error::Request(format!(
            "exported domain start {start} exceeds logical end {end}"
        ))
    })
}

fn hash_dtype(hasher: &mut Sha256, dtype: DType) {
    hasher.update(format!("{dtype:?}").as_bytes());
    hasher.update([0u8]);
}

fn hash_layer(hasher: &mut Sha256, layer: LayerRef) {
    match layer {
        LayerRef::Target(b) => {
            hasher.update([1u8]);
            hasher.update(b.to_le_bytes());
        }
        LayerRef::Head(b) => {
            hasher.update([2u8]);
            hasher.update(b.to_le_bytes());
        }
        LayerRef::Pooled { block, part } => {
            hasher.update([3u8]);
            hasher.update(block.to_le_bytes());
            hasher.update(part.to_le_bytes());
        }
        LayerRef::IndexKeys { block, part } => {
            hasher.update([4u8]);
            hasher.update(block.to_le_bytes());
            hasher.update(part.to_le_bytes());
        }
        LayerRef::HeadPooled { block, part } => {
            hasher.update([5u8]);
            hasher.update(block.to_le_bytes());
            hasher.update(part.to_le_bytes());
        }
        LayerRef::HeadIndexKeys { block, part } => {
            hasher.update([6u8]);
            hasher.update(block.to_le_bytes());
            hasher.update(part.to_le_bytes());
        }
    }
}

fn hash_role(hasher: &mut Sha256, role: ComponentRole) {
    let tag = match role {
        ComponentRole::History => 1u8,
        ComponentRole::ModelHistory => 2u8,
        ComponentRole::Produced => 3u8,
    };
    hasher.update([tag]);
}

fn hash_vector(hasher: &mut Sha256, vector: VectorKind) {
    let tag = match vector {
        VectorKind::Key => 1u8,
        VectorKind::Value => 2u8,
    };
    hasher.update([tag]);
}

fn hash_plane_name(hasher: &mut Sha256, name: PlaneName) {
    let tag = match name {
        PlaneName::Dense => 1u8,
        PlaneName::Codes => 2u8,
        PlaneName::Coefficients => 3u8,
        PlaneName::Norm => 4u8,
    };
    hasher.update([tag]);
}

fn hash_component(hasher: &mut Sha256, component: &ComponentDescriptor) {
    hash_layer(hasher, component.layer);
    hash_role(hasher, component.role);
    hasher.update((component.heads as u64).to_le_bytes());
    hasher.update([component.codec.packing]);
    let planes = component.planes();
    hasher.update((planes.len() as u64).to_le_bytes());
    for plane in planes {
        hash_vector(hasher, plane.vector);
        hash_plane_name(hasher, plane.name);
        hash_dtype(hasher, plane.dtype);
        hasher.update((plane.row_extents.len() as u64).to_le_bytes());
        for &extent in &plane.row_extents {
            hasher.update((extent as u64).to_le_bytes());
        }
        hasher.update((plane.row_elements as u64).to_le_bytes());
        hasher.update((plane.row_bytes as u64).to_le_bytes());
    }
}

impl StateStore {
    /// Structural SHA-256 fingerprint of this store's history domains, codecs,
    /// plane geometries, and recurrent bank component specs.
    ///
    /// Intentionally independent of `context_capacity`, `slab_rows`,
    /// `page_rows`, and `bank_capacity`, so checkpoints stay portable across
    /// loads whose memory budgets differ while guaranteeing exact byte-layout
    /// identity.
    pub fn layout_fingerprint(&self) -> [u8; 32] {
        let mut hasher = Sha256::new();
        hasher.update(LAYOUT_FINGERPRINT_TAG);
        hasher.update((self.domains.len() as u64).to_le_bytes());
        for domain in &self.domains {
            match domain.kind {
                HistoryDomainKind::Token => hasher.update([1u8]),
                HistoryDomainKind::Window { rows } => {
                    hasher.update([2u8]);
                    hasher.update((rows as u64).to_le_bytes());
                }
                HistoryDomainKind::Block { rate } => {
                    hasher.update([3u8]);
                    hasher.update((rate as u64).to_le_bytes());
                }
                HistoryDomainKind::Shared { source } => {
                    hasher.update([4u8]);
                    hash_layer(&mut hasher, source);
                }
            }
            hasher.update(domain.row_bytes.to_le_bytes());
            hasher.update((domain.components.len() as u64).to_le_bytes());
            for component in &domain.components {
                hash_component(&mut hasher, component);
            }
        }
        hasher.update((self.component_specs.len() as u64).to_le_bytes());
        for spec in &self.component_specs {
            hash_dtype(&mut hasher, spec.dtype);
            hasher.update((spec.shape.len() as u64).to_le_bytes());
            for &dim in &spec.shape {
                hasher.update((dim as u64).to_le_bytes());
            }
        }
        hasher.finalize().into()
    }

    /// Validate that `exported` matches this store's layout, context capacity,
    /// and exact per-plane / per-component byte counts.
    pub fn validate_export(&self, exported: &ExportedCheckpoint) -> Result<(), Error> {
        let expected_fp = self.layout_fingerprint();
        if exported.layout_fingerprint != expected_fp {
            return Err(Error::Request(
                "state checkpoint layout fingerprint does not match this store".into(),
            ));
        }
        if exported.position > self.context_capacity {
            return Err(Error::Request(format!(
                "state checkpoint position {} exceeds store context capacity {}",
                exported.position, self.context_capacity
            )));
        }
        if exported.history_start > exported.position {
            return Err(Error::Request(format!(
                "state checkpoint history_start {} exceeds position {}",
                exported.history_start, exported.position
            )));
        }
        if exported.tape > exported.position {
            return Err(Error::Request(format!(
                "state checkpoint tape {} exceeds position {}",
                exported.tape, exported.position
            )));
        }
        if exported.domains.len() != self.domains.len() {
            return Err(Error::Request(format!(
                "state checkpoint domain count {} differs from store domain count {}",
                exported.domains.len(),
                self.domains.len()
            )));
        }
        for (index, (domain, exp_dom)) in
            self.domains.iter().zip(&exported.domains).enumerate()
        {
            let expected_start =
                domain.history_start(exported.position, exported.history_start);
            if exp_dom.start != expected_start {
                return Err(Error::Request(format!(
                    "state checkpoint domain {index} start {} differs from expected {expected_start}",
                    exp_dom.start
                )));
            }
            let expected_rows =
                expected_domain_rows(domain.kind, exported.position, expected_start)?;
            if exp_dom.row_count != expected_rows {
                return Err(Error::Request(format!(
                    "state checkpoint domain {index} row_count {} differs from expected {expected_rows}",
                    exp_dom.row_count
                )));
            }
            if expected_rows > domain.capacity {
                return Err(Error::Request(format!(
                    "state checkpoint domain {index} row_count {expected_rows} exceeds domain capacity {}",
                    domain.capacity
                )));
            }
            let planes: Vec<_> = domain
                .components
                .iter()
                .flat_map(|c| c.planes().iter())
                .collect();
            if exp_dom.planes.len() != planes.len() {
                return Err(Error::Request(format!(
                    "state checkpoint domain {index} plane count {} differs from store {}",
                    exp_dom.planes.len(),
                    planes.len()
                )));
            }
            for (plane_idx, (plane, bytes)) in planes.iter().zip(&exp_dom.planes).enumerate() {
                let expected_bytes = expected_rows
                    .checked_mul(plane.row_bytes)
                    .ok_or(LayoutError::ArithmeticOverflow("exported plane bytes"))?;
                if bytes.len() != expected_bytes {
                    return Err(Error::Request(format!(
                        "state checkpoint domain {index} plane {plane_idx} has {} bytes, expected {expected_bytes}",
                        bytes.len()
                    )));
                }
            }
        }
        match (&exported.bank, self.has_recurrent_components()) {
            (None, _) => {
                if exported.tape != 0 {
                    return Err(Error::Request(
                        "state checkpoint has nonzero tape without a recurrent bank".into(),
                    ));
                }
            }
            (Some(_), false) => {
                return Err(Error::Request(
                    "state checkpoint carries a recurrent bank for a store without recurrent components"
                        .into(),
                ));
            }
            (Some(components), true) => {
                if components.len() != self.component_specs.len() {
                    return Err(Error::Request(format!(
                        "state checkpoint recurrent component count {} differs from store {}",
                        components.len(),
                        self.component_specs.len()
                    )));
                }
                for (comp_idx, (spec, bytes)) in
                    self.component_specs.iter().zip(components).enumerate()
                {
                    let expected = spec.bytes().map_err(Error::Request)?;
                    if bytes.len() != expected {
                        return Err(Error::Request(format!(
                            "state checkpoint recurrent component {comp_idx} has {} bytes, expected {expected}",
                            bytes.len()
                        )));
                    }
                }
            }
        }
        Ok(())
    }

    /// History row demands (page-rounded fresh pages) and recurrent bank count
    /// that must be provisioned on this store before [`Self::import_checkpoint`]
    /// can materialize `exported`.
    pub fn import_demands(
        &self,
        exported: &ExportedCheckpoint,
    ) -> Result<(Vec<RowDemand>, usize), Error> {
        self.validate_export(exported)?;
        let demands = exported
            .domains
            .iter()
            .enumerate()
            .map(|(index, exp_dom)| RowDemand {
                domain: HistoryDomainId(index),
                rows: self.page_demand(HistoryDomainId(index), None, exp_dom.row_count),
            })
            .collect();
        let banks = usize::from(exported.bank.is_some());
        Ok((demands, banks))
    }

    /// Materialize `exported` into freshly claimed rows and (when present) a
    /// freshly acquired recurrent bank of this store.
    ///
    /// Callers must provision [`Self::import_demands`] first through
    /// [`StoreBindings`] (or call [`StoreBindings::import_checkpoint`]). Any
    /// failure rolls back all row and bank claims via RAII drop.
    pub fn import_checkpoint(
        self: &Rc<Self>,
        exported: &ExportedCheckpoint,
    ) -> Result<StateCheckpoint, Error> {
        self.validate_export(exported)?;
        let backing = self.backing.borrow();
        let mut domains = Vec::with_capacity(self.domains.len());
        for (domain_idx, (domain, exp_dom)) in
            self.domains.iter().zip(&exported.domains).enumerate()
        {
            let claims = if exp_dom.row_count == 0 {
                Claims::new(&domain.arena, Vec::new())
            } else {
                let ranges = {
                    let mut arena = domain.arena.borrow_mut();
                    let claimable = arena.claimable(None);
                    if claimable < exp_dom.row_count {
                        let required = (exp_dom.row_count as u64)
                            .checked_mul(domain.row_bytes)
                            .ok_or(LayoutError::ArithmeticOverflow("required history bytes"))?;
                        let available_bytes = (claimable as u64)
                            .checked_mul(domain.row_bytes)
                            .ok_or(LayoutError::ArithmeticOverflow("available history bytes"))?;
                        return Err(Error::Capacity {
                            required,
                            available_bytes,
                        });
                    }
                    arena.claim(None, exp_dom.row_count)
                };
                Claims::new(&domain.arena, ranges)
            };
            if exp_dom.row_count > 0 {
                let slabs = &backing.history.slabs()[domain_idx].slabs;
                let ranges = claims.ranges();
                let planes: Vec<_> = domain
                    .components
                    .iter()
                    .flat_map(|c| c.planes().iter())
                    .collect();
                for (region, (plane, plane_bytes)) in
                    planes.iter().zip(&exp_dom.planes).enumerate()
                {
                    let mut row_cursor = 0usize;
                    for &(start, count) in &ranges {
                        let mut at = start;
                        let mut remaining = count;
                        while remaining > 0 {
                            let taken = remaining.min(domain.slab_rows - at % domain.slab_rows);
                            let byte_start = row_cursor * plane.row_bytes;
                            let byte_end = (row_cursor + taken) * plane.row_bytes;
                            let mut view =
                                slabs.region_rows(region, at as u64, taken as u64)?;
                            view.write_from_host(&plane_bytes[byte_start..byte_end])?;
                            at += taken;
                            row_cursor += taken;
                            remaining -= taken;
                        }
                    }
                    debug_assert_eq!(row_cursor, exp_dom.row_count);
                }
            }
            domains.push(DomainHistory {
                start: exp_dom.start,
                claims,
            });
        }
        let bank = match &exported.bank {
            None => self.zero_seed.clone(),
            Some(components) => {
                let bank = self.banks.acquire()?;
                let slot = bank.index() as u64;
                let rec_slabs = backing
                    .recurrent
                    .as_ref()
                    .expect("validated store has recurrent slabs")
                    .slabs();
                for (region, bytes) in components.iter().enumerate() {
                    let mut view = rec_slabs.region_rows(region, slot, 1)?;
                    view.write_from_host(bytes)?;
                }
                bank
            }
        };
        drop(backing);
        Ok(StateCheckpoint {
            snapshot: HistorySnapshot {
                store: self.clone(),
                position: exported.position,
                history_start: exported.history_start,
                domains,
                bank,
                tape: exported.tape,
            },
        })
    }
}

impl StoreBindings {
    /// Provision backing slabs for `exported` and materialize it as a frozen
    /// [`StateCheckpoint`] in this store.
    pub fn import_checkpoint(
        &mut self,
        exported: &ExportedCheckpoint,
    ) -> Result<StateCheckpoint, Error> {
        let (demands, banks) = self.store.import_demands(exported)?;
        self.provision(&demands, banks)?;
        self.store.import_checkpoint(exported)
    }
}

impl StateCheckpoint {
    /// Export this checkpoint's history rows and recurrent bank to host memory.
    pub fn export(&self) -> Result<ExportedCheckpoint, Error> {
        let store = &self.snapshot.store;
        let backing = store.backing.borrow();
        let mut domains = Vec::with_capacity(store.domains.len());
        for (domain_idx, (domain, history)) in store
            .domains
            .iter()
            .zip(&self.snapshot.domains)
            .enumerate()
        {
            let ranges = history.claims.ranges();
            let row_count = history.claims.rows();
            let slabs = &backing.history.slabs()[domain_idx].slabs;
            let planes_meta: Vec<_> = domain
                .components
                .iter()
                .flat_map(|c| c.planes().iter())
                .collect();
            let mut planes = Vec::with_capacity(planes_meta.len());
            for (region, plane) in planes_meta.iter().enumerate() {
                let total_bytes = row_count
                    .checked_mul(plane.row_bytes)
                    .ok_or(LayoutError::ArithmeticOverflow("exported plane bytes"))?;
                let mut buf = Vec::with_capacity(total_bytes);
                for &(start, count) in &ranges {
                    let mut at = start;
                    let mut remaining = count;
                    while remaining > 0 {
                        let taken = remaining.min(domain.slab_rows - at % domain.slab_rows);
                        let chunk = slabs
                            .region_rows(region, at as u64, taken as u64)?
                            .read_to_host()?;
                        buf.extend_from_slice(&chunk);
                        at += taken;
                        remaining -= taken;
                    }
                }
                debug_assert_eq!(buf.len(), total_bytes);
                planes.push(buf);
            }
            domains.push(ExportedHistoryDomain {
                start: history.start,
                row_count,
                planes,
            });
        }
        let bank = if store.has_recurrent_components()
            && self.snapshot.bank.index() != ZERO_SEED_BANK
        {
            let slot = self.snapshot.bank.index() as u64;
            let rec_slabs = backing
                .recurrent
                .as_ref()
                .expect("store with recurrent components has recurrent slabs")
                .slabs();
            let mut components = Vec::with_capacity(store.component_specs.len());
            for region in 0..store.component_specs.len() {
                let bytes = rec_slabs.region_rows(region, slot, 1)?.read_to_host()?;
                components.push(bytes);
            }
            Some(components)
        } else {
            None
        };
        Ok(ExportedCheckpoint {
            layout_fingerprint: store.layout_fingerprint(),
            position: self.snapshot.position,
            history_start: self.snapshot.history_start,
            tape: self.snapshot.tape,
            domains,
            bank,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        BankCapacity, CodecSpec, ComponentSpec, HistoryDomainLayout, HistoryDomainPlan,
        OwnedAdvanceResolution, OwnedStateAdvance, OwnDevice, SequenceState,
    };

    fn sample_domains(context: usize, max_advance: usize) -> Vec<HistoryDomainPlan> {
        let token = HistoryDomainLayout::Token {
            components: vec![
                ComponentDescriptor::new(
                    LayerRef::Target(0),
                    CodecSpec::dense(DType::F32, 8, 8),
                    2,
                )
                .unwrap(),
            ],
        };
        let window = HistoryDomainLayout::Window {
            rows: 4,
            components: vec![
                ComponentDescriptor::new(
                    LayerRef::Target(1),
                    CodecSpec::dense(DType::F32, 4, 4),
                    2,
                )
                .unwrap(),
            ],
        };
        let _ = max_advance;
        vec![
            HistoryDomainPlan {
                layout: token,
                logical_rows: context,
            },
            HistoryDomainPlan {
                layout: window,
                logical_rows: context,
            },
        ]
    }

    fn commit_ok(advance: OwnedStateAdvance, rows: usize) -> SequenceState {
        match advance.commit(rows) {
            Ok(OwnedAdvanceResolution::Committed(seq)) => seq,
            Ok(OwnedAdvanceResolution::Aborted(_)) => panic!("unexpected abort"),
            Err((_, err)) => panic!("commit failed: {err}"),
        }
    }

    fn begin_ok(
        seq: SequenceState,
        committed: usize,
        acceptable: usize,
        front: usize,
    ) -> OwnedStateAdvance {
        match OwnedStateAdvance::begin_rows(seq, committed, acceptable, front) {
            Ok(adv) => adv,
            Err((_, err)) => panic!("begin_rows failed: {err}"),
        }
    }

    fn sample_specs() -> Vec<ComponentSpec> {
        vec![
            ComponentSpec {
                shape: vec![4, 8],
                dtype: DType::F32,
            },
            ComponentSpec {
                shape: vec![16],
                dtype: DType::I32,
            },
        ]
    }

    fn write_f32_rows(
        store: &StateStore,
        domain_idx: usize,
        ranges: &[(usize, usize)],
        seed: u32,
    ) {
        let backing = store.backing.borrow();
        let slabs = &backing.history.slabs()[domain_idx].slabs;
        let domain = &store.domains[domain_idx];
        let planes: Vec<_> = domain
            .components
            .iter()
            .flat_map(|c| c.planes().iter())
            .collect();
        for (region, plane) in planes.iter().enumerate() {
            let mut row_cursor = 0usize;
            for &(start, count) in ranges {
                let mut bytes = Vec::with_capacity(count * plane.row_bytes);
                for r in 0..count {
                    let row = row_cursor + r;
                    for word in 0..(plane.row_bytes / 4) {
                        let val = (seed as f32)
                            + (region as f32) * 100.0
                            + (row as f32) * 10.0
                            + word as f32;
                        bytes.extend_from_slice(&val.to_le_bytes());
                    }
                }
                let mut view = slabs
                    .region_rows(region, start as u64, count as u64)
                    .unwrap();
                view.write_from_host(&bytes).unwrap();
                row_cursor += count;
            }
        }
    }

    fn write_bank(store: &StateStore, slot: usize, seed: u32) {
        let backing = store.backing.borrow();
        let rec_slabs = backing.recurrent.as_ref().unwrap().slabs();
        for (region, spec) in store.component_specs.iter().enumerate() {
            let nbytes = spec.bytes().unwrap();
            let mut bytes = Vec::with_capacity(nbytes);
            for i in 0..(nbytes / 4) {
                let v = seed.wrapping_add((region as u32) * 1000 + i as u32);
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let mut view = rec_slabs.region_rows(region, slot as u64, 1).unwrap();
            view.write_from_host(&bytes).unwrap();
        }
    }

    fn run_roundtrip_on(dev_a: OwnDevice, dev_b: OwnDevice) {
        let banks = BankCapacity {
            active: 2,
            in_flight: 2,
            retained: 2,
        };
        let (store_a, mut bindings_a) = dev_a
            .store(32, 8, sample_domains(32, 8), sample_specs(), banks)
            .unwrap();

        // Advance a sequence by 6 rows (Token keeps all 6; Window(4) keeps last 4) with tape = 2.
        let seq = store_a.create().unwrap();
        let demands = seq.demands(6);
        bindings_a.provision(&demands, 1).unwrap();
        let advance = begin_ok(seq, 4, 2, 0);
        let seq = commit_ok(advance, 6);
        assert_eq!(seq.position(), 6);
        assert_eq!(seq.tape_rows(), 2);
        assert_ne!(seq.bank_index(), ZERO_SEED_BANK);

        write_f32_rows(&store_a, 0, &seq.history_ranges(HistoryDomainId(0)), 1);
        write_f32_rows(&store_a, 1, &seq.history_ranges(HistoryDomainId(1)), 2);
        write_bank(&store_a, seq.bank_index(), 42);

        let ckpt_a = seq.checkpoint();
        let exported = ckpt_a.export().unwrap();
        assert_eq!(exported.position, 6);
        assert_eq!(exported.tape, 2);
        assert_eq!(exported.domains[0].row_count, 6);
        assert_eq!(exported.domains[1].start, 2);
        assert_eq!(exported.domains[1].row_count, 4);
        assert!(exported.bank.is_some());

        // Wire roundtrip through binary format.
        let mut wire = Vec::new();
        exported.write_to(&mut wire).unwrap();
        let decoded = ExportedCheckpoint::read_from(&mut wire.as_slice(), 16 << 20).unwrap();
        assert_eq!(decoded, exported);

        // Import into a completely separate store with larger context capacity (64 vs 32).
        let (store_b, mut bindings_b) = dev_b
            .store(64, 8, sample_domains(64, 8), sample_specs(), banks)
            .unwrap();
        assert_eq!(store_a.layout_fingerprint(), store_b.layout_fingerprint());

        let ckpt_b = bindings_b.import_checkpoint(&decoded).unwrap();
        assert_eq!(ckpt_b.position(), 6);
        assert_eq!(ckpt_b.tape_rows(), 2);
        assert_ne!(ckpt_b.bank_index(), ZERO_SEED_BANK);

        // Re-exporting from store_b must be byte-for-byte identical.
        let reexported = ckpt_b.export().unwrap();
        assert_eq!(reexported, exported);

        // Forking and advancing further on store_b must work cleanly.
        let forked = ckpt_b.fork();
        assert_eq!(forked.position(), 6);
        assert_eq!(forked.tape_rows(), 2);
        let next_demands = forked.demands(2);
        bindings_b.provision(&next_demands, 1).unwrap();
        let next = begin_ok(forked, 2, 0, 0);
        let advanced = commit_ok(next, 2);
        assert_eq!(advanced.position(), 8);
    }

    #[test]
    fn export_wire_and_import_roundtrip_across_stores_preserves_exact_bytes() {
        run_roundtrip_on(OwnDevice::cpu(), OwnDevice::cpu());
        let catalog = seismic::Devices::discover(&[]).unwrap();
        if let (Ok(a), Ok(b)) = (
            OwnDevice::open(&catalog, seismic::BackendName::Metal, crate::TEST_GRANULE),
            OwnDevice::open(&catalog, seismic::BackendName::Metal, crate::TEST_GRANULE),
        ) {
            run_roundtrip_on(a, b);
        }
    }

    #[test]
    fn layout_fingerprint_rejects_mismatched_store() {
        let banks = BankCapacity {
            active: 2,
            in_flight: 2,
            retained: 2,
        };
        let dev = OwnDevice::cpu();
        let (store_a, mut bindings_a) = dev
            .store(32, 8, sample_domains(32, 8), sample_specs(), banks)
            .unwrap();
        let seq = store_a.create().unwrap();
        let demands = seq.demands(2);
        bindings_a.provision(&demands, 1).unwrap();
        let seq = commit_ok(begin_ok(seq, 2, 0, 0), 2);
        let exported = seq.checkpoint().export().unwrap();

        // Store with a different recurrent shape must reject the export.
        let dev_b = OwnDevice::cpu();
        let mut alt_specs = sample_specs();
        alt_specs[0].shape = vec![5, 8];
        let (_store_b, mut bindings_b) = dev_b
            .store(32, 8, sample_domains(32, 8), alt_specs, banks)
            .unwrap();
        let err = match bindings_b.import_checkpoint(&exported) {
            Ok(_) => panic!("expected layout fingerprint mismatch error"),
            Err(err) => err,
        };
        assert!(
            err.to_string().contains("layout fingerprint"),
            "unexpected error: {err}"
        );
    }
}
