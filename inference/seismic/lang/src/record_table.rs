//! Resident launch barrier constants and record-table address encoding.

/// The bytes of a resident launch's barrier, at the start of its `sync`
/// scratch buffer: four words, arrivals, departures, the give-up word and
/// a pad (`seismic_grid` in the runtime's `native/metal_resident.h`).
pub const RESIDENT_BARRIER_BYTES: u64 = 16;

/// The byte of a resident barrier's give-up word, which the runtime reads
/// once the work completes (`NativeSubmission::wait`).
pub const RESIDENT_GIVE_UP_BYTE: u64 = 8;

/// The bytes of one entry of a record table: the 8-byte device address of
/// its record. A native implementation reaches a record port's tensor
/// (`records`) a record at a time through such a table, on every backend:
/// its runtime binds the port as the table, entry `i` the little-endian
/// address of record `i`'s first byte (the slab table's format, a U32
/// `[records, 2]` of address pairs, low word first), and the record's
/// values are rows 0.. from there. No kernel reads a record port's records
/// as one contiguous range, so each record may lie anywhere.
pub const RECORD_TABLE_ENTRY_BYTES: u64 = 8;

/// The bytes of a record table of `records` entries, one device address a
/// record; `None` past the bytes a `u64` counts.
pub const fn record_table_bytes(records: u64) -> Option<u64> {
    records.checked_mul(RECORD_TABLE_ENTRY_BYTES)
}

/// Where entry `index` of a formed record table lies, in bytes from its
/// first: an entry of a table whose bytes [`record_table_bytes`] counted,
/// so it lies within them.
pub const fn record_table_entry(index: u64) -> u64 {
    index * RECORD_TABLE_ENTRY_BYTES
}

/// The bytes of a record table whose entries are `addresses` in turn, each
/// a record's device address, little-endian.
pub fn record_table(addresses: impl IntoIterator<Item = u64>) -> Vec<u8> {
    addresses
        .into_iter()
        .flat_map(u64::to_le_bytes)
        .collect()
}

/// The table entries of chunk `index` of `granule` bytes, at device address
/// `address`, in a reservation of `records` records of `record` bytes: its
/// first record, and the table bytes of its records' addresses, each
/// record's within the chunk (the last chunk may hold fewer).
pub fn chunk_entries(
    index: u64,
    granule: u64,
    record: u64,
    records: u64,
    address: u64,
) -> (u64, Vec<u8>) {
    let per = granule / record;
    let start = (index * per).min(records);
    let end = ((index + 1) * per).min(records);
    (
        start,
        record_table((start..end).map(|entry| address + (entry - index * per) * record)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A chunk's entries are its records' addresses within it, from its
    /// first record; the last chunk's stop at the reservation's last.
    #[test]
    fn a_chunk_enters_its_records_from_its_first() {
        let address = |entries: &[u8]| {
            entries
                .chunks_exact(RECORD_TABLE_ENTRY_BYTES as usize)
                .map(|entry| u64::from_le_bytes(entry.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        // 4 records of 512 bytes a 2 KiB chunk, 10 records in all.
        let (start, entries) = chunk_entries(1, 2048, 512, 10, 0x10_0000);
        assert_eq!(
            (start, address(&entries)),
            (4, vec![0x10_0000, 0x10_0200, 0x10_0400, 0x10_0600])
        );
        let (start, entries) = chunk_entries(2, 2048, 512, 10, 0x20_0000);
        assert_eq!((start, address(&entries)), (8, vec![0x20_0000, 0x20_0200]));
    }
}
