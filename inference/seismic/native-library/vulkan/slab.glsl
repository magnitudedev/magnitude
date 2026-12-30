// Address a component region in a slab-stored tensor. The table is an
// 8-byte-aligned array of little-endian 64-bit device addresses (typed as U32
// [capacity, 2] on the ABI boundary), each already offset to this component's
// region. Loaded as a single 64-bit word (`element_u64_at`) so concurrent
// host-visible repoints never tear between halves. The caller passes an
// allocated slot; a span uses `slab_region` once, while a write uses `slab_row`.
#include <seismic/element.glsl>

uint64_t slab_region(uint64_t table, uint64_t slab_index) {
    return element_u64_at(table + slab_index * 8ul);
}

uint64_t slab_row(uint64_t table, uint64_t row_index, uint64_t rows_per_slab,
    uint64_t row_bytes) {
    return slab_region(table, row_index / rows_per_slab)
        + (row_index % rows_per_slab) * row_bytes;
}

// Where an expert-stacked weight's matrix is read for one use (a routed
// choice's, a grouped block's): `code` >= 0 is record `code` of the primary
// table, <= -2 record -2 - code of the secondary, and -1 none (the use reads
// no record and contributes nothing). The routed entries' `decode_source`.
struct slab_source {
    int code;
};

bool slab_source_none(slab_source source) {
    return source.code == -1;
}

// An expert-stacked weight bound as record tables, each entry an expert's
// matrix: `primary` (a bank's records, a held layer's slots, a resident
// layer's experts) and `secondary` (the host tier's records, read in place,
// or the experts' homes by index). `slab_experts_matrix` is the address of
// the matrix a source names.
struct slab_experts {
    uint64_t primary;
    uint64_t secondary;
};

uint64_t slab_experts_matrix(slab_experts experts, slab_source source) {
    if (slab_source_none(source))
        return 0ul;
    return source.code >= 0 ? slab_region(experts.primary, uint64_t(source.code))
                            : slab_region(experts.secondary, uint64_t(-2 - source.code));
}

// Row maps use i32 indices and slab counts use u32. Keep their quotient and
// remainder in that domain before widening the byte address.
uint64_t slab_row(uint64_t table, uint row_index, uint rows_per_slab,
    uint64_t row_bytes) {
    return slab_region(table, uint64_t(row_index / rows_per_slab))
        + uint64_t(row_index % rows_per_slab) * row_bytes;
}

// A floating slab-stored tensor a kernel mutates (`&slab mut`), as the kernel writes it: the slab
// address table and the tensor's element kind, from the ABI macro `SEISMIC_OUT_<NAME>`. Its
// regions and rows are reached only as `Out`.
struct SlabOut {
    uint64_t seismic_table;
    int seismic_kind;
};

Out slab_out_region(SlabOut slab, uint64_t slab_index) {
    return Out(slab_region(slab.seismic_table, slab_index), slab.seismic_kind);
}
Out slab_out_row(SlabOut slab, uint64_t row_index, uint64_t rows_per_slab, uint64_t row_elements) {
    return Out(slab_row(slab.seismic_table, row_index, rows_per_slab,
        row_elements * uint64_t(ELEMENT_BYTES(slab.seismic_kind))), slab.seismic_kind);
}
// The 32-bit form (row maps use i32 indices and slab counts u32), as `slab_row`'s.
Out slab_out_row(SlabOut slab, uint row_index, uint rows_per_slab, uint64_t row_elements) {
    return Out(slab_row(slab.seismic_table, row_index, rows_per_slab,
        row_elements * uint64_t(ELEMENT_BYTES(slab.seismic_kind))), slab.seismic_kind);
}
