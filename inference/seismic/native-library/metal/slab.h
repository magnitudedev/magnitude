#pragma once
// Address a component region in a slab-stored tensor, or a record of a
// record port. Each table entry is a device address already offset to that
// component's region, or to that record.
//
// A port's records lie in an address space (`space`): `device`, or, for a
// record parameter the generated prefix marks host-written
// (`<PORT>_HOST_WRITTEN`: records the host lands while work that reads them
// runs), `volatile coherent(system) device`, whose loads read what the host
// last wrote where plain loads within one command buffer may not
// (`BackendName::plain_loads_read_host_writes`). `SLAB_SPACE(P)` is port P's.
// `as<T>(p)` reads p's bytes as T in p's space.

#include <seismic/element.h>

// `coherent(system)`.
#pragma METAL internals : enable

namespace slab {

template <bool HOST_WRITTEN>
struct space {
    template <typename T> using pointer = device T *;
};
template <>
struct space<true> {
    template <typename T> using pointer = volatile coherent(system) device T *;
};

#define SLAB_SPACE(P) slab::space<ELEMENT_HAS(P, _HOST_WRITTEN)>

namespace detail {
// The pointer to T in the space and constness of byte pointer P.
template <typename T, typename P> struct rebound;
template <typename T> struct rebound<T, device uchar *> { typedef device T *type; };
template <typename T> struct rebound<T, device const uchar *> { typedef device const T *type; };
template <typename T> struct rebound<T, volatile coherent(system) device uchar *> {
    typedef volatile coherent(system) device T *type;
};
template <typename T> struct rebound<T, volatile coherent(system) device const uchar *> {
    typedef volatile coherent(system) device const T *type;
};
} // namespace detail

template <typename T, typename P>
inline typename detail::rebound<T, P>::type as(P bytes) {
    return reinterpret_cast<typename detail::rebound<T, P>::type>(bytes);
}

template <typename S = space<false>>
inline ulong address(device const ulong *table, ulong slab_index) {
    return reinterpret_cast<typename S::template pointer<const ulong>>(table)[slab_index];
}

template <typename T, typename S = space<false>>
inline typename S::template pointer<T> region(device const ulong *table, ulong slab_index) {
    return reinterpret_cast<typename S::template pointer<T>>(address<S>(table, slab_index));
}

// Where an expert-stacked weight's matrix is read for one use (a routed
// choice's, a grouped block's): `code` >= 0 is record `code` of the primary
// table, <= -2 record -2 - code of the secondary, and -1 none (the use reads
// no record and contributes nothing). The routed entries' `decode_source`.
struct Source {
    int code;
    bool none() const { return code == -1; }
};

// An expert-stacked weight bound as record tables, each entry an expert's
// matrix in space S: `primary` (a bank's records, a held layer's slots, a
// resident layer's experts) and `secondary` (the host tier's records, read
// in place, or the experts' homes by index).
template <typename S = space<false>>
struct Experts {
    device const ulong *primary;
    device const ulong *secondary;
    typename S::template pointer<const uchar> matrix(Source source) const {
        if (source.none())
            return nullptr;
        return source.code >= 0 ? region<const uchar, S>(primary, ulong(source.code))
                                : region<const uchar, S>(secondary, ulong(-2 - source.code));
    }
};

template <typename T>
inline device T *row(device const ulong *table, ulong index, ulong rows_per_slab,
    ulong row_elements) {
    return region<T>(table, index / rows_per_slab)
        + (index % rows_per_slab) * row_elements;
}

// The address table of a floating slab-stored tensor a kernel mutates (`&slab mut`, element E): its
// regions and rows are reached only as `element::Out<E>` handles, and read through `const` pointers.
// An entry is one region's address; `row_entry` resolves a row to an entry of its own, which a kernel
// holds (in thread or threadgroup memory) where a loop would resolve the row on every pass.
template <typename E> class Table {
    ulong address;

    template <typename F> friend element::Out<F> out(Table<F> entry);
    template <typename F> friend device const typename F::storage *view(Table<F> entry);
    template <typename F>
    friend Table<F> row_entry(device const Table<F> *table, ulong index, ulong rows_per_slab,
        ulong row_elements);
    template <typename T, typename F>
    friend device const T *region(device const Table<F> *table, ulong slab_index);
};

// The table as plain addresses: its read view, for read paths that take any table.
template <typename E>
inline device const ulong *reads(device const Table<E> *table) {
    return reinterpret_cast<device const ulong *>(table);
}

template <typename E>
inline element::Out<E> out(Table<E> entry) {
    return element::Out<E>(reinterpret_cast<device element::Cell<E> *>(entry.address));
}

template <typename E>
inline device const typename E::storage *view(Table<E> entry) {
    return reinterpret_cast<device const typename E::storage *>(entry.address);
}

template <typename E>
inline Table<E> row_entry(device const Table<E> *table, ulong index, ulong rows_per_slab, ulong row_elements) {
    Table<E> entry;
    entry.address = table[index / rows_per_slab].address
        + (index % rows_per_slab) * row_elements * sizeof(typename E::storage);
    return entry;
}

template <typename E>
inline element::Out<E> out_region(device const Table<E> *table, ulong slab_index) {
    return out(table[slab_index]);
}

template <typename E>
inline element::Out<E> out_row(device const Table<E> *table, ulong index, ulong rows_per_slab,
    ulong row_elements) {
    return out(row_entry(table, index, rows_per_slab, row_elements));
}

template <typename T, typename E>
inline device const T *region(device const Table<E> *table, ulong slab_index) {
    return reinterpret_cast<device const T *>(table[slab_index].address);
}

template <typename T, typename E>
inline device const T *row(device const Table<E> *table, ulong index, ulong rows_per_slab,
    ulong row_elements) {
    return region<T, E>(table, index / rows_per_slab) + (index % rows_per_slab) * row_elements;
}
} // namespace slab
