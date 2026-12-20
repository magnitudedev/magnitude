#pragma once
// Seismic native library (Metal): `Out` over memory other threadgroups or the host read while a
// kernel runs. `#include <seismic/coherent.h>`; `coherent(...)` address qualifiers need internals.
#pragma METAL internals : enable
#include <seismic/element.h>

namespace element {

// `CoherentOut` is
// `coherent(device)` (grid-wide phases), `SystemOut` is `volatile coherent(system)` (host-mapped).
// Writes are the owner's, as `Out`'s.
template <typename E> struct CoherentOut {
    coherent(device) device Cell<E> *cells;
    explicit CoherentOut(coherent(device) device Cell<E> *cells) : cells(cells) {}
    float at(ulong index) const { return E::load(cells[index].stored); }
    void put(ulong index, float value) const { cells[index].stored = E::store(value); }
    void put4(ulong index, float4 values) const {
        *reinterpret_cast<coherent(device) device typename E::packed4 *>(&cells[index].stored) =
            typename E::packed4(E::store4(values));
    }
    void put8(ulong index, float4 even, float4 odd) const {
        if constexpr (E::bytes == 4) {
            put4(index, float4(even.x, odd.x, even.y, odd.y));
            put4(index + 4, float4(even.z, odd.z, even.w, odd.w));
        } else {
            *reinterpret_cast<coherent(device) device uint4 *>(&cells[index].stored) =
                E::pack8(float4(E::round(even.x), E::round(even.y), E::round(even.z), E::round(even.w)),
                    float4(E::round(odd.x), E::round(odd.y), E::round(odd.z), E::round(odd.w)));
        }
    }
};

template <typename E> struct SystemOut {
    volatile coherent(system) device Cell<E> *cells;
    explicit SystemOut(volatile coherent(system) device Cell<E> *cells) : cells(cells) {}
    void put(ulong index, float value) const { cells[index].stored = E::store(value); }
};

// The same tensor through `coherent(device)` memory (reads and writes other threadgroups see).
template <typename E> CoherentOut<E> coherent_device(Out<E> out) {
    return CoherentOut<E>(reinterpret_cast<coherent(device) device Cell<E> *>(out.cells));
}

// The same tensor through host-visible `volatile coherent(system)` memory.
template <typename E> SystemOut<E> system(Out<E> out) {
    return SystemOut<E>(reinterpret_cast<volatile coherent(system) device Cell<E> *>(out.cells));
}

// Host-coherent scratch at `scratch` as a `SystemOut` of E: preserves
// `volatile coherent(system)` without stripping qualifiers through `Out`.
template <typename E> inline SystemOut<E> system_out_over_scratch(volatile coherent(system) device uchar *scratch) {
    return SystemOut<E>(reinterpret_cast<volatile coherent(system) device Cell<E> *>(scratch));
}
} // namespace element
