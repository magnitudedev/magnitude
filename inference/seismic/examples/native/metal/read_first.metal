#include <seismic/element.h>

// The first element of `x`, of whichever dense element `E` binds, as F32.
kernel void read_first(
    device const uchar *x [[buffer(SEISMIC_BUFFER_X)]],
    device float *result [[buffer(SEISMIC_BUFFER_RESULT)]]) {
    typedef ELEMENT_OF(SEISMIC_ELEMENT_E) E;
    result[0] = E::load(*reinterpret_cast<device const E::storage *>(x));
}
