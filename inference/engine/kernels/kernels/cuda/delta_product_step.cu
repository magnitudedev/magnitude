// delta_product_step (decode, MTP verify and small row classes): the
// row-sequential Gated DeltaProduct rule with its preparation and
// GateBeforeNorm output gating fused (`delta_product::step`).

#define KERNEL_A SEISMIC_ELEMENT_A
#include "lib/recurrent/delta_product.cuh"

SEISMIC_PROGRAMMATIC_DEPENDENCY

#ifdef SEISMIC_FORMING_DELTA_PRODUCT_STEP
template <unsigned ROWS, unsigned WARPS>
__global__ void delta_product_step(SEISMIC_KERNEL_PARAMS) {
    const delta_product::Inputs in = DELTA_PRODUCT_INPUTS();
    delta_product::step<ROWS, WARPS, ELEMENT_OF(SEISMIC_RECURRENT_NORM)>(
        in, SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_MIXED),
        reinterpret_cast<unsigned *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_ARRIVALS)),
        SEISMIC_PTR(SEISMIC_BUFFER_RECURRENT_NORM), element::word_f32(SEISMIC_PARAM_EPSILON),
        SEISMIC_RESULT_0_OUT);
}
#endif
