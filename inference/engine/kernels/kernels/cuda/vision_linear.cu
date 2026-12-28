// vision_linear: one block tile of y = x . transpose(weight) with the `Linear`
// epilogue (lib/vision/vision.cuh): dense weights run the dense tensor-core
// GEMM; packed mma16 weights run the projection library's 128 x 128
// tensor-core GEMM (`lib/projection/projection.cuh`) directly over canonical A
// rows without a staging launch.
#define KERNEL_A SEISMIC_ELEMENT_A
#define KERNEL_W0 SEISMIC_WEIGHT
#include "lib/projection/projection.cuh"
#include "lib/vision/vision.cuh"

using vision::u32;
using vision::u64;
using vision::u8;
typedef activation::Act A;
typedef ELEMENT_OF(SEISMIC_BIAS) BiasElement;
typedef ELEMENT_OF(SEISMIC_ELEMENT_Y) Y;

template <class Inner> struct PackedLinear {
    Inner inner;
    __device__ __forceinline__ void operator()(u32 m, u64 n, float a, float) const {
        inner.put1(m, (u32)n, a);
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float a0, float a1, float, float) const {
        inner(m, (u32)n, a0, a1);
    }
};

extern __shared__ u8 vision_linear_shared[];

template <class W, class Epi>
__device__ __forceinline__ void run_vision_linear(const u8 *x, u64 x_stride, const u8 *weight_ptr, const W &w, u32 m,
                                                  u64 n, u64 k, const Epi &epilogue) {
    if constexpr (W::DENSE) {
        __shared__ vision::GemmShared shared;
        vision::gemm<A, typename W::Elem>(shared, x, x_stride, weight_ptr, m, (u32)n, (u32)k, epilogue);
    } else {
        using Shape = projection::LargeGemm<2, 1>;
        static_assert(Shape::template LAYOUT_BYTES<W, projection::NoWeight, false, false, false> <=
                          2 * (128 * 144 + 10240) + 2048,
                      "vision_linear packed shared_bytes covers every admitted representation");
        const u64 column = projection::gemm_column<Shape>();
        if (column < projection::gemm_columns(n)) {
            projection::gemm_run<Shape, false, false>(vision_linear_shared, x, x_stride, nullptr, m, k, column, n, w,
                                                      projection::NoWeight{}, PackedLinear<Epi>{epilogue});
        }
    }
}

extern "C" __launch_bounds__(256, 1) __global__ void vision_linear(SEISMIC_KERNEL_PARAMS) {
    constexpr bool clamped = SEISMIC_DIM_NC == 1;
    const float *minimum = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MINIMUM));
    const float *maximum = reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_MAXIMUM));
    const vision::Linear<A, BiasElement, Y, SEISMIC_DIM_NB == 1, SEISMIC_DIM_NR == 1, SEISMIC_DIM_NG == 1, clamped>
        epilogue{SEISMIC_RESULT_0_OUT,
                 SEISMIC_RESULT_0_STRIDE_0,
                 SEISMIC_PTR(SEISMIC_BUFFER_BIAS),
                 reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_RESIDUAL)),
                 SEISMIC_RESIDUAL_STRIDE_1,
                 SEISMIC_PTR(SEISMIC_BUFFER_GATE),
                 SEISMIC_GATE_STRIDE_1,
                 clamped ? minimum[0] : 0.0f,
                 clamped ? maximum[0] : 0.0f,
                 (int)SEISMIC_PARAM_ACTIVATION};
    const u8 *weight_ptr = SEISMIC_PTR(SEISMIC_BUFFER_WEIGHT);
    run_vision_linear(SEISMIC_PTR(SEISMIC_BUFFER_X), SEISMIC_X_STRIDE_0, weight_ptr, KERNEL_W0_AT(weight_ptr),
                      (u32)SEISMIC_DIM_M, (u64)SEISMIC_DIM_N, (u64)SEISMIC_DIM_K, epilogue);
}
