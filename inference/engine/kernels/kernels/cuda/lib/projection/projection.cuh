// K1 packed projection family for CUDA: y[m, n] = sum_k x[m, k] * W[n, k]
// over mma16 weights, with a prologue that forms x and an epilogue that
// publishes y. Entry sources are thin instantiations.
//
// Numerics. Activations are rounded to the activation element A (bf16 or
// f16). GEMV: codes enter `mma.sync.m16n8k16` as exact 16-bit integers; each
// representation group (32 codes for q4k/q5k/q8/iq4, 16 for q6k; iq4 codes
// enter as their exact table values) accumulates in
// F32 from zero and is folded as acc += scale * P - bias * sum(x), the
// group-factored form. GEMM: SCALED_GEMM representations also retain exact
// codes and fold each group's F32 partial output with its decoded coefficient.
// Other packed representations form round_A(code * scale - bias) from F32
// coefficient arithmetic and accumulate those operands in F32. Dense weights
// enter as their operand values. The GEMM's INT8 candidate quantizes activation
// rows (`int8_activations`): see `QuantizedRows`. Reductions across K run in a
// fixed order. A row's GEMV
// result does not depend on M (every activation row is its own MMA column),
// so rows 1..GEMV_ROWS of one request match M = 1 bit for bit under one
// launch configuration (TPW, KSPLIT).
//
// Rows. A prologue that is not a plain read of A forms its rows with
// `form_row` (the staging launch into global scratch, or at M = 1 the GEMV
// block itself into its shared memory), so every path reads the same A rows.
//
// GEMV (M <= GEMV_ROWS = 16): swap-AB. The 16 weight rows of a tile are the A
// operand, the M activation rows the N = 8 columns of NB column blocks (NB 1
// for M <= 8, 2 up to 16). A warp owns TPW consecutive tiles of one weight
// segment over a 1/KSPLIT share of K; KSPLIT warps reduce through shared
// memory in part order. Codes arrive in fragment order, one 16 B
// non-coherent, L1-bypassing load per lane per 64-code k-block (high-bit
// planes as whole-superblock loads redistributed by shuffles); the codes and
// packed coefficients of the next superblock are in flight in registers while
// the current one decodes (an explicit L2 prefetch, and pipelining across
// consecutive tiles, measured no gain on top of that), except that a staged
// weight's group copies its tiles' coefficient fields into shared memory as
// whole-row runs once (`GemvStaged`). Group sums of x come
// from the same B operands, added on the CUDA cores (`gemv_sums`). Vector-coded
// weights run in entry order (`gemv_entries_group`): k permuted within each
// scale group so a lane's A values are half an entry, looked up once per row.
//
// GEMM (M > GEMV_ROWS): a staging launch writes the prologue's rows when the
// prologue is not a plain read of A; the main launch runs BM x 128 x 64 block
// tiles over a STAGES-deep cp.async pipeline (activation rows and code chunks
// per k-block, the weight rows' coefficient records once per superblock),
// ldmatrix activation fragments, and weight B fragments dequantized from the
// staged mma16 chunks (an A-fragment register pair of a 16-row weight tile is
// the B fragment of one of its 8-row halves). Blocks walk the grid column-major
// in groups of row bands, so co-resident blocks share a block column's
// weights. Entries run it in two row bands with their own launches:
// `SmallGemm` up to SMALL_GEMM_ROWS (64-row tiles, the INT8 candidate) and
// `LargeGemm` beyond (128-row tiles, the 16-bit path, its copies issued by a
// rotating set of warps: the launches' tuning parameter ROTATE). Entries with
// few output columns also split it over K up to SPLIT_ROWS rows. The current
// row schedule uses small tiles through 64 rows, large tiles beyond, and splits
// few-column entries through 128 rows. Numerical-class admission is separate
// from this schedule; a row count does not grant activation quantization.
#include "../core/activation.cuh"
#include "../core/functions.cuh"
#include "../core/rht.cuh"
#include <seismic/activation.cuh>
#include <seismic/packets.cuh>
#include "../core/reduce.cuh"
#include "join.cuh"

namespace projection {

using element::u8;
using element::u16;
using element::u32;
using element::u64;
using element::Same;
using packets::Coefficients;
using packets::s8_times;
typedef activation::Act Act;

static_assert(Act::bytes == 2, "the CUDA projection family requires a bf16 or f16 activation element");
using Op = typename packets::OperandOf<Act>::type;

// Semantic Act owns prologue/epilogue rounding. A physical operand policy owns
// reusable row storage and the tensor operands; choosing it is a separate
// numerical transformation, never permission inferred from the row schedule.
struct SemanticGemmOperands {
    using Storage = Act;
    using Operand = Op;
    static constexpr bool EXACT_CODES = true;
    static constexpr bool MATERIALIZE = false;
    static constexpr bool FP4 = false;
    static constexpr bool MXFP8 = false;
};
struct F16GemmOperands {
    using Storage = Act;
    using Operand = packets::OpF16;
    static constexpr bool EXACT_CODES = false;
    static constexpr bool MATERIALIZE = false;
    static constexpr bool FP4 = false;
    static constexpr bool MXFP8 = false;
};
// NVFP4 operand rows staged packed (`PackedRows`) and multiplied with NVFP4
// weights on FP4 tensor operations (`FP4_MMA`, `gemm_multiply_fp4`). Every
// product is exact, as the 16-bit operands' are; the row's global scale
// multiplies its sums at publication.
struct Fp4GemmOperands {
    using Storage = Act;
    static constexpr bool MATERIALIZE = true;
    static constexpr bool FP4 = true;
    static constexpr bool MXFP8 = false;
};
// MXFP8 operand rows staged packed (`PackedMxfp8Rows`) and multiplied with
// MXFP8 weights on SM120 `mxf8f6f4` FP8 tensor operations (`FP4_MMA`,
// `gemm_multiply_mxfp8`).
struct Mxfp8GemmOperands {
    using Storage = Act;
    static constexpr bool MATERIALIZE = true;
    static constexpr bool FP4 = false;
    static constexpr bool MXFP8 = true;
};
template <unsigned Representation> struct GemmOperands;
template <> struct GemmOperands<0> { using type = SemanticGemmOperands; };
template <> struct GemmOperands<1> { using type = F16GemmOperands; };

// A when C, else B.
template <bool C, class A, class B> struct Pick {
    using Type = A;
};
template <class A, class B> struct Pick<false, A, B> {
    using Type = B;
};


// The largest row count the GEMV serves; larger counts run the GEMM.
constexpr u32 GEMV_ROWS = 16;

__device__ __forceinline__ float silu(float value) { return value / (1.0f + expf(-value)); }

// The named barrier of a GEMV block's tile group `group`, for the group's
// KSPLIT warps: barrier FIRST + group of GROUPS. A block reserves the hardware
// barriers 0 .. FIRST + GROUPS - 1 (ptxas counts up to the largest id) of an
// SM's 16, so the ids bound how many synchronizing blocks, of its own launch
// or another, share its SM (`GemvResidency`): with RESIDENCY R > 0 the block
// takes the top ids 16 / R - GROUPS .. 16 / R - 1 and at most R blocks fit
// (R = 1 holds the SM alone); with 0 it takes ids 1 .. GROUPS and registers
// and shared memory alone bound the blocks per SM. The id is selected among
// compile-time constants (a run-time id would reserve all 16 whatever the
// block's residency).
template <int GROUPS_, int RESIDENCY> struct GroupBarrier {
    static constexpr int GROUPS = GROUPS_;
    static constexpr int FIRST = RESIDENCY == 0 ? 1 : 16 / RESIDENCY - GROUPS;
    static_assert(FIRST >= 1, "barrier 0 is the block's own");
    u32 group;
    template <int ID = FIRST> __device__ __forceinline__ void sync(u32 threads) const {
        if constexpr (ID < FIRST + GROUPS - 1)
            if (group + FIRST != ID) {
                sync<ID + 1>(threads);
                return;
            }
        asm volatile("barrier.sync %0, %1;" ::"n"(ID), "r"(threads) : "memory");
    }
};

// Trap unless the launch declared at least `bytes` of dynamic shared memory:
// a launch that omits what a block lays out there fails at that launch, not
// by writing past the block's memory.
__device__ __forceinline__ void require_dynamic_shared(u64 bytes) {
    u32 declared;
    asm("mov.u32 %0, %%dynamic_smem_size;" : "=r"(declared));
    if (bytes > declared)
        __trap();
}

// The segment of a segmented projection holding work item `index`, given the
// items (GEMV tile groups or GEMM block columns) of each segment in order;
// `index` becomes segment-local. Returns N past the last segment.
template <int N> __device__ __forceinline__ int locate_segment(u64 &index, const u64 (&items)[N]) {
#pragma unroll
    for (int segment = 0; segment < N; ++segment) {
        if (index < items[segment])
            return segment;
        index -= items[segment];
    }
    return N;
}

#include "stage.cuh"

// The operands of a GEMM over weights W: FP4 or MXFP8 tensor operations where
// the weights take NVFP4 or MXFP8 operand rows and the device has them, else
// `OPERAND`'s.
template <unsigned OPERAND, class... W>
using GemmOperandsOf =
    typename Pick<FP4_MMA && (packets::nvfp4_operands<W>::value && ...), Fp4GemmOperands,
                  typename Pick<FP4_MMA && (packets::mxfp8_operands<W>::value && ...), Mxfp8GemmOperands,
                                typename GemmOperands<OPERAND>::type>::Type>::Type;

// ---------------------------------------------------------------------------
// Epilogues: called once per (m, n) with the F32 projection (and, paired, the
// second stream's projection of the same n). The joins onto the residual are
// `join.cuh`'s.

// y[m, offset + n] rounded to the stored element E.
template <class E> struct Store {
    element::Out<E> out;
    u64 stride;
    u64 offset;
    using TargetElement = E;
    __device__ __forceinline__ bool is_aligned16() const {
        return ((reinterpret_cast<u64>(out.stored(offset)) | (stride * E::bytes)) & 15u) == 0u;
    }
    __device__ __forceinline__ element::Out<E> row_out(u32 m) const { return out.offset((u64)m * stride + offset); }
    __device__ static __forceinline__ float eval(float value, float) { return value; }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float value, float) const {
        row_out(m).put(n, value);
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float first, float second, float, float) const {
        row_out(m).put2(n, first, second);
    }
};

// out[m, n] = round(round_A(silu(round_A(gate))) * round_A(up)).
template <class E> struct SiluMul {
    element::Out<E> out;
    u64 stride;
    using TargetElement = E;
    __device__ __forceinline__ bool is_aligned16() const {
        return ((reinterpret_cast<u64>(out.stored(0)) | (stride * E::bytes)) & 15u) == 0u;
    }
    __device__ __forceinline__ element::Out<E> row_out(u32 m) const { return out.offset((u64)m * stride); }
    __device__ static __forceinline__ float value(float gate, float up) {
        return Act::round(silu(Act::round(gate))) * Act::round(up);
    }
    __device__ static __forceinline__ float eval(float gate, float up) { return value(gate, up); }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float gate, float up) const {
        row_out(m).put(n, value(gate, up));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float gate0, float gate1, float up0, float up1) const {
        row_out(m).put2(n, value(gate0, up0), value(gate1, up1));
    }
};

// Activation-generic GLU (paired), `glu` (functions.seismic), `function` a
// `functions::` code (SiLU gives SiluMul's bits):
// out[m, n] = round(round_A(act(round_A(gate))) * round_A(up)).
// An entry that defines PROJECTION_GLU_LIMIT (its static LB, nonzero: the F32
// bits of its expansion's limit L) compiles in the clamp: the rounded gate
// to (-inf, L] and up to [-L, L], each written `x > L ? L : x` so a NaN stays
// NaN. Any other entry compiles none.
template <class E, class Publication = E> struct Glu {
    element::Out<E> out;
    u64 stride;
    int function;
    using TargetElement = E;
    __device__ __forceinline__ bool is_aligned16() const {
        return ((reinterpret_cast<u64>(out.stored(0)) | (stride * E::bytes)) & 15u) == 0u;
    }
    __device__ __forceinline__ element::Out<E> row_out(u32 m) const { return out.offset((u64)m * stride); }
    __device__ __forceinline__ float value(float gate, float up) const {
#if defined(PROJECTION_GLU_LIMIT)
        gate = Act::round(gate);
        up = Act::round(up);
        float product;
        if (function == functions::situ) {
            const unsigned bits = static_cast<unsigned>(PROJECTION_GLU_LIMIT);
            const float gate_cap = __uint_as_float(bits & 0xFFFF0000u);
            const float up_cap = __uint_as_float((bits & 0x0000FFFFu) << 16u);
            product = functions::softcap(gate_cap, gate) * functions::sigmoid(gate) * functions::softcap(up_cap, up);
        } else {
            const float limit = __uint_as_float(PROJECTION_GLU_LIMIT);
            gate = gate > limit ? limit : gate;
            up = up > limit ? limit : up;
            up = up < -limit ? -limit : up;
            product = Act::round(functions::activate(function, gate)) * up;
        }
#else
        const float product = Act::round(functions::activate(function, Act::round(gate))) * Act::round(up);
#endif
        if constexpr (Same<E, Publication>::value)
            return product;
        else
            return Publication::round(product);
    }
    __device__ __forceinline__ float eval(float gate, float up) const { return value(gate, up); }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float gate, float up) const {
        row_out(m).put(n, value(gate, up));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float gate0, float gate1, float up0, float up1) const {
        row_out(m).put2(n, value(gate0, up0), value(gate1, up1));
    }
};

// A plain activated projection (up-only feed-forward, ReLU²):
// out[m, n] = round(act(round_A(projection))).
template <class E, class Publication = E> struct Activated {
    element::Out<E> out;
    u64 stride;
    int function;
    using TargetElement = E;
    __device__ __forceinline__ bool is_aligned16() const {
        return ((reinterpret_cast<u64>(out.stored(0)) | (stride * E::bytes)) & 15u) == 0u;
    }
    __device__ __forceinline__ element::Out<E> row_out(u32 m) const { return out.offset((u64)m * stride); }
    __device__ __forceinline__ float value(float projected) const {
        const float activated = functions::activate(function, Act::round(projected));
        if constexpr (Same<E, Publication>::value)
            return activated;
        else
            return Publication::round(activated);
    }
    __device__ __forceinline__ float eval(float projected, float) const { return value(projected); }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float projected, float) const {
        row_out(m).put(n, value(projected));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float first, float second, float, float) const {
        row_out(m).put2(n, value(first), value(second));
    }
};

// A mix site's low-rank rows (`stream_mix_down`) over S streams:
// out[m, n] = round_E(silu(projection / S)).
template <class E> struct MixLow {
    element::Out<E> out;
    u64 stride;
    float streams;
    __device__ __forceinline__ float value(float projected) const {
        const float v = projected / streams;
        return v / (1.0f + expf(-v));
    }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float projected, float) const {
        out.put(m * stride + n, value(projected));
    }
};

// A mix site's inject values (`stream_mix_down`) over S streams:
// out[m, n] = 2 sigmoid(projection / S) (F32).
struct MixInject {
    element::Out<element::F32> out;
    u64 stride;
    float streams;
    __device__ __forceinline__ void operator()(u32 m, u64 n, float projected, float) const {
        out.put(m * stride + n, 2.0f / (1.0f + expf(-projected / streams)));
    }
};

// A mix site's per-stream partials (`stream_mix_up`): column n of stream
// n / width gated by its projection,
// out[m, n] = sigmoid(projection) * x[m, n] * inverse[m, n / width] * w[n] / S (F32).
template <class NORM, u64 WIDTH = 0> struct Mix {
    element::Out<element::F32> out;
    u64 stride;
    const float *x;
    u64 x_stride;
    const float *inverse;
    u64 inverse_stride;
    const u8 *norm;
    u64 width;
    float streams;
    __device__ __forceinline__ u64 stream_of(u64 n) const {
        if constexpr (WIDTH != 0)
            return n / WIDTH;
        else
            return n / width;
    }
    __device__ __forceinline__ float eval_lane(float projected, float xv, float inv, float nv) const {
        const float normalized = xv * inv * nv;
        const float gate = 1.0f / (1.0f + expf(-projected));
        return gate * normalized / streams;
    }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float projected, float) const {
        const float inv = inverse[m * inverse_stride + stream_of(n)];
        out.put(m * stride + n, eval_lane(projected, x[m * x_stride + n], inv, element::at<NORM>(norm, n)));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float p0, float p1, float, float) const {
        const float inv = inverse[m * inverse_stride + stream_of(n)];
        const u64 x_at = m * x_stride + n;
        const float *x_ptr = x + x_at;
        const float2 xv = ((reinterpret_cast<u64>(x_ptr) & 7u) == 0u)
                              ? *reinterpret_cast<const float2 *>(x_ptr)
                              : make_float2(x_ptr[0], x_ptr[1]);
        float n0, n1;
        if constexpr (NORM::bytes == 2) {
            const u8 *n_ptr = norm + n * 2u;
            if ((reinterpret_cast<u64>(n_ptr) & 3u) == 0u) {
                const float2 nv = NORM::unpack2(*reinterpret_cast<const u32 *>(n_ptr));
                n0 = nv.x;
                n1 = nv.y;
            } else {
                n0 = element::at<NORM>(norm, n);
                n1 = element::at<NORM>(norm, n + 1);
            }
        } else {
            n0 = element::at<NORM>(norm, n);
            n1 = element::at<NORM>(norm, n + 1);
        }
        const float y0 = eval_lane(p0, xv.x, inv, n0);
        const float y1 = eval_lane(p1, xv.y, inv, n1);
        const u64 out_at = m * stride + n;
        if ((reinterpret_cast<u64>(out.stored(out_at)) & 7u) == 0u) {
            out.put2(out_at, y0, y1);
        } else {
            out.put(out_at, y0);
            out.put(out_at + 1, y1);
        }
    }
    using CoalescedF32Stage = void;
    template <int THREADS>
    __device__ __forceinline__ void drain_f32_coalesced(const float *s_f32, u32 pitch, u64 m0, u64 n0,
                                                        u32 pass_rows, u32 live_cols) const {
        const u32 warp = threadIdx.x >> 5u;
        const u32 lane = threadIdx.x & 31u;
        constexpr u32 WARPS = THREADS >> 5u;
        const u32 col = lane * 4u;
        const u64 n = n0 + col;
        const bool full4 = (col + 4u) <= live_cols;
        const bool same_stream4 = full4 && (stream_of(n) == stream_of(n + 3u));
        const bool norm_aligned = (reinterpret_cast<u64>(norm + n * NORM::bytes) & (4u * NORM::bytes - 1u)) == 0u;
        float nv[4];
        if (full4) {
            if (norm_aligned) {
                element::span<NORM, 4, true>(norm, n, nv);
            } else {
                nv[0] = element::at<NORM>(norm, n);
                nv[1] = element::at<NORM>(norm, n + 1u);
                nv[2] = element::at<NORM>(norm, n + 2u);
                nv[3] = element::at<NORM>(norm, n + 3u);
            }
        }
        for (u32 r = warp; r < pass_rows; r += WARPS) {
            if (col >= live_cols)
                continue;
            const u32 m = static_cast<u32>(m0 + r);
            const float *p_ptr = s_f32 + r * pitch + col;
            const float *x_ptr = x + (u64)m * x_stride + n;
            const u8 *out_ptr = out.stored((u64)m * stride + n);
            if (same_stream4 && ((reinterpret_cast<u64>(x_ptr) | reinterpret_cast<u64>(out_ptr)) & 15ull) == 0ull) {
                const float inv = inverse[(u64)m * inverse_stride + stream_of(n)];
                const float4 p = *reinterpret_cast<const float4 *>(p_ptr);
                const float4 xv = *reinterpret_cast<const float4 *>(x_ptr);
                float4 y;
                y.x = eval_lane(p.x, xv.x, inv, nv[0]);
                y.y = eval_lane(p.y, xv.y, inv, nv[1]);
                y.z = eval_lane(p.z, xv.z, inv, nv[2]);
                y.w = eval_lane(p.w, xv.w, inv, nv[3]);
                out.move_stored_aligned16((u64)m * stride + n,
                                          element::stored<element::F32>(reinterpret_cast<const u8 *>(&y)));
            } else {
                const u32 rem = min(4u, live_cols - col);
                for (u32 j = 0; j < rem; ++j)
                    (*this)(m, n + j, p_ptr[j], 0.0f);
            }
        }
    }
};
// out[m, n] = gate * up.
struct Mul {
    element::Out<element::F32> out;
    u64 stride;
    __device__ __forceinline__ void operator()(u32 m, u64 n, float gate, float up) const {
        out.put(m * stride + n, gate * up);
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float gate0, float gate1, float up0, float up1) const {
        out.put(m * stride + n, gate0 * up0);
        out.put(m * stride + n + 1, gate1 * up1);
    }
};

// An activated projection times an external F32 multiplier:
// out[m, n] = round(round_A(act(round_A(projection))) * external[m, n]).
template <class E> struct ActivatedMul {
    element::Out<E> out;
    u64 stride;
    const float *external;
    u64 external_stride;
    int function;
    __device__ __forceinline__ float value(u32 m, u64 n, float projected) const {
        return Act::round(functions::activate(function, Act::round(projected))) * external[m * external_stride + n];
    }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float projected, float) const {
        out.put(m * stride + n, value(m, n, projected));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float first, float second, float, float) const {
        out.put2(m * stride + n, value(m, n, first), value(m, n + 1, second));
    }
};

// F32 logits, softcapped in F32 from the accumulator when `cap` > 0:
// out[m, n] = cap > 0 ? cap * tanh(projection / cap) : projection.
struct Logits {
    element::Out<element::F32> out;
    u64 stride;
    float cap;
    __device__ __forceinline__ float value(float projected) const {
        return cap > 0.0f ? functions::softcap(cap, projected) : projected;
    }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float projected, float) const {
        out.put(m * stride + n, value(projected));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float first, float second, float, float) const {
        out.put2(m * stride + n, value(first), value(second));
    }
};

// The absent second stream of an unpaired projection.
struct NoWeight {
    static constexpr int GROUP = 16;
    static constexpr int GROUPS = 4;
    static constexpr bool BIAS = false;
    static constexpr bool HAS_RESIDUAL = false;
    static constexpr bool DENSE = false;
    static constexpr int CHUNKS = 0;
    static constexpr int CHUNK_BYTES = 16;
    static constexpr int SUPER_WORDS = 0;
    struct Raw {};
    typedef Raw EntryRaw;
    struct Block {};
    struct Super {};
    struct KPayload {};
    struct KCarry {};
    __device__ __forceinline__ Super fetch_superblock(u64, u64, u64, u32) const { return Super{}; }
    __device__ __forceinline__ Raw fetch(u64, u64, u32) const { return Raw{}; }
    __device__ __forceinline__ KPayload fetch_kblock(u64, u64, u32) const { return KPayload{}; }
    __device__ __forceinline__ Raw raw_from_kpayload(const KPayload &, const KCarry &, const Block &, int, u32) const {
        return Raw{};
    }
    __device__ static __forceinline__ KCarry kcarry_from_kpayload(const KPayload &) { return KCarry{}; }
    template <class W> __device__ static __forceinline__ EntryRaw fetch_entries(const W &, u64, u64, u32) {
        return EntryRaw{};
    }
    __device__ __forceinline__ Raw raw(const Super &, int, u32) const { return Raw{}; }
    __device__ __forceinline__ Block block(u64, u64, u32) const { return Block{}; }
};

// Restrict a sliced weight view (e.g., one group's N rows inside a [G * N, K]
// weight) to its own row count so dense bounds checks never read into the next
// group or past the end of the weight buffer.
template <class W> __device__ __forceinline__ W slice_rows(W w, u64 count) {
    if constexpr (W::DENSE)
        w.rows = count < w.rows ? count : w.rows;
    return w;
}

// ---------------------------------------------------------------------------
// GEMV (M <= GEMV_ROWS).

// Operand sums of x over each GROUP-code group of a k-block, for the lane's
// C-fragment columns 2t and 2t+1 of each 8-row column block: the sums a
// biased weight of GROUP-code groups folds its biases with (`gemv_sums`),
// none for GROUP 0 (no bias).
template <int NB, int GROUP_> struct GroupSums {
    static constexpr int GROUP = GROUP_;
    float group[NB][64 / GROUP][2];
};
template <int NB> struct GroupSums<NB, 0> {
    static constexpr int GROUP = 0;
};
// The group a weight's biases take operand sums over: its own, or 0.
template <class W> constexpr int bias_group = W::BIAS ? W::GROUP : 0;

// The sums of the B operands `b` of one k-block over GROUP-code groups, on
// the CUDA cores: lane (g, t) holds row 8 nb + g's four values of each step
// and adds its values of a group's steps in order, the quad's four sums are
// added across t (lanes t ^ 1, then t ^ 2), and the C-fragment places of
// columns 2t and 2t + 1 take the sums of rows 2t and 2t + 1 from the lanes
// of those rows. Each row's sum is formed in one fixed order from its own
// values, so its bits do not depend on M. An all-ones MMA per step would
// spend as many tensor operations as the product itself (a q4k GEMV twice
// its product's), and a GEMV at M <= 8 is bound by the tensor pipe where
// an F32 accumulate runs at half rate (RTX 3090: dense_output H = F = 8192,
// q4k at M = 1, tuned KSPLIT 74.4 -> 62.7 us).
template <int NB, int GROUP>
__device__ __forceinline__ void gemv_sums(const u32 (&b)[NB][4][2], GroupSums<NB, GROUP> &sums, u32 M = 8u * NB) {
    if constexpr (GROUP != 0) {
        constexpr int STEPS = GROUP / 16;
        static_assert(STEPS == 1 || STEPS == 2 || STEPS == 4, "groups of 16, 32 or 64 codes");
        const u32 t = threadIdx.x % 4;
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if (nb > 0 && 8u * (u32)nb >= M)
                continue;
#pragma unroll
            for (int h = 0; h < 64 / GROUP; ++h) {
                float own = 0.0f;
#pragma unroll
                for (int j = 0; j < STEPS; ++j) {
                    const float2 low = Op::unpack(b[nb][STEPS * h + j][0]);
                    const float2 high = Op::unpack(b[nb][STEPS * h + j][1]);
                    own += (low.x + low.y) + (high.x + high.y);
                }
                own += __uint_as_float(seismic_shfl_xor_u32(__float_as_uint(own), 1));
                own += __uint_as_float(seismic_shfl_xor_u32(__float_as_uint(own), 2));
                sums.group[nb][h][0] = __uint_as_float(seismic_shfl_idx_u32(__float_as_uint(own), 8 * t));
                sums.group[nb][h][1] = __uint_as_float(seismic_shfl_idx_u32(__float_as_uint(own), 8 * t + 4));
            }
        }
    }
}

// The activation row of every one-row GEMV block (`shared_row`), formed in
// its shared memory: K A elements at `row` (16-byte aligned), then the row's
// operand sums of every biased weight's groups (`form_row_sums`), one area
// of up to K / 16 sums per weight stream. Every MMA column reads the row:
// a column past M only feeds C-fragment places no epilogue stores (each
// column is its own activation row), so the B fragments load with no
// per-column condition, from shared memory, with no alignment test.
struct SharedRow {
    const u8 *row;
    float *sums;
    u64 k;
    static constexpr bool STAGED = false;
    static constexpr int FACTORS = 0;
    __device__ __forceinline__ u32 pair(const float *, u32, u64 at) const {
        return *reinterpret_cast<const u32 *>(row + at * 2);
    }
    __device__ __forceinline__ uint2 quad(const float *, u32, u64 at) const {
        return *reinterpret_cast<const uint2 *>(row + at * 2);
    }
    __device__ __forceinline__ uint4 octet(const float *, u32, u64 at) const {
        return *reinterpret_cast<const uint4 *>(row + at * 2);
    }
    // The sums area of weight stream `stream` (0 or 1).
    __device__ __forceinline__ float *area(int stream) const { return sums + stream * (k / 16); }
};
// A one-row NVFP4 GEMV block's packed operand row (`form_packed_row` or
// pre-staged `PackedRows`), in dynamic shared memory.
struct PackedSharedRow {
    const u8 *row;
    u64 k;
    static constexpr bool STAGED = false;
    static constexpr int FACTORS = 0;
    __device__ __forceinline__ const u8 *packed_row(u32) const { return row; }
};
// Whether a GEMV source is a block-shared row (`SharedRow` or `PackedSharedRow`), which every column reads.
template <class Pro>
constexpr bool is_shared_row = Same<Pro, SharedRow>::value || Same<Pro, PackedSharedRow>::value;
// A one-row GEMV block's source: row 0 of the prologue `pro`, formed by the
// whole block (`form_packed_row` under SM120 FP4 MMA over NVFP4 operands into
// `PackedSharedRow`, else `form_row` into `SharedRow` with its two areas of
// `slice_k / 16` sums) at the start of the block's dynamic shared memory,
// within the `slice_k * SHARED_ROW_PAIR_BYTES / 2` bytes the launch declares.
static_assert(SEISMIC_CONST_SHARED_ROW_PAIR_BYTES == 2 * 2 + 2 * 2 * sizeof(float) / 16,
              "a shared row's two columns: two A elements and their part of two sum areas");
template <u64 PAIR_BYTES = (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES, class Pro>
__device__ __forceinline__ auto shared_row(const Pro &pro, u64 K,
                                           const element::Out<element::F32> *published = nullptr,
                                           u64 store_lo = 0ull, u64 store_hi = ~0ull) {
    const u64 clipped_hi = store_hi < K ? store_hi : K;
    const u64 slice_k = clipped_hi > store_lo ? clipped_hi - store_lo : 0ull;
    require_dynamic_shared(slice_k * PAIR_BYTES / 2);
    extern __shared__ uint4 dynamic_shared[];
    u8 *row = reinterpret_cast<u8 *>(dynamic_shared);
    if constexpr (FP4_MMA && nvfp4_rows<Pro>::value) {
        if (store_lo != 0ull || clipped_hi < K)
            __trap();
        form_packed_row(pro, 0, K, row, published);
        __syncthreads();
        return PackedSharedRow{row, K};
    } else {
        form_row(pro, 0, K, row, published, 1, store_lo, store_hi);
        __syncthreads();
        return SharedRow{row, reinterpret_cast<float *>(row + slice_k * 2), slice_k};
    }
}
// Copy a pre-staged `PackedRows` row from global memory into dynamic shared memory.
__device__ __forceinline__ PackedSharedRow packed_shared_row(const u8 *src, u64 K) {
    require_dynamic_shared(PackedRows::global(K) + 4);
    extern __shared__ uint4 dynamic_shared[];
    u8 *row = reinterpret_cast<u8 *>(dynamic_shared);
    const u64 words = (PackedRows::global(K) + 4) / 4;
    const u32 *s = reinterpret_cast<const u32 *>(src);
    u32 *d = reinterpret_cast<u32 *>(row);
    for (u64 i = threadIdx.x; i < words; i += blockDim.x)
        d[i] = s[i];
    __syncthreads();
    return PackedSharedRow{row, K};
}

// The int8_rule rows of an INT8 GEMV (`stage_row_s8`'s layout): row m's K
// codes in the s8 fragments' virtual order at q + m K, and its groups'
// (d, d * sum q) at groups + m K / 32. ONE: a one-row block's own row in its
// shared memory (`shared_s8_row`), which every column reads, as every column
// reads a `SharedRow`.
template <bool ONE_> struct S8Rows {
    static constexpr bool ONE = ONE_;
    static constexpr bool STAGED = false;
    static constexpr int FACTORS = 0;
    const u8 *q;
    const float2 *groups;
    u64 k;
    __device__ __forceinline__ u32 word(u32 m, u64 at) const {
        return *reinterpret_cast<const u32 *>(q + (ONE ? 0 : m * k) + at);
    }
    __device__ __forceinline__ float2 group(u32 m, u64 index) const { return groups[(ONE ? 0 : m * (k / 32)) + index]; }
};
// Whether a GEMV source is `S8Rows`, and a one-row block's own (ONE).
template <class Pro> struct IsS8Rows {
    static constexpr bool value = false;
    static constexpr bool ONE = false;
};
template <bool ONE_> struct IsS8Rows<S8Rows<ONE_>> {
    static constexpr bool value = true;
    static constexpr bool ONE = ONE_;
};
// A list of weight types.
template <class... Ts> struct Types {};

// The points source of a GEMV block over weights Ws (`packets::points_of`):
// its own copy where any reads a grid (`stage_points`), else global memory.
template <class... Ws> struct PointsOf {
    typedef packets::points_of<Ws...> type;
};
template <class... Ws> struct PointsOf<Types<Ws...>> : PointsOf<Ws...> {};
template <class O, class... Ws> struct OpPointsOf {
    typedef packets::op_points_of<O, Ws...> type;
};
template <class O, class... Ws> struct OpPointsOf<O, Types<Ws...>> : OpPointsOf<O, Ws...> {};
template <class O, class... Ws> struct TrellisOpPointsOf {
    typedef packets::trellis_op_points_of<O, Ws...> type;
};
template <class O, class... Ws> struct TrellisOpPointsOf<O, Types<Ws...>> : TrellisOpPointsOf<O, Ws...> {};
// Elastic Trellis weight traits (`TrellisPlanes` via `Packed` / `Window` / `Gathered`).
template <class W, class = void> struct IsTrellisWeight {
    static constexpr bool value = false;
};
template <class W> struct IsTrellisWeight<W, decltype((void)W::TRELLIS_SHARED)> {
    static constexpr bool value = W::TRELLIS_SHARED;
};
template <class List> struct TrellisWeightsOf {
    static constexpr bool any = false;
};
template <class... Ws> struct TrellisWeightsOf<Types<Ws...>> {
    static constexpr bool any = (IsTrellisWeight<Ws>::value || ...);
};
template <class W, class = void> struct TrellisHasResidual {
    static constexpr bool value = false;
};
template <class W> struct TrellisHasResidual<W, decltype((void)W::HAS_RESIDUAL)> {
    static constexpr bool value = W::HAS_RESIDUAL;
};
template <class W, class = void> struct IsGathered {
    static constexpr bool value = false;
};
template <class W> struct IsGathered<W, decltype((void)W::IS_GATHERED)> {
    static constexpr bool value = W::IS_GATHERED;
};
template <class W, class = void> struct TrellisKPayloadOf {
    struct type {};
};
template <class W> struct TrellisKPayloadOf<W, decltype(void(sizeof(typename W::KPayload)))> {
    typedef typename W::KPayload type;
};
template <class W, class = void> struct TrellisKCarryOf {
    struct type {};
};
template <class W> struct TrellisKCarryOf<W, decltype(void(sizeof(typename W::KCarry)))> {
    typedef typename W::KCarry type;
};
template <class W, bool IS_TRELLIS = IsTrellisWeight<W>::value> struct GemmCarryOf {
    struct type {};
};
template <class W> struct GemmCarryOf<W, true> {
    typedef typename W::GemmCarry type;
};
// Fill the block's copy of each distinct grid weights Ws read, and
// synchronize the block, where any reads one (`packets::stage_points`;
// block-collective).
template <class... Ws> __device__ __forceinline__ void stage_points(Types<Ws...>) { packets::stage_points<Ws...>(); }
template <class O, class... Ws> __device__ __forceinline__ void stage_trellis_op_points(Types<Ws...>) {
    packets::stage_trellis_op_points<O, Ws...>();
}
template <class O, class... Ws> __device__ __forceinline__ void stage_op_points(Types<Ws...>) {
    packets::stage_op_points<O, Ws...>();
}

// The order of weights W's int8 codes in the GEMV (`W::S8_ENTRIES`):
// 1 entry order (grid weights, which read slot order too), 0 slot order, -1
// none (dense weights, no weight).
template <class W, class = void> struct S8OrderOf {
    static constexpr int value = -1;
};
template <class W> struct S8OrderOf<W, decltype(void(W::S8_ENTRIES))> {
    static constexpr int value = W::S8_ENTRIES ? 1 : 0;
};
// Whether int8_rule rows (S8) that the GEMV of weights Ws reads are in entry
// order (`s8_real_offset`): the weights' one order, which `where` makes them
// agree on (`agree(W, form(W, S8_ENTRIES))`); false where the rows are not
// int8.
template <bool S8, class... Ws> __host__ __device__ constexpr bool s8_entries() {
    static_assert(!S8 || ((S8OrderOf<Ws>::value != 1) && ...) || ((S8OrderOf<Ws>::value != 0) && ...),
                  "weights that read one launch's int8 rows share one code order (`form(W, S8_ENTRIES)`)");
    return S8 && ((S8OrderOf<Ws>::value == 1) || ...);
}
template <bool S8, class... Ws> __host__ __device__ constexpr bool s8_entries_of(Types<Ws...>) {
    return s8_entries<S8, Ws...>();
}
// Whether weights Ws read int8 rows in entry order (ENTRIES) or slot order:
// every weight reads slot order, only grid weights entry order.
template <bool ENTRIES, class... Ws> __host__ __device__ constexpr bool s8_order_read_by() {
    return !ENTRIES || ((S8OrderOf<Ws>::value != 0) && ...);
}
// The order of weights W's int8 codes in the GEMM (`W::S8_GEMM_ENTRIES`): 1
// entry order, 0 slot order, -1 none (dense weights, no weight).
template <class W, class = void> struct S8GemmOrderOf {
    static constexpr int value = -1;
};
template <class W> struct S8GemmOrderOf<W, decltype(void(W::S8_GEMM_ENTRIES))> {
    static constexpr int value = W::S8_GEMM_ENTRIES ? 1 : 0;
};
// The order of the int8 rows (S8) a GEMM of weights Ws reads
// (`QuantizedRows::entries`): entry order where every weight's GEMM reads
// it, else slot order, which every weight reads. The GEMV reads its weights'
// own order (`s8_entries`) instead.
template <bool S8, class... Ws> __host__ __device__ constexpr bool gemm_s8_entries() {
    return S8 && ((S8GemmOrderOf<Ws>::value != 0) && ...) && ((S8GemmOrderOf<Ws>::value == 1) || ...);
}
template <bool S8, class... Ws> __host__ __device__ constexpr bool gemm_s8_entries_of(Types<Ws...>) {
    return gemm_s8_entries<S8, Ws...>();
}
// Of a half's int8 registers (`s8_half`: a = {row g low, row g + 8 low, row g
// high, row g + 8 high}, lane t), whether register i holds codes of the
// half's 16-code group `part`: in slot order the registers of step `part`, in
// entry order all four where the lane's entry is in it.
template <bool ENTRIES> __device__ __forceinline__ bool s8_holds(int i, int part, u32 t) {
    return ENTRIES ? (int)(t / 2) == part : i / 2 == part;
}
// The coefficient group of GROUP codes register i of half h holds.
template <bool ENTRIES, int GROUP> __device__ __forceinline__ int s8_group(int h, int i, u32 t) {
    return ENTRIES ? (32 * h + 8 * (int)t) / GROUP : (32 * h + 16 * (i / 2)) / GROUP;
}
// A one-row INT8 GEMV block's source: row 0 of the prologue `pro` under the
// int8_rule (`stage_row_s8`, in the weights' order: ENTRIES), formed by the
// whole block at the start of its dynamic shared memory: K codes, then K / 32
// groups (K * 5 / 4 bytes, within the shared row's every one-row launch
// declares).
template <bool ENTRIES, class Pro> __device__ __forceinline__ S8Rows<true> shared_s8_row(const Pro &pro, u64 K) {
    require_dynamic_shared(K + K / 32 * sizeof(float2));
    extern __shared__ uint4 dynamic_shared[];
    u8 *q = reinterpret_cast<u8 *>(dynamic_shared);
    float2 *groups = reinterpret_cast<float2 *>(q + K);
    stage_row_s8<ENTRIES>(pro, 0, K, q, groups);
    __syncthreads();
    return S8Rows<true>{q, groups, K};
}

// The operand sums of a `SharedRow`'s GROUP-code groups, formed by the whole
// block into `sums`, sum g of group g: each formed as `gemv_sums` forms a
// row's sum, so in its order of additions (each lane t's values of a group's
// steps in step order, then lanes t ^ 1, then t ^ 2) and of the same bits.
template <int GROUP> __device__ __forceinline__ void form_row_sums(const SharedRow &x, float *sums) {
    constexpr int STEPS = GROUP / 16;
    static_assert(STEPS == 1 || STEPS == 2 || STEPS == 4, "groups of 16, 32 or 64 codes");
    for (u64 g = threadIdx.x; g < x.k / GROUP; g += blockDim.x) {
        const u64 k0 = g * GROUP / 64 * 64;
        const int h = (int)(g % (64 / GROUP));
        float own[4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            own[t] = 0.0f;
#pragma unroll
            for (int j = 0; j < STEPS; ++j) {
                const u64 low = k0 + 16 * (STEPS * h + j) + 2 * t;
                const float2 a = Op::unpack(x.pair(nullptr, 0, low));
                const float2 b = Op::unpack(x.pair(nullptr, 0, low + 8));
                own[t] += (a.x + a.y) + (b.x + b.y);
            }
        }
        sums[g] = (own[0] + own[1]) + (own[2] + own[3]);
    }
}

// A k-block's sums of a `SharedRow` (`form_row_sums`), at every column.
template <int GROUP>
__device__ __forceinline__ void row_sums(const float *area, u64 kblock, GroupSums<1, GROUP> &sums) {
    if constexpr (GROUP != 0) {
#pragma unroll
        for (int h = 0; h < 64 / GROUP; ++h)
            sums.group[0][h][0] = sums.group[0][h][1] = area[kblock * (64 / GROUP) + h];
    }
}

// No-op barrier for KSPLIT == 1 non-records GEMVs, which never synchronize
// across warps of a tile group and reserve no hardware barriers beyond 0.
template <int GROUPS_> struct NoBarrier {
    static constexpr int GROUPS = GROUPS_;
    __device__ __forceinline__ void sync(u32) const {}
};

// Whether a weight representation's 16-bit GEMV/GEMM decodes block scales
// directly into packed 16-bit MMA operands in registers (e.g., `nvfp4g16`:
// `E2M1 × UE4M3` exact in BF16/F16).
template <class W, class = void> struct DirectOperandScale {
    static constexpr bool value = false;
};
template <class W> struct DirectOperandScale<W, decltype(void(W::DIRECT_OPERAND_SCALE))> {
    static constexpr bool value = W::DIRECT_OPERAND_SCALE;
};
template <class W> __host__ __device__ constexpr bool direct_operand_scale() {
    return DirectOperandScale<W>::value;
}

template <class W, class = void> struct IsScaledGemm {
    static constexpr bool value = false;
};
template <class W> struct IsScaledGemm<W, decltype(void(W::SCALED_GEMM))> {
    static constexpr bool value = W::SCALED_GEMM;
};
template <class W> __host__ __device__ constexpr bool is_scaled_gemm() {
    return IsScaledGemm<W>::value;
}

template <int NB, class Src, bool PERMUTED = false, class W, class Sums>
__device__ __forceinline__ void gemv_accumulate(float (&acc)[NB][4], const typename W::Raw &raw, const W &w,
                                                const typename W::Block &block, int q, const u32 (&b)[NB][4][2],
                                                const Sums &sums, u32 M = 8u * NB) {
    static_assert(Sums::GROUP == bias_group<W> || !W::BIAS, "a biased weight folds its groups' operand sums");
    if constexpr (direct_operand_scale<W>()) {
        static_assert(W::GROUPS == 4 && W::GROUP == 16 && !W::BIAS,
                      "direct operand scale expects 4 unbiased group-16 scales");
        if constexpr (packets::nvfp4_operands<W>::value) {
            const u32 t = (threadIdx.x % 32) % 4;
            const u32 sel = (t & 2u) ? 0x3232u : 0x1010u;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const u32 scales_low = W::template staged_scale_pair<Op>(block.words[0], (u64)q, half);
                const u32 scales_high = W::template staged_scale_pair<Op>(block.words[1], (u64)q, half);
                u32 sl, sh;
                asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sl) : "r"(scales_low), "r"(sel));
                asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sh) : "r"(scales_high), "r"(sel));
#pragma unroll
                for (int local = 0; local < 2; ++local) {
                    const int step = 2 * half + local;
                    u32 a[4];
                    w.template decode_fp4_gemv<Op>(raw, half, local, a);
                    a[0] = Op::scale(a[0], sl);
                    a[2] = Op::scale(a[2], sl);
                    a[1] = Op::scale(a[1], sh);
                    a[3] = Op::scale(a[3], sh);
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        if (nb > 0 && 8u * (u32)nb >= M)
                            continue;
                        Op::mma(acc[nb], a, b[nb][step]);
                    }
                }
            }
            return;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const u32 scales_low = W::template staged_scale_pair<Op>(block.words[0], (u64)q, half);
            const u32 scales_high = W::template staged_scale_pair<Op>(block.words[1], (u64)q, half);
#pragma unroll
            for (int local = 0; local < 2; ++local) {
                const int step = 2 * half + local;
                u32 a[4];
                w.template decode<Op, Src>(raw, step, a);
                const u32 sel = local == 0 ? 0x1010u : 0x3232u;
                u32 sl, sh;
                asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sl) : "r"(scales_low), "r"(sel));
                asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sh) : "r"(scales_high), "r"(sel));
                a[0] = Op::scale(a[0], sl);
                a[2] = Op::scale(a[2], sl);
                a[1] = Op::scale(a[1], sh);
                a[3] = Op::scale(a[3], sh);
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    if (nb > 0 && 8u * (u32)nb >= M)
                        continue;
                    Op::mma(acc[nb], a, b[nb][step]);
                }
            }
        }
        return;
    }
    Coefficients<W::GROUPS> c;
    w.coefficients(block, q, c);
    constexpr int STEPS = W::GROUP / 16;
#pragma unroll
    for (int group = 0; group < W::GROUPS; ++group) {
        float p[NB][4];
        float p_lo[NB][4];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if (nb > 0 && 8u * (u32)nb >= M)
                continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                p[nb][e] = 0.0f;
                if constexpr (W::HAS_RESIDUAL)
                    p_lo[nb][e] = 0.0f;
            }
        }
#pragma unroll
        for (int j = 0; j < STEPS; ++j) {
            u32 a[4];
            if constexpr (PERMUTED && IsTrellisWeight<W>::value)
                w.template decode_permuted<Op, Src>(raw, group * STEPS + j, a);
            else
                w.template decode<Op, Src>(raw, group * STEPS + j, a);
            u32 a_lo[4];
            if constexpr (W::HAS_RESIDUAL) {
                if constexpr (PERMUTED && IsTrellisWeight<W>::value)
                    w.template decode_residual_permuted<Op, Src>(raw, group * STEPS + j, a_lo);
                else
                    w.template decode_residual<Op, Src>(raw, group * STEPS + j, a_lo);
            }
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if (nb > 0 && 8u * (u32)nb >= M)
                    continue;
                Op::mma(p[nb], a, b[nb][group * STEPS + j]);
                if constexpr (W::HAS_RESIDUAL)
                    Op::mma(p_lo[nb], a_lo, b[nb][group * STEPS + j]);
            }
        }
        // p[nb]: (row g, col 2t), (row g, col 2t+1), (row g+8, col 2t), (row g+8, col 2t+1).
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if (nb > 0 && 8u * (u32)nb >= M)
                continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc[nb][e] = seismic_fma_rn(c.scale[e / 2][group], p[nb][e], acc[nb][e]);
                if constexpr (W::HAS_RESIDUAL)
                    acc[nb][e] = seismic_fma_rn(c.bias[e / 2][group], p_lo[nb][e], acc[nb][e]);
            }
            if constexpr (W::BIAS) {
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[nb][e] = seismic_fma_rn(-c.bias[e / 2][group], sums.group[nb][group][e % 2], acc[nb][e]);
            }
        }
    }
}

// An s8 MMA product as F32, exactly: |p| <= 32 * 127 * 128 < 2^22, so
// p + 1.5 * 2^23 is an integer-valued float whose low mantissa bits are p.
// The MMAs accumulate onto that bias (`GEMM_S8_BIAS`, their accumulator's
// initial value), so one F32 subtraction alone replaces the quarter-rate
// integer-to-float conversion, which bounded the int8 GEMM's fold at about
// half the s8 MMA rate.
constexpr int GEMM_S8_BIAS = 0x4B400000;
__device__ __forceinline__ float gemm_s8_product(int biased) { return __int_as_float(biased) - 12582912.0f; }

// Half h of one k-block of an INT8 GEMV (`gemv_mma_group` over `S8Rows`) for
// one tile: the swap-AB transpose of `gemm_tile_s8`. The weight's int8
// registers of the half (`W::s8_half`, rows g and g + 8, points from Src) are
// the A fragment of one m16n8k32 s8 MMA per column block, whose B fragment
// `b[nb]` is the 32 codes of the half (virtual order, the weights') of
// activation row 8 nb + g: an exact int32 product per (row, column), two
// masked ones for 16-code groups (`s8_holds`), plus an all-ones MMA for a
// biased 16-code group's sum q_x. Each folds in k order as
// acc += scale * (d_x * P) - bias * (d_x * sum q_x), d_x and d_x sum q_x the
// group `x[nb][c]` of the C places' column 2t + c (as `gemm_tile_s8` folds),
// so a row's bits do not depend on the rows beside it. A one-row block (ONE)
// folds only column 2t's places, column 0 on lanes t = 0 (no other column
// is stored).
template <int NB, bool ONE, class Src, class W, class R>
__device__ __forceinline__ void gemv_accumulate_s8(float (&acc)[NB][4], const R &raw, const W &w,
                                                   const Coefficients<W::GROUPS> &c, int h, const u32 (&b)[NB][2],
                                                   const float2 (&x)[NB][2]) {
    static_assert(W::GROUP == 16 || W::GROUP >= 32, "groups of 16 codes, or of 32 or more");
    constexpr bool ENTRIES = W::S8_ENTRIES;
    const u32 t = threadIdx.x % 4;
    u32 a[4];
    w.template s8_half<Src>(raw, h, a);
    u32 a_lo[4];
    if constexpr (W::HAS_RESIDUAL)
        w.template s8_residual_half<Src>(raw, h, a_lo);
    auto fold = [&](float(&value)[4], const int (&p)[4], const int (&sum)[4], int group, const float2 (&xs)[2]) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int r = e / 2, col = e % 2;
            if (ONE && col == 1)
                continue;
            value[e] = seismic_fma_rn(c.scale[r][group], xs[col].x * gemm_s8_product(p[e]), value[e]);
            if constexpr (W::HAS_RESIDUAL)
                value[e] = seismic_fma_rn(c.bias[r][group], xs[col].x * gemm_s8_product(sum[e]), value[e]);
            else if constexpr (W::BIAS && W::GROUP < 32)
                value[e] = seismic_fma_rn(-c.bias[r][group], xs[col].x * gemm_s8_product(sum[e]), value[e]);
            else if constexpr (W::BIAS)
                value[e] = seismic_fma_rn(-c.bias[r][group], xs[col].y, value[e]);
        }
    };
    const int none[4] = {0, 0, 0, 0};
    if constexpr (W::GROUP >= 32) {
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            int p[4] = {GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS};
            seismic_mma_m16n8k32_s8(p, a, b[nb]);
            if constexpr (W::HAS_RESIDUAL) {
                int p_lo[4] = {GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS};
                seismic_mma_m16n8k32_s8(p_lo, a_lo, b[nb]);
                fold(acc[nb], p, p_lo, 32 * h / W::GROUP, x[nb]);
            } else {
                fold(acc[nb], p, none, 32 * h / W::GROUP, x[nb]);
            }
        }
    } else {
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            u32 held[4], all[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const bool holds = s8_holds<ENTRIES>(i, part, t);
                held[i] = holds ? a[i] : 0u;
                all[i] = holds ? 0x01010101u : 0u;
            }
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                int p[4] = {GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS};
                int sum[4] = {GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS};
                seismic_mma_m16n8k32_s8(p, held, b[nb]);
                if constexpr (W::BIAS)
                    seismic_mma_m16n8k32_s8(sum, all, b[nb]);
                fold(acc[nb], p, sum, 2 * h + part, x[nb]);
            }
        }
    }
}

// Whether a weight's GEMV reads its k-blocks in the permuted column order
// (`fetch_superblock_permuted`): dense weights, whose rows load as whole
// vectors that way.
template <class W, class = void> struct GemvPermuted {
    static constexpr bool value = false;
};
template <class W> struct GemvPermuted<W, decltype((void)W::GEMV_PERMUTED)> {
    static constexpr bool value = W::GEMV_PERMUTED;
};

// Whether a weight's GEMV runs in entry order (`W::GEMV_ENTRIES`): vector
// codes, whose eight values an entry names together, run
// `gemv_entries_group`, which looks each entry up once per row instead of
// once per two values.
template <class W, class = void> struct GemvEntries {
    static constexpr bool value = false;
};
template <class W> struct GemvEntries<W, decltype((void)W::GEMV_ENTRIES)> {
    static constexpr bool value = W::GEMV_ENTRIES;
};

// Whether a weight's GEMV reads its superblocks as records (`W::GEMV_RECORDS`,
// a weight of form `GEMV_RECORDS`; see `gemv_records_group`).
template <class W, class = void> struct GemvRecords {
    static constexpr bool value = false;
};
template <class W> struct GemvRecords<W, decltype((void)W::GEMV_RECORDS)> {
    static constexpr bool value = W::GEMV_RECORDS;
};
// The INT8 GEMV's superblocks of weights W (`W::S8Super`, `fetch_s8_superblock`:
// a packed weight's lanes hold only the codes they multiply), else its whole
// superblocks.
template <bool PERMUTED = false, class W>
__device__ __forceinline__ typename W::Raw gemv_super_raw(const W &w, const typename W::Super &super,
                                                          const typename W::Block &blk, int q, u32 lane) {
    if constexpr (IsTrellisWeight<W>::value) {
        if constexpr (PERMUTED)
            return w.raw_permuted(super, blk, q, lane);
        else
            return w.raw(super, blk, q, lane);
    } else {
        return w.raw(super, q, lane);
    }
}
template <class W, class = void> struct S8Superblock {
    typedef typename W::Super type;
    __device__ static __forceinline__ type fetch(const W &w, u64 tile, u64 superblock, u64 kblocks, u32 lane) {
        return w.fetch_superblock(tile, superblock, kblocks, lane);
    }
    __device__ static __forceinline__ auto raw(const W &w, const type &super, const typename W::Block &blk, int q,
                                               u32 lane) {
        return gemv_super_raw(w, super, blk, q, lane);
    }
};
template <class W> struct S8Superblock<W, decltype(void(sizeof(typename W::S8Super)))> {
    typedef typename W::S8Super type;
    __device__ static __forceinline__ type fetch(const W &w, u64 tile, u64 superblock, u64 kblocks, u32 lane) {
        return w.fetch_s8_superblock(tile, superblock, kblocks, lane);
    }
    __device__ static __forceinline__ auto raw(const W &w, const type &super, const typename W::Block &blk, int q,
                                               u32 lane) {
        if constexpr (IsTrellisWeight<W>::value)
            return w.s8_raw(super, blk, q, lane);
        else
            return w.s8_raw(super, q, lane);
    }
};
template <bool PERMUTED, class W, class KPayload, class KCarry>
__device__ __forceinline__ typename W::Raw gemv_trellis_raw(const W &w, const KPayload &kp, const KCarry &pc,
                                                            const typename W::Block &bk, int q, u32 lane) {
    if constexpr (PERMUTED)
        return w.raw_from_kpayload_permuted(kp, pc, bk, q, lane);
    else
        return w.raw_from_kpayload(kp, pc, bk, q, lane);
}
// Deferred unpack of tile-packed coefficient blocks: `block()` issues ONLY
// coalesced global loads into `SuperBlock` (zero shuffles, 4x smaller in
// registers), and `unpack()` performs the warp shuffles at consume time.
template <class W, class = void> struct BlockPipe {
    typedef typename W::Block SuperBlock;
    __device__ static __forceinline__ typename W::Block unpack(const W &, const SuperBlock &b, u64, u64, u32) {
        return b;
    }
};
template <class W> struct BlockPipe<W, decltype(void(sizeof(typename W::SuperBlock)))> {
    typedef typename W::SuperBlock SuperBlock;
    __device__ static __forceinline__ typename W::Block unpack(const W &w, const SuperBlock &b, u64 tile,
                                                               u64 superblock, u32 lane) {
        return w.unpack_block(b, tile, superblock, lane);
    }
};

// The weights of a GEMV whose decoders read grid points from the block's
// source (`GemvShared::points`): none where the pair runs `gemv_records_group`
// (16-bit rows of records weights, which read the records' own table), else both.
template <bool S8, class WA, class WB> struct GemvPointReaders {
    typedef typename element::Select<!S8 && GemvRecords<WA>::value &&
                                         (Same<WB, NoWeight>::value || Same<WA, WB>::value),
                                     Types<>, Types<WA, WB>>::type type;
};

template <int TPW, int NB, bool HW_FP4_MMA = false, bool PAIR = false, class Epi, class Pro = decltype(nullptr)>
__device__ __forceinline__ void gemv_finish_emit(const float (&acc)[2][TPW][NB][4], u32 M, u64 tile0, u64 tiles,
                                                 u64 rows, const Epi &epi, const Pro &pro = nullptr, u64 K = 0) {
    const u32 lane = threadIdx.x % 32;
    const u32 g = lane / 4;
    const u32 t = lane % 4;
    float row_scale[NB][2];
    if constexpr (HW_FP4_MMA) {
        if (tile0 < tiles) {
#pragma unroll
            for (int nb = 0; nb < NB; ++nb)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const u32 m = 8 * nb + 2 * t + c;
                    row_scale[nb][c] =
                        m < M ? PackedRows::global(pro.packed_row(is_shared_row<Pro> ? 0u : m), K) : 1.0f;
                }
        }
    }
#pragma unroll
    for (int i = 0; i < TPW; ++i) {
        const u64 tile = tile0 + i;
        if (tile >= tiles)
            continue;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const u64 n = tile * 16 + g + 8 * r;
            if (n >= rows)
                continue;
#pragma unroll
            for (int nb = 0; nb < NB; ++nb)
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const u32 m = 8 * nb + 2 * t + c;
                    if (m < M) {
                        float v0 = acc[0][i][nb][2 * r + c];
                        float v1 = acc[1][i][nb][2 * r + c];
                        if constexpr (HW_FP4_MMA) {
                            v0 = __fmul_rn(v0, row_scale[nb][c]);
                            if constexpr (PAIR)
                                v1 = __fmul_rn(v1, row_scale[nb][c]);
                        }
                        epi(m, n, v0, v1);
                    }
                }
        }
    }
}

// The K-split reduction and epilogue of a GEMV group's accumulators (the
// MMA C-fragment places: (row g, col 2t), (row g, col 2t+1), (row g+8, col
// 2t), (row g+8, col 2t+1) of each column block).
template <int TPW, int KSPLIT, int NB, bool HW_FP4_MMA = false, bool PAIR = false, class Epi, class Barrier,
          class Pro = decltype(nullptr)>
__device__ __forceinline__ void gemv_finish(float (&acc)[2][TPW][NB][4], u32 M, u64 tile0, u64 tiles, u64 rows,
                                            const Epi &epi, float *reduce, const Barrier &barrier, u32 part,
                                            const Pro &pro = nullptr, u64 K = 0) {
    const u32 lane = threadIdx.x % 32;
    if constexpr (KSPLIT > 1) {
        constexpr int VALUES = 2 * TPW * NB * 4;
#pragma unroll
        for (int v = 0; v < VALUES; ++v)
            reduce[(part * VALUES + v) * 32 + lane] = acc[v / (TPW * NB * 4)][(v / (NB * 4)) % TPW][(v / 4) % NB][v % 4];
        barrier.sync(KSPLIT * 32);
        if (part != 0)
            return;
#pragma unroll
        for (int v = 0; v < VALUES; ++v) {
            float total = reduce[v * 32 + lane];
            for (int other = 1; other < KSPLIT; ++other)
                total += reduce[(other * VALUES + v) * 32 + lane];
            acc[v / (TPW * NB * 4)][(v / (NB * 4)) % TPW][(v / 4) % NB][v % 4] = total;
        }
    }
    if constexpr (EpilogueRound<Epi>::CONDITIONAL) {
        if (!EpilogueRound<Epi>::is_unrounded(epi))
            gemv_finish_emit<TPW, NB, HW_FP4_MMA, PAIR>(
                acc, M, tile0, tiles, rows, EpilogueRound<Epi>::static_rounded(epi), pro, K);
        else
            gemv_finish_emit<TPW, NB, HW_FP4_MMA, PAIR>(
                acc, M, tile0, tiles, rows, EpilogueRound<Epi>::unrounded(epi), pro, K);
    } else {
        gemv_finish_emit<TPW, NB, HW_FP4_MMA, PAIR>(acc, M, tile0, tiles, rows, epi, pro, K);
    }
}

// Whether a weight's superblock is four independent per-k-block fetches (no
// warp-collective superblock high plane), so a register-heavy GEMV can
// pipeline one k-block (`Raw`) at a time instead of four (`Super`).
template <class W> constexpr bool can_kblock_pipe =
    Same<W, NoWeight>::value || W::DENSE || (sizeof(typename W::Super) == 4 * sizeof(typename W::Raw));

// Single-k-block fetch for `KBLOCK_PIPE`, specialized for `Window` and
// `Gathered` below.
template <class W> struct GemvKblockFetch {
    template <bool PERMUTED>
    __device__ static __forceinline__ typename W::Raw fetch(const W &w, u64 tile, u64 kblock, u32 lane) {
        if constexpr (PERMUTED)
            return w.fetch_rows_permuted(tile * 16 + lane / 4, tile * 16 + lane / 4 + 8, kblock, lane % 4);
        else
            return w.fetch(tile, kblock, lane);
    }
};

// One warp of a tile group: tiles [tile0, tile0 + TPW) of a segment with
// `tiles` tiles and `rows` valid rows, superblock share `part` of KSPLIT, for
// M <= 8 * NB activation rows (column block nb holds rows 8 nb .. 8 nb + 7).
// Each iteration decodes one superblock (4 k-blocks) while the codes and
// packed coefficients of the next are in flight in registers, unless a
// superblock's staging exceeds the residency-2 register budget (44 regs/buffer),
// in which case independent-k-block weights (`can_kblock_pipe`, e.g. dense
// bf16/f32 and q8g32s) pipeline one k-block (`Raw`) at a time and
// superblock-coupled weights (e.g. q5k/q6k) single-buffer `Stage` to avoid
// local-memory spills. `ready()` returns the activation source, which reads
// its A operands in place (`pair`); it runs once the first weight loads are
// issued, so it may wait for the previous launch (`seismic_dependency_wait`)
// while they are in flight. Every group makes the same calls, so every warp
// reaches the block-collective `ready()` and the group's named barrier: a
// group past the
// segment (tile0 >= tiles) owns no superblocks, so it loads and multiplies
// nothing and its epilogue stores nothing. `reduce` is the group's reduction
// area, `barrier` its named barrier.
// Single-owner superblock/k-block stage layouts, double-buffer register
// budgets, and staging-mode decision shared by `gemv_mma_group` and
// `routed::decode_min_blocks_tpw`:
// - Residency-2 budget is 128 regs/thread; reserving ~40 regs for accumulators,
//   activations, and addresses leaves 88 regs (44 regs/buffer double-buffered = 176 B).
// - Paired streams (`PAIR == true`) hold twice the accumulators and unpacked
//   block scales, so when `can_kblock_pipe` holds for both weights AND
//   `sizeof(GemvKStage) <= 96 B` (24 regs), switch paired stages in `(96 B, 176 B]`
//   to double-buffered `KBlockPipe` (~20 regs total instead of ~72 regs) so they
//   fit 4 blocks/SM (<=128 regs/thread). Pairs that cannot use `KBlockPipe` or
//   whose `GemvKStage` exceeds 96 B preserve `DoubleSuper` whenever `Stage <= 176 B`.
static constexpr u64 GEMV_DOUBLE_STAGE_LIMIT = 44ull * 4ull;
static constexpr u64 GEMV_PAIRED_KBLOCK_LIMIT = 24ull * 4ull;

enum class GemvStageMode { KBlockPipe, DoubleSuper, SingleSuper };

template <class WA, class WB, int TPW, bool S8 = false> struct GemvStage {
    typedef typename element::Select<S8, typename S8Superblock<WA>::type, typename WA::Super>::type SuperA;
    typedef typename element::Select<S8, typename S8Superblock<WB>::type, typename WB::Super>::type SuperB;
    SuperA ra[TPW];
    SuperB rb[TPW];
    typename BlockPipe<WA>::SuperBlock ba[TPW];
    typename BlockPipe<WB>::SuperBlock bb[TPW];
};

template <class WA, class WB, int TPW> struct GemvKStage {
    typename WA::Raw ra[TPW];
    typename WB::Raw rb[TPW];
};

template <class WA, class WB, int TPW> struct TrellisGemvKStage {
    typename TrellisKPayloadOf<WA>::type ra[TPW];
    typename TrellisKPayloadOf<WB>::type rb[TPW];
};

template <class WA, int TPW> struct TrellisGemvKStage<WA, NoWeight, TPW> {
    typename TrellisKPayloadOf<WA>::type ra[TPW];
};

template <class WA, class WB, int TPW> struct TrellisGemvKCarry {
    typename TrellisKCarryOf<WA>::type ca[TPW];
    typename TrellisKCarryOf<WB>::type cb[TPW];
};

template <class WA, int TPW> struct TrellisGemvKCarry<WA, NoWeight, TPW> {
    typename TrellisKCarryOf<WA>::type ca[TPW];
};

template <class WA, class WB, int TPW, bool S8 = false, int NB = 1>
__host__ __device__ constexpr GemvStageMode gemv_stage_mode() {
    constexpr bool PAIR = !Same<WB, NoWeight>::value;
    using Stage = GemvStage<WA, WB, TPW, S8>;
    using KStage = GemvKStage<WA, WB, TPW>;
    constexpr bool CAN_KBLOCK =
        (!S8 || (Same<typename Stage::SuperA, typename WA::Super>::value &&
                 Same<typename Stage::SuperB, typename WB::Super>::value)) &&
        can_kblock_pipe<WA> && can_kblock_pipe<WB>;
    constexpr bool WIDE_KBLOCK = CAN_KBLOCK && sizeof(Stage) > GEMV_DOUBLE_STAGE_LIMIT;
    constexpr bool NARROW_KBLOCK =
        (NB == 1) && CAN_KBLOCK && sizeof(KStage) <= GEMV_PAIRED_KBLOCK_LIMIT &&
        (PAIR ? (sizeof(Stage) > GEMV_PAIRED_KBLOCK_LIMIT &&
                 sizeof(Stage) <= GEMV_DOUBLE_STAGE_LIMIT)
              : (!FP4_MMA && sizeof(Stage) > 48ull && sizeof(Stage) <= GEMV_DOUBLE_STAGE_LIMIT));
    constexpr bool NVFP4_KBLOCK = !FP4_MMA && packets::nvfp4_operands<WA>::value && !PAIR &&
                                  CAN_KBLOCK && sizeof(KStage) <= GEMV_PAIRED_KBLOCK_LIMIT;
    if constexpr (WIDE_KBLOCK || NARROW_KBLOCK || NVFP4_KBLOCK)
        return GemvStageMode::KBlockPipe;
    else if constexpr (sizeof(Stage) <= GEMV_DOUBLE_STAGE_LIMIT)
        return GemvStageMode::DoubleSuper;
    else
        return GemvStageMode::SingleSuper;
}

// D += A B over one 64-value k-block on FP4 tensor operations (`FP4_MMA`):
// `a` the A fragment of E2M1 codes (rows g, g + 8 of registers 0, 1 and 2,
// 3; values 8t .. 8t + 7 in registers 0 and 1, 32 + 8t .. in 2 and 3), `b`
// the B fragment (column g, values 8t .. 8t + 7, then 32 + 8t ..), `sa` the
// four UE4M3 scales of row g (lane t = 0) or g + 8 (t = 1), `sb` column g's
// (t = 0).
__device__ __forceinline__ void mma_fp4(float (&d)[4], const u32 (&a)[4], const u32 (&b)[2], u32 sa, u32 sb) {
#if PROJECTION_FP4_MMA
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32."
                 "ue4m3 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
#endif
}

template <int BLOCK_WORDS>
__device__ __forceinline__ u32 fp4_scale_word(const u32 (&words)[2][BLOCK_WORDS], u32 t, int q) {
    if constexpr (BLOCK_WORDS == 4) {
        const bool r1 = (t == 1u);
        const u32 w0 = r1 ? words[1][0] : words[0][0];
        const u32 w1 = r1 ? words[1][1] : words[0][1];
        const u32 w2 = r1 ? words[1][2] : words[0][2];
        const u32 w3 = r1 ? words[1][3] : words[0][3];
        return q == 0 ? w0 : q == 1 ? w1 : q == 2 ? w2 : w3;
    } else {
        return (t == 1u) ? words[1][q] : words[0][q];
    }
}

template <int NB, class Raw, class Blk>
__device__ __forceinline__ void gemv_issue_fp4(float (&tile_acc)[NB][4], const Raw &raw, const Blk &blk,
                                               const u32 (&b)[NB][2], const u32 (&sb)[NB], u32 M, u32 t, int q) {
#if PROJECTION_FP4_MMA
    const u32 aa[4] = {raw.low.x, raw.low.y, raw.low.z, raw.low.w};
    const u32 sa = fp4_scale_word(blk.words, t, q);
#pragma unroll
    for (int nb = 0; nb < NB; ++nb) {
        if (nb > 0 && 8u * (u32)nb >= M)
            continue;
        mma_fp4(tile_acc[nb], aa, b[nb], sa, sb[nb]);
    }
#endif
}

template <int TPW, bool PAIR, class WA, class WB, class Bs>
__device__ __forceinline__ void unpack_gemv_blocks(const WA &wa, const WB &wb, const Bs &bs,
                                                   typename WA::Block (&ua)[TPW], typename WB::Block (&ub)[TPW],
                                                   u64 superblock, u64 tile0, u64 tiles, u32 lane) {
#pragma unroll
    for (int i = 0; i < TPW; ++i)
        if (tile0 + i < tiles) {
            ua[i] = BlockPipe<WA>::unpack(wa, bs.ba[i], tile0 + i, superblock, lane);
            if constexpr (PAIR)
                ub[i] = BlockPipe<WB>::unpack(wb, bs.bb[i], tile0 + i, superblock, lane);
        }
}

template <int TPW, int KSPLIT, int NB, class Src, int WARPS = 8, class Ready, class WA, class WB, class Epi,
          class Barrier>
__device__ __forceinline__ void gemv_mma_group(const Ready &ready, u32 M, u64 kblocks, u64 tile0, u64 tiles,
                                               u64 rows, const WA &wa, const WB &wb, const Epi &epi, float *reduce,
                                               const Barrier &barrier, u32 part) {
    constexpr bool PAIR = !Same<WB, NoWeight>::value;
    // The INT8 GEMV's int8_rule rows (`S8Rows`), a one-row block's own (S8_ONE).
    constexpr bool S8 = IsS8Rows<decltype(ready())>::value;
    constexpr bool S8_ONE = IsS8Rows<decltype(ready())>::ONE;
    // Both weights read permuted, or neither: the activations follow one order.
    constexpr bool PERMUTED = !S8 && GemvPermuted<WA>::value && (!PAIR || GemvPermuted<WB>::value);
    constexpr bool NVFP4 = packets::nvfp4_operands<WA>::value || (PAIR && packets::nvfp4_operands<WB>::value);
    static_assert(!NVFP4 || (packets::nvfp4_operands<WA>::value && (!PAIR || packets::nvfp4_operands<WB>::value)),
                  "paired GEMV streams must agree on native FP4 MMA weight layout");
    constexpr bool HW_FP4_MMA = projection::FP4_MMA && NVFP4;
    // The operand sums each stream's biases take, formed once where both
    // take the same.
    constexpr int SUMS_A = bias_group<WA>, SUMS_B = bias_group<WB>;
    constexpr bool OWN_B = SUMS_B != 0 && SUMS_B != SUMS_A;
    const u32 lane = threadIdx.x % 32;
    const u32 g = lane / 4;
    const u32 t = lane % 4;
    const float *factors = nullptr;
    float acc[2][TPW][NB][4];
#pragma unroll
    for (int stream = 0; stream < 2; ++stream)
#pragma unroll
        for (int i = 0; i < TPW; ++i)
#pragma unroll
            for (int nb = 0; nb < NB; ++nb)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[stream][i][nb][e] = 0.0f;
    const u64 superblocks = (kblocks + 3) / 4;
    const u64 begin = superblocks * part / KSPLIT;
    const u64 end = tile0 < tiles ? superblocks * (part + 1) / KSPLIT : begin;
    // Codes and packed coefficients of one superblock of the group's tiles:
    // under S8 only what each lane multiplies (`S8Superblock`).
    typedef GemvStage<WA, WB, TPW, S8> Stage;
    typedef typename Stage::SuperA SuperA;
    typedef typename Stage::SuperB SuperB;
    typedef GemvKStage<WA, WB, TPW> KStage;
    typedef TrellisGemvKStage<WA, WB, TPW> TrellisKStage;
    typedef TrellisGemvKCarry<WA, WB, TPW> TrellisKCarryStage;
    // Wide paired multi-superblock Trellis (`el4p3`/`el4p4` `routed_gate_up`,
    // `WARPS <= 4` where 2 CTAs/SM admit 256 regs/thr, `KStage > 96 B` with
    // `KSPLIT < 8`) and unpaired 2-plane residual-free Trellis (`el4p2` /
    // `el6 COARSE=1` `readout_project_rows`, `KStage == 32 B`) stay on
    // `DoubleSuper` (4x fewer `LDG.128`, 4x deeper superblock burst); 8-warp
    // paired GEMVs (`dense_expand`, 128 regs/thr at `R=2`) use single-buffered
    // `TRELLIS_STAGGER` for `KStage >= 96 B` (`el4p3`/`el4p4`) so `KSPLIT=1..4`
    // keep 2 CTAs/SM with 0 local spills and full ILP.
    static constexpr bool TRELLIS_WIDE_PAIRED_SUPER =
        PAIR && (WARPS <= 4) && (KSPLIT < 8) && (sizeof(TrellisKStage) > GEMV_PAIRED_KBLOCK_LIMIT);
    static constexpr bool TRELLIS_COARSE_DOUBLE_SUPER =
        !PAIR && !TrellisHasResidual<WA>::value && (sizeof(TrellisKStage) == 32ull);
    static constexpr bool TRELLIS_KBLOCK_PIPE =
        !S8 && !IsGathered<WA>::value && !IsGathered<WB>::value &&
        IsTrellisWeight<WA>::value && (Same<WB, NoWeight>::value || IsTrellisWeight<WB>::value) &&
        !TRELLIS_WIDE_PAIRED_SUPER && !TRELLIS_COARSE_DOUBLE_SUPER;
    static constexpr GemvStageMode STAGE_MODE = gemv_stage_mode<WA, WB, TPW, S8, NB>();
    static constexpr bool KBLOCK_PIPE = !TRELLIS_KBLOCK_PIPE && (STAGE_MODE == GemvStageMode::KBlockPipe);
    static constexpr bool DOUBLE_SUPER = STAGE_MODE == GemvStageMode::DoubleSuper;
    struct BlockStage {
        typename BlockPipe<WA>::SuperBlock ba[TPW];
        typename BlockPipe<WB>::SuperBlock bb[TPW];
    };
    struct EmptyStage {};
    static constexpr bool DOUBLE_KBLOCK = sizeof(KStage) <= GEMV_DOUBLE_STAGE_LIMIT;
    static constexpr bool TRELLIS_STAGGER =
        TRELLIS_KBLOCK_PIPE &&
        ((PAIR && TPW == 1 && (sizeof(TrellisKStage) > GEMV_PAIRED_KBLOCK_LIMIT ||
                               (WARPS >= 8 && sizeof(TrellisKStage) >= GEMV_PAIRED_KBLOCK_LIMIT))) ||
         (!PAIR && TPW == 2 && sizeof(TrellisKStage) > GEMV_PAIRED_KBLOCK_LIMIT));
    static constexpr bool DOUBLE_TRELLIS_K = !TRELLIS_STAGGER && sizeof(TrellisKStage) <= GEMV_DOUBLE_STAGE_LIMIT;
    auto load = [&](Stage &stage, u64 sb) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            if (tile0 + i >= tiles)
                continue;
            if constexpr (S8) {
                stage.ra[i] = S8Superblock<WA>::fetch(wa, tile0 + i, sb, kblocks, lane);
                if constexpr (PAIR)
                    stage.rb[i] = S8Superblock<WB>::fetch(wb, tile0 + i, sb, kblocks, lane);
            } else if constexpr (PERMUTED) {
                stage.ra[i] = wa.fetch_superblock_permuted(tile0 + i, sb, kblocks, lane);
                if constexpr (PAIR)
                    stage.rb[i] = wb.fetch_superblock_permuted(tile0 + i, sb, kblocks, lane);
            } else {
                stage.ra[i] = wa.fetch_superblock(tile0 + i, sb, kblocks, lane);
                if constexpr (PAIR)
                    stage.rb[i] = wb.fetch_superblock(tile0 + i, sb, kblocks, lane);
            }
            stage.ba[i] = wa.block(tile0 + i, sb, lane);
            if constexpr (PAIR)
                stage.bb[i] = wb.block(tile0 + i, sb, lane);
        }
    };
    auto load_kblock = [&](KStage &ks, u64 kblock) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            if (tile0 + i >= tiles)
                continue;
            ks.ra[i] = GemvKblockFetch<WA>::template fetch<PERMUTED>(wa, tile0 + i, kblock, lane);
            if constexpr (PAIR)
                ks.rb[i] = GemvKblockFetch<WB>::template fetch<PERMUTED>(wb, tile0 + i, kblock, lane);
        }
    };
    auto load_trellis_kblock = [&](TrellisKStage &ks, u64 kblock) {
        if constexpr (TRELLIS_KBLOCK_PIPE) {
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                if (tile0 + i >= tiles)
                    continue;
                ks.ra[i] = wa.fetch_kblock(tile0 + i, kblock, lane);
                if constexpr (PAIR)
                    ks.rb[i] = wb.fetch_kblock(tile0 + i, kblock, lane);
            }
        }
    };
    auto save_trellis_carry = [&](TrellisKCarryStage &carry, const TrellisKStage &ks) {
        if constexpr (TRELLIS_KBLOCK_PIPE) {
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                if (tile0 + i >= tiles)
                    continue;
                carry.ca[i] = WA::kcarry_from_kpayload(ks.ra[i]);
                if constexpr (PAIR)
                    carry.cb[i] = WB::kcarry_from_kpayload(ks.rb[i]);
            }
        }
    };
    auto load_blocks = [&](BlockStage &bs, u64 sb) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            if (tile0 + i >= tiles)
                continue;
            bs.ba[i] = wa.block(tile0 + i, sb, lane);
            if constexpr (PAIR)
                bs.bb[i] = wb.block(tile0 + i, sb, lane);
        }
    };
    // The next superblock's (or k-block's) loads are in flight while the
    // current one decodes; the first loads are issued before the source is
    // ready. Only dense weights (which have no 256-value superblock and always
    // take KBLOCK_PIPE regardless of NB or Gathered<W>) divide `kblocks`
    // directly across KSPLIT warps; packed weights always divide whole
    // superblocks so register-staging choices (KBlockPipe vs DoubleSuper) never
    // perturb reduction order between full/gathered or M=1..8/M=9..16 GEMVs.
    constexpr bool SPLIT_KBLOCKS =
        !S8 && (KSPLIT > 1) &&
        ((!FP4_MMA && NVFP4 && (KBLOCK_PIPE || DOUBLE_SUPER)) ||
         (KBLOCK_PIPE && WA::DENSE && (Same<WB, NoWeight>::value || WB::DENSE)));
    const u64 kblock_begin = SPLIT_KBLOCKS ? kblocks * part / KSPLIT : 4 * begin;
    const u64 kblock_end = SPLIT_KBLOCKS
                               ? (tile0 < tiles ? kblocks * (part + 1) / KSPLIT : kblock_begin)
                               : (begin < end ? (4 * end < kblocks ? 4 * end : kblocks) : kblock_begin);
    const u64 sb_begin = SPLIT_KBLOCKS ? (kblock_begin / 4) : begin;
    const u64 sb_end = SPLIT_KBLOCKS ? (kblock_begin < kblock_end ? (kblock_end + 3) / 4 : sb_begin) : end;
    typedef typename element::Select<
        TRELLIS_KBLOCK_PIPE, TrellisKStage,
        typename element::Select<KBLOCK_PIPE, KStage, Stage>::type>::type SrcStage;
    SrcStage current;
    typename element::Select<TRELLIS_KBLOCK_PIPE || KBLOCK_PIPE, BlockStage, EmptyStage>::type blocks;
    if constexpr (TRELLIS_KBLOCK_PIPE) {
        if (sb_begin < sb_end) {
            load_trellis_kblock(current, 4 * sb_begin);
            load_blocks(blocks, sb_begin);
        }
    } else if constexpr (KBLOCK_PIPE) {
        if (kblock_begin < kblock_end) {
            load_kblock(current, kblock_begin);
            load_blocks(blocks, kblock_begin / 4);
        }
    } else {
        if (sb_begin < sb_end)
            load(current, sb_begin);
    }
    const auto pro = ready();
    static_assert(decltype(ready())::FACTORS == 0, "a GEMV reads its operands in place");
    // A one-row block forms its weights' operand sums once (block-collective:
    // every warp of the block runs the GEMV, as `ready()` requires).
    constexpr bool ROW = is_shared_row<decltype(ready())>;
    static_assert(!ROW || NB == 1, "a shared row is one activation row");
    static_assert(!S8_ONE || NB == 1, "a shared s8 row is one activation row");
    static_assert(!S8 || !PERMUTED, "the INT8 GEMV multiplies packed weights");
    static_assert(!PERMUTED || (SUMS_A == 0 && SUMS_B == 0), "permuted weights take no operand sums");
    if constexpr (ROW && (SUMS_A != 0 || SUMS_B != 0)) {
        if constexpr (SUMS_A != 0)
            form_row_sums<SUMS_A>(pro, pro.area(0));
        if constexpr (OWN_B)
            form_row_sums<SUMS_B>(pro, pro.area(1));
        else if constexpr (SUMS_A == 0)
            form_row_sums<SUMS_B>(pro, pro.area(0));
        __syncthreads();
    }

    u64 packed_scale_bytes = 0ull;
    const u8 *rp0 = nullptr;
    if constexpr (HW_FP4_MMA) {
        packed_scale_bytes = PackedRows::scales(kblocks * 64);
        if constexpr (NB == 1) {
            if (ROW || g < M)
                rp0 = pro.packed_row(ROW ? 0u : g);
        }
    }
    // One k-block's compute: over int8_rule rows (`S8Rows`), each half's B
    // fragments and groups, once for every tile, then each tile's weights'
    // halves (`gemv_accumulate_s8`); over 16-bit rows, each k-block's B
    // fragments and group sums, then each tile's (`gemv_accumulate`).
    auto compute_kblock = [&](SrcStage &src, TrellisKCarryStage &prev_carry,
                              const typename WA::Block (&ba)[TPW], const typename WB::Block (&bb)[TPW], u64 kblock,
                              int q, bool has_next) {
        if constexpr (S8) {
            u32 b[2][NB][2];
            float2 x[2][NB][2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const u64 group = 2 * kblock + h;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    const u32 m = 8 * nb + g;
                    const bool feeds = S8_ONE || m < M;
                    b[h][nb][0] = feeds ? pro.word(m, group * 32 + 4 * t) : 0u;
                    b[h][nb][1] = feeds ? pro.word(m, group * 32 + 16 + 4 * t) : 0u;
#pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        const u32 column = 8 * nb + 2 * t + c;
                        x[h][nb][c] = S8_ONE || column < M ? pro.group(column, group) : make_float2(0.0f, 0.0f);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                if (tile0 + i >= tiles)
                    continue;
                if constexpr (KBLOCK_PIPE) {
                    Coefficients<WA::GROUPS> ca;
                    wa.coefficients(ba[i], q, ca);
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        gemv_accumulate_s8<NB, S8_ONE, Src>(acc[0][i], src.ra[i], wa, ca, h, b[h], x[h]);
                } else {
                    const auto ra = S8Superblock<WA>::raw(wa, src.ra[i], ba[i], q, lane);
                    Coefficients<WA::GROUPS> ca;
                    wa.coefficients(ba[i], q, ca);
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        gemv_accumulate_s8<NB, S8_ONE, Src>(acc[0][i], ra, wa, ca, h, b[h], x[h]);
                }
                if constexpr (PAIR) {
                    if constexpr (KBLOCK_PIPE) {
                        Coefficients<WB::GROUPS> cb;
                        wb.coefficients(bb[i], q, cb);
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                            gemv_accumulate_s8<NB, S8_ONE, Src>(acc[1][i], src.rb[i], wb, cb, h, b[h], x[h]);
                    } else {
                        const auto rb = S8Superblock<WB>::raw(wb, src.rb[i], bb[i], q, lane);
                        Coefficients<WB::GROUPS> cb;
                        wb.coefficients(bb[i], q, cb);
#pragma unroll
                        for (int h = 0; h < 2; ++h)
                            gemv_accumulate_s8<NB, S8_ONE, Src>(acc[1][i], rb, wb, cb, h, b[h], x[h]);
                    }
                }
            }
        } else if constexpr (HW_FP4_MMA) {
            u32 b[NB][2];
            u32 sb_row[NB];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if (nb > 0 && 8u * (u32)nb >= M)
                    continue;
                const u32 m = 8 * nb + g;
                const bool feeds = ROW || m < M;
                if (feeds) {
                    const u8 *rp = rp0;
                    if constexpr (NB != 1)
                        rp = pro.packed_row(ROW ? 0u : m);
                    const u8 *kp = rp + kblock * 32;
                    b[nb][0] = *reinterpret_cast<const u32 *>(kp + 4 * t);
                    b[nb][1] = *reinterpret_cast<const u32 *>(kp + 16 + 4 * t);
                    sb_row[nb] = t == 0u ? *reinterpret_cast<const u32 *>(rp + packed_scale_bytes + kblock * 4) : 0u;
                } else {
                    b[nb][0] = 0u;
                    b[nb][1] = 0u;
                    sb_row[nb] = 0u;
                }
            }
#if PROJECTION_FP4_MMA
#pragma unroll
            for (int i = 0; i < TPW; ++i)
                if (tile0 + i < tiles) {
                    if constexpr (KBLOCK_PIPE) {
                        gemv_issue_fp4<NB>(acc[0][i], src.ra[i], ba[i], b, sb_row, M, t, q);
                        if constexpr (PAIR)
                            gemv_issue_fp4<NB>(acc[1][i], src.rb[i], bb[i], b, sb_row, M, t, q);
                    } else {
                        gemv_issue_fp4<NB>(acc[0][i], gemv_super_raw(wa, src.ra[i], ba[i], q, lane), ba[i], b, sb_row,
                                           M, t, q);
                        if constexpr (PAIR)
                            gemv_issue_fp4<NB>(acc[1][i], gemv_super_raw(wb, src.rb[i], bb[i], q, lane), bb[i], b,
                                               sb_row, M, t, q);
                    }
                }
#endif
        } else {
            const u64 k0 = kblock * 64;
            u32 b[NB][4][2];
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if (nb > 0 && 8u * (u32)nb >= M)
                    continue;
                const u32 m = 8 * nb + g;
                const bool feeds = ROW || m < M;
                if constexpr (NVFP4) {
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const u64 kbase = k0 + 32 * half + 8 * t;
                        const u32 p0 = feeds ? pro.pair(factors, m, kbase + 0) : 0u;
                        const u32 p1 = feeds ? pro.pair(factors, m, kbase + 2) : 0u;
                        const u32 p2 = feeds ? pro.pair(factors, m, kbase + 4) : 0u;
                        const u32 p3 = feeds ? pro.pair(factors, m, kbase + 6) : 0u;
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(b[nb][2 * half + 0][0]) : "r"(p0), "r"(p2));
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(b[nb][2 * half + 0][1]) : "r"(p0), "r"(p2));
                        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(b[nb][2 * half + 1][0]) : "r"(p1), "r"(p3));
                        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(b[nb][2 * half + 1][1]) : "r"(p1), "r"(p3));
                    }
                } else if constexpr (PERMUTED) {
                    // Two contiguous 16-byte loads per lane (`k0 + 16*t + 0..15`),
                    // directly matching `Dense::GEMV_PERMUTED` and permuted Trellis
                    // with zero warp shuffles for both SharedRow and Plain sources.
                    const uint4 lo4 = feeds ? pro.octet(factors, m, k0 + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 hi4 = feeds ? pro.octet(factors, m, k0 + 16 * t + 8) : make_uint4(0u, 0u, 0u, 0u);
                    b[nb][0][0] = lo4.x;
                    b[nb][0][1] = lo4.y;
                    b[nb][1][0] = lo4.z;
                    b[nb][1][1] = lo4.w;
                    b[nb][2][0] = hi4.x;
                    b[nb][2][1] = hi4.y;
                    b[nb][3][0] = hi4.z;
                    b[nb][3][1] = hi4.w;
                } else if constexpr (!ROW) {
                    // Two coalesced 16-byte loads per lane across the 4-lane quad (t = 0..3)
                    // instead of eight strided 4-byte loads, followed by a 4x4 in-quad transpose.
                    const uint4 lo4 = feeds ? pro.octet(factors, m, k0 + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 hi4 = feeds ? pro.octet(factors, m, k0 + 16 * t + 8) : make_uint4(0u, 0u, 0u, 0u);
                    auto transpose4 = [&](const uint4 &v, int col) {
                        const u32 p0 = (t & 1u) == 0u ? v.x : v.y;
                        const u32 p1 = (t & 1u) == 0u ? v.y : v.x;
                        const u32 p2 = (t & 1u) == 0u ? v.z : v.w;
                        const u32 p3 = (t & 1u) == 0u ? v.w : v.z;
                        const u32 q1 = seismic_shfl_xor_u32(p1, 1);
                        const u32 q3 = seismic_shfl_xor_u32(p3, 1);
                        const u32 a0 = (t & 1u) == 0u ? p0 : q1;
                        const u32 a1 = (t & 1u) == 0u ? q1 : p0;
                        const u32 a2 = (t & 1u) == 0u ? p2 : q3;
                        const u32 a3 = (t & 1u) == 0u ? q3 : p2;
                        const u32 s0 = (t & 2u) == 0u ? a0 : a2;
                        const u32 s1 = (t & 2u) == 0u ? a1 : a3;
                        const u32 send0 = (t & 2u) == 0u ? a2 : a0;
                        const u32 send1 = (t & 2u) == 0u ? a3 : a1;
                        const u32 r0 = seismic_shfl_xor_u32(send0, 2);
                        const u32 r1 = seismic_shfl_xor_u32(send1, 2);
                        b[nb][0][col] = (t & 2u) == 0u ? s0 : r0;
                        b[nb][1][col] = (t & 2u) == 0u ? s1 : r1;
                        b[nb][2][col] = (t & 2u) == 0u ? r0 : s0;
                        b[nb][3][col] = (t & 2u) == 0u ? r1 : s1;
                    };
                    transpose4(lo4, 0);
                    transpose4(hi4, 1);
                } else {
#pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        // The B fragment's columns 2t, 2t + 1 and 2t + 8, 2t + 9 of step s.
                        const u64 low = 16 * s + 2 * t;
                        const u64 high = low + 8;
                        b[nb][s][0] = feeds ? pro.pair(factors, m, k0 + low) : 0u;
                        b[nb][s][1] = feeds ? pro.pair(factors, m, k0 + high) : 0u;
                    }
                }
            }
            GroupSums<NB, SUMS_A != 0 ? SUMS_A : SUMS_B> sums;
            GroupSums<NB, OWN_B ? SUMS_B : 0> sums_b;
            if constexpr (ROW) {
                row_sums(pro.area(0), kblock, sums);
                row_sums(pro.area(1), kblock, sums_b);
            } else {
                gemv_sums(b, sums, M);
                gemv_sums(b, sums_b, M);
            }
            if constexpr (TRELLIS_STAGGER && PAIR && TPW == 1) {
                if (tile0 < tiles) {
                    gemv_accumulate<NB, Src, PERMUTED>(
                        acc[0][0], gemv_trellis_raw<PERMUTED>(wa, src.ra[0], prev_carry.ca[0], ba[0], q, lane), wa,
                        ba[0], q, b, sums, M);
                    if (q < 3)
                        prev_carry.ca[0] = WA::kcarry_from_kpayload(src.ra[0]);
                    if (has_next)
                        src.ra[0] = wa.fetch_kblock(tile0, kblock + 1, lane);
                    if constexpr (OWN_B)
                        gemv_accumulate<NB, Src, PERMUTED>(
                            acc[1][0], gemv_trellis_raw<PERMUTED>(wb, src.rb[0], prev_carry.cb[0], bb[0], q, lane), wb,
                            bb[0], q, b, sums_b, M);
                    else
                        gemv_accumulate<NB, Src, PERMUTED>(
                            acc[1][0], gemv_trellis_raw<PERMUTED>(wb, src.rb[0], prev_carry.cb[0], bb[0], q, lane), wb,
                            bb[0], q, b, sums, M);
                    if (q < 3)
                        prev_carry.cb[0] = WB::kcarry_from_kpayload(src.rb[0]);
                    if (has_next)
                        src.rb[0] = wb.fetch_kblock(tile0, kblock + 1, lane);
                }
            } else if constexpr (TRELLIS_STAGGER && !PAIR && TPW == 2) {
#pragma unroll
                for (int i = 0; i < 2; ++i)
                    if (tile0 + i < tiles) {
                        gemv_accumulate<NB, Src, PERMUTED>(
                            acc[0][i], gemv_trellis_raw<PERMUTED>(wa, src.ra[i], prev_carry.ca[i], ba[i], q, lane), wa,
                            ba[i], q, b, sums, M);
                        if (q < 3)
                            prev_carry.ca[i] = WA::kcarry_from_kpayload(src.ra[i]);
                        if (has_next)
                            src.ra[i] = wa.fetch_kblock(tile0 + i, kblock + 1, lane);
                    }
            } else {
#pragma unroll
                for (int i = 0; i < TPW; ++i)
                    if (tile0 + i < tiles) {
                        if constexpr (TRELLIS_KBLOCK_PIPE) {
                            gemv_accumulate<NB, Src, PERMUTED>(
                                acc[0][i], gemv_trellis_raw<PERMUTED>(wa, src.ra[i], prev_carry.ca[i], ba[i], q, lane),
                                wa, ba[i], q, b, sums, M);
                            if constexpr (PAIR && OWN_B)
                                gemv_accumulate<NB, Src, PERMUTED>(
                                    acc[1][i],
                                    gemv_trellis_raw<PERMUTED>(wb, src.rb[i], prev_carry.cb[i], bb[i], q, lane), wb,
                                    bb[i], q, b, sums_b, M);
                            else if constexpr (PAIR)
                                gemv_accumulate<NB, Src, PERMUTED>(
                                    acc[1][i],
                                    gemv_trellis_raw<PERMUTED>(wb, src.rb[i], prev_carry.cb[i], bb[i], q, lane), wb,
                                    bb[i], q, b, sums, M);
                        } else if constexpr (KBLOCK_PIPE) {
                            gemv_accumulate<NB, Src, PERMUTED>(acc[0][i], src.ra[i], wa, ba[i], q, b, sums, M);
                            if constexpr (PAIR && OWN_B)
                                gemv_accumulate<NB, Src, PERMUTED>(acc[1][i], src.rb[i], wb, bb[i], q, b, sums_b, M);
                            else if constexpr (PAIR)
                                gemv_accumulate<NB, Src, PERMUTED>(acc[1][i], src.rb[i], wb, bb[i], q, b, sums, M);
                        } else {
                            gemv_accumulate<NB, Src, PERMUTED>(acc[0][i],
                                                               gemv_super_raw<PERMUTED>(wa, src.ra[i], ba[i], q, lane),
                                                               wa, ba[i], q, b, sums, M);
                            if constexpr (PAIR && OWN_B)
                                gemv_accumulate<NB, Src, PERMUTED>(acc[1][i],
                                                                   gemv_super_raw<PERMUTED>(wb, src.rb[i], bb[i], q, lane),
                                                                   wb, bb[i], q, b, sums_b, M);
                            else if constexpr (PAIR)
                                gemv_accumulate<NB, Src, PERMUTED>(acc[1][i],
                                                                   gemv_super_raw<PERMUTED>(wb, src.rb[i], bb[i], q, lane),
                                                                   wb, bb[i], q, b, sums, M);
                        }
                    }
            }
        }
    };
    TrellisKCarryStage no_carry{};
    if constexpr (TRELLIS_KBLOCK_PIPE) {
        typename WA::Block uba[TPW];
        typename WB::Block ubb[TPW];
        TrellisKCarryStage prev_carry{};
        for (u64 sb = sb_begin; sb < sb_end; ++sb) {
            unpack_gemv_blocks<TPW, PAIR>(wa, wb, blocks, uba, ubb, sb, tile0, tiles, lane);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const u64 kblock = 4 * sb + (u64)q;
                if (kblock >= kblocks)
                    break;
                const bool has_next = (kblock + 1 < kblocks) && ((q < 3) || (sb + 1 < sb_end));
                if constexpr (TRELLIS_STAGGER) {
                    compute_kblock(current, prev_carry, uba, ubb, kblock, q, has_next);
                    if (has_next && q == 3)
                        load_blocks(blocks, sb + 1);
                } else if constexpr (DOUBLE_TRELLIS_K) {
                    TrellisKStage next{};
                    if (has_next) {
                        load_trellis_kblock(next, kblock + 1);
                        if (q == 3)
                            load_blocks(blocks, sb + 1);
                    }
                    compute_kblock(current, prev_carry, uba, ubb, kblock, q, false);
                    if (q < 3)
                        save_trellis_carry(prev_carry, current);
                    if (has_next)
                        current = next;
                } else {
                    compute_kblock(current, prev_carry, uba, ubb, kblock, q, false);
                    if (q < 3)
                        save_trellis_carry(prev_carry, current);
                    if (has_next) {
                        load_trellis_kblock(current, kblock + 1);
                        if (q == 3)
                            load_blocks(blocks, sb + 1);
                    }
                }
            }
        }
    } else if constexpr (KBLOCK_PIPE) {
        typename WA::Block uba[TPW];
        typename WB::Block ubb[TPW];
        if (kblock_begin < kblock_end) {
            unpack_gemv_blocks<TPW, PAIR>(wa, wb, blocks, uba, ubb, kblock_begin / 4, tile0, tiles, lane);
            auto step_kblock = [&](u64 kblock, u64 superblock, int q) {
                const bool has_next = kblock + 1 < kblock_end;
                if constexpr (DOUBLE_KBLOCK) {
                    KStage next;
                    if (has_next) {
                        load_kblock(next, kblock + 1);
                        if (q == 3)
                            load_blocks(blocks, superblock + 1);
                    }
                    compute_kblock(current, no_carry, uba, ubb, kblock, q, false);
                    current = next;
                    if (has_next && q == 3)
                        unpack_gemv_blocks<TPW, PAIR>(wa, wb, blocks, uba, ubb, superblock + 1, tile0, tiles, lane);
                } else {
                    compute_kblock(current, no_carry, uba, ubb, kblock, q, false);
                    if (has_next) {
                        load_kblock(current, kblock + 1);
                        if (q == 3) {
                            load_blocks(blocks, superblock + 1);
                            unpack_gemv_blocks<TPW, PAIR>(wa, wb, blocks, uba, ubb, superblock + 1, tile0, tiles, lane);
                        }
                    }
                }
            };
            // Unroll q = 0..3 inside KBlockPipe only on pre-Blackwell (!FP4_MMA)
            // packed weights (SM86/89 local block-scale folding), where compile-time
            // `q` avoids local-memory spills on `Block` scale arrays. On SM120
            // (`FP4_MMA`) and on dense weights (which have no superblock scales),
            // 4x unrolling explodes register pressure by +24..44 regs and regresses
            // paired/narrow GEMV latency by 10-20%.
            constexpr bool UNROLL_KBLOCK_Q =
                !FP4_MMA && (!WA::DENSE || !(Same<WB, NoWeight>::value || WB::DENSE));
            if constexpr (UNROLL_KBLOCK_Q) {
                const u64 sb_first = kblock_begin / 4;
                const u64 sb_last = (kblock_end - 1) / 4;
                for (u64 superblock = sb_first; superblock <= sb_last; ++superblock) {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const u64 kblock = 4 * superblock + (u64)q;
                        if constexpr (KSPLIT > 1) {
                            if (kblock < kblock_begin)
                                continue;
                        }
                        if (kblock >= kblock_end)
                            break;
                        step_kblock(kblock, superblock, q);
                    }
                }
            } else {
                for (u64 kblock = kblock_begin; kblock < kblock_end; ++kblock) {
                    const u64 superblock = kblock / 4;
                    const int q = (int)(kblock % 4);
                    step_kblock(kblock, superblock, q);
                }
            }
        }
    } else {
        auto compute = [&](Stage &stage, u64 sb) {
            typename WA::Block uba[TPW];
            typename WB::Block ubb[TPW];
            unpack_gemv_blocks<TPW, PAIR>(wa, wb, stage, uba, ubb, sb, tile0, tiles, lane);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const u64 kblock = 4 * sb + q;
                if constexpr (SPLIT_KBLOCKS) {
                    if (kblock < kblock_begin)
                        continue;
                    if (kblock >= kblock_end)
                        break;
                }
                if (kblock >= kblocks)
                    break;
                compute_kblock(stage, no_carry, uba, ubb, kblock, q, false);
            }
        };
        for (u64 sb = sb_begin; sb < sb_end; ++sb) {
            if constexpr (DOUBLE_SUPER) {
                Stage next;
                if (sb + 1 < sb_end)
                    load(next, sb + 1);
                compute(current, sb);
                current = next;
            } else {
                compute(current, sb);
                if (sb + 1 < sb_end)
                    load(current, sb + 1);
            }
        }
    }
    gemv_finish<TPW, KSPLIT, NB, (!S8 && HW_FP4_MMA), PAIR>(acc, M, tile0, tiles, rows, epi, reduce, barrier, part,
                                                           pro, kblocks * 64);
}

// One k-block of an entry-order GEMV (`W::GEMV_ENTRIES`) for one tile:
// rows g and g + 8 of the lane (`raw`, the k-block's entries of both), the
// k-block's scales (`c`), the M <= 8 NB activation rows as the N columns of
// NB column blocks. Each scale group's steps accumulate into a fresh MMA
// sum, which then takes the group's scale once per row; every column is its
// own activation row, so a row's bits do not depend on M.
template <int NB, class Src, class Pro, class W>
__device__ __forceinline__ void gemv_entries_kblock(float (&acc)[NB][4], const W &, const typename W::EntryRaw &raw,
                                                    const Coefficients<W::GROUPS> &c, const Pro &pro, u32 M,
                                                    u64 kblock) {
    const u32 lane = threadIdx.x % 32;
    const u32 g = lane / 4, t = lane % 4;
    const float *factors = nullptr;
    const typename W::PreparedEntries prepared = W::prepare_entries(raw);
#pragma unroll
    for (int group = 0; group < W::GROUPS; ++group) {
        const int entry = W::gemv_entry(group, t);
        float d[NB][4];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if (nb > 0 && 8u * (u32)nb >= M)
                continue;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                d[nb][e] = 0.0f;
        }
        if constexpr (W::GROUP_STEPS == 2) {
            u32 rg[4], rg8[4];
            W::template entry_all_pairs<Op, Src>(prepared, 0, group, t, rg);
            W::template entry_all_pairs<Op, Src>(prepared, 1, group, t, rg8);
            const u64 k = kblock * 64 + 8 * entry;
            const u32 a0[4] = {rg[0], rg8[0], rg[1], rg8[1]};
            const u32 a1[4] = {rg[2], rg8[2], rg[3], rg8[3]};
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if (nb > 0 && 8u * (u32)nb >= M)
                    continue;
                const u32 m = 8 * nb + g;
                const uint4 x = is_shared_row<Pro> || m < M ? pro.octet(factors, m, k) : make_uint4(0u, 0u, 0u, 0u);
                const u32 b0[2] = {x.x, x.y};
                const u32 b1[2] = {x.z, x.w};
                Op::mma(d[nb], a0, b0);
                Op::mma(d[nb], a1, b1);
            }
        } else {
#pragma unroll
            for (int step = 0; step < W::GROUP_STEPS; ++step) {
                const int h = W::gemv_half(step, t);
                u32 a[4];
                W::template entry_pairs<Op, Src>(prepared, 0, group, t, h, a[0], a[2]);
                W::template entry_pairs<Op, Src>(prepared, 1, group, t, h, a[1], a[3]);
                const u64 k = kblock * 64 + 8 * entry + 4 * h;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    if (nb > 0 && 8u * (u32)nb >= M)
                        continue;
                    const u32 m = 8 * nb + g;
                    const bool feeds = is_shared_row<Pro> || m < M;
                    const uint2 x = feeds ? pro.quad(factors, m, k) : make_uint2(0u, 0u);
                    const u32 b[2] = {x.x, x.y};
                    Op::mma(d[nb], a, b);
                }
            }
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if (nb > 0 && 8u * (u32)nb >= M)
                continue;
#pragma unroll
            for (int e = 0; e < 4; ++e)
                acc[nb][e] = seismic_fma_rn(c.scale[e / 2][group], d[nb][e], acc[nb][e]);
        }
    }
}

// Paired entry-order k-block (`gate` + `up` sharing one weight representation):
// loads each activation octet/quad ONCE per `(group, nb)` and feeds both
// streams' MMAs, halving activation loads with bit-identical accumulation.
template <int NB, class Src, class Pro, class W>
__device__ __forceinline__ void gemv_entries_kblock_pair(float (&acc_a)[NB][4], float (&acc_b)[NB][4], const W &,
                                                         const typename W::EntryRaw &raw_a,
                                                         const Coefficients<W::GROUPS> &ca,
                                                         const typename W::EntryRaw &raw_b,
                                                         const Coefficients<W::GROUPS> &cb, const Pro &pro, u32 M,
                                                         u64 kblock) {
    const u32 lane = threadIdx.x % 32;
    const u32 g = lane / 4, t = lane % 4;
    const float *factors = nullptr;
    const typename W::PreparedEntries prep_a = W::prepare_entries(raw_a);
    const typename W::PreparedEntries prep_b = W::prepare_entries(raw_b);
#pragma unroll
    for (int group = 0; group < W::GROUPS; ++group) {
        const int entry = W::gemv_entry(group, t);
        float da[NB][4], db[NB][4];
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if (nb > 0 && 8u * (u32)nb >= M)
                continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                da[nb][e] = 0.0f;
                db[nb][e] = 0.0f;
            }
        }
        if constexpr (W::GROUP_STEPS == 2) {
            u32 rg_a[4], rg8_a[4], rg_b[4], rg8_b[4];
            W::template entry_all_pairs<Op, Src>(prep_a, 0, group, t, rg_a);
            W::template entry_all_pairs<Op, Src>(prep_a, 1, group, t, rg8_a);
            W::template entry_all_pairs<Op, Src>(prep_b, 0, group, t, rg_b);
            W::template entry_all_pairs<Op, Src>(prep_b, 1, group, t, rg8_b);
            const u64 k = kblock * 64 + 8 * entry;
            const u32 a0_a[4] = {rg_a[0], rg8_a[0], rg_a[1], rg8_a[1]};
            const u32 a1_a[4] = {rg_a[2], rg8_a[2], rg_a[3], rg8_a[3]};
            const u32 a0_b[4] = {rg_b[0], rg8_b[0], rg_b[1], rg8_b[1]};
            const u32 a1_b[4] = {rg_b[2], rg8_b[2], rg_b[3], rg8_b[3]};
#pragma unroll
            for (int nb = 0; nb < NB; ++nb) {
                if (nb > 0 && 8u * (u32)nb >= M)
                    continue;
                const u32 m = 8 * nb + g;
                const uint4 x = is_shared_row<Pro> || m < M ? pro.octet(factors, m, k) : make_uint4(0u, 0u, 0u, 0u);
                const u32 b0[2] = {x.x, x.y};
                const u32 b1[2] = {x.z, x.w};
                Op::mma(da[nb], a0_a, b0);
                Op::mma(da[nb], a1_a, b1);
                Op::mma(db[nb], a0_b, b0);
                Op::mma(db[nb], a1_b, b1);
            }
        } else {
#pragma unroll
            for (int step = 0; step < W::GROUP_STEPS; ++step) {
                const int h = W::gemv_half(step, t);
                u32 aa[4], ab[4];
                W::template entry_pairs<Op, Src>(prep_a, 0, group, t, h, aa[0], aa[2]);
                W::template entry_pairs<Op, Src>(prep_a, 1, group, t, h, aa[1], aa[3]);
                W::template entry_pairs<Op, Src>(prep_b, 0, group, t, h, ab[0], ab[2]);
                W::template entry_pairs<Op, Src>(prep_b, 1, group, t, h, ab[1], ab[3]);
                const u64 k = kblock * 64 + 8 * entry + 4 * h;
#pragma unroll
                for (int nb = 0; nb < NB; ++nb) {
                    if (nb > 0 && 8u * (u32)nb >= M)
                        continue;
                    const u32 m = 8 * nb + g;
                    const bool feeds = is_shared_row<Pro> || m < M;
                    const uint2 x = feeds ? pro.quad(factors, m, k) : make_uint2(0u, 0u);
                    const u32 b[2] = {x.x, x.y};
                    Op::mma(da[nb], aa, b);
                    Op::mma(db[nb], ab, b);
                }
            }
        }
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
            if (nb > 0 && 8u * (u32)nb >= M)
                continue;
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc_a[nb][e] = seismic_fma_rn(ca.scale[e / 2][group], da[nb][e], acc_a[nb][e]);
                acc_b[nb][e] = seismic_fma_rn(cb.scale[e / 2][group], db[nb][e], acc_b[nb][e]);
            }
        }
    }
}

// One warp of a tile group of an entry-order weight (and its pair, when WB is
// one): tiles [tile0, tile0 + TPW) over superblock share `part` of KSPLIT.
// Double-buffers one k-block of entries at a time across `q = 0..3`, while
// holding one superblock of coefficient blocks (`ba`/`bb`) and reloading the
// next superblock's blocks after `q == 3` so coefficients never stay live
// across block loads and weight staging stays within the occupancy budget.
// The first k-block and superblock loads are issued before `ready()`.
template <int TPW, int KSPLIT, int NB, class Src, class Ready, class WA, class WB, class Epi, class Barrier>
__device__ __forceinline__ void gemv_entries_group(const Ready &ready, u32 M, u64 kblocks, u64 tile0, u64 tiles,
                                                   u64 rows, const WA &wa, const WB &wb, const Epi &epi,
                                                   float *reduce, const Barrier &barrier, u32 part) {
    constexpr bool PAIR = !Same<WB, NoWeight>::value;
    const u32 lane = threadIdx.x % 32;
    float acc[2][TPW][NB][4];
#pragma unroll
    for (int stream = 0; stream < 2; ++stream)
#pragma unroll
        for (int i = 0; i < TPW; ++i)
#pragma unroll
            for (int nb = 0; nb < NB; ++nb)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[stream][i][nb][e] = 0.0f;
    const u64 superblocks = (kblocks + 3) / 4;
    const u64 begin = superblocks * part / KSPLIT;
    const u64 end = tile0 < tiles ? superblocks * (part + 1) / KSPLIT : begin;
    struct EntriesStage {
        typename WA::EntryRaw ra[TPW];
        typename WB::EntryRaw rb[TPW];
    };
    auto load_entries = [&](EntriesStage &stage, u64 kblock) {
#pragma unroll
        for (int i = 0; i < TPW; ++i)
            if (tile0 + i < tiles) {
                stage.ra[i] = WA::fetch_entries(wa, tile0 + i, kblock, lane);
                if constexpr (PAIR)
                    stage.rb[i] = WB::fetch_entries(wb, tile0 + i, kblock, lane);
            }
    };
    typename BlockPipe<WA>::SuperBlock ba[TPW];
    typename BlockPipe<WB>::SuperBlock bb[TPW];
    auto load_blocks = [&](u64 sb) {
#pragma unroll
        for (int i = 0; i < TPW; ++i)
            if (tile0 + i < tiles) {
                ba[i] = wa.block(tile0 + i, sb, lane);
                if constexpr (PAIR)
                    bb[i] = wb.block(tile0 + i, sb, lane);
            }
    };
    EntriesStage current;
    if (begin < end) {
        if (4 * begin < kblocks)
            load_entries(current, 4 * begin);
        load_blocks(begin);
    }
    const auto pro = ready();
    static_assert(decltype(ready())::FACTORS == 0, "a GEMV reads its operands in place");
    for (u64 sb = begin; sb < end; ++sb) {
        typename WA::Block uba[TPW];
        typename WB::Block ubb[TPW];
#pragma unroll
        for (int i = 0; i < TPW; ++i)
            if (tile0 + i < tiles) {
                uba[i] = BlockPipe<WA>::unpack(wa, ba[i], tile0 + i, sb, lane);
                if constexpr (PAIR)
                    ubb[i] = BlockPipe<WB>::unpack(wb, bb[i], tile0 + i, sb, lane);
            }
        // Prefetch the next superblock's coefficient blocks right after
        // unpacking `ba`/`bb` so their DRAM latency overlaps all four k-blocks
        // of compute below.
        if (sb + 1 < end)
            load_blocks(sb + 1);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const u64 kblock = 4 * sb + q;
            if (kblock >= kblocks)
                break;
            const u64 next_kblock = kblock + 1;
            const bool has_next = next_kblock < kblocks && (q < 3 || sb + 1 < end);
            EntriesStage next;
            if (has_next)
                load_entries(next, next_kblock);
#pragma unroll
            for (int i = 0; i < TPW; ++i) {
                if (tile0 + i >= tiles)
                    continue;
                Coefficients<WA::GROUPS> ca;
                wa.coefficients(uba[i], q, ca);
                if constexpr (PAIR && Same<WA, WB>::value) {
                    Coefficients<WB::GROUPS> cb;
                    wb.coefficients(ubb[i], q, cb);
                    gemv_entries_kblock_pair<NB, Src>(acc[0][i], acc[1][i], wa, current.ra[i], ca, current.rb[i], cb,
                                                      pro, M, kblock);
                } else {
                    gemv_entries_kblock<NB, Src>(acc[0][i], wa, current.ra[i], ca, pro, M, kblock);
                    if constexpr (PAIR) {
                        Coefficients<WB::GROUPS> cb;
                        wb.coefficients(ubb[i], q, cb);
                        gemv_entries_kblock<NB, Src>(acc[1][i], wb, current.rb[i], cb, pro, M, kblock);
                    }
                }
            }
            if (has_next)
                current = next;
        }
    }
    gemv_finish<TPW, KSPLIT, NB>(acc, M, tile0, tiles, rows, epi, reduce, barrier, part);
}

// One warp of a tile group of a records weight (`GemvRecords`; WB its
// pair of the same representation, or none): tiles [tile0, tile0 + TPW)
// over superblock share `part` of KSPLIT. A superblock of a tile is one
// record whose bytes the lanes load 16 at a time, contiguous over the warp;
// one next record is kept in flight while the current record decodes (at most
// two `Record`s live regardless of TPW and PAIR).
// As in `gemv_entries_kblock`, the k of a step is permuted within its scale
// group so that lane t's four A values of a row are half of its entry
// 4 group + t, and its B values are x at the same places: one 16-byte read
// of x covers a group's two steps. Each group's MMA sum takes its scale once
// per row, so a row's bits do not depend on M. All threads in the block form
// one shared copy of the representation's decode table (`W::Table`) while the
// first record loads, synchronized once across the block.
// One deduplicated shared-memory decode table per (Records weight, tile-group
// count) in a block, so M == 1 vs M > 1 branches and multiple segments of the
// same representation share a single static SMEM allocation.
template <class W, int GROUPS>
__device__ __forceinline__ typename W::Table *records_block_tables() {
    constexpr bool PER_GROUP = sizeof(typename W::Table) <= 1024;
    __shared__ typename W::Table tables[PER_GROUP ? GROUPS : 1];
    return tables;
}

template <int TPW, int KSPLIT, int NB, class Ready, class WA, class WB, class Epi, class Barrier>
__device__ __forceinline__ void gemv_records_group(const Ready &ready, u32 M, u64 kblocks, u64 tile0, u64 tiles,
                                                   u64 rows, const WA &wa, const WB &wb, const Epi &epi,
                                                   float *reduce, const Barrier &barrier, u32 part) {
    constexpr bool PAIR = !Same<WB, NoWeight>::value;
    static_assert(!PAIR || Same<WA, WB>::value, "paired records weights share one representation");
    // Keep small tables (iq2xxs, 1 KiB) per tile-group so warps sync on their
    // own named barrier with zero __syncthreads(); larger tables (iq2xs 2 KiB,
    // iq1m 4 KiB) share one block-wide copy to preserve SM occupancy.
    constexpr bool PER_GROUP_TABLE = sizeof(typename WA::Table) <= 1024;
    typename WA::Table *tables = records_block_tables<WA, Barrier::GROUPS>();
    typename WA::Table &table = tables[(PER_GROUP_TABLE && Barrier::GROUPS > 1) ? barrier.group : 0];
    const u32 lane = threadIdx.x % 32;
    const u32 g = lane / 4, t = lane % 4;
    const float *factors = nullptr;
    float acc[2][TPW][NB][4];
#pragma unroll
    for (int stream = 0; stream < 2; ++stream)
#pragma unroll
        for (int i = 0; i < TPW; ++i)
#pragma unroll
            for (int nb = 0; nb < NB; ++nb)
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    acc[stream][i][nb][e] = 0.0f;
    const u64 superblocks = (kblocks + 3) / 4;
    const u64 begin = superblocks * part / KSPLIT;
    const u64 end = tile0 < tiles ? superblocks * (part + 1) / KSPLIT : begin;
    typename WA::Record cur;
    if (begin < end)
        cur = wa.record(tile0, begin, lane);
    if constexpr (!PER_GROUP_TABLE || Barrier::GROUPS == 1) {
        WA::form_table(table, threadIdx.x, blockDim.x);
    } else {
        WA::form_table(table, part * 32 + lane, KSPLIT * 32);
    }
    const auto pro = ready();
    static_assert(decltype(ready())::FACTORS == 0, "a GEMV reads its operands in place");
    if constexpr (!PER_GROUP_TABLE || Barrier::GROUPS == 1) {
        __syncthreads();
    } else {
        barrier.sync(KSPLIT * 32);
    }
    // One record of one tile and stream into its accumulators.
    auto accumulate = [&](float (&sum)[NB][4], const typename WA::Record &record, u64 sb) {
        const typename WA::Scales scale = WA::scales(record, t);
        // Records hold whole superblocks: all four k-blocks exist.
        if constexpr (WA::GROUP == 32) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const u64 kblock = 4 * sb + q;
#pragma unroll
                for (int group = 0; group < WA::GROUPS; ++group) {
                    // Entry 4 group + t of rows g and g + 8: values 0..3 (step
                    // 0) and 4..7 (step 1) of the lane's A pairs.
                    u32 rg[4], rg8[4];
                    WA::template operands<Op>(table, record.w[2 * q] >> (16 * group), rg);
                    WA::template operands<Op>(table, record.w[2 * q + 1] >> (16 * group), rg8);
                    const u64 k = kblock * 64 + 8 * (4 * group + t);
                    const float s0 = scale(0, 2 * q + group);
                    const float s1 = scale(1, 2 * q + group);
                    const u32 a0[4] = {rg[0], rg8[0], rg[1], rg8[1]};
                    const u32 a1[4] = {rg[2], rg8[2], rg[3], rg8[3]};
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        if (nb > 0 && 8u * (u32)nb >= M)
                            continue;
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const u32 m = 8 * nb + g;
                        const uint4 x = is_shared_row<decltype(ready())> || m < M ? pro.octet(factors, m, k)
                                                                                  : make_uint4(0u, 0u, 0u, 0u);
                        const u32 b0[2] = {x.x, x.y}, b1[2] = {x.z, x.w};
                        Op::mma(d, a0, b0);
                        Op::mma(d, a1, b1);
                        sum[nb][0] = seismic_fma_rn(s0, d[0], sum[nb][0]);
                        sum[nb][1] = seismic_fma_rn(s0, d[1], sum[nb][1]);
                        sum[nb][2] = seismic_fma_rn(s1, d[2], sum[nb][2]);
                        sum[nb][3] = seismic_fma_rn(s1, d[3], sum[nb][3]);
                    }
                }
            }
        } else {
            static_assert(WA::GROUP == 16 && WA::GROUPS == 4, "records GEMV supports groups of 32 or 16");
            const int h = (int)(t % 2);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const u64 kblock = 4 * sb + q;
                const auto kb = WA::kblock_entries(record, q, lane);
#pragma unroll
                for (int group = 0; group < WA::GROUPS; ++group) {
                    u32 e_g, e_g8;
                    WA::group_entries(kb, group, e_g, e_g8);
                    u32 a[4];
                    WA::template operands_half<Op>(table, e_g, h, a[0], a[2]);
                    WA::template operands_half<Op>(table, e_g8, h, a[1], a[3]);
                    const u64 k = kblock * 64 + 8 * (2 * group + t / 2) + 4 * h;
                    const float s0 = scale(0, 4 * q + group);
                    const float s1 = scale(1, 4 * q + group);
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        if (nb > 0 && 8u * (u32)nb >= M)
                            continue;
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const u32 m = 8 * nb + g;
                        const uint2 x = is_shared_row<decltype(ready())> || m < M ? pro.quad(factors, m, k)
                                                                                  : make_uint2(0u, 0u);
                        const u32 b[2] = {x.x, x.y};
                        Op::mma(d, a, b);
                        sum[nb][0] = seismic_fma_rn(s0, d[0], sum[nb][0]);
                        sum[nb][1] = seismic_fma_rn(s0, d[1], sum[nb][1]);
                        sum[nb][2] = seismic_fma_rn(s1, d[2], sum[nb][2]);
                        sum[nb][3] = seismic_fma_rn(s1, d[3], sum[nb][3]);
                    }
                }
            }
        }
    };
    // Paired group-32 records accumulation: loads each activation octet once
    // per `(q, group, nb)` and feeds both gate and up MMAs, halving activation
    // loads with bit-identical accumulation and tight per-k-block live ranges.
    auto accumulate_pair_g32 = [&](float (&sum_a)[NB][4], float (&sum_b)[NB][4], const typename WA::Record &rec_a,
                                   const typename WA::Record &rec_b, u64 sb) {
        if constexpr (PAIR && WA::GROUP == 32) {
            const typename WA::Scales scale_a = WA::scales(rec_a, t);
            const typename WA::Scales scale_b = WA::scales(rec_b, t);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const u64 kblock = 4 * sb + q;
#pragma unroll
                for (int group = 0; group < WA::GROUPS; ++group) {
                    u32 rg_a[4], rg8_a[4], rg_b[4], rg8_b[4];
                    WA::template operands<Op>(table, rec_a.w[2 * q] >> (16 * group), rg_a);
                    WA::template operands<Op>(table, rec_a.w[2 * q + 1] >> (16 * group), rg8_a);
                    WA::template operands<Op>(table, rec_b.w[2 * q] >> (16 * group), rg_b);
                    WA::template operands<Op>(table, rec_b.w[2 * q + 1] >> (16 * group), rg8_b);
                    const u64 k = kblock * 64 + 8 * (4 * group + t);
                    const float s0_a = scale_a(0, 2 * q + group), s1_a = scale_a(1, 2 * q + group);
                    const float s0_b = scale_b(0, 2 * q + group), s1_b = scale_b(1, 2 * q + group);
                    const u32 a0_a[4] = {rg_a[0], rg8_a[0], rg_a[1], rg8_a[1]};
                    const u32 a1_a[4] = {rg_a[2], rg8_a[2], rg_a[3], rg8_a[3]};
                    const u32 a0_b[4] = {rg_b[0], rg8_b[0], rg_b[1], rg8_b[1]};
                    const u32 a1_b[4] = {rg_b[2], rg8_b[2], rg_b[3], rg8_b[3]};
#pragma unroll
                    for (int nb = 0; nb < NB; ++nb) {
                        if (nb > 0 && 8u * (u32)nb >= M)
                            continue;
                        float da[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const u32 m = 8 * nb + g;
                        const uint4 x = is_shared_row<decltype(ready())> || m < M ? pro.octet(factors, m, k)
                                                                                  : make_uint4(0u, 0u, 0u, 0u);
                        const u32 b0[2] = {x.x, x.y}, b1[2] = {x.z, x.w};
                        Op::mma(da, a0_a, b0);
                        Op::mma(da, a1_a, b1);
                        Op::mma(db, a0_b, b0);
                        Op::mma(db, a1_b, b1);
                        sum_a[nb][0] = seismic_fma_rn(s0_a, da[0], sum_a[nb][0]);
                        sum_a[nb][1] = seismic_fma_rn(s0_a, da[1], sum_a[nb][1]);
                        sum_a[nb][2] = seismic_fma_rn(s1_a, da[2], sum_a[nb][2]);
                        sum_a[nb][3] = seismic_fma_rn(s1_a, da[3], sum_a[nb][3]);
                        sum_b[nb][0] = seismic_fma_rn(s0_b, db[0], sum_b[nb][0]);
                        sum_b[nb][1] = seismic_fma_rn(s0_b, db[1], sum_b[nb][1]);
                        sum_b[nb][2] = seismic_fma_rn(s1_b, db[2], sum_b[nb][2]);
                        sum_b[nb][3] = seismic_fma_rn(s1_b, db[3], sum_b[nb][3]);
                    }
                }
            }
        }
    };
    for (u64 sb = begin; sb < end; ++sb) {
#pragma unroll
        for (int i = 0; i < TPW; ++i) {
            if (tile0 + i >= tiles)
                break;
            if constexpr (PAIR && WA::GROUP == 32) {
                const typename WA::Record rec_b = wb.record(tile0 + i, sb, lane);
                accumulate_pair_g32(acc[0][i], acc[1][i], cur, rec_b, sb);
                if (i + 1 < TPW && tile0 + i + 1 < tiles)
                    cur = wa.record(tile0 + i + 1, sb, lane);
                else if (sb + 1 < end)
                    cur = wa.record(tile0, sb + 1, lane);
            } else if constexpr (PAIR) {
                const typename WA::Record next_b = wb.record(tile0 + i, sb, lane);
                accumulate(acc[0][i], cur, sb);
                if (i + 1 < TPW && tile0 + i + 1 < tiles)
                    cur = wa.record(tile0 + i + 1, sb, lane);
                else if (sb + 1 < end)
                    cur = wa.record(tile0, sb + 1, lane);
                accumulate(acc[1][i], next_b, sb);
            } else {
                typename WA::Record next_a;
                if (i + 1 < TPW && tile0 + i + 1 < tiles)
                    next_a = wa.record(tile0 + i + 1, sb, lane);
                else if (sb + 1 < end)
                    next_a = wa.record(tile0, sb + 1, lane);
                accumulate(acc[0][i], cur, sb);
                cur = next_a;
            }
        }
    }
    gemv_finish<TPW, KSPLIT, NB>(acc, M, tile0, tiles, rows, epi, reduce, barrier, part);
}

// Whether `gemv_group` dispatches (WA, WB) to `gemv_entries_group` (which
// reads pre-converted `OpBlockPoints<Op, GRID>`) rather than `gemv_records_group`
// or `gemv_mma_group` (which read raw `block_points<GRID>`). Shared by staging
// (`operator.cuh`) and dispatch (`gemv_group`) so staged and read tables always agree.
template <bool S8, class WA, class WB> __host__ __device__ constexpr bool gemv_uses_entries() {
    return !S8 && !(GemvRecords<WA>::value && (Same<WB, NoWeight>::value || Same<WA, WB>::value))
        && GemvEntries<WA>::value && (Same<WB, NoWeight>::value || GemvEntries<WB>::value);
}

// One warp of a tile group: the INT8 GEMV (`gemv_mma_group` over the
// weights' s8 codes) where the source is int8_rule rows (`S8Rows`), whatever
// the weights' order; else `gemv_records_group` for records weights,
// `gemv_entries_group` for entry-order weights, otherwise `gemv_mma_group`
// (`staging`: see there). Grid points are read from Src (the block's copy
// where it staged its weights' tables: `GemvShared::points`).
template <int TPW, int KSPLIT, int NB, bool = false, class Src = packets::points_of<>, int WARPS = 8, class Ready,
          class WA, class WB, class Epi, class Barrier>
__device__ __forceinline__ void gemv_group(const Ready &ready, u32 M, u64 kblocks, u64 tile0, u64 tiles, u64 rows,
                                           const WA &wa, const WB &wb, const Epi &epi, float *reduce,
                                           const Barrier &barrier, u32 part) {
    if constexpr (IsS8Rows<decltype(ready())>::value) {
        if constexpr (WA::DENSE || WB::DENSE) {
            // A dense weight has no s8 codes: `where` admits it under INT8
            // only in a segment of no rows, whose groups own no tiles. They
            // still take part in forming the block's row (block-collective).
            ready();
            if (tile0 < tiles)
                __trap();
        } else {
            gemv_mma_group<TPW, KSPLIT, NB, Src, WARPS>(ready, M, kblocks, tile0, tiles, rows, wa, wb, epi, reduce,
                                                        barrier, part);
        }
    } else if constexpr (GemvRecords<WA>::value && (Same<WB, NoWeight>::value || Same<WA, WB>::value))
        gemv_records_group<TPW, KSPLIT, NB>(ready, M, kblocks, tile0, tiles, rows, wa, wb, epi, reduce, barrier,
                                            part);
    else if constexpr (gemv_uses_entries<false, WA, WB>())
        gemv_entries_group<TPW, KSPLIT, NB, Src>(ready, M, kblocks, tile0, tiles, rows, wa, wb, epi, reduce, barrier,
                                                 part);
    else
        gemv_mma_group<TPW, KSPLIT, NB, Src, WARPS>(ready, M, kblocks, tile0, tiles, rows, wa, wb, epi, reduce,
                                                    barrier, part);
}

// A weight read over a window of its K for a GEMV (a K split's share):
// superblocks `first` .. of every row, whole superblocks of 4 k-blocks, so a
// GEMV over `kblocks` k-blocks reads k-blocks 4 * first .. 4 * first +
// kblocks - 1 of the stored rows. The GEMV of `gemv_mma_group` reads a
// weight only through these accessors; the staged, records and entry-order
// GEMVs address k-blocks otherwise.
template <class W> struct Window : W {
    static_assert(!GemvRecords<W>::value && !GemvEntries<W>::value,
                  "a windowed weight runs the MMA GEMV");
    u64 first;
    __device__ __forceinline__ Window(const W &w, u64 superblock) : W(w), first(superblock) {}
    __device__ __forceinline__ typename W::Super fetch_superblock(u64 tile, u64 superblock, u64 kblocks,
                                                                  u32 lane) const {
        return W::fetch_superblock(tile, first + superblock, 4 * first + kblocks, lane);
    }
    __device__ __forceinline__ typename W::Super fetch_superblock_permuted(u64 tile, u64 superblock, u64 kblocks,
                                                                           u32 lane) const {
        return W::fetch_superblock_permuted(tile, first + superblock, 4 * first + kblocks, lane);
    }
    __device__ __forceinline__ typename TrellisKPayloadOf<W>::type fetch_kblock(u64 tile, u64 kblock, u32 lane) const {
        return W::fetch_kblock(tile, 4 * first + kblock, lane);
    }
    typedef typename BlockPipe<W>::SuperBlock SuperBlock;
    __device__ __forceinline__ SuperBlock block(u64 tile, u64 superblock, u32 lane) const {
        return W::block(tile, first + superblock, lane);
    }
    __device__ __forceinline__ typename W::Block unpack_block(const SuperBlock &sb, u64 tile, u64 superblock,
                                                              u32 lane) const {
        return BlockPipe<W>::unpack(static_cast<const W &>(*this), sb, tile, first + superblock, lane);
    }
};
template <class W> struct GemvKblockFetch<Window<W>> {
    template <bool PERMUTED>
    __device__ static __forceinline__ typename W::Raw fetch(const Window<W> &w, u64 tile, u64 kblock, u32 lane) {
        return GemvKblockFetch<W>::template fetch<PERMUTED>(static_cast<const W &>(w), tile, 4 * w.first + kblock,
                                                            lane);
    }
};

// A weight read at the rows a table selects (a per-row gathered entry's
// routed `choice`, routed.seismic): its row n is the weight's row
// table[n * table_stride] for n < count. A selection outside the weight's `extent`
// rows, and a row of the last tile past `count`, read row 0, whose results
// the entry masks or no epilogue stores. Every decoder reads a lane's rows g
// and g + 8 as any two rows (`fetch_rows`, `block_rows`, `record_rows`,
// `fetch_entries_rows`; packets.cuh), so each 16-row tile of the selection is
// a tile of the GEMV, which runs as over any weight (`gemv_mma_group`,
// `gemv_entries_group`, `gemv_records_group`): every decode and MMA serves 16
// selected rows. A code plane holds rows g and g + 8 in alternate slots of
// one lane chunk, so a selected row reads its pair's codes too: twice its
// own, an eighth of the whole tile a GEMV of the stored tile reads for it.
// Coefficients are read per row, never staged per tile (`GEMV_STAGED`).
template <class W> struct Gathered : W {
    static constexpr bool IS_GATHERED = true;
    const int *table;
    u64 table_stride;
    u64 count;
    u64 extent;
    __device__ __forceinline__ Gathered(const W &w, const int *table_, u64 table_stride_, u64 count_, u64 extent_)
        : W(w), table(table_), table_stride(table_stride_), count(count_), extent(extent_) {}
    // The stored row of selected row n.
    __device__ __forceinline__ u64 stored(u64 n) const {
        const u64 row = n < count ? (u64)(long long)table[n * table_stride] : 0;
        return row < extent ? row : 0;
    }
    __device__ __forceinline__ u64 row_g(u64 tile, u32 lane) const { return stored(tile * 16 + lane / 4); }
    __device__ __forceinline__ u64 row_g8(u64 tile, u32 lane) const { return stored(tile * 16 + lane / 4 + 8); }
    struct Super {
        typename W::Raw raw[4];
    };
    __device__ __forceinline__ Super fetch_superblock(u64 tile, u64 superblock, u64 kblocks, u32 lane) const {
        const u64 a = row_g(tile, lane), b = row_g8(tile, lane);
        Super super;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (4 * superblock + q < kblocks)
                super.raw[q] = W::fetch_rows(a, b, 4 * superblock + q, lane % 4);
        return super;
    }
    __device__ __forceinline__ Super fetch_superblock_permuted(u64 tile, u64 superblock, u64 kblocks,
                                                               u32 lane) const {
        const u64 a = row_g(tile, lane), b = row_g8(tile, lane);
        Super super;
#pragma unroll
        for (int q = 0; q < 4; ++q)
            if (4 * superblock + q < kblocks)
                super.raw[q] = W::fetch_rows_permuted(a, b, 4 * superblock + q, lane % 4);
        return super;
    }
    __device__ __forceinline__ typename W::Raw raw(const Super &super, int q, u32) const { return super.raw[q]; }
    __device__ __forceinline__ typename W::Raw raw(const Super &super, const typename W::Block &, int q, u32) const {
        return super.raw[q];
    }
    __device__ __forceinline__ typename W::Raw raw_permuted(const Super &super, const typename W::Block &, int q,
                                                            u32) const {
        return super.raw[q];
    }
    typedef typename W::Block SuperBlock;
    __device__ __forceinline__ typename W::Block block(u64 tile, u64 superblock, u32 lane) const {
        return W::block_rows(row_g(tile, lane), row_g8(tile, lane), superblock);
    }
    __device__ __forceinline__ typename W::Block unpack_block(const SuperBlock &b, u64, u64, u32) const { return b; }
    __device__ static __forceinline__ auto fetch_entries(const Gathered &w, u64 tile, u64 kblock, u32 lane) {
        return W::fetch_entries_rows(static_cast<const W &>(w), w.row_g(tile, lane), w.row_g8(tile, lane), kblock,
                                     lane % 4);
    }
    __device__ __forceinline__ auto record(u64 tile, u64 superblock, u32 lane) const {
        return W::record_rows(row_g(tile, lane), row_g8(tile, lane), superblock, lane % 4);
    }
};
template <class W> struct GemvKblockFetch<Gathered<W>> {
    template <bool PERMUTED>
    __device__ static __forceinline__ typename W::Raw fetch(const Gathered<W> &w, u64 tile, u64 kblock, u32 lane) {
        if constexpr (PERMUTED)
            return static_cast<const W &>(w).fetch_rows_permuted(w.row_g(tile, lane), w.row_g8(tile, lane), kblock,
                                                                 lane % 4);
        else
            return static_cast<const W &>(w).fetch_rows(w.row_g(tile, lane), w.row_g8(tile, lane), kblock, lane % 4);
    }
};

// Launch shape of a GEMV: WARPS warps per block in groups of KSPLIT; a group
// owns TPW tiles for up to 8 * NB activation rows. Threads per block = 32 *
// WARPS; tile groups per block = WARPS / KSPLIT.
template <int WARPS_, int TPW_, int KSPLIT_, int NB_> struct GemvShape {
    static constexpr int WARPS = WARPS_;
    static constexpr int TPW = TPW_;
    static constexpr int KSPLIT = KSPLIT_;
    static constexpr int NB = NB_;
    static constexpr int GROUPS = WARPS / KSPLIT;
    static_assert(WARPS % KSPLIT == 0, "KSPLIT divides WARPS");
    static_assert(GROUPS <= 15, "one named barrier per group");
    static_assert(NB >= 1 && 8 * NB <= (int)GEMV_ROWS, "column blocks of 8 rows up to GEMV_ROWS");
    static constexpr int REDUCE = KSPLIT > 1 ? KSPLIT * 2 * TPW * NB * 4 * 32 : 1;
    __device__ static __forceinline__ u32 group() { return threadIdx.x / 32 / KSPLIT; }
    __device__ static __forceinline__ u32 part() { return threadIdx.x / 32 % KSPLIT; }
    // Global tile-group index of this warp.
    __device__ static __forceinline__ u64 tile_group() { return (u64)blockIdx.x * GROUPS + group(); }
};

// Shared memory of a GEMV block: the KSPLIT reduction of each tile group.
// Its decoders read grid points from Points (`packets::points_of`): the block's
// copy where it staged its weights' tables (`stage_points`), else global memory.
template <class Shape, class Pro, u64 = 0, class Points = packets::points_of<>> struct GemvShared {
    float reduce[Shape::GROUPS][Shape::REDUCE];
    static constexpr bool STAGED = false;
    typedef Points points;
};

// Tile groups of a segment of `rows` rows.
template <class Shape> __device__ __forceinline__ u64 gemv_groups(u64 rows) {
    return ((rows + 15) / 16 + Shape::TPW - 1) / Shape::TPW;
}

// Blocks of a launch of `rows` rows (one segment, `gemv_groups` blocks of
// Shape::GROUPS tile groups).
template <class Shape> __host__ __device__ constexpr u64 gemv_grid(u64 rows) {
    return (((rows + 15) / 16 + Shape::TPW - 1) / Shape::TPW + Shape::GROUPS - 1) / Shape::GROUPS;
}

// Tile groups of a segment of `rows` rows in a segmented GEMV whose segments
// select their weights by branch: whole blocks (`gemv_grid`), so a block runs
// one segment and all its warps reach its barriers (the source row's) through
// the same instructions. The groups past the segment's rows own no tiles; the
// launch's grid is the sum of its segments' `gemv_grid`.
template <class Shape> __device__ __forceinline__ u64 gemv_segment_groups(u64 rows) {
    return gemv_grid<Shape>(rows) * Shape::GROUPS;
}

// How many blocks of a GEMV launch of weights WA (and WB) share an SM
// (`GroupBarrier`): a launch of GRID blocks (0 when the kernel does not state
// its grid) on a device of SEISMIC_MULTIPROCESSORS SMs.
//
// A streaming weight's warp keeps whole superblocks of 2 to 4 KiB per tile in
// flight. Where one block per SM draws the device's memory rate, the block
// holds its SM alone. Measured on GB10 (Nemotron 3.5 Bolt decode, 4096
// context, against these weights sharing their SMs): the q8 output head
// 2400 -> 2308 us, a q8 attention input projection 107 -> 92 us, an NVFP4
// state-space input projection 196 -> 193 us, a step 25.0 -> 24.6 ms. Where
// it does not, a launch that states its grid shares its SMs among up to
// RESIDENCY of its blocks (its launch's tuned parameter, 1 or 2; at most the
// blocks of one wave), each SM then hiding one block's decode under
// another's: an RTX 3090's 82 SMs draw 890 GB/s, and one 8-warp block per SM
// does not. Measured on it (dense_output, H = F = 8192, M = 1, tuned KSPLIT):
// q4k 62.7 -> 59.6 us, q6k 80.5 -> 78.1 us, iq2xs 82.7 -> 75.8 us, q2g256
// 35.0 -> 32.3 us, q8g32s 94.1 -> 91.2 us, q4g32s level.
//
// A records weight's warp (`GemvRecords`) keeps one 1 KiB record per tile in
// flight, so its launch needs its blocks resident together, up to four per
// SM. A launch that states its grid takes exactly the blocks per SM that
// hold it in one wave, ceil(GRID / SMs): fewer leave a second wave of a few
// blocks, each re-forming its source row, behind the first; more let the SMs
// that free first take more than their share, since a programmatic launch's
// blocks are placed as its predecessor's retire, each freed SM filling to
// its residency. The kernel declares the same residency as its launch bounds
// (`gemv_min_blocks`), so its registers admit it. Measured on GB10 (Bolt, 48
// SMs, the IQ2_XXS shared expert decode chain): the up (168 blocks) at 4
// rather than 3 per SM 33.3 -> 28.5 us; the down that follows (128 blocks)
// at 3 rather than 4 per SM 28.6 -> 25.4 us. A records launch that does not
// state its grid shares its SM as registers allow.
template <class Shape, class WA, class WB, u64 GRID, int RESIDENCY, bool S8 = false, bool SEGMENTED = false,
          u64 CTA_SMEM = 0>
struct GemvResidency {
    static constexpr bool RECORDS =
        !S8 && GemvRecords<WA>::value && (Same<WB, NoWeight>::value || GemvRecords<WB>::value);
    static constexpr bool USES_BARRIER = Shape::KSPLIT > 1 || RECORDS;
    // The most blocks whose barrier ids fit an SM's 16 (barrier 0 is each
    // block's own), and the records design's four (two for paired `dense_expand`
    // and multi-segment launches whose live state spills heavily at 64 regs).
    // Non-records KSPLIT == 1 blocks never synchronize across warps and
    // reserve no group barriers.
    static constexpr u64 BARRIER_LIMIT = USES_BARRIER ? 16 / (Shape::GROUPS + 1) : 4;
    static constexpr u64 RECORDS_CAP = (RECORDS && (!Same<WB, NoWeight>::value || SEGMENTED)) ? 2 : 4;
    static constexpr u64 SMEM_LIMIT =
        CTA_SMEM == 0
            ? 64ull
            : (((u64)SEISMIC_DEVICE_SHARED_BYTES_PER_UNIT / CTA_SMEM) > 0ull
                   ? ((u64)SEISMIC_DEVICE_SHARED_BYTES_PER_UNIT / CTA_SMEM)
                   : 1ull);
    static constexpr u64 BARRIER_MOST = BARRIER_LIMIT < RECORDS_CAP ? BARRIER_LIMIT : RECORDS_CAP;
    static constexpr u64 MOST = BARRIER_MOST < SMEM_LIMIT ? BARRIER_MOST : SMEM_LIMIT;
    // Single unpaired entry-order GEMV (`GemvEntries`, e.g. IQ3_XXS `project_rows`)
    // uses ~76-88 regs and can hold 3 CTAs/SM when barrier headroom admits it,
    // eliminating 2-wave quantization on grids in (2 * SMs, 3 * SMs] (e.g. 416
    // CTAs on 170 SMs).
    static constexpr bool ENTRIES_WAVE3 = !SEGMENTED && Same<WB, NoWeight>::value && !S8 && !RECORDS
        && GemvEntries<WA>::value && RESIDENCY == 2 && BARRIER_LIMIT >= 3;
    // Single unpaired 4-warp Trellis GEMV (`WARPS == 4`, `KSPLIT == 4`, e.g.
    // `attention_output` 2048x4096) uses 128 threads/CTA and fits up to 4
    // CTAs/SM (<=128 regs/thread), collapsing 128-CTA grids into 1 wave on GB10.
    static constexpr bool TRELLIS_WARPS4 = !SEGMENTED && Same<WB, NoWeight>::value && !S8 && !RECORDS
        && IsTrellisWeight<WA>::value && Shape::WARPS == 4 && RESIDENCY == 2 && BARRIER_LIMIT >= 4;
    // Narrow 2-warp Trellis GEMV (`WARPS == 2`, `KSPLIT == 2`, e.g. `stream_mix_down`
    // 272-CTA `PART_SUB=4` grid): 64 threads/CTA fits up to 6 CTAs/SM (12 warps/SM,
    // 168 regs/thread), turning 272 CTAs on 48 SMs (GB10) and 82 SMs (3090) into
    // 1 wave with 3x higher latency-hiding occupancy than `RESIDENCY == 2`.
    static constexpr bool TRELLIS_WARPS2 = Same<WB, NoWeight>::value && !S8 && !RECORDS
        && IsTrellisWeight<WA>::value && Shape::WARPS == 2 && RESIDENCY == 2 && BARRIER_LIMIT >= 6;
    // Narrow residual-free 8-warp Trellis GEMV (`el4p1`/`el4p2`/`el6 COARSE=1`,
    // `KStage <= 32 B`, e.g. `readout_project_rows` `COARSE=1`) fits 3 CTAs/SM
    // (24 warps/SM, <=85 regs/thread), raising in-flight bytes/SM to 24 KiB.
    static constexpr bool TRELLIS_WAVE3 = !SEGMENTED && Same<WB, NoWeight>::value && !S8 && !RECORDS
        && IsTrellisWeight<WA>::value && !TrellisHasResidual<WA>::value
        && (sizeof(TrellisGemvKStage<WA, WB, Shape::TPW>) <= 32ull)
        && Shape::WARPS == 8 && RESIDENCY == 2 && BARRIER_LIMIT >= 3;
    static constexpr u64 RAW_CAP =
        TRELLIS_WARPS2 ? 6 : (TRELLIS_WARPS4 ? 4 : ((ENTRIES_WAVE3 || TRELLIS_WAVE3) ? 3 : (u64)RESIDENCY));
    // Cap target residency by hardware SMEM admission by construction so
    // `__launch_bounds__` never demands more CTAs/SM than SMEM can hold.
    static constexpr u64 CAP = RAW_CAP < SMEM_LIMIT ? RAW_CAP : SMEM_LIMIT;
    __host__ __device__ static constexpr u64 wave() {
        const u64 per = (GRID + SEISMIC_MULTIPROCESSORS - 1) / SEISMIC_MULTIPROCESSORS;
        const u64 max_wave = (TRELLIS_WARPS2 ? 6ull : MOST) < SMEM_LIMIT ? (TRELLIS_WARPS2 ? 6ull : MOST) : SMEM_LIMIT;
        return per < 1 ? 1 : per > max_wave ? max_wave : per;
    }
    static constexpr int value =
        GRID == 0
            ? 0
            : (RECORDS ? (int)wave() : (wave() < CAP ? (int)wave() : (int)CAP));
};

// The launch bounds' minimum blocks per SM of a GEMV kernel of that launch.
template <class Shape, class WA, class WB, u64 GRID, int RESIDENCY, bool S8 = false, bool SEGMENTED = false,
          u64 CTA_SMEM = 0>
__host__ __device__ constexpr int gemv_min_blocks() {
    using R = GemvResidency<Shape, WA, WB, GRID, RESIDENCY, S8, SEGMENTED, CTA_SMEM>;
    return R::value > 1 ? R::value : 1;
}

// Run a GEMV warp over one segment of a launch of GRID blocks (0: not
// stated) whose streaming blocks share an SM up to RESIDENCY at a time (see
// `GemvResidency`): `group` is the segment-local tile group.
// When `FORCED_RES >= 0`, the caller (a segmented launch) supplies the single
// coherent residency shared by its launch bounds and every segment's barrier.
// `ready()` returns the activation source once the warp's first weight loads
// are issued (see `gemv_group`).
template <class Shape, u64 GRID = 0, int RESIDENCY = 1, int FORCED_RES = -1, u64 CTA_SMEM = 0, class Ready, class WA,
          class WB, class Epi, class Shared>
__device__ __forceinline__ void gemv_segment_ready(Shared &shared, const Ready &ready, u32 M, u64 kblocks, u64 group,
                                                   u64 rows, const WA &wa, const WB &wb, const Epi &epi) {
    constexpr bool S8 = IsS8Rows<decltype(ready())>::value;
    using R = GemvResidency<Shape, WA, WB, GRID, RESIDENCY, S8, (FORCED_RES >= 0), CTA_SMEM>;
    constexpr int BARRIER_RES = FORCED_RES >= 0 ? FORCED_RES : R::value;
    if constexpr (R::USES_BARRIER) {
        gemv_group<Shape::TPW, Shape::KSPLIT, Shape::NB, false, typename Shared::points, Shape::WARPS>(
            ready, M, kblocks, group * Shape::TPW, (rows + 15) / 16, rows, wa, wb, epi,
            shared.reduce[Shape::group()], GroupBarrier<Shape::GROUPS, BARRIER_RES>{Shape::group()}, Shape::part());
    } else {
        gemv_group<Shape::TPW, Shape::KSPLIT, Shape::NB, false, typename Shared::points, Shape::WARPS>(
            ready, M, kblocks, group * Shape::TPW, (rows + 15) / 16, rows, wa, wb, epi,
            shared.reduce[Shape::group()], NoBarrier<Shape::GROUPS>{}, Shape::part());
    }
}

template <class Shape, u64 GRID = 0, class Pro, class WA, class WB, class Epi, class Shared>
__device__ __forceinline__ void gemv_segment(Shared &shared, const Pro &pro, u32 M, u64 kblocks, u64 group,
                                             u64 rows, const WA &wa, const WB &wb, const Epi &epi) {
    gemv_segment_ready<Shape, GRID>(shared, [&] { return pro; }, M, kblocks, group, rows, wa, wb, epi);
}

// Ready callbacks of a programmatic dependent (SEISMIC_PROGRAMMATIC_DEPENDENCY):
// wait for the previous launch, let the next one start, and return the
// source: `after_dependency` for a source read in place,
// `source_after_dependency` for a `GemvSource`, `shared_row_after_dependency`
// for a one-row block's `shared_row` (block-collective).
template <class Pro> __device__ __forceinline__ auto after_dependency(const Pro &pro) {
    return [pro] {
        seismic_dependency_start();
        return pro;
    };
}

// ---------------------------------------------------------------------------
// GEMM (M > GEMV_ROWS).

// Block tile BM activation rows x 128 weight rows (8 tiles) x 64 codes, warps
// WM x WN; each warp owns (BM / WM) x (128 / WN). A pipeline stage holds one
// k-block: the activation rows (A at pitch 144, or s8 at pitch 80 followed by
// each row's two (d, d * sum q) groups, 16 B), and per weight stream the code
// chunks of the 8 tiles (`TILE`: the representation's CHUNKS 16 B chunks per
// tile). The 128 rows' coefficient records (`RECORD` bytes per row: the
// representation's SUPER_WORDS words, 16 B aligned) are staged once per
// superblock into one of two record buffers, with the stage of the
// superblock's first k-block (or of the share's first). Each warp decodes its
// own rows' coefficients of every k-block into its area (per row per stream
// its k-block's coefficients padded to 16 B: `COEF_AREA`).
// Whether a warp's decoded coefficients (`gemm_decode_coefficients`) hold
// each group's local multiplier: in the int8 GEMM (S8) of weights whose
// local codes multiply their codes (`packets::int8_local`).
template <class W, bool S8> __host__ __device__ constexpr bool staged_multiplier() {
    return S8 && packets::int8_local<W>() != 0;
}
// Words of each group's decoded coefficients: a scale, and its bias or its
// local multiplier.
template <class W, bool S8> __host__ __device__ constexpr int coefficient_words() {
    return W::BIAS || W::HAS_RESIDUAL || staged_multiplier<W, S8>() ? 2 : 1;
}

template <class W, bool DENSE = W::DENSE> struct IsDense16 {
    static constexpr bool value = false;
};
template <class W> struct IsDense16<W, true> {
    static constexpr bool value = W::WORDS == 1;
};
template <class W0, class W1, bool D0 = IsDense16<W0>::value, bool D1 = IsDense16<W1>::value>
struct SameDense16 {
    static constexpr bool value = false;
};
template <class W0, class W1> struct SameDense16<W0, W1, true, true> {
    static constexpr bool value = Same<typename W0::Elem, typename W1::Elem>::value;
};

// Two 16-bit dense weight matrices packed vertically into one contiguous row
// space `[0..w0.rows)` followed by `[w0.rows..w0.rows + w1.rows)`, so a small
// trailing segment (e.g. `stream_mix_down` `inject` of 4 rows) shares the
// previous segment's partial 128-row tile instead of launching a nearly empty
// block column.
template <class W0, class W1> struct ConcatDense16 {
    static_assert(SameDense16<W0, W1>::value,
                  "ConcatDense16 requires matching 16-bit dense weight types");
    static constexpr bool DENSE = true;
    static constexpr int WORDS = 1;
    static constexpr int GROUPS = 0;
    static constexpr int CHUNKS = 0;
    static constexpr int CHUNK_BYTES = 0;
    static constexpr int SUPER_WORDS = 0;
    static constexpr int GROUP = 0;
    static constexpr bool LOCAL = false;
    static constexpr bool BIAS = false;
    static constexpr bool HAS_RESIDUAL = false;
    using Elem = typename W0::Elem;
    template <class Operand> __device__ static __forceinline__ void decode_staged(u32 (&r)[4]) {
        W0::template decode_staged<Operand>(r);
    }
    W0 w0;
    W1 w1;
    u64 rows0;
    u64 rows;
};
template <class W> struct IsConcatDense16 {
    static constexpr bool value = false;
};
template <class W0, class W1> struct IsConcatDense16<ConcatDense16<W0, W1>> {
    static constexpr bool value = true;
};

template <int BM_, int WM_, int WN_, int STAGES_, bool ORDERED_ = false, int ROTATE_ = 1, int SPAN_ = 1,
          int DENSE_MODE_ = 0>
struct GemmShape {
    static constexpr int BM = BM_;
    static constexpr int WM = WM_;
    static constexpr int WN = WN_;
    static constexpr int STAGES = STAGES_;
    static constexpr bool ORDERED = ORDERED_;
    static constexpr int DENSE_MODE = DENSE_MODE_;
    static constexpr int WARPS = WM * WN;
    static constexpr int THREADS = 32 * WARPS;
    // A stage's copies are issued by LOADERS threads, a set of WARPS / ROTATE
    // warps that rotates with the k-block (`gemm_segment`).
    static constexpr int ROTATE = ROTATE_;
    static constexpr int LOADERS = THREADS / ROTATE;
    static_assert(WARPS % ROTATE == 0 && BM * 8 % LOADERS == 0, "loader sets of whole warps and chunks");
    // K-blocks staged together (`gemm_segment`): a span's consecutive stages
    // are issued at once, its weight copies interleaved so that one warp copy
    // covers a row's codes of all SPAN k-blocks.
    static constexpr int SPAN = SPAN_;
    static_assert(SPAN == 1 || (ROTATE == 1 && STAGES % SPAN == 0 && STAGES / SPAN >= 2),
                  "a spanned pipeline rotates whole spans through at least two span slots");
    static constexpr int MI = BM / WM / 16; // m16 tiles per warp
    static constexpr int NJ = 8 / WN;       // weight tiles per warp
    static_assert(MI * 16 * WM == BM && NJ * WN == 8, "warp tiling covers the block tile");
    static_assert(STAGES >= 2 && STAGES <= 5, "a record buffer is reloaded only after its superblock's k-blocks");
    template <bool S8, bool FP4 = false, bool MXFP8 = false, bool SWIZZLE_A = false>
    static constexpr int A_PITCH = S8 ? 80 : (FP4 ? 48 : (MXFP8 ? 64 : (SWIZZLE_A ? 128 : 144)));
    // Activation bytes per row per stage (s8 rows carry their groups; FP4 rows
    // pack 32 code bytes + 4 scale bytes into 48 bytes; MXFP8 rows stage 64
    // XOR-swizzled code bytes for bank-conflict-free ldmatrix.x4, with their
    // block scales batched into double-buffered `A_SCALE_BYTES`; STAGE_DENSE uses
    // 128-byte XOR-swizzled rows matching B).
    template <bool S8, bool FP4 = false, bool MXFP8 = false, bool SWIZZLE_A = false>
    static constexpr int A_ROW = S8 ? 96 : (FP4 ? 48 : (MXFP8 ? 64 : (SWIZZLE_A ? 128 : 144)));
    template <bool MXFP8_SCALES = false>
    static constexpr int A_SCALE_BYTES = MXFP8_SCALES ? 2 * BM * 16 : 0;
    template <class W> static constexpr int TILE = W::CHUNKS * W::CHUNK_BYTES;
    template <class W> static constexpr int RECORD = (W::SUPER_WORDS * 4 + 7) / 8 * 8;
    // A warp's coefficient area per stream: its NJ * 16 rows' k-block
    // coefficients (`coefficient_words` a group), each row's padded to whole
    // 16 B, the larger of WA's and WB's. COEF_WARP is 16 B a row.
    static constexpr int COEF_WARP = NJ * 16 * 16;
    template <class W, bool S8, bool BLOCK_SCALED = false>
    static constexpr int COEF_ROW =
        (W::DENSE || Same<W, NoWeight>::value || BLOCK_SCALED || (!S8 && direct_operand_scale<W>()))
            ? 0
            : (W::GROUPS * coefficient_words<W, S8>() * 4 + 15) / 16 * 16;
    template <class WA, class WB, bool S8, bool BLOCK_SCALED = false>
    static constexpr int COEF_AREA =
        NJ * 16 *
        (COEF_ROW<WA, S8, BLOCK_SCALED> > COEF_ROW<WB, S8, BLOCK_SCALED> ? COEF_ROW<WA, S8, BLOCK_SCALED>
                                                                         : COEF_ROW<WB, S8, BLOCK_SCALED>);
    // Single-stream 16-bit dense weights (`WA::DENSE && WA::WORDS == 1`) stage
    // their 128 x 64 k-block cooperatively in SMEM at 128-byte XOR-swizzled
    // pitch (bank-conflict-free for both `cp.async.16` and `ldmatrix.x4`,
    // saving 2 KiB/tile vs 144-byte padding).
    static constexpr int DENSE_PITCH = 128;
    template <class WA, class WB, bool S8>
    static constexpr bool STAGE_DENSE = !S8 && Same<WB, NoWeight>::value && IsDense16<WA>::value;
    template <class WA, class WB, bool S8, bool FP4 = false, bool MXFP8 = false>
    static constexpr int STAGE_BYTES =
        BM * A_ROW<S8, FP4, MXFP8, STAGE_DENSE<WA, WB, S8>> +
        (STAGE_DENSE<WA, WB, S8> ? 128 * DENSE_PITCH : 8 * (TILE<WA> + TILE<WB>));
    // One record buffer: both streams' 128 rows.
    template <class WA, class WB> static constexpr int RECORDS = 128 * (RECORD<WA> + RECORD<WB>);
    template <class WA, class WB, bool S8, bool FP4 = false, bool MXFP8 = false>
    static constexpr int LAYOUT_BYTES =
        STAGES * STAGE_BYTES<WA, WB, S8, FP4, MXFP8> + 2 * RECORDS<WA, WB> + A_SCALE_BYTES<MXFP8> +
        (Same<WB, NoWeight>::value ? 1 : 2) * WARPS * COEF_AREA<WA, WB, S8, FP4 || MXFP8>;
    // Shared bytes (the declared `shared_bytes` of a GEMM launch), a bound on
    // every representation's layout:
    //   STAGES * (BM * 144 + STREAMS * 10240) + STREAMS * WARPS * NJ * 256
    // (or `128 * DENSE_PITCH = 18432` per stage for single-stream 16-bit dense
    // weights, whose `COEF_AREA` is 0).
    template <int STREAMS>
    static constexpr int SHARED_BYTES =
        STAGES * (BM * 144 + (STREAMS == 1 ? 18432 : STREAMS * 10240)) + STREAMS * WARPS * COEF_WARP;
};

// The block column and row band of a GEMM block over a grid of block columns
// (x) by row bands (y). An ordered shape walks the blocks in groups of BANDS
// row bands: within a group, consecutive blocks take the group's bands of one
// block column in turn, so the co-resident blocks of a column share its weight
// tiles (fetched once from memory per group) while the group's activation rows
// stay in L2. Unordered shapes take (x, y) as they are. Measured on GB10 (4B
// expand and output at 512 and 2048 rows): the column-major walk cuts the q8
// expand's time by 40% at 512 rows (its weights exceed L2), and 4 bands per
// group keep the output's activation rows (K = 9216) in L2 at 2048 rows,
// where 16 bands lose a quarter of its rate.
// Group bands per L2-locality block group: 4 bands at BM = 128 (or 8 bands at
// BM = 64) so each column group spans 512 activation rows in L2 before moving to
// the next weight block column.
constexpr u64 BANDS = 4;
template <class Shape> __host__ __device__ constexpr u64 gemm_group_bands() {
    return Shape::BM < 128 ? (512u / (u64)Shape::BM) : BANDS;
}
template <class Shape> __device__ __forceinline__ u64 gemm_column() {
    if constexpr (!Shape::ORDERED)
        return blockIdx.x;
    constexpr u64 GROUP_BANDS = gemm_group_bands<Shape>();
    const u64 linear = blockIdx.x + (u64)gridDim.x * blockIdx.y;
    const u64 group = linear / ((u64)gridDim.x * GROUP_BANDS);
    const u64 bands = min((u64)gridDim.y - group * GROUP_BANDS, GROUP_BANDS);
    return (linear - group * gridDim.x * GROUP_BANDS) / bands;
}
template <class Shape> __device__ __forceinline__ u64 gemm_band() {
    if constexpr (!Shape::ORDERED)
        return blockIdx.y;
    constexpr u64 GROUP_BANDS = gemm_group_bands<Shape>();
    const u64 linear = blockIdx.x + (u64)gridDim.x * blockIdx.y;
    const u64 group = linear / ((u64)gridDim.x * GROUP_BANDS);
    const u64 bands = min((u64)gridDim.y - group * GROUP_BANDS, GROUP_BANDS);
    return group * GROUP_BANDS + (linear - group * gridDim.x * GROUP_BANDS) % bands;
}

// The GEMM row bands of the K1 entries (declared as their `_gemm_small` and
// `_gemm` launches). Each warp owns one weight tile of the block tile and all
// its activation rows (one warp row: measured faster than two at every row
// count, most at 512 rows; sixteen warps in two warp rows measured slower
// too). Shared bytes: small 3 * (64 * 144 + STREAMS * 10240) + STREAMS *
// 2048, large 2 * (128 * 144 + STREAMS * 10240) + STREAMS * 2048.
//
// The large band's loader rotation is its launches' tuning parameter ROTATE
// (1, 2 or 4 loader sets). Measured on GB10 (4B expand and output, 512 and
// 2048 rows): the q5k, q6k and q8 expands and every output want 2 sets (up
// to +10%), the q4k expand 4 or 1, the mxfp4 expand 1 (2 lose a fifth). A
// third stage, a producer warp (nine warps leave 168 registers: the
// multiplying warps spill) and bulk (TMA) copies of the 128-byte activation
// rows all measured slower.
constexpr u32 SMALL_GEMM_ROWS = 64;
using SmallGemm = GemmShape<64, 1, 8, 3, true>;
template <unsigned ROTATE, unsigned BLOCKS = 0>
using LargeGemm = GemmShape<128, 1, 8, 2, true, ROTATE, 1, (int)BLOCKS>;
template <bool COND, class T, class F> struct SelectType {
    using type = F;
};
template <class T, class F> struct SelectType<true, T, F> {
    using type = T;
};
// Strip `DENSE_MODE` unless the launch's grid.y was sized for BM = 64.
template <class Shape, bool ENABLE_DENSE64>
using DenseModeShape = GemmShape<Shape::BM, Shape::WM, Shape::WN, Shape::STAGES, Shape::ORDERED,
                                 Shape::ROTATE, Shape::SPAN, ENABLE_DENSE64 ? Shape::DENSE_MODE : 0>;
// Single authoritative physical GEMM tile schedule for a dispatched weight pair
// and operand policy: resolves cooperative dense 2x4 warp retiling (including
// BM = 64 under DENSE_MODE == 2), FP4 stages, and MXFP8 stages, and zeroes
// DENSE_MODE afterward so repeated resolution is idempotent and callers of
// gemm_column/gemm_band/zero_segment share one CTA height and group-band count.
template <class Shape, class WA, class WB, bool S8, class Operands> struct GemmActiveShapeHelper {
    static constexpr bool RETILE_DENSE = Shape::template STAGE_DENSE<WA, WB, S8> && Shape::WARPS == 8 && Shape::BM >= 32;
    static constexpr int DENSE_BM = (RETILE_DENSE && Shape::DENSE_MODE == 2) ? 64 : Shape::BM;
    static constexpr int DENSE_STAGES =
        (DENSE_BM >= 128 && Shape::DENSE_MODE == 1 && SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP >= 98304)
            ? 3
            : Shape::STAGES;
    static constexpr bool RETILE_FP4 = !S8 && Operands::FP4 && Shape::WARPS == 8 && Shape::SPAN == 1;
    static constexpr bool RETILE_MXFP8 = !S8 && Operands::MXFP8 && Shape::WARPS == 8 && Shape::SPAN == 1;
    static constexpr bool PAIRED_STREAMS = !Same<WB, NoWeight>::value;
    static constexpr int FP4_STAGES = Shape::BM >= 128 ? 4 : 3;
    static constexpr int FP4_SPAN = Shape::BM >= 128 ? 2 : 1;
    static constexpr int MXFP8_STAGES = (Shape::BM >= 128 && PAIRED_STREAMS) ? 3 : Shape::STAGES;
    using type = typename SelectType<
        RETILE_DENSE,
        GemmShape<DENSE_BM, 2, 4, DENSE_STAGES, Shape::ORDERED, Shape::ROTATE, Shape::SPAN>,
        typename SelectType<
            RETILE_FP4,
            GemmShape<Shape::BM, Shape::WM, Shape::WN, FP4_STAGES, Shape::ORDERED, 1, FP4_SPAN>,
            typename SelectType<
                RETILE_MXFP8,
                GemmShape<Shape::BM, Shape::WM, Shape::WN, MXFP8_STAGES, Shape::ORDERED, 1, 1>,
                Shape>::type>::type>::type;
};
template <class Shape, class WA, class WB, bool S8, class Operands>
using GemmActiveShape = typename GemmActiveShapeHelper<Shape, WA, WB, S8, Operands>::type;
// Entries with few output columns split their GEMM over K into SPLIT shares
// up to SPLIT_ROWS rows (the declarations' grid z `1 + min(1, 128 / rows)`,
// partials scratch and finalize launch): their block columns alone leave most
// of the device idle there.
constexpr u32 SPLIT_ROWS = 128;
constexpr u32 SPLIT = 2;

// The raw fragments of weight tile `tile`, k-block `kblock` for the lane: from
// the stage's staged chunks, or for dense weights (nothing staged) from
// global memory. For contiguous 16-bit dense weights (W::WORDS == 1), each
// 4-lane quad loads two coalesced 64-byte runs (four 16-byte uint4 loads per
// lane across both row halves) and transposes them in-warp with shfl_xor,
// replacing 16 strided 4-byte loads (50% sector utilization) with 4 full-sector
// loads.
template <bool ENTRIES = false, class W, class Carry>
__device__ __forceinline__ typename W::Raw gemm_raw(const W &w, const u8 *staged_tile, const u8 *records,
                                                    int record_stride, u32 row0, u64 tile, u64 tiles, u64 kblock,
                                                    bool use_prev_carry, Carry &prev_carry, u32 lane, int half = -1) {
    if constexpr (W::DENSE) {
        if constexpr (W::WORDS == 1) {
            if (w.col_stride == 1) {
                const u32 g = lane / 4;
                const u32 t = lane % 4;
                typename W::Raw raw;
                auto transpose4 = [t](uint4 v, u32 &r0, u32 &r1, u32 &r2, u32 &r3) {
                    u32 a0 = v.x, a1 = v.y, a2 = v.z, a3 = v.w;
                    const u32 b0 = seismic_shfl_xor_u32((t & 1u) ? a0 : a1, 1);
                    const u32 b1 = seismic_shfl_xor_u32((t & 1u) ? a2 : a3, 1);
                    if (t & 1u) {
                        a0 = b0;
                        a2 = b1;
                    } else {
                        a1 = b0;
                        a3 = b1;
                    }
                    const u32 c0 = seismic_shfl_xor_u32((t & 2u) ? a0 : a2, 2);
                    const u32 c1 = seismic_shfl_xor_u32((t & 2u) ? a1 : a3, 2);
                    if (t & 2u) {
                        a0 = c0;
                        a1 = c1;
                    } else {
                        a2 = c0;
                        a3 = c1;
                    }
                    r0 = a0;
                    r1 = a1;
                    r2 = a2;
                    r3 = a3;
                };
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const u64 row = tile * 16 + g + 8 * half;
                    const bool valid = row < w.rows;
                    const u8 *line = w.base + (valid ? row : 0) * w.stride * 2 + kblock * 128;
                    const uint4 lo = valid ? seismic_ld_nc_v4(line + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 hi = valid ? seismic_ld_nc_v4(line + 64 + 16 * t) : make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (ENTRIES) {
                        raw.w[0][half][0] = lo.x;
                        raw.w[0][half + 2][0] = lo.y;
                        raw.w[1][half][0] = lo.z;
                        raw.w[1][half + 2][0] = lo.w;
                        raw.w[2][half][0] = hi.x;
                        raw.w[2][half + 2][0] = hi.y;
                        raw.w[3][half][0] = hi.z;
                        raw.w[3][half + 2][0] = hi.w;
                    } else {
                        transpose4(lo, raw.w[0][half][0], raw.w[0][half + 2][0], raw.w[1][half][0], raw.w[1][half + 2][0]);
                        transpose4(hi, raw.w[2][half][0], raw.w[2][half + 2][0], raw.w[3][half][0], raw.w[3][half + 2][0]);
                    }
                }
                return raw;
            } else if constexpr (ENTRIES) {
                const u32 g = lane / 4;
                const u32 t = lane % 4;
                typename W::Raw raw;
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const u64 row = tile * 16 + g + 8 * half;
                    const bool valid = row < w.rows;
                    const u8 *line = w.base + (valid ? row : 0) * w.stride * 2;
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const u64 k0 = kblock * 64 + 32 * h + 8 * t;
#pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const u32 low = valid ? *reinterpret_cast<const u16 *>(line + (k0 + 2 * p) * w.col_stride * 2) : 0u;
                            const u32 high = valid ? *reinterpret_cast<const u16 *>(line + (k0 + 2 * p + 1) * w.col_stride * 2) : 0u;
                            raw.w[2 * h + p / 2][half + 2 * (p % 2)][0] = low | (high << 16);
                        }
                    }
                }
                return raw;
            }
        }
        return w.fetch(tile, kblock, lane);
    } else {
        if constexpr (W::TRELLIS_SHARED)
            return tile < tiles ? w.template from_shared_trellis<ENTRIES>(staged_tile, records, record_stride, row0,
                                                                          tile, kblock, use_prev_carry, prev_carry,
                                                                          lane, half)
                                : typename W::Raw{};
        else
            return w.from_shared(staged_tile, lane);
    }
}

__device__ __forceinline__ void cp_async_4_zfill(void *shared, const void *global, u32 source_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;" ::"r"(seismic_shared_address(shared)), "l"(global),
                 "r"(source_bytes)
                 : "memory");
}
__device__ __forceinline__ void cp_async_8_zfill(void *shared, const void *global, u32 source_bytes) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;" ::"r"(seismic_shared_address(shared)), "l"(global),
                 "r"(source_bytes)
                 : "memory");
}
// One staged chunk of CHUNK bytes (`W::CHUNK_BYTES`), zero when not `valid`.
template <int CHUNK> __device__ __forceinline__ void cp_async_chunk(u8 *shared, const u8 *global, bool valid) {
    static_assert(CHUNK == 16 || CHUNK == 8, "a staged chunk is 16 or 8 bytes");
    if constexpr (CHUNK == 16)
        seismic_cp_async_16_zfill(shared, global, valid ? 16u : 0u);
    else
        cp_async_8_zfill(shared, global, valid ? 8u : 0u);
}

// One loader thread's copies of one weight stream into a GEMM's stages and
// record buffers: the code chunks of SPAN consecutive k-blocks of tiles
// [tile0, tile0 + 8) (STAGE bytes apart, TILE bytes a tile) and the records
// (RECORD bytes a row) of a superblock of their 128 rows, chunk and word
// c = first, first + STRIDE, ... Computes tile addresses from `tile0` /
// `tiles` on demand instead of holding per-chunk 64-bit base pointers and
// valid flags across the k-block loop, freeing 6–12+ registers per stream.
template <class W, int STRIDE, int SPAN, int TILE, int RECORD, int STAGE> struct GemmStreamLoader {
    static constexpr int CHUNK = W::CHUNK_BYTES;
    static constexpr int POS_CODES = 8 * W::CHUNKS;
    static constexpr int CODES = SPAN * POS_CODES;
    static constexpr int WORDS = 128 * W::SUPER_WORDS;
    static constexpr int NP = (POS_CODES + STRIDE - 1) / STRIDE;
    static constexpr int NW = (WORDS + STRIDE - 1) / STRIDE;
    u32 first;

    __device__ __forceinline__ GemmStreamLoader(u32 first_) : first(first_) {}
    // The code chunks of k-blocks [kblock, kblock + count) (count <= SPAN).
    __device__ __forceinline__ void codes(const W &w, u64 tile0, u64 tiles, u8 *stages, u64 kblock, u64 count) const {
        if constexpr (CODES > 0) {
#pragma unroll
            for (int d = 0; d < SPAN; ++d) {
                if ((u64)d >= count)
                    break;
                u8 *dst_stage = stages + d * STAGE;
#pragma unroll
                for (int p = 0; p < NP; ++p) {
                    const u32 pos = first + p * STRIDE;
                    if (pos >= (u32)POS_CODES)
                        continue;
                    const u32 j = pos / W::CHUNKS;
                    const u32 q = pos % W::CHUNKS;
                    const u64 tile = tile0 + j;
                    const bool valid = tile < tiles;
                    cp_async_chunk<CHUNK>(dst_stage + j * TILE + q * CHUNK,
                                          w.chunk_source(valid ? tile : 0, kblock + d, q), valid);
                }
            }
        }
    }
    // The records of superblock `superblock` into `records`.
    __device__ __forceinline__ void records(const W &w, u64 tile0, u64 tiles, u8 *records, u64 superblock,
                                            u64 ktotal) const {
        if constexpr (WORDS > 0) {
#pragma unroll
            for (int i = 0; i < NW; ++i) {
                const u32 c = first + i * STRIDE;
                if (c >= (u32)WORDS)
                    continue;
                const u32 row = c / W::SUPER_WORDS;
                const int word = c % W::SUPER_WORDS;
                const u64 tile = tile0 + row / 16;
                const bool tile_ok = tile < tiles;
                const bool valid = tile_ok && 4 * superblock + W::word_kblock(word) < ktotal;
                W tile_w = w;
                tile_w.base = tile_ok ? w.tile_base(tile) : w.base;
                const u8 *src_p = tile_w.super_word(valid ? row % 16 : 0, valid ? superblock : 0, valid ? word : 0);
                cp_async_4_zfill(records + row * RECORD + word * 4, src_p, valid ? 4u : 0u);
            }
        }
    }
};

// The warp's decoded coefficients of k-block `kblock`: its NJ tiles' rows
// (block-tile rows first..first + NJ * 16) from their records (the record
// buffer of the k-block's superblock), area[row * GROUPS + group] as F32
// (scale, -bias), the bias absent when the representation has none; for the
// int8 GEMM (S8) of weights whose local codes multiply their codes
// (`packets::int8_local`), (factor, local multiplier) instead.
template <class W, int NJ, int RECORD, int TILE, bool S8>
__device__ __forceinline__ void gemm_decode_coefficients(const W &w, const u8 *records, const u8 *codes, u32 first,
                                                         u64 kblock, float *area) {
    if constexpr (W::DENSE || (!S8 && direct_operand_scale<W>()))
        return;
    constexpr bool LOCAL = staged_multiplier<W, S8>();
    constexpr int ITEMS = NJ * 16 * W::GROUPS;
    constexpr int WORDS = coefficient_words<W, S8>();
    for (int item = threadIdx.x % 32; item < ITEMS; item += 32) {
        const u32 row = item / W::GROUPS;
        const u32 *words = reinterpret_cast<const u32 *>(records + (first + row) * RECORD);
        if constexpr (LOCAL) {
            float factor;
            u32 multiplier;
            W::staged_local(words, (first + row) % 16, kblock, item % W::GROUPS, factor, multiplier);
            area[item * WORDS] = factor;
            area[item * WORDS + 1] = __uint_as_float(multiplier);
        } else {
            float scale, bias;
            w.staged_coefficient(words, codes + (first + row) / 16 * TILE, (first + row) % 16, kblock,
                                 item % W::GROUPS, scale, bias);
            area[item * WORDS] = scale;
            if constexpr (W::BIAS)
                area[item * WORDS + 1] = -bias;
            else if constexpr (W::HAS_RESIDUAL)
                area[item * WORDS + 1] = bias;
        }
    }
    __syncwarp();
}

// (scale, -bias) of (row, group) in a warp's decoded area; in the int8
// GEMM's (S8) of weights whose local codes multiply their codes, (factor, 0).
template <class W, bool S8 = false>
__device__ __forceinline__ float2 gemm_coefficient(const float *area, u32 row, int group) {
    if constexpr (W::BIAS || W::HAS_RESIDUAL)
        return reinterpret_cast<const float2 *>(area)[row * W::GROUPS + group];
    else if constexpr (staged_multiplier<W, S8>())
        return make_float2(reinterpret_cast<const float2 *>(area)[row * W::GROUPS + group].x, 0.0f);
    else
        return make_float2(area[row * W::GROUPS + group], 0.0f);
}
// The local multiplier of (row, group) in the int8 GEMM's decoded area of
// weights whose local codes multiply their codes (`packets::s8_times`).
template <class W> __device__ __forceinline__ u32 gemm_multiplier(const float *area, u32 row, int group) {
    return __float_as_uint(reinterpret_cast<const float2 *>(area)[row * W::GROUPS + group].y);
}

// The A pair of two codes (an exact A pair, as `decode` forms it) of one row:
// round_A(code * scale - bias) per half, from F32 arithmetic.
template <class Operand = Op>
__device__ __forceinline__ u32 dequantize_pair(u32 codes, float2 coefficient) {
    const float2 pair = Operand::unpack(codes);
    return Operand::pack(seismic_fma_rn(pair.x, coefficient.x, coefficient.y),
                    seismic_fma_rn(pair.y, coefficient.x, coefficient.y));
}

// Epilogue of columns n and n + 1 (n even, n + 1 < rows): the epilogue's
// `pair` when it has one, else two element calls.
template <class Epi>
__device__ __forceinline__ auto epilogue_pair(const Epi &epi, u32 m, u64 n, float a0, float a1, float b0, float b1,
                                              int) -> decltype(epi.pair(m, n, a0, a1, b0, b1), void()) {
    epi.pair(m, n, a0, a1, b0, b1);
}
template <class Epi>
__device__ __forceinline__ void epilogue_pair(const Epi &epi, u32 m, u64 n, float a0, float a1, float b0, float b1,
                                              long) {
    epi(m, n, a0, b0);
    epi(m, n + 1, a1, b1);
}

// Scale reference for a weight's second-level scale (`.scale` and/or `.row_scale`):
// `PER_ROW == false` carries one F32 scalar per tensor/expert; `PER_ROW == true`
// carries a device F32 row-scale slice `[N]` (already fused with any `.scale` at
// load time) indexed by output column `n`.
template <bool PER_ROW> struct ScaleRef;
template <> struct ScaleRef<false> {
    float value;
    __device__ __forceinline__ float at(u64) const { return value; }
};
template <> struct ScaleRef<true> {
    const float *ptr;
    u64 stride;
    __device__ __forceinline__ float at(u64 n) const { return ptr[n * stride]; }
};

// A weight's second-level scale (`.scale` and/or `.row_scale`) on the F32
// accumulator, before the wrapped epilogue: `first` scales the projection (a
// paired epilogue's first stream), `second` the second stream. Entries wrap
// their epilogue only when a scale port is present (`scaling`), so an unscaled
// entry compiles as before.
template <class Epi, bool FIRST_ROW = false, bool SECOND_ROW = false> struct Scaled {
    Epi epi;
    ScaleRef<FIRST_ROW> first;
    ScaleRef<SECOND_ROW> second;
    __device__ __forceinline__ void operator()(u32 m, u64 n, float a, float b) const {
        epi(m, n, a * first.at(n), b * second.at(n));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float a0, float a1, float b0, float b1) const {
        epilogue_pair(epi, m, n, a0 * first.at(n), a1 * first.at(n + 1), b0 * second.at(n), b1 * second.at(n + 1), 0);
    }
};

template <bool SCALED, bool FIRST_ROW = false, bool SECOND_ROW = false> struct scaling;
template <bool FIRST_ROW, bool SECOND_ROW> struct scaling<false, FIRST_ROW, SECOND_ROW> {
    template <class Epi> using type = Epi;
    template <class Epi> __device__ __forceinline__ static Epi wrap(const Epi &epi, float, float) { return epi; }
    template <class Epi>
    __device__ __forceinline__ static Epi wrap(const Epi &epi, ScaleRef<FIRST_ROW>, ScaleRef<SECOND_ROW>) {
        return epi;
    }
};
template <bool FIRST_ROW, bool SECOND_ROW> struct scaling<true, FIRST_ROW, SECOND_ROW> {
    template <class Epi> using type = Scaled<Epi, FIRST_ROW, SECOND_ROW>;
    template <class Epi>
    __device__ __forceinline__ static Scaled<Epi, false, false> wrap(const Epi &epi, float first, float second) {
        return Scaled<Epi, false, false>{epi, ScaleRef<false>{first}, ScaleRef<false>{second}};
    }
    template <class Epi>
    __device__ __forceinline__ static Scaled<Epi, FIRST_ROW, SECOND_ROW> wrap(const Epi &epi,
                                                                              ScaleRef<FIRST_ROW> first,
                                                                              ScaleRef<SECOND_ROW> second) {
        return Scaled<Epi, FIRST_ROW, SECOND_ROW>{epi, first, second};
    }
};

// A scale port's value at `index` along its expert axis (0 for a
// per-tensor port; `stride` that axis' stride), or 1 for an absent port
// (static `extent` 0: the port is never read).
__device__ __forceinline__ float scale_factor(const u8 *scale, u64 extent, u64 stride, u64 index) {
    return extent == 0 ? 1.0f : reinterpret_cast<const float *>(scale)[index * stride];
}

// A 2D routed scale port `[S, R]` at expert `index`: per-row slice when
// `PER_ROW` (`R > 1`), else per-expert scalar (or 1 when `extent == 0`).
template <bool PER_ROW>
__device__ __forceinline__ ScaleRef<PER_ROW> scale_ref(const u8 *scale, u64 extent, u64 stride0, u64 index,
                                                       u64 stride1) {
    if constexpr (PER_ROW)
        return ScaleRef<true>{reinterpret_cast<const float *>(scale) + index * stride0, stride1};
    else
        return ScaleRef<false>{extent == 0 ? 1.0f : reinterpret_cast<const float *>(scale)[index * stride0]};
}

// A 1D dense scale port `[WS]` starting at row `first`: per-row slice when
// `PER_ROW` (`WS > 1`), else per-tensor scalar (or 1 when `extent == 0`).
template <bool PER_ROW>
__device__ __forceinline__ ScaleRef<PER_ROW> dense_scale_ref(const u8 *scale, u64 extent, u64 stride0, u64 first = 0) {
    if constexpr (PER_ROW)
        return ScaleRef<true>{reinterpret_cast<const float *>(scale) + first * stride0, stride0};
    else
        return ScaleRef<false>{extent == 0 ? 1.0f : reinterpret_cast<const float *>(scale)[0]};
}

template <bool C, class T = void> struct EnableIf {};
template <class T> struct EnableIf<true, T> { using type = T; };

template <class T> struct StripConst { using type = T; };
template <class T> struct StripConst<const T> { using type = T; };

// Epilogue trait for 16-bit row-wise output epilogues eligible for
// SMEM-coalesced 128-bit global stores (`gemm_publish_coalesced`).
template <class Epi, class = void> struct CoalescedEpiImpl {
    static constexpr bool SUPPORTED = false;
};
template <class Epi> struct CoalescedEpi : CoalescedEpiImpl<typename StripConst<Epi>::type> {};
template <class Epi, class = void> struct HasEvalCoalesced {
    static constexpr bool value = false;
};
template <class Epi>
struct HasEvalCoalesced<Epi, decltype(void(static_cast<const Epi *>(nullptr)->eval_coalesced(0ull, 0.0f, 0.0f)))> {
    static constexpr bool value = true;
};

template <class Epi, class = void> struct CoalescedF32RowEpi {
    static constexpr bool SUPPORTED = false;
};
template <class Epi>
struct CoalescedF32RowEpi<Epi, decltype(void(static_cast<typename Epi::CoalescedF32Stage *>(nullptr)))> {
    static constexpr bool SUPPORTED = true;
};

template <class Epi, class = void> struct CoalescedRowEpi {
    static constexpr bool SUPPORTED = false;
};
template <class Epi>
struct CoalescedRowEpi<Epi, decltype(void(sizeof(typename Epi::CoalescedStageElement)))> {
    using E = typename Epi::CoalescedStageElement;
    static constexpr bool SUPPORTED = (E::bytes == 2);
    __device__ static __forceinline__ float eval(const Epi &epi, u64 n, float a, float b) {
        if constexpr (HasEvalCoalesced<Epi>::value)
            return epi.eval_coalesced(n, a, b);
        else
            return a;
    }
};

// Fused SMEM-coalesced S8 quantization epilogue (`CoalescedRowEpi`): stages
// the inner epilogue's exact 16-bit rounded output (`Glu`/`Activated`/scaled)
// into the shared `BM x 128` XOR-swizzled SMEM tile, then quantizes each
// 32-code (or 64-code when GROUP64) group directly into `codes` + `groups`,
// bit-identical to `expand -> product -> stage_row_s8_warp` with zero
// intermediate BF16 global memory traffic and no separate quantize launch.
template <class E, bool ENTRIES, bool GROUP64, class InnerEpi> struct FusedS8Epi {
    using CoalescedStageElement = E;
    InnerEpi inner;
    u8 *codes;
    float2 *groups;
    u64 row_base;
    u64 width;
    __device__ __forceinline__ float eval_coalesced(u64 n, float a, float b) const {
        return CoalescedEpi<InnerEpi>::eval(inner, n, a, b);
    }
    template <int BM, int THREADS>
    __device__ __forceinline__ void drain_coalesced(const u8 *s_out, u64 m0, u64 n0, u32 block_live_rows,
                                                    u32 live_cols) const {
        static_assert(THREADS % 4 == 0, "FusedS8Epi requires a multiple of 4 threads (4 groups per 128-col row)");
        constexpr u32 ROWS_PER_STEP = THREADS / 4;
        const u32 g_in_row = threadIdx.x & 3u;
        const u32 local_m0 = threadIdx.x >> 2;
        const u32 col_base = g_in_row * 32u;
        const u32 col_chunk0 = g_in_row * 4u;
#pragma unroll 1
        for (u32 local_m = local_m0; local_m < (u32)BM; local_m += ROWS_PER_STEP) {
            const bool active = local_m < block_live_rows && col_base < live_cols;
            const u32 row_swiz = local_m & 7u;
            const u8 *row_smem = s_out + local_m * 256u;
            // Pass 1: compute group amax directly from SMEM (zero values[32] register array).
            float maximum = 0.0f;
            if (active) {
#pragma unroll
                for (u32 c = 0; c < 4u; ++c) {
                    const u32 swiz_chunk = (col_chunk0 + c) ^ row_swiz;
                    const uint4 raw = *reinterpret_cast<const uint4 *>(row_smem + swiz_chunk * 16u);
                    const element::Stored<E> src = element::stored<E>(reinterpret_cast<const u8 *>(&raw));
#pragma unroll
                    for (u32 j = 0; j < 8u; ++j)
                        maximum = packets::peak_with(maximum, src.at(j));
                }
            }
            if constexpr (GROUP64)
                maximum = packets::peak_with(maximum, __shfl_xor_sync(0xffffffffu, maximum, 1));
            const float d = packets::int8_scale_of(maximum);
            // Pass 2: quantize and store 16 bytes (1 uint4) at a time directly from SMEM.
            int total = 0;
            if (active) {
                const u64 global_row = row_base + m0 + local_m;
                uint4 *out = reinterpret_cast<uint4 *>(codes + global_row * width + n0 + col_base);
#pragma unroll
                for (u32 half = 0; half < 2u; ++half) {
                    u32 words[4];
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        u32 word = 0u;
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const int off = s8_real_offset<ENTRIES>(static_cast<int>(half * 16u) + 4 * w + b);
                            const u32 swiz_chunk = (col_chunk0 + static_cast<u32>(off >> 3)) ^ row_swiz;
                            const u16 bits =
                                *reinterpret_cast<const u16 *>(row_smem + swiz_chunk * 16u + (off & 7) * 2);
                            const float v = element::stored<E>(reinterpret_cast<const u8 *>(&bits)).at(0);
                            const int code = packets::int8_code_of(v, d);
                            total += code;
                            word |= ((u32)code & 0xFFu) << (8 * b);
                        }
                        words[w] = word;
                    }
                    out[half] = make_uint4(words[0], words[1], words[2], words[3]);
                }
            }
            if (active) {
                const u64 global_row = row_base + m0 + local_m;
                groups[global_row * (width / 32ull) + (n0 / 32ull) + g_in_row] =
                    make_float2(d, d * static_cast<float>(total));
            }
        }
    }
};
template <class Epi>
struct CoalescedEpiImpl<Epi, decltype(void(sizeof(typename Epi::TargetElement)))> {
    using E = typename Epi::TargetElement;
    static constexpr bool SUPPORTED = (E::bytes == 2);
    __device__ static __forceinline__ bool is_aligned16(const Epi &epi) { return epi.is_aligned16(); }
    __device__ static __forceinline__ float eval(const Epi &epi, u64, float a, float b) { return epi.eval(a, b); }
    __device__ static __forceinline__ element::Out<E> row_out(const Epi &epi, u32 m) { return epi.row_out(m); }
};
template <class Epi, bool FIRST_ROW, bool SECOND_ROW>
struct CoalescedEpiImpl<Scaled<Epi, FIRST_ROW, SECOND_ROW>, typename EnableIf<CoalescedEpi<Epi>::SUPPORTED>::type> {
    using Inner = CoalescedEpi<Epi>;
    using E = typename Inner::E;
    static constexpr bool SUPPORTED = true;
    __device__ static __forceinline__ bool is_aligned16(const Scaled<Epi, FIRST_ROW, SECOND_ROW> &s) {
        return Inner::is_aligned16(s.epi);
    }
    __device__ static __forceinline__ float eval(const Scaled<Epi, FIRST_ROW, SECOND_ROW> &s, u64 n, float a, float b) {
        return Inner::eval(s.epi, n, a * s.first.at(n), b * s.second.at(n));
    }
    __device__ static __forceinline__ element::Out<E> row_out(const Scaled<Epi, FIRST_ROW, SECOND_ROW> &s, u32 m) {
        return Inner::row_out(s.epi, m);
    }
};

// An epilogue over the sums of packed NVFP4 operand rows: each row's sums
// times its global scale (exact, a power of two), then `epi`.
template <class Rows, class Epi> struct RowGlobal {
    Rows rows;
    u64 K;
    Epi epi;
    __device__ __forceinline__ float global(u32 m) const { return PackedRows::global(rows.row(m), K); }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float a, float b) const {
        const float g = global(m);
        epi(m, n, __fmul_rn(a, g), __fmul_rn(b, g));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float a0, float a1, float b0, float b1) const {
        const float g = global(m);
        epilogue_pair(epi, m, n, __fmul_rn(a0, g), __fmul_rn(a1, g), __fmul_rn(b0, g), __fmul_rn(b1, g), 0);
    }
};

// `RowGlobal` backed by pre-staged per-row global scales in SMEM (`s_row_global[m - m0]`).
template <class Epi> struct SmemRowGlobal {
    const float *row_scales;
    u32 m0;
    Epi epi;
    __device__ __forceinline__ float global(u32 m) const { return row_scales[m - m0]; }
    __device__ __forceinline__ void operator()(u32 m, u64 n, float a, float b) const {
        const float g = global(m);
        epi(m, n, __fmul_rn(a, g), __fmul_rn(b, g));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float a0, float a1, float b0, float b1) const {
        const float g = global(m);
        epilogue_pair(epi, m, n, __fmul_rn(a0, g), __fmul_rn(a1, g), __fmul_rn(b0, g), __fmul_rn(b1, g), 0);
    }
};

// Row-bound wrapper hoisting `RowGlobal::global(m)` once per row `(mi, r)`
// in the direct `gemm_publish` path using explicit `__fmul_rn`.
template <class Epi> struct FixedScale {
    Epi epi;
    float g;
    __device__ __forceinline__ void operator()(u32 m, u64 n, float a, float b) const {
        epi(m, n, __fmul_rn(a, g), __fmul_rn(b, g));
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float a0, float a1, float b0, float b1) const {
        epilogue_pair(epi, m, n, __fmul_rn(a0, g), __fmul_rn(a1, g), __fmul_rn(b0, g), __fmul_rn(b1, g), 0);
    }
};
template <class Epi> struct RowBoundEpi {
    __device__ static __forceinline__ const Epi &bind(const Epi &epi, u32) { return epi; }
};
template <class Rows, class Epi> struct RowBoundEpi<RowGlobal<Rows, Epi>> {
    __device__ static __forceinline__ FixedScale<Epi> bind(const RowGlobal<Rows, Epi> &rg, u32 m) {
        return FixedScale<Epi>{rg.epi, rg.global(m)};
    }
};
template <class Epi> struct RowBoundEpi<SmemRowGlobal<Epi>> {
    __device__ static __forceinline__ FixedScale<Epi> bind(const SmemRowGlobal<Epi> &rg, u32 m) {
        return FixedScale<Epi>{rg.epi, rg.global(m)};
    }
};

template <class Epi>
__device__ __forceinline__ auto published_row_out(const Epi &epi, u32 m) {
    return CoalescedEpi<Epi>::row_out(epi, m);
}
template <class Rows, class Epi>
__device__ __forceinline__ auto published_row_out(const RowGlobal<Rows, Epi> &rg, u32 m) {
    return CoalescedEpi<Epi>::row_out(rg.epi, m);
}
template <class Epi>
__device__ __forceinline__ auto published_row_out(const SmemRowGlobal<Epi> &rg, u32 m) {
    return CoalescedEpi<Epi>::row_out(rg.epi, m);
}

// Optional per-row unsigned-max tracker for fusing NVFP4 whole-row global scale
// reduction into GEMM publication without re-reading the published tensor.
struct NoRowAmax {
    static constexpr bool ACTIVE = false;
    __device__ __forceinline__ void flush_coalesced(u32, bool, u32) const {}
    __device__ __forceinline__ void observe_f32(u32, float) const {}
};

struct RowAmax {
    static constexpr bool ACTIVE = true;
    u32 *row_amax;
    u64 global_row_base;
    __device__ __forceinline__ void flush_coalesced(u32 row_m, bool live, u32 half_max) const {
        const u32 mask = (threadIdx.x & 16u) ? 0xffff0000u : 0x0000ffffu;
        half_max = max(half_max, __shfl_xor_sync(mask, half_max, 1));
        half_max = max(half_max, __shfl_xor_sync(mask, half_max, 2));
        half_max = max(half_max, __shfl_xor_sync(mask, half_max, 4));
        half_max = max(half_max, __shfl_xor_sync(mask, half_max, 8));
        if (live && (threadIdx.x & 15u) == 0u)
            atomicMax(row_amax + global_row_base + row_m, half_max);
    }
    __device__ __forceinline__ void observe_f32(u32 m, float val) const {
        atomicMax(row_amax + global_row_base + m, __float_as_uint(val) & 0x7fffffffu);
    }
};

template <class Epi, bool FIRST_ROW, bool SECOND_ROW> struct EpilogueRound<Scaled<Epi, FIRST_ROW, SECOND_ROW>> {
    static constexpr bool CONDITIONAL = EpilogueRound<Epi>::CONDITIONAL;
    __device__ static __forceinline__ bool is_unrounded(const Scaled<Epi, FIRST_ROW, SECOND_ROW> &s) {
        return EpilogueRound<Epi>::is_unrounded(s.epi);
    }
    __device__ static __forceinline__ auto static_rounded(const Scaled<Epi, FIRST_ROW, SECOND_ROW> &s) {
        auto inner = EpilogueRound<Epi>::static_rounded(s.epi);
        return Scaled<decltype(inner), FIRST_ROW, SECOND_ROW>{inner, s.first, s.second};
    }
    __device__ static __forceinline__ auto unrounded(const Scaled<Epi, FIRST_ROW, SECOND_ROW> &s) {
        auto inner = EpilogueRound<Epi>::unrounded(s.epi);
        return Scaled<decltype(inner), FIRST_ROW, SECOND_ROW>{inner, s.first, s.second};
    }
};

template <class Rows, class Epi> struct EpilogueRound<RowGlobal<Rows, Epi>> {
    static constexpr bool CONDITIONAL = EpilogueRound<Epi>::CONDITIONAL;
    __device__ static __forceinline__ bool is_unrounded(const RowGlobal<Rows, Epi> &rg) {
        return EpilogueRound<Epi>::is_unrounded(rg.epi);
    }
    __device__ static __forceinline__ auto static_rounded(const RowGlobal<Rows, Epi> &rg) {
        auto inner = EpilogueRound<Epi>::static_rounded(rg.epi);
        return RowGlobal<Rows, decltype(inner)>{rg.rows, rg.K, inner};
    }
    __device__ static __forceinline__ auto unrounded(const RowGlobal<Rows, Epi> &rg) {
        auto inner = EpilogueRound<Epi>::unrounded(rg.epi);
        return RowGlobal<Rows, decltype(inner)>{rg.rows, rg.K, inner};
    }
};

template <class Epi> struct EpilogueRound<SmemRowGlobal<Epi>> {
    static constexpr bool CONDITIONAL = EpilogueRound<Epi>::CONDITIONAL;
    __device__ static __forceinline__ bool is_unrounded(const SmemRowGlobal<Epi> &rg) {
        return EpilogueRound<Epi>::is_unrounded(rg.epi);
    }
    __device__ static __forceinline__ auto static_rounded(const SmemRowGlobal<Epi> &rg) {
        auto inner = EpilogueRound<Epi>::static_rounded(rg.epi);
        return SmemRowGlobal<decltype(inner)>{rg.row_scales, rg.m0, inner};
    }
    __device__ static __forceinline__ auto unrounded(const SmemRowGlobal<Epi> &rg) {
        auto inner = EpilogueRound<Epi>::unrounded(rg.epi);
        return SmemRowGlobal<decltype(inner)>{rg.row_scales, rg.m0, inner};
    }
};

template <class Epi> struct EpilogueRound<FixedScale<Epi>> {
    static constexpr bool CONDITIONAL = EpilogueRound<Epi>::CONDITIONAL;
    __device__ static __forceinline__ bool is_unrounded(const FixedScale<Epi> &fs) {
        return EpilogueRound<Epi>::is_unrounded(fs.epi);
    }
    __device__ static __forceinline__ auto static_rounded(const FixedScale<Epi> &fs) {
        auto inner = EpilogueRound<Epi>::static_rounded(fs.epi);
        return FixedScale<decltype(inner)>{inner, fs.g};
    }
    __device__ static __forceinline__ auto unrounded(const FixedScale<Epi> &fs) {
        auto inner = EpilogueRound<Epi>::unrounded(fs.epi);
        return FixedScale<decltype(inner)>{inner, fs.g};
    }
};

template <int NJ, int MI, class Epi, class RowMaxT = NoRowAmax>
__device__ __forceinline__ void gemm_publish_emit(const float (&acc)[2][NJ][MI][2][4], u64 m0, u64 tile0, u32 M,
                                                  u64 rows, const Epi &epi, const RowMaxT &row_max) {
    const u32 lane = threadIdx.x % 32;
    const u32 g = lane / 4;
    const u32 t = lane % 4;
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const u64 m = m0 + mi * 16 + g + 8 * r;
            if (m >= M)
                continue;
            const auto row_epi = RowBoundEpi<Epi>::bind(epi, (u32)m);
#pragma unroll
            for (int j = 0; j < NJ; ++j)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const u64 n = (tile0 + j) * 16 + h * 8 + 2 * t;
                    if (n >= rows)
                        continue;
                    if (n + 1 < rows) {
                        epilogue_pair(row_epi, (u32)m, n, acc[0][j][mi][h][2 * r], acc[0][j][mi][h][2 * r + 1],
                                      acc[1][j][mi][h][2 * r], acc[1][j][mi][h][2 * r + 1], 0);
                        if constexpr (RowMaxT::ACTIVE) {
                            const auto row_out = published_row_out(epi, (u32)m);
                            row_max.observe_f32((u32)m, row_out.at(n));
                            row_max.observe_f32((u32)m, row_out.at(n + 1));
                        }
                    } else {
                        row_epi((u32)m, n, acc[0][j][mi][h][2 * r], acc[1][j][mi][h][2 * r]);
                        if constexpr (RowMaxT::ACTIVE) {
                            const auto row_out = published_row_out(epi, (u32)m);
                            row_max.observe_f32((u32)m, row_out.at(n));
                        }
                    }
                }
        }
}

// The C fragment of one warp tile: acc[j][mi][h][e] is row m0 + mi * 16 + g +
// 8 * (e / 2), column (tile0 + j) * 16 + h * 8 + 2 * t + e % 2.
template <int NJ, int MI, class Epi, class RowMaxT = NoRowAmax>
__device__ __forceinline__ void gemm_publish(const float (&acc)[2][NJ][MI][2][4], u64 m0, u64 tile0, u32 M, u64 rows,
                                             const Epi &epi, const RowMaxT &row_max = RowMaxT{}) {
    if constexpr (EpilogueRound<Epi>::CONDITIONAL) {
        if (!EpilogueRound<Epi>::is_unrounded(epi))
            gemm_publish_emit<NJ, MI>(acc, m0, tile0, M, rows, EpilogueRound<Epi>::static_rounded(epi), row_max);
        else
            gemm_publish_emit<NJ, MI>(acc, m0, tile0, M, rows, EpilogueRound<Epi>::unrounded(epi), row_max);
    } else {
        gemm_publish_emit<NJ, MI>(acc, m0, tile0, M, rows, epi, row_max);
    }
}

// Shared SMEM tile writer for coalesced 16-bit epilogue publication: each warp
// evaluates and stores its fragment pairs into a bank-conflict-free XOR-swizzled
// `BM x 128` SMEM buffer (`256 B/row`, `chunk ^ (local_m & 7)`), preserving odd
// trailing columns. Callers synchronize and specialize the drain.
template <class Shape, bool HAS_ROW_GLOBAL, class E, class Eval>
__device__ __forceinline__ void gemm_stage_tile_coalesced(u8 *s_out, const float *s_row_global,
                                                          const float (&acc)[2][Shape::NJ][Shape::MI][2][4],
                                                          u32 block_live_rows, u32 live_cols, const Eval &eval) {
    static_assert(E::bytes == 2, "coalesced SMEM staging requires a 16-bit element");
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    const u32 lane = threadIdx.x % 32;
    const u32 warp = threadIdx.x / 32;
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    const u32 g = lane / 4;
    const u32 t = lane % 4;

#pragma unroll
    for (int mi = 0; mi < MI; ++mi) {
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const u32 local_m = wm * (MI * 16) + mi * 16 + g + 8 * r;
            if (local_m >= block_live_rows)
                continue;
            float row_g = 1.0f;
            if constexpr (HAS_ROW_GLOBAL)
                row_g = s_row_global[local_m];
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const u32 local_n = (wn * NJ + j) * 16 + h * 8 + 2 * t;
                    if (local_n >= live_cols)
                        continue;
                    const u32 chunk = (local_n >> 3) ^ (local_m & 7u);
                    const u32 smem_off = local_m * 256u + chunk * 16u + t * 4u;
                    float a0 = acc[0][j][mi][h][2 * r];
                    float b0 = acc[1][j][mi][h][2 * r];
                    if constexpr (HAS_ROW_GLOBAL) {
                        a0 = __fmul_rn(a0, row_g);
                        b0 = __fmul_rn(b0, row_g);
                    }
                    if (local_n + 1u < live_cols) {
                        float a1 = acc[0][j][mi][h][2 * r + 1];
                        float b1 = acc[1][j][mi][h][2 * r + 1];
                        if constexpr (HAS_ROW_GLOBAL) {
                            a1 = __fmul_rn(a1, row_g);
                            b1 = __fmul_rn(b1, row_g);
                        }
                        *reinterpret_cast<u32 *>(s_out + smem_off) =
                            E::pack2(eval(local_n, a0, b0), eval(local_n + 1u, a1, b1));
                    } else {
                        *reinterpret_cast<u16 *>(s_out + smem_off) = E::store(eval(local_n, a0, b0));
                    }
                }
            }
        }
    }
}

// Coalesced SMEM-staged 16-bit epilogue publication: stages via
// `gemm_stage_tile_coalesced`, then writes contiguous rows out via 128-bit
// (`uint4`) `move_stored_aligned16` (with scalar fallback for trailing columns).
template <class Shape, bool HAS_ROW_GLOBAL, class Epi, class RowMaxT = NoRowAmax>
__device__ __forceinline__ void gemm_publish_coalesced(u8 *s_out, const float *s_row_global,
                                                       const float (&acc)[2][Shape::NJ][Shape::MI][2][4], u64 m0,
                                                       u64 tile0, u32 M, u64 rows, u32 block_live_rows,
                                                       const Epi &epi, const RowMaxT &row_max = RowMaxT{}) {
    using Trait = CoalescedEpi<Epi>;
    using E = typename Trait::E;
    static_assert(Trait::SUPPORTED && E::bytes == 2 && Shape::THREADS % 16 == 0,
                  "coalesced SMEM publish requires 16-bit target element and multiple-of-16 threads");
    const u64 n0 = tile0 * 16;
    const u32 live_cols = n0 < rows ? (u32)min((u64)128, rows - n0) : 0u;
    if (block_live_rows == 0u || live_cols == 0u)
        return;

    gemm_stage_tile_coalesced<Shape, HAS_ROW_GLOBAL, E>(
        s_out, s_row_global, acc, block_live_rows, live_cols,
        [&](u32 local_n, float a, float b) { return Trait::eval(epi, n0 + local_n, a, b); });
    __syncthreads();

    constexpr u32 ROWS_PER_STEP = Shape::THREADS / 16;
    const u32 col_chunk = threadIdx.x & 15u;
    const u32 col_elem = col_chunk * 8u;
    const u32 local_m0 = threadIdx.x >> 4;
    const bool full_8 = (col_elem + 8u) <= live_cols;
    const u32 n_rem = col_elem < live_cols ? min(8u, live_cols - col_elem) : 0u;
#pragma unroll 1
    for (u32 local_m = local_m0; local_m < (u32)Shape::BM; local_m += ROWS_PER_STEP) {
        const bool row_live = local_m < block_live_rows;
        u32 half_max = 0u;
        if (row_live && col_elem < live_cols) {
            const u32 swiz_chunk = col_chunk ^ (local_m & 7u);
            const u8 *smem_ptr = s_out + local_m * 256u + swiz_chunk * 16u;
            const element::Out<E> row_out = Trait::row_out(epi, (u32)(m0 + local_m));
            if (full_8) {
                const uint4 w4 = *reinterpret_cast<const uint4 *>(smem_ptr);
                row_out.move_stored_aligned16(n0 + col_elem, element::stored<E>(reinterpret_cast<const u8 *>(&w4)));
                if constexpr (RowMaxT::ACTIVE) {
                    const u32 m01 = element::abs_f32_pair_max_bits<E>(w4.x);
                    const u32 m23 = element::abs_f32_pair_max_bits<E>(w4.y);
                    const u32 m45 = element::abs_f32_pair_max_bits<E>(w4.z);
                    const u32 m67 = element::abs_f32_pair_max_bits<E>(w4.w);
                    half_max = max(max(m01, m23), max(m45, m67));
                }
            } else {
                const element::Stored<E> src = element::stored<E>(smem_ptr);
#pragma unroll 1
                for (u32 c = 0; c < n_rem; ++c) {
                    const element::StoredValue<E> item = src.item(c);
                    row_out.put_stored(n0 + col_elem + c, item);
                    if constexpr (RowMaxT::ACTIVE) {
                        const u32 bits = __float_as_uint(src.at(c)) & 0x7fffffffu;
                        half_max = max(half_max, bits);
                    }
                }
            }
        }
        if constexpr (RowMaxT::ACTIVE)
            row_max.flush_coalesced(static_cast<u32>(m0) + local_m, row_live, half_max);
    }
}

template <class Shape, bool HAS_ROW_GLOBAL, class Epi>
__device__ __forceinline__ void gemm_publish_row_coalesced(u8 *s_out, const float *s_row_global,
                                                           const float (&acc)[2][Shape::NJ][Shape::MI][2][4], u64 m0,
                                                           u64 tile0, u32 M, u64 rows, u32 block_live_rows,
                                                           const Epi &epi) {
    using E = typename CoalescedRowEpi<Epi>::E;
    const u64 n0 = tile0 * 16;
    const u32 live_cols = n0 < rows ? static_cast<u32>(min(128ull, rows - n0)) : 0u;
    if (block_live_rows == 0u || live_cols == 0u)
        return;

    gemm_stage_tile_coalesced<Shape, HAS_ROW_GLOBAL, E>(
        s_out, s_row_global, acc, block_live_rows, live_cols,
        [&](u32 local_n, float a, float b) { return CoalescedRowEpi<Epi>::eval(epi, n0 + local_n, a, b); });
    __syncthreads();
    epi.template drain_coalesced<Shape::BM, Shape::THREADS>(s_out, m0, n0, block_live_rows, live_cols);
}

template <class Shape, bool HAS_ROW_GLOBAL, class Epi>
__device__ __forceinline__ void gemm_publish_f32_row_coalesced(u8 *s_out, const float *s_row_global,
                                                               const float (&acc)[2][Shape::NJ][Shape::MI][2][4],
                                                               u64 m0, u64 tile0, u32 M, u64 rows,
                                                               u32 block_live_rows, const Epi &epi) {
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    constexpr u32 PASS_ROWS = 32u;
    constexpr u32 PITCH = 132u;
    const u64 n0 = tile0 * 16;
    const u32 live_cols = n0 < rows ? static_cast<u32>(min(128ull, rows - n0)) : 0u;
    if (block_live_rows == 0u || live_cols == 0u)
        return;
    const u32 lane = threadIdx.x % 32u;
    const u32 warp = threadIdx.x / 32u;
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    const u32 g = lane / 4u;
    const u32 t = lane % 4u;
    float *s_f32 = reinterpret_cast<float *>(s_out);

    for (u32 m_off = 0u; m_off < block_live_rows; m_off += PASS_ROWS) {
        const u32 pass_rows = min(PASS_ROWS, block_live_rows - m_off);
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            const u32 tile_m0 = wm * (MI * 16u) + static_cast<u32>(mi) * 16u;
            if (tile_m0 + 16u <= m_off || tile_m0 >= m_off + pass_rows)
                continue;
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const u32 local_m = tile_m0 + g + 8u * r;
                if (local_m < m_off || local_m >= m_off + pass_rows)
                    continue;
                float row_g = 1.0f;
                if constexpr (HAS_ROW_GLOBAL)
                    row_g = s_row_global[local_m];
                float *dst_row = s_f32 + (local_m - m_off) * PITCH;
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
#pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const u32 local_n = (wn * NJ + j) * 16u + h * 8u + 2u * t;
                        if (local_n >= live_cols)
                            continue;
                        float a0 = acc[0][j][mi][h][2 * r];
                        if constexpr (HAS_ROW_GLOBAL)
                            a0 = __fmul_rn(a0, row_g);
                        dst_row[local_n] = a0;
                        if (local_n + 1u < live_cols) {
                            float a1 = acc[0][j][mi][h][2 * r + 1];
                            if constexpr (HAS_ROW_GLOBAL)
                                a1 = __fmul_rn(a1, row_g);
                            dst_row[local_n + 1u] = a1;
                        }
                    }
                }
            }
        }
        __syncthreads();
        epi.template drain_f32_coalesced<Shape::THREADS>(s_f32, PITCH, m0 + m_off, n0, pass_rows, live_cols);
        __syncthreads();
    }
}

template <class Shape, int LAYOUT_BYTES, bool HAS_ROW_GLOBAL, class Epi, class RowMaxT = NoRowAmax>
__device__ __forceinline__ void gemm_publish_block(u8 *shared, float fp4_row_global, u32 block_live_rows,
                                                   const float (&acc)[2][Shape::NJ][Shape::MI][2][4], u64 m0,
                                                   u64 tile0, u32 M, u64 rows, const Epi &epi,
                                                   const RowMaxT &row_max = RowMaxT{}) {
    const u32 warp = threadIdx.x / 32;
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    constexpr int SMEM_GLOBAL_BYTES = HAS_ROW_GLOBAL ? Shape::BM * 4 : 0;
    constexpr int F32_STAGE_BYTES = 32 * 132 * 4;
    constexpr bool USE_COALESCED =
        CoalescedEpi<Epi>::SUPPORTED && (Shape::THREADS % 16 == 0) && (SMEM_GLOBAL_BYTES + Shape::BM * 256 <= LAYOUT_BYTES);
    constexpr bool USE_ROW_COALESCED =
        !USE_COALESCED && CoalescedRowEpi<Epi>::SUPPORTED && (Shape::THREADS % 32 == 0) &&
        (SMEM_GLOBAL_BYTES + Shape::BM * 256 <= LAYOUT_BYTES);
    constexpr bool USE_F32_ROW_COALESCED =
        !USE_COALESCED && !USE_ROW_COALESCED && CoalescedF32RowEpi<Epi>::SUPPORTED && (Shape::THREADS % 32 == 0) &&
        (SMEM_GLOBAL_BYTES + F32_STAGE_BYTES <= LAYOUT_BYTES);
    const bool coalesced_aligned = [&] {
        if constexpr (USE_COALESCED)
            return CoalescedEpi<Epi>::is_aligned16(epi);
        else
            return false;
    }();
    if constexpr (HAS_ROW_GLOBAL || USE_ROW_COALESCED || USE_F32_ROW_COALESCED) {
        __syncthreads();
    } else if constexpr (USE_COALESCED) {
        if (coalesced_aligned)
            __syncthreads();
    }
    float *s_row_global = nullptr;
    if constexpr (HAS_ROW_GLOBAL) {
        s_row_global = reinterpret_cast<float *>(shared);
        if (threadIdx.x < block_live_rows)
            s_row_global[threadIdx.x] = fp4_row_global;
        __syncthreads();
    }
    if constexpr (USE_COALESCED) {
        if (coalesced_aligned) {
            gemm_publish_coalesced<Shape, HAS_ROW_GLOBAL>(shared + SMEM_GLOBAL_BYTES, s_row_global, acc, m0, tile0, M,
                                                          rows, block_live_rows, epi, row_max);
            return;
        }
    }
    if constexpr (USE_ROW_COALESCED) {
        gemm_publish_row_coalesced<Shape, HAS_ROW_GLOBAL>(shared + SMEM_GLOBAL_BYTES, s_row_global, acc, m0, tile0, M,
                                                          rows, block_live_rows, epi);
    } else if constexpr (USE_F32_ROW_COALESCED) {
        gemm_publish_f32_row_coalesced<Shape, HAS_ROW_GLOBAL>(shared + SMEM_GLOBAL_BYTES, s_row_global, acc, m0, tile0,
                                                              M, rows, block_live_rows, epi);
    } else if constexpr (HAS_ROW_GLOBAL) {
        gemm_publish(acc, m0 + wm * (Shape::MI * 16), tile0 + wn * Shape::NJ, M, rows,
                     SmemRowGlobal<Epi>{s_row_global, (u32)m0, epi}, row_max);
    } else {
        gemm_publish(acc, m0 + wm * (Shape::MI * 16), tile0 + wn * Shape::NJ, M, rows, epi, row_max);
    }
}

// acc[mi][h] += x . w over the 32-code half `half` (k16 steps 2 * half,
// 2 * half + 1) of the warp's weight tile j, its codes dequantized to A with
// the warp's decoded coefficients (a holds the half's two steps).
//
// A representation with `SCALED_GEMM` keeps its codes exact in the operand
// (they are small integers) and scales each group's F32 partial product, as
// the GEMV does: acc += scale * (x . code) - bias * sum(x), the group's
// activation sum formed by the same MMA against an all-ones operand. Its
// weights are then never rounded to A, whose 8-bit mantissa (bf16) would
// otherwise round every dequantized weight.
// 2x-rate FP16-accumulate m16n8k16 MMA on SM 80+ (RTX 30xx/40xx/50xx, GB10):
// accumulates two k16 steps (K=32) into f16x2 registers before widening to F32
// in `gemm_tile_half`, delivering 2x Tensor Core throughput with <0.03 BF16-ULP
// RMS error.
__device__ __forceinline__ void mma_f16_acc(u32 (&d)[2], const u32 (&a)[4], const u32 (&b)[2]) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};"
                 : "+r"(d[0]), "+r"(d[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

// Whether a GEMM operand policy reads non-F16 storage (BF16) and converts A
// tiles in registers to F16 after ldmatrix for OpF16 MMAs.
template <class Operands> __host__ __device__ constexpr bool gemm_convert_a_to_f16() {
    if constexpr (Operands::FP4 || Operands::MXFP8)
        return false;
    else
        return Same<typename Operands::Operand, packets::OpF16>::value &&
               !Same<typename Operands::Storage, element::F16>::value;
}

// Whether a GEMM operand policy accumulates into 2x-rate FP16-acc MMA
// registers (`mma_f16_acc`, SM 80+).
template <class Operands> __host__ __device__ constexpr bool gemm_use_f16_acc() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (Operands::FP4 || Operands::MXFP8)
        return false;
    else
        return !Operands::EXACT_CODES && Same<typename Operands::Operand, packets::OpF16>::value;
#else
    return false;
#endif
}

template <class Shape, class Operands = SemanticGemmOperands, int RECORD = 0, class W>
__device__ __forceinline__ void gemm_tile_half(float acc[Shape::MI][2][4], const W &w, const typename W::Raw &raw,
                                               const float *coefficients, const u8 *records, u32 row0, u64 kb,
                                               int j_tile, int half, const u32 a[2][Shape::MI][4], u32 live_tiles) {
    using Operand = typename Operands::Operand;
    const u32 g = (threadIdx.x % 32) / 4;
    constexpr int STEPS = W::GROUP / 16;
    if constexpr (W::HAS_RESIDUAL) {
        const u32 t = threadIdx.x % 4;
        u32 r_hi[2][4], r_lo[2][4];
#pragma unroll
        for (int local = 0; local < 2; ++local) {
            w.template decode<Operand>(raw, 2 * half + local, r_hi[local]);
            w.template decode_residual<Operand>(raw, 2 * half + local, r_lo[local]);
        }
        float2 k[2][2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int c = 0; c < 2; ++c)
                k[h][c] = gemm_coefficient<W>(coefficients, j_tile * 16 + h * 8 + 2 * t + c, 0);
#pragma unroll
        for (int mi = 0; mi < Shape::MI; ++mi) {
            if (mi > 0 && (u32)mi >= live_tiles)
                continue;
            float p_hi[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
            float p_lo[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
#pragma unroll
            for (int local = 0; local < 2; ++local) {
                const u32 b0_hi[2] = {r_hi[local][0], r_hi[local][2]};
                const u32 b1_hi[2] = {r_hi[local][1], r_hi[local][3]};
                const u32 b0_lo[2] = {r_lo[local][0], r_lo[local][2]};
                const u32 b1_lo[2] = {r_lo[local][1], r_lo[local][3]};
                Operand::mma(p_hi[0], a[local][mi], b0_hi);
                Operand::mma(p_hi[1], a[local][mi], b1_hi);
                Operand::mma(p_lo[0], a[local][mi], b0_lo);
                Operand::mma(p_lo[1], a[local][mi], b1_lo);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc[mi][h][e] = seismic_fma_rn(k[h][e % 2].x, p_hi[h][e], acc[mi][h][e]);
                    acc[mi][h][e] = seismic_fma_rn(k[h][e % 2].y, p_lo[h][e], acc[mi][h][e]);
                }
        }
        return;
    }
    if constexpr (W::SCALED_GEMM && Operands::EXACT_CODES) {
        const u32 t = threadIdx.x % 4;
        const u32 ones[2] = {Operand::ONES, Operand::ONES};
        u32 r[2][4];
#pragma unroll
        for (int local = 0; local < 2; ++local)
            w.template decode<Operand>(raw, 2 * half + local, r[local]);
        // One partial product per coefficient group: both steps of the half
        // for 32-code groups, each step for 16-code groups.
        static_assert(STEPS <= 2, "the scaled GEMM folds groups within a 32-code half");
        constexpr int FOLDS = 2 / STEPS;
#pragma unroll
        for (int fold = 0; fold < FOLDS; ++fold) {
            const int group = (2 * half) / STEPS + fold;
            // The C columns of this lane: weight rows h * 8 + 2t + c, with
            // their (scale, -bias).
            float2 k[2][2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    k[h][c] = gemm_coefficient<W>(coefficients, j_tile * 16 + h * 8 + 2 * t + c, group);
#pragma unroll
            for (int mi = 0; mi < Shape::MI; ++mi) {
                if (mi > 0 && (u32)mi >= live_tiles)
                    continue;
                float p[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                // sum(x) of the group per C row (every column equal).
                float s[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
                for (int local = fold * STEPS; local < (fold + 1) * STEPS; ++local) {
                    const u32 b0[2] = {r[local][0], r[local][2]};
                    const u32 b1[2] = {r[local][1], r[local][3]};
                    Operand::mma(p[0], a[local][mi], b0);
                    Operand::mma(p[1], a[local][mi], b1);
                    if constexpr (W::BIAS)
                        Operand::mma(s, a[local][mi], ones);
                }
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        acc[mi][h][e] = seismic_fma_rn(k[h][e % 2].x, p[h][e], acc[mi][h][e]);
                        if constexpr (W::BIAS)
                            acc[mi][h][e] = seismic_fma_rn(k[h][e % 2].y, s[e], acc[mi][h][e]);
                    }
            }
        }
        return;
    }
    constexpr bool USE_F16_ACC = gemm_use_f16_acc<Operands>();
    // For direct-scaled formats like nvfp4g16 (ue4m3 scales up to 448 when
    // global_scale is deferred to the epilogue), prescale the f16x2 group
    // scales by 2^-6 (0x2400: 1/64) before mma_f16_acc and multiply by 64.0f
    // when widening into f32 acc. Worst-case K=32 peak-scale partial stays
    // below 65,504 for |x| <= 48.74; runtime RoundingCells qualification gates
    // admission per model/shape and falls back to OPERAND=0 if exceeded.
    constexpr bool PRESCALE_F16_ACC = USE_F16_ACC && direct_operand_scale<W>();
    constexpr bool FAST_F16_SCALE = USE_F16_ACC && !W::DENSE && !direct_operand_scale<W>() && !W::BIAS && STEPS == 2;
    u32 scales_low = 0u, scales_high = 0u;
    if constexpr (direct_operand_scale<W>()) {
        const u32 *rec_low = reinterpret_cast<const u32 *>(records + (row0 + g) * RECORD);
        const u32 *rec_high = reinterpret_cast<const u32 *>(records + (row0 + g + 8) * RECORD);
        scales_low = W::template staged_scale_pair<Operand>(rec_low, kb, half);
        scales_high = W::template staged_scale_pair<Operand>(rec_high, kb, half);
        if constexpr (PRESCALE_F16_ACC) {
            scales_low = Operand::scale(scales_low, 0x24002400u);
            scales_high = Operand::scale(scales_high, 0x24002400u);
        }
    } else if constexpr (FAST_F16_SCALE) {
        const float2 low = gemm_coefficient<W>(coefficients, j_tile * 16 + g, half);
        const float2 high = gemm_coefficient<W>(coefficients, j_tile * 16 + g + 8, half);
        scales_low = Operand::pack(low.x, low.x);
        scales_high = Operand::pack(high.x, high.x);
    }
    u32 hacc[Shape::MI][2][2];
    if constexpr (USE_F16_ACC) {
#pragma unroll
        for (int mi = 0; mi < Shape::MI; ++mi) {
            hacc[mi][0][0] = 0u;
            hacc[mi][0][1] = 0u;
            hacc[mi][1][0] = 0u;
            hacc[mi][1][1] = 0u;
        }
    }
#pragma unroll
    for (int local = 0; local < 2; ++local) {
        const int step = 2 * half + local;
        // Registers 0 and 2 hold row g of the tile, 1 and 3 row g + 8.
        u32 r[4];
        w.template decode<Operand>(raw, step, r);
        // Dense weights decode to their operand values directly.
        if constexpr (direct_operand_scale<W>()) {
            const u32 sel = local == 0 ? 0x1010u : 0x3232u;
            u32 sl, sh;
            asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sl) : "r"(scales_low), "r"(sel));
            asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sh) : "r"(scales_high), "r"(sel));
            r[0] = Operand::scale(r[0], sl);
            r[2] = Operand::scale(r[2], sl);
            r[1] = Operand::scale(r[1], sh);
            r[3] = Operand::scale(r[3], sh);
        } else if constexpr (FAST_F16_SCALE) {
            r[0] = Operand::scale(r[0], scales_low);
            r[2] = Operand::scale(r[2], scales_low);
            r[1] = Operand::scale(r[1], scales_high);
            r[3] = Operand::scale(r[3], scales_high);
        } else if constexpr (!W::DENSE) {
            const float2 low = gemm_coefficient<W>(coefficients, j_tile * 16 + g, step / STEPS);
            const float2 high = gemm_coefficient<W>(coefficients, j_tile * 16 + g + 8, step / STEPS);
            r[0] = dequantize_pair<Operand>(r[0], low);
            r[2] = dequantize_pair<Operand>(r[2], low);
            r[1] = dequantize_pair<Operand>(r[1], high);
            r[3] = dequantize_pair<Operand>(r[3], high);
        }
        const u32 b0[2] = {r[0], r[2]};
        const u32 b1[2] = {r[1], r[3]};
#pragma unroll
        for (int mi = 0; mi < Shape::MI; ++mi) {
            if (mi > 0 && (u32)mi >= live_tiles)
                continue;
            if constexpr (USE_F16_ACC) {
                mma_f16_acc(hacc[mi][0], a[local][mi], b0);
                mma_f16_acc(hacc[mi][1], a[local][mi], b1);
            } else {
                Operand::mma(acc[mi][0], a[local][mi], b0);
                Operand::mma(acc[mi][1], a[local][mi], b1);
            }
        }
    }
    if constexpr (USE_F16_ACC) {
        constexpr float WIDEN_SCALE = PRESCALE_F16_ACC ? 64.0f : 1.0f;
#pragma unroll
        for (int mi = 0; mi < Shape::MI; ++mi) {
            if (mi > 0 && (u32)mi >= live_tiles)
                continue;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 lo = seismic_unpack_f16x2(hacc[mi][h][0]);
                const float2 hi = seismic_unpack_f16x2(hacc[mi][h][1]);
                if constexpr (PRESCALE_F16_ACC) {
                    acc[mi][h][0] = seismic_fma_rn(lo.x, WIDEN_SCALE, acc[mi][h][0]);
                    acc[mi][h][1] = seismic_fma_rn(lo.y, WIDEN_SCALE, acc[mi][h][1]);
                    acc[mi][h][2] = seismic_fma_rn(hi.x, WIDEN_SCALE, acc[mi][h][2]);
                    acc[mi][h][3] = seismic_fma_rn(hi.y, WIDEN_SCALE, acc[mi][h][3]);
                } else {
                    acc[mi][h][0] += lo.x;
                    acc[mi][h][1] += lo.y;
                    acc[mi][h][2] += hi.x;
                    acc[mi][h][3] += hi.y;
                }
            }
        }
    }
}

// The A-typed activation rows of a GEMM at a fixed row stride (elements):
// row m starts at `act + m * stride`. Any row source gives `row(m)` for
// m < M, the rows the GEMM reads.
struct ActivationRows {
    const u8 *act;
    u64 stride;
    __device__ __forceinline__ const u8 *row(u64 m) const { return act + m * stride * 2; }
    // Whether every row starts 16-byte aligned: a view's base and stride are
    // only element-aligned, so a GEMM stages its rows whole only where this
    // holds (`gemm_segment`).
    __device__ __forceinline__ bool wide() const { return stride % 8 == 0 && ((u64)act & 15) == 0; }
};

// The weight side of a GEMM block's shared memory: STAGES stages (BM
// activation rows of A_ROW<S8> bytes, then each stream's codes), the two
// record buffers (each stream's records) and the warps' coefficient areas
// (each stream's). `load` stages k-block `index` of the share (with its
// superblock's records when it starts one or the share) by threads `first`,
// `first + STRIDE`, ...; `decode` forms the warp's coefficients of the share's
// k-block `index` from its record buffer.
template <class Shape, class WA, class WB, bool S8, bool FP4 = false, bool MXFP8 = false> struct GemmWeights {
    static constexpr bool PAIR = !Same<WB, NoWeight>::value;
    static constexpr bool STAGE_DENSE = Shape::template STAGE_DENSE<WA, WB, S8>;
    static constexpr int STREAMS = PAIR ? 2 : 1;
    static constexpr int ROWS = Shape::BM * Shape::template A_ROW<S8, FP4, MXFP8, STAGE_DENSE>;
    static constexpr int TILE_A = STAGE_DENSE ? 16 * Shape::DENSE_PITCH : Shape::template TILE<WA>;
    static constexpr int TILE_B = Shape::template TILE<WB>;
    static constexpr int RECORD_A = Shape::template RECORD<WA>;
    static constexpr int RECORD_B = Shape::template RECORD<WB>;
    static constexpr int STAGE = Shape::template STAGE_BYTES<WA, WB, S8, FP4, MXFP8>;
    static constexpr int BUFFER = Shape::template RECORDS<WA, WB>;
    static constexpr int RECORDS = Shape::STAGES * STAGE;
    static constexpr int A_SCALES = Shape::template A_SCALE_BYTES<MXFP8>;
    static constexpr int AREAS = RECORDS + 2 * BUFFER + A_SCALES;
    static_assert(Shape::template LAYOUT_BYTES<WA, WB, S8, FP4, MXFP8> ==
                      AREAS + STREAMS * Shape::WARPS * Shape::template COEF_AREA<WA, WB, S8, FP4 || MXFP8>,
                  "the layout of GemmShape");
    static_assert(Shape::template LAYOUT_BYTES<WA, WB, S8, FP4, MXFP8> <= Shape::template SHARED_BYTES<STREAMS>,
                  "the declared shared bytes bound every representation's layout");

    u8 *shared;
    WA wa;
    WB wb;
    u64 tile0, tiles, kbegin, ktotal;

    __device__ __forceinline__ u8 *stage(int s) const { return shared + s * STAGE; }
    __device__ __forceinline__ u8 *a_scales(u64 kb) const {
        return shared + RECORDS + 2 * BUFFER + (int)((kb / 8) % 2) * (Shape::BM * 16);
    }
    __device__ __forceinline__ const u8 *codes(int s, int stream, int tile) const {
        return shared + s * STAGE + ROWS + (stream == 0 ? tile * TILE_A : 8 * TILE_A + tile * TILE_B);
    }
    // Prevent SM120 ptxas from mis-optimizing double-buffer record slot selection
    // across lanes inside split-K loops when staged_coefficient has constant phase.
    __device__ __forceinline__ const u8 *records(u64 kb, int stream) const {
        u32 k32 = static_cast<u32>(kb);
        asm("" : "+r"(k32));
        u32 off = (u32)RECORDS + (((k32 >> 2) & 1u) ? (u32)BUFFER : 0u) + (u32)(stream == 0 ? 0 : 128 * RECORD_A);
        asm("" : "+r"(off));
        return shared + off;
    }
    __device__ __forceinline__ float *area(u32 warp, int stream) const {
        return reinterpret_cast<float *>(
            shared + AREAS + (warp * STREAMS + stream) * Shape::template COEF_AREA<WA, WB, S8, FP4 || MXFP8>);
    }
    // A loader thread's copies of both weights (`GemmStreamLoader`), copy
    // c = first, first + STRIDE, ... of each stage and record buffer, the
    // stages SPAN k-blocks at a time.
    template <int STRIDE, int SPAN> struct Loader {
        GemmStreamLoader<WA, STRIDE, SPAN, TILE_A, RECORD_A, STAGE> a;
        GemmStreamLoader<WB, STRIDE, SPAN, TILE_B, RECORD_B, STAGE> b;
        // The weights of the share's k-blocks [index, index + count) into
        // stages s, s + 1, ..., and the records of each superblock that
        // starts among them (or of the share's first).
        __device__ __forceinline__ void load(const GemmWeights &weights, int s, u64 index, u64 count = 1) const {
            const u64 kb = weights.kbegin + index;
            a.codes(weights.wa, weights.tile0, weights.tiles, weights.stage(s) + ROWS, kb, count);
            if constexpr (PAIR)
                b.codes(weights.wb, weights.tile0, weights.tiles, weights.stage(s) + ROWS + 8 * TILE_A, kb, count);
            for (u64 d = 0; d < count; ++d) {
                if (index + d != 0 && (kb + d) % 4 != 0)
                    continue;
                const u32 slot = (static_cast<u32>(kb + d) >> 2) & 1u;
                u8 *buffer = weights.shared + (u32)RECORDS + (slot ? (u32)BUFFER : 0u);
                a.records(weights.wa, weights.tile0, weights.tiles, buffer, (kb + d) / 4, weights.ktotal);
                if constexpr (PAIR)
                    b.records(weights.wb, weights.tile0, weights.tiles, buffer + 128 * RECORD_A, (kb + d) / 4,
                              weights.ktotal);
            }
        }
    };
    template <int STRIDE, int SPAN = 1> __device__ __forceinline__ Loader<STRIDE, SPAN> loader(u32 first) const {
        return Loader<STRIDE, SPAN>{{first}, {first}};
    }
    __device__ __forceinline__ void decode(int s, u64 index, u32 warp, u32 first) const {
        const u64 kb = kbegin + index;
        gemm_decode_coefficients<WA, Shape::NJ, RECORD_A, TILE_A, S8>(wa, records(kb, 0), codes(s, 0, 0), first, kb,
                                                                      area(warp, 0));
        if constexpr (PAIR)
            gemm_decode_coefficients<WB, Shape::NJ, RECORD_B, TILE_B, S8>(wb, records(kb, 1), codes(s, 1, 0), first,
                                                                          kb, area(warp, 1));
    }
};

// One warp's multiply of the share's staged k-block `index` (in stage
// `stage`) into its accumulators: the warp decodes its rows' coefficients,
// then per 32-code half multiplies the half's two k16 steps of activation
// fragments by its tiles' dequantized weight fragments.
// One warp's multiply of a single-stream 16-bit dense staged k-block `stage`:
// loads and converts B fragments once per k16 step, streams each live A tile
// one `mi` at a time to eliminate fragment spills, and (for OpF16) accumulates
// into caller-held FP16 registers widened each k-block (64 products) into
// FP32 `acc`.
template <class Shape, class Operands = SemanticGemmOperands, class Weights, class HAcc>
__device__ __forceinline__ void gemm_multiply_dense_step(
    float (&acc)[2][Shape::NJ][Shape::MI][2][4], HAcc &hacc, const Weights &weights,
    int stage, u32 warp, u32 lane, u32 live_tiles) {
    constexpr int PITCH = Shape::template A_PITCH<false, false, false, true>;
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    constexpr bool CONVERT_A = gemm_convert_a_to_f16<Operands>();
    constexpr bool USE_F16_ACC = gemm_use_f16_acc<Operands>();
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    const u8 *base = weights.stage(stage);
    const bool full_tiles = live_tiles >= (u32)MI;
#pragma unroll
    for (int step = 0; step < 4; ++step) {
        const u32 col_chunk = (u32)(step * 2) + (lane >> 4);
        const u32 swizzled_off = (col_chunk ^ (lane & 7u)) * 16u;
        u32 r[NJ][4];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const u8 *staged_tile = weights.codes(stage, 0, wn * NJ + j);
            seismic_ldmatrix_x4(r[j], staged_tile + (lane & 15u) * Shape::DENSE_PITCH + swizzled_off);
            decltype(weights.wa)::template decode_staged<typename Operands::Operand>(r[j]);
        }
        auto issue_mi = [&](int mi) {
            const u32 row = wm * (MI * 16) + mi * 16;
            u32 a[4];
            seismic_ldmatrix_x4(a, base + (row + (lane & 15u)) * PITCH + swizzled_off);
            if constexpr (CONVERT_A) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 v = seismic_unpack_bf16x2(a[k]);
                    a[k] = seismic_pack_f16x2(v.x, v.y);
                }
            }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const u32 b0[2] = {r[j][0], r[j][2]};
                const u32 b1[2] = {r[j][1], r[j][3]};
                if constexpr (USE_F16_ACC) {
                    mma_f16_acc(hacc[j][mi][0], a, b0);
                    mma_f16_acc(hacc[j][mi][1], a, b1);
                } else {
                    Operands::Operand::mma(acc[0][j][mi][0], a, b0);
                    Operands::Operand::mma(acc[0][j][mi][1], a, b1);
                }
            }
        };
        if (full_tiles) {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
                issue_mi(mi);
        } else {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                if (mi > 0 && (u32)mi >= live_tiles)
                    break;
                issue_mi(mi);
            }
        }
    }
}

template <class Shape>
__device__ __forceinline__ void gemm_widen_dense_f16_acc(
    float (&acc)[2][Shape::NJ][Shape::MI][2][4], u32 (&hacc)[Shape::NJ][Shape::MI][2][2], u32 live_tiles) {
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    const bool full_tiles = live_tiles >= (u32)MI;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            if (!full_tiles && mi > 0 && (u32)mi >= live_tiles)
                break;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float2 lo = seismic_unpack_f16x2(hacc[j][mi][h][0]);
                const float2 hi = seismic_unpack_f16x2(hacc[j][mi][h][1]);
                acc[0][j][mi][h][0] += lo.x;
                acc[0][j][mi][h][1] += lo.y;
                acc[0][j][mi][h][2] += hi.x;
                acc[0][j][mi][h][3] += hi.y;
                hacc[j][mi][h][0] = 0u;
                hacc[j][mi][h][1] = 0u;
            }
        }
    }
}

template <class Operands, int RECORD, class W, class RawHalf>
__device__ __forceinline__ void gemm_decode_half(u32 (&b)[2][4], const W &w, const RawHalf &raw_half,
                                                 const float *coefficients, const u8 *records, u32 row0, u64 kb,
                                                 int j_tile, int half) {
    using Operand = typename Operands::Operand;
    const u32 g = (threadIdx.x % 32) / 4;
    constexpr int STEPS = W::GROUP / 16;
    constexpr bool USE_F16_ACC = gemm_use_f16_acc<Operands>();
    // For direct-scaled formats like nvfp4g16 (ue4m3 scales up to 448 when
    // global_scale is deferred to the epilogue), prescale the f16x2 group
    // scales by 2^-6 (1/64) directly during UE4M3 decode before mma_f16_acc
    // and multiply by 64.0f when widening into f32 acc. Worst-case K=32
    // peak-scale partial stays below 65,504 for |x| <= 48.74; runtime
    // RoundingCells qualification gates admission per model/shape and falls
    // back to OPERAND=0 if exceeded.
    constexpr bool PRESCALE_F16_ACC = USE_F16_ACC && direct_operand_scale<W>();
    constexpr bool FAST_F16_SCALE = USE_F16_ACC && !W::DENSE && !direct_operand_scale<W>() && !W::BIAS && STEPS == 2;
    u32 scales_low = 0u, scales_high = 0u;
    if constexpr (direct_operand_scale<W>()) {
        const u32 *rec_low = reinterpret_cast<const u32 *>(records + (row0 + g) * RECORD);
        const u32 *rec_high = reinterpret_cast<const u32 *>(records + (row0 + g + 8) * RECORD);
        scales_low = W::template staged_scale_pair<Operand, PRESCALE_F16_ACC ? -6 : 0>(rec_low, kb, half);
        scales_high = W::template staged_scale_pair<Operand, PRESCALE_F16_ACC ? -6 : 0>(rec_high, kb, half);
    } else if constexpr (FAST_F16_SCALE) {
        const float2 low = gemm_coefficient<W>(coefficients, j_tile * 16 + g, half);
        const float2 high = gemm_coefficient<W>(coefficients, j_tile * 16 + g + 8, half);
        scales_low = Operand::pack(low.x, low.x);
        scales_high = Operand::pack(high.x, high.x);
    }
#pragma unroll
    for (int local = 0; local < 2; ++local) {
        const int step = 2 * half + local;
        // Registers 0 and 2 hold row g of the tile, 1 and 3 row g + 8.
        u32 r[4];
        if constexpr (packets::nvfp4_operands<W>::value)
            W::template decode_fp4_word<Operand>(local == 0 ? raw_half.x : raw_half.y, r);
        else
            w.template decode<Operand>(raw_half, step, r);
        if constexpr (direct_operand_scale<W>()) {
            const u32 sel = local == 0 ? 0x1010u : 0x3232u;
            u32 sl, sh;
            asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sl) : "r"(scales_low), "r"(sel));
            asm("prmt.b32 %0, %1, %1, %2;" : "=r"(sh) : "r"(scales_high), "r"(sel));
            r[0] = Operand::scale(r[0], sl);
            r[2] = Operand::scale(r[2], sl);
            r[1] = Operand::scale(r[1], sh);
            r[3] = Operand::scale(r[3], sh);
        } else if constexpr (FAST_F16_SCALE) {
            r[0] = Operand::scale(r[0], scales_low);
            r[2] = Operand::scale(r[2], scales_low);
            r[1] = Operand::scale(r[1], scales_high);
            r[3] = Operand::scale(r[3], scales_high);
        } else if constexpr (W::HAS_RESIDUAL) {
            u32 r_lo[4];
            w.template decode_residual<Operand>(raw_half, step, r_lo);
            const float2 low = gemm_coefficient<W>(coefficients, j_tile * 16 + g, 0);
            const float2 high = gemm_coefficient<W>(coefficients, j_tile * 16 + g + 8, 0);
            auto combine = [](u32 hi_pair, u32 lo_pair, float2 coeff) -> u32 {
                const float2 hv = Operand::unpack(hi_pair);
                const float2 lv = Operand::unpack(lo_pair);
                return Operand::pack(seismic_fma_rn(coeff.y, lv.x, coeff.x * hv.x),
                                     seismic_fma_rn(coeff.y, lv.y, coeff.x * hv.y));
            };
            r[0] = combine(r[0], r_lo[0], low);
            r[2] = combine(r[2], r_lo[2], low);
            r[1] = combine(r[1], r_lo[1], high);
            r[3] = combine(r[3], r_lo[3], high);
        } else if constexpr (!W::DENSE) {
            const float2 low = gemm_coefficient<W>(coefficients, j_tile * 16 + g, step / STEPS);
            const float2 high = gemm_coefficient<W>(coefficients, j_tile * 16 + g + 8, step / STEPS);
            r[0] = dequantize_pair<Operand>(r[0], low);
            r[2] = dequantize_pair<Operand>(r[2], low);
            r[1] = dequantize_pair<Operand>(r[1], high);
            r[3] = dequantize_pair<Operand>(r[3], high);
        }
        b[local][0] = r[0];
        b[local][1] = r[2];
        b[local][2] = r[1];
        b[local][3] = r[3];
    }
}

template <class W>
__device__ __forceinline__ void gemm_widen_hacc(float (&acc)[2][4], const u32 (&hacc)[2][2]) {
    constexpr bool PRESCALE_F16_ACC = direct_operand_scale<W>();
    constexpr float WIDEN_SCALE = PRESCALE_F16_ACC ? 64.0f : 1.0f;
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const float2 lo = seismic_unpack_f16x2(hacc[h][0]);
        const float2 hi = seismic_unpack_f16x2(hacc[h][1]);
        if constexpr (PRESCALE_F16_ACC) {
            acc[h][0] = seismic_fma_rn(lo.x, WIDEN_SCALE, acc[h][0]);
            acc[h][1] = seismic_fma_rn(lo.y, WIDEN_SCALE, acc[h][1]);
            acc[h][2] = seismic_fma_rn(hi.x, WIDEN_SCALE, acc[h][2]);
            acc[h][3] = seismic_fma_rn(hi.y, WIDEN_SCALE, acc[h][3]);
        } else {
            acc[h][0] += lo.x;
            acc[h][1] += lo.y;
            acc[h][2] += hi.x;
            acc[h][3] += hi.y;
        }
    }
}

__device__ __forceinline__ u32 bf16x2_to_f16x2(u32 pair) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    u32 result;
    asm("{\n\t.reg .b32 lo, hi;\n\tshl.b32 lo, %1, 16;\n\tand.b32 hi, %1, 0xffff0000;\n\tcvt.rn.f16x2.f32 %0, hi, lo;\n\t}"
        : "=r"(result)
        : "r"(pair));
    return result;
#else
    const float2 v = seismic_unpack_bf16x2(pair);
    return seismic_pack_f16x2(v.x, v.y);
#endif
}

template <class Shape, class Operands = SemanticGemmOperands, class Weights, class CarryA, class CarryB>
__device__ __forceinline__ void gemm_multiply(float (&acc)[2][Shape::NJ][Shape::MI][2][4], const Weights &weights,
                                              int stage, u64 index, u32 warp, u32 lane, u32 live_tiles,
                                              CarryA (&carry_a)[Shape::NJ], CarryB (&carry_b)[Shape::NJ]) {
    static_assert(!Weights::STAGE_DENSE, "staged dense GEMM dispatches directly to gemm_multiply_dense_step");
    constexpr int PITCH = Shape::template A_PITCH<false, false, false, Weights::STAGE_DENSE>;
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    constexpr bool CONVERT_A = gemm_convert_a_to_f16<Operands>();
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    const u8 *base = weights.stage(stage);
    const u64 kb = weights.kbegin + index;
    const bool use_prev_carry = index > 0ull;
    weights.decode(stage, index, warp, wn * NJ * 16);
    const float *coefficients_a = weights.area(warp, 0);
    const float *coefficients_b = weights.area(warp, 1);
    constexpr bool SCALED_EXACT =
        (is_scaled_gemm<decltype(weights.wa)>() || (Weights::PAIR && is_scaled_gemm<decltype(weights.wb)>())) &&
        Operands::EXACT_CODES;
    if constexpr (SCALED_EXACT) {
        typename decltype(weights.wa)::Raw raw_a[NJ];
        typename decltype(weights.wb)::Raw raw_b[NJ];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const u32 row0 = (wn * NJ + j) * 16;
            const u64 tile = weights.tile0 + wn * NJ + j;
            raw_a[j] = gemm_raw(weights.wa, weights.codes(stage, 0, wn * NJ + j), weights.records(kb, 0),
                                Weights::RECORD_A, row0, tile, weights.tiles, kb, use_prev_carry, carry_a[j], lane);
            if constexpr (Weights::PAIR)
                raw_b[j] = gemm_raw(weights.wb, weights.codes(stage, 1, wn * NJ + j), weights.records(kb, 1),
                                    Weights::RECORD_B, row0, tile, weights.tiles, kb, use_prev_carry, carry_b[j], lane);
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            u32 a[2][MI][4];
#pragma unroll
            for (int local = 0; local < 2; ++local)
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    if (mi > 0 && (u32)mi >= live_tiles)
                        continue;
                    const int s = 2 * half + local;
                    const u32 row = wm * (MI * 16) + mi * 16;
                    seismic_ldmatrix_x4(a[local][mi], base + (row + lane % 16) * PITCH + (s * 16 + (lane / 16) * 8) * 2);
                    if constexpr (CONVERT_A) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const float2 v = seismic_unpack_bf16x2(a[local][mi][k]);
                            a[local][mi][k] = seismic_pack_f16x2(v.x, v.y);
                        }
                    }
                }
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const u32 row0 = (wn * NJ + j) * 16;
                gemm_tile_half<Shape, Operands, Weights::RECORD_A>(acc[0][j], weights.wa, raw_a[j], coefficients_a,
                                                                   weights.records(kb, 0), row0, kb, j, half, a,
                                                                   live_tiles);
                if constexpr (Weights::PAIR)
                    gemm_tile_half<Shape, Operands, Weights::RECORD_B>(acc[1][j], weights.wb, raw_b[j], coefficients_b,
                                                                       weights.records(kb, 1), row0, kb, j, half, a,
                                                                       live_tiles);
            }
        }
        return;
    }

    using Operand = typename Operands::Operand;
    constexpr bool USE_F16_ACC = gemm_use_f16_acc<Operands>();
    constexpr bool HALF_FP4_A = packets::nvfp4_operands<decltype(weights.wa)>::value;
    constexpr bool HALF_FP4_B = Weights::PAIR && packets::nvfp4_operands<decltype(weights.wb)>::value;
    constexpr bool HALF_TRELLIS_A = IsTrellisWeight<decltype(weights.wa)>::value;
    constexpr bool HALF_TRELLIS_B = Weights::PAIR && IsTrellisWeight<decltype(weights.wb)>::value;
    typename element::Select<HALF_FP4_A || HALF_TRELLIS_A, u32, typename decltype(weights.wa)::Raw>::type raw_a[NJ];
    typename element::Select<HALF_FP4_B || HALF_TRELLIS_B, u32, typename decltype(weights.wb)::Raw>::type raw_b[NJ];
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const u32 row0 = (wn * NJ + j) * 16;
        const u64 tile = weights.tile0 + wn * NJ + j;
        if constexpr (!HALF_FP4_A && !HALF_TRELLIS_A)
            raw_a[j] = gemm_raw(weights.wa, weights.codes(stage, 0, wn * NJ + j), weights.records(kb, 0),
                                Weights::RECORD_A, row0, tile, weights.tiles, kb, use_prev_carry, carry_a[j], lane);
        else
            raw_a[j] = 0u;
        if constexpr (Weights::PAIR) {
            if constexpr (!HALF_FP4_B && !HALF_TRELLIS_B)
                raw_b[j] = gemm_raw(weights.wb, weights.codes(stage, 1, wn * NJ + j), weights.records(kb, 1),
                                    Weights::RECORD_B, row0, tile, weights.tiles, kb, use_prev_carry, carry_b[j], lane);
            else
                raw_b[j] = 0u;
        }
    }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        u32 ba[NJ][2][4];
        u32 bb[NJ][2][4];
#pragma unroll
        for (int j = 0; j < NJ; ++j) {
            const u32 row0 = (wn * NJ + j) * 16;
            const u64 tile = weights.tile0 + wn * NJ + j;
            if constexpr (HALF_FP4_A) {
                const uint2 fp4_a =
                    decltype(weights.wa)::fp4_half_words(weights.codes(stage, 0, wn * NJ + j), lane, half);
                gemm_decode_half<Operands, Weights::RECORD_A>(
                    ba[j], weights.wa, fp4_a, coefficients_a, weights.records(kb, 0), row0, kb, j, half);
            } else if constexpr (HALF_TRELLIS_A) {
                const auto trellis_a = gemm_raw<false>(weights.wa, weights.codes(stage, 0, wn * NJ + j),
                                                       weights.records(kb, 0), Weights::RECORD_A, row0, tile,
                                                       weights.tiles, kb, use_prev_carry, carry_a[j], lane, half);
                gemm_decode_half<Operands, Weights::RECORD_A>(
                    ba[j], weights.wa, trellis_a, coefficients_a, weights.records(kb, 0), row0, kb, j, half);
            } else {
                gemm_decode_half<Operands, Weights::RECORD_A>(
                    ba[j], weights.wa, raw_a[j], coefficients_a, weights.records(kb, 0), row0, kb, j, half);
            }
            if constexpr (Weights::PAIR) {
                if constexpr (HALF_FP4_B) {
                    const uint2 fp4_b =
                        decltype(weights.wb)::fp4_half_words(weights.codes(stage, 1, wn * NJ + j), lane, half);
                    gemm_decode_half<Operands, Weights::RECORD_B>(
                        bb[j], weights.wb, fp4_b, coefficients_b, weights.records(kb, 1), row0, kb, j, half);
                } else if constexpr (HALF_TRELLIS_B) {
                    const auto trellis_b = gemm_raw<false>(weights.wb, weights.codes(stage, 1, wn * NJ + j),
                                                           weights.records(kb, 1), Weights::RECORD_B, row0, tile,
                                                           weights.tiles, kb, use_prev_carry, carry_b[j], lane, half);
                    gemm_decode_half<Operands, Weights::RECORD_B>(
                        bb[j], weights.wb, trellis_b, coefficients_b, weights.records(kb, 1), row0, kb, j, half);
                } else {
                    gemm_decode_half<Operands, Weights::RECORD_B>(
                        bb[j], weights.wb, raw_b[j], coefficients_b, weights.records(kb, 1), row0, kb, j, half);
                }
            }
        }
        auto run_mi = [&](int mi) {
            u32 ha[NJ][2][2];
            u32 hb[NJ][2][2];
            if constexpr (USE_F16_ACC) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    ha[j][0][0] = ha[j][0][1] = ha[j][1][0] = ha[j][1][1] = 0u;
                    if constexpr (Weights::PAIR)
                        hb[j][0][0] = hb[j][0][1] = hb[j][1][0] = hb[j][1][1] = 0u;
                }
            }
            const u32 row = wm * (MI * 16) + mi * 16;
#pragma unroll
            for (int local = 0; local < 2; ++local) {
                const int s = 2 * half + local;
                u32 a[4];
                seismic_ldmatrix_x4(a, base + (row + lane % 16) * PITCH + (s * 16 + (lane / 16) * 8) * 2);
                if constexpr (CONVERT_A) {
#pragma unroll
                    for (int k = 0; k < 4; ++k)
                        a[k] = bf16x2_to_f16x2(a[k]);
                }
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const u32 b0[2] = {ba[j][local][0], ba[j][local][1]};
                    const u32 b1[2] = {ba[j][local][2], ba[j][local][3]};
                    if constexpr (USE_F16_ACC) {
                        mma_f16_acc(ha[j][0], a, b0);
                        mma_f16_acc(ha[j][1], a, b1);
                        if constexpr (Weights::PAIR) {
                            const u32 wb0[2] = {bb[j][local][0], bb[j][local][1]};
                            const u32 wb1[2] = {bb[j][local][2], bb[j][local][3]};
                            mma_f16_acc(hb[j][0], a, wb0);
                            mma_f16_acc(hb[j][1], a, wb1);
                        }
                    } else {
                        Operand::mma(acc[0][j][mi][0], a, b0);
                        Operand::mma(acc[0][j][mi][1], a, b1);
                        if constexpr (Weights::PAIR) {
                            const u32 wb0[2] = {bb[j][local][0], bb[j][local][1]};
                            const u32 wb1[2] = {bb[j][local][2], bb[j][local][3]};
                            Operand::mma(acc[1][j][mi][0], a, wb0);
                            Operand::mma(acc[1][j][mi][1], a, wb1);
                        }
                    }
                }
            }
            if constexpr (USE_F16_ACC) {
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    gemm_widen_hacc<decltype(weights.wa)>(acc[0][j][mi], ha[j]);
                    if constexpr (Weights::PAIR)
                        gemm_widen_hacc<decltype(weights.wb)>(acc[1][j][mi], hb[j]);
                }
            }
        };
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) {
            if (mi > 0 && (u32)mi >= live_tiles)
                break;
            run_mi(mi);
        }
    }
}

// One warp's multiply of the share's staged k-block `index` (in stage
// `stage`) on FP4 tensor operations: decode each weight tile's B fragments
// once (`W::fp4_fragments`), then stream each live A tile via bank-conflict-
// free `ldmatrix.x4` (at 48-byte row pitch, with row scales placed at `+32` /
// `+36` by `(row & 8) >> 1` for bank-conflict-free scale reads) and issue its
// FP4 MMAs across both 8-row halves (and both streams when paired). Streaming
// A one tile at a time cuts fragment register pressure from 5*MI (40 regs at
// BM=128) to 5 regs, eliminating spills in paired BM=128 and enabling 2
// CTAs/SM in down (BM=128) and expand (BM=64).
template <class Shape, class Weights>
__device__ __forceinline__ void gemm_multiply_fp4(float (&acc)[2][Shape::NJ][Shape::MI][2][4],
                                                  const Weights &weights, int stage, u64 index, u32 warp, u32 lane,
                                                  u32 live_tiles) {
    static_assert(packets::nvfp4_operands<decltype(weights.wa)>::value &&
                      (!Weights::PAIR || packets::nvfp4_operands<decltype(weights.wb)>::value),
                  "FP4 tensor operations multiply W4A4 NVFP4 weights");
    constexpr int PITCH = Shape::template A_PITCH<false, true>;
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    const u32 g = lane / 4, t = lane % 4;
    const u8 *base = weights.stage(stage);
    const u8 *a_base = base + (wm * (MI * 16) + (lane & 15u)) * PITCH + (lane >> 4) * 16;
    const u32 sa_row = wm * (MI * 16) + g + (t == 1 ? 8u : 0u);
    const u8 *sa_base = base + sa_row * PITCH + 32u + ((sa_row & 8u) >> 1);
    const u64 kb = weights.kbegin + index;
    const bool full_tiles = live_tiles >= (u32)MI;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const u32 row0 = (wn * NJ + j) * 16;
        u32 ba[2][2], sba[2];
        decltype(weights.wa)::template fp4_fragments<Weights::RECORD_A>(
            weights.codes(stage, 0, wn * NJ + j), weights.records(kb, 0), row0, kb, lane, ba, sba);
        u32 bb[2][2], sbb[2];
        if constexpr (Weights::PAIR)
            decltype(weights.wb)::template fp4_fragments<Weights::RECORD_B>(
                weights.codes(stage, 1, wn * NJ + j), weights.records(kb, 1), row0, kb, lane, bb, sbb);
        auto issue = [&](int mi, const u32 (&a)[4], u32 sa) {
            mma_fp4(acc[0][j][mi][0], a, ba[0], sa, sba[0]);
            mma_fp4(acc[0][j][mi][1], a, ba[1], sa, sba[1]);
            if constexpr (Weights::PAIR) {
                mma_fp4(acc[1][j][mi][0], a, bb[0], sa, sbb[0]);
                mma_fp4(acc[1][j][mi][1], a, bb[1], sa, sbb[1]);
            }
        };
        if (full_tiles) {
            if constexpr (Weights::PAIR && MI >= 2) {
                u32 a[2][4];
                u32 sa[2];
                seismic_ldmatrix_x4(a[0], a_base);
                sa[0] = *reinterpret_cast<const u32 *>(sa_base);
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    if (mi + 1 < MI) {
                        seismic_ldmatrix_x4(a[(mi + 1) & 1], a_base + (mi + 1) * (16 * PITCH));
                        sa[(mi + 1) & 1] = *reinterpret_cast<const u32 *>(sa_base + (mi + 1) * (16 * PITCH));
                    }
                    issue(mi, a[mi & 1], sa[mi & 1]);
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    u32 a[4];
                    seismic_ldmatrix_x4(a, a_base + mi * (16 * PITCH));
                    const u32 sa = *reinterpret_cast<const u32 *>(sa_base + mi * (16 * PITCH));
                    issue(mi, a, sa);
                }
            }
        } else {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                if (mi > 0 && (u32)mi >= live_tiles)
                    break;
                u32 a[4];
                seismic_ldmatrix_x4(a, a_base + mi * (16 * PITCH));
                const u32 sa = *reinterpret_cast<const u32 *>(sa_base + mi * (16 * PITCH));
                issue(mi, a, sa);
            }
        }
    }
}

// D += A B over one 32-value half on SM120 MXFP8 tensor operations
// (`mxf8f6f4`, `scale_vec::1X`, `ue8m0`): `BID` (0 or 1) selects byte 0
// (k 0..31) or byte 1 (k 32..63) of the UE8M0 scale words `sa` (row g on
// lane t = 0, row g + 8 on t = 1) and `sb` (column g on lane t = 0).
template <int BID>
__device__ __forceinline__ void mma_mxfp8(float (&d)[4], const u32 (&a)[4], const u32 (&b)[2], u32 sa, u32 sb) {
#if PROJECTION_FP4_MMA
    if constexpr (BID == 0) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32."
                     "ue8m0 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
    } else {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32."
                     "ue8m0 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {1, 0}, %11, {1, 0};"
                     : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
    }
#endif
}

// One warp's multiply of the share's staged k-block `index` (in stage `stage`)
// on SM120 MXFP8 tensor operations: loads each tile's UE8M0 scale pair once,
// streams `ldmatrix.x4` across `mi` at 64-byte XOR-swizzled pitch (`a_base0`,
// `a_base1`), and reads batched activation scale words from `a_scales`.
template <class Shape, class Weights>
__device__ __forceinline__ void gemm_multiply_mxfp8(float (&acc)[2][Shape::NJ][Shape::MI][2][4],
                                                    const Weights &weights, int stage, u64 index, u32 warp, u32 lane,
                                                    u32 live_tiles) {
    static_assert(packets::mxfp8_operands<decltype(weights.wa)>::value &&
                      (!Weights::PAIR || packets::mxfp8_operands<decltype(weights.wb)>::value),
                  "MXFP8 tensor operations multiply W8A8 MXFP8 weights");
    constexpr int PITCH = Shape::template A_PITCH<false, false, true>;
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    const u32 g = lane / 4, t = lane % 4;
    const u64 kb = weights.kbegin + index;
    const u8 *base = weights.stage(stage);
    const u32 a_swiz = (lane >> 1) & 3u;
    const u8 *a_base0 = base + (wm * (MI * 16) + (lane & 15u)) * PITCH + (((lane >> 4) + 0u) ^ a_swiz) * 16u;
    const u8 *a_base1 = base + (wm * (MI * 16) + (lane & 15u)) * PITCH + (((lane >> 4) + 2u) ^ a_swiz) * 16u;
    const u8 *sa_base = weights.a_scales(kb) + (wm * (MI * 16) + g + (t == 1 ? 8u : 0u)) * 16u + (kb & 7ull) * 2u;
    const bool full_tiles = live_tiles >= (u32)MI;
#pragma unroll
    for (int j = 0; j < NJ; ++j) {
        const u32 row0 = (wn * NJ + j) * 16;
        u32 sba[2];
        weights.wa.template mxfp8_scales<Weights::RECORD_A>(weights.records(kb, 0), row0, kb, lane, sba);
        u32 sbb[2];
        if constexpr (Weights::PAIR)
            weights.wb.template mxfp8_scales<Weights::RECORD_B>(weights.records(kb, 1), row0, kb, lane, sbb);
        const u8 *chunk_a = weights.codes(stage, 0, wn * NJ + j);
        const u8 *chunk_b = Weights::PAIR ? weights.codes(stage, 1, wn * NJ + j) : nullptr;
        auto issue = [&](int h, int mi, const u32 (&a)[4], const u32 (&ba)[2][2], const u32 (&bb)[2][2], u32 sa) {
            if (h == 0) {
                mma_mxfp8<0>(acc[0][j][mi][0], a, ba[0], sa, sba[0]);
                mma_mxfp8<0>(acc[0][j][mi][1], a, ba[1], sa, sba[1]);
                if constexpr (Weights::PAIR) {
                    mma_mxfp8<0>(acc[1][j][mi][0], a, bb[0], sa, sbb[0]);
                    mma_mxfp8<0>(acc[1][j][mi][1], a, bb[1], sa, sbb[1]);
                }
            } else {
                mma_mxfp8<1>(acc[0][j][mi][0], a, ba[0], sa, sba[0]);
                mma_mxfp8<1>(acc[0][j][mi][1], a, ba[1], sa, sba[1]);
                if constexpr (Weights::PAIR) {
                    mma_mxfp8<1>(acc[1][j][mi][0], a, bb[0], sa, sbb[0]);
                    mma_mxfp8<1>(acc[1][j][mi][1], a, bb[1], sa, sbb[1]);
                }
            }
        };
        if (full_tiles) {
            u32 sa_h[MI <= 2 ? MI : 1];
            if constexpr (MI <= 2) {
#pragma unroll
                for (int mi = 0; mi < MI; ++mi)
                    sa_h[mi] = (u32)*reinterpret_cast<const u16 *>(sa_base + mi * (16 * 16));
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                u32 ba[2][2], bb[2][2];
                decltype(weights.wa)::mxfp8_half_fragments(chunk_a, h, lane, ba);
                if constexpr (Weights::PAIR)
                    decltype(weights.wb)::mxfp8_half_fragments(chunk_b, h, lane, bb);
                const u8 *a_hbase = (h == 0) ? a_base0 : a_base1;
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    u32 a[4];
                    seismic_ldmatrix_x4(a, a_hbase + mi * (16 * PITCH));
                    const u32 sa = (MI <= 2) ? sa_h[mi] : (u32)*reinterpret_cast<const u16 *>(sa_base + mi * (16 * 16));
                    issue(h, mi, a, ba, bb, sa);
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                u32 ba[2][2], bb[2][2];
                decltype(weights.wa)::mxfp8_half_fragments(chunk_a, h, lane, ba);
                if constexpr (Weights::PAIR)
                    decltype(weights.wb)::mxfp8_half_fragments(chunk_b, h, lane, bb);
                const u8 *a_hbase = (h == 0) ? a_base0 : a_base1;
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    if (mi > 0 && (u32)mi >= live_tiles)
                        break;
                    u32 a[4];
                    seismic_ldmatrix_x4(a, a_hbase + mi * (16 * PITCH));
                    const u32 sa = (u32)*reinterpret_cast<const u16 *>(sa_base + mi * (16 * 16));
                    issue(h, mi, a, ba, bb, sa);
                }
            }
        }
    }
}

// One GEMM block over segment-local block column `nblock` (tiles
// [8 * nblock, 8 * nblock + 8)), activation rows [BM * gemm_band(), ...) of
// `source` (the A-typed input [M, K], staged or in place) and K share `part`
// of `parts` (split-K: the epilogue is then a `PartialStore` and
// `split_finalize` applies the real one). Rows at or past M read zeros; a warp
// whose rows all lie there decodes and multiplies nothing.
template <class Shape, class Operands = SemanticGemmOperands, class Rows, class WA, class WB, class Epi,
          class RowMaxT = NoRowAmax>
__device__ __forceinline__ void gemm_segment(u8 *shared, const Rows &source, u32 M, u64 K, u64 nblock, u64 rows,
                                             const WA &wa, const WB &wb, const Epi &epi, u64 part = 0,
                                             u64 parts = 1, const RowMaxT &row_max = RowMaxT{}) {
    using Weights = GemmWeights<Shape, WA, WB, false, Operands::FP4, Operands::MXFP8>;
    constexpr int LOADERS = Shape::LOADERS;
    constexpr int PITCH = Shape::template A_PITCH<false, Operands::FP4, Operands::MXFP8, Weights::STAGE_DENSE>;
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    const u32 lane = threadIdx.x % 32;
    const u32 warp = threadIdx.x / 32;
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    const u64 m0 = gemm_band<Shape>() * Shape::BM;
    const u64 tile0 = nblock * 8;
    const u64 kbegin = K / 64 * part / parts;
    const u64 kblocks = K / 64 * (part + 1) / parts - kbegin;
    const Weights weights{shared, wa, wb, tile0, (rows + 15) / 16, kbegin, K / 64};
    const u64 warp_m0 = m0 + wm * (MI * 16);
    const bool active = warp_m0 < M;
    const u32 live_tiles = active ? ((u32)min((u64)(M - warp_m0), (u64)(MI * 16)) + 15u) / 16u : 0u;
    const u32 block_live_rows = m0 < M ? (u32)min((u64)(M - m0), (u64)Shape::BM) : 0u;
    const u32 block_live_padded = (block_live_rows + 15u) & ~15u;

    // The loader set of the share's k-block `index` issues its stage: the
    // loaders' other warps multiply meanwhile, their tensor pipes busy while
    // the loaders stall on the load-store unit (ROTATE is tuned: the best set
    // size depends on the representation's copy and decode work).
    const u32 loader = threadIdx.x % LOADERS;
    // A loader's activation chunks (16 bytes of one tile row per k-block)
    // keep their rows across k-blocks, so their addresses are formed once;
    // a chunk past M reads zeros from a valid address. For `ActivationRows`
    // under `STAGE_DENSE`, walk from one base pointer + constant row step
    // (matching `load_dense_b`) so `ROTATE=2` keeps <= 128 regs with 0 spills.
    constexpr bool STRIDED_DENSE_A = Same<Rows, ActivationRows>::value && Weights::STAGE_DENSE;
    constexpr bool NEEDS_ACT_CHUNKS = !STRIDED_DENSE_A && !Operands::FP4 && !Operands::MXFP8;
    constexpr int CHUNKS = Shape::BM * 8 / LOADERS;
    constexpr int A_ARRAY_LEN = NEEDS_ACT_CHUNKS ? CHUNKS : 1;
    static_assert(!NEEDS_ACT_CHUNKS || CHUNKS <= 16, "activation chunk bitmasks fit in u16 halves of u32");
    const u8 *chunk[A_ARRAY_LEN];
    u32 chunk_mask = 0u; // low 16 bits: needed, high 16 bits: valid
    if constexpr (NEEDS_ACT_CHUNKS) {
#pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            const int c = (int)loader + i * LOADERS;
            const u32 local_row = (u32)(c / 8);
            const u32 row = m0 + local_row;
            const bool is_valid = row < M;
            if (is_valid)
                chunk_mask |= 1u << (16 + i);
            if (local_row < block_live_padded)
                chunk_mask |= 1u << i;
            chunk[i] = source.row(is_valid ? row : 0) + (c % 8) * 16;
        }
    }
    // Packed NVFP4 operand rows (`Fp4GemmOperands`) stage a row's 32 code
    // bytes (2 x 16 B chunks) and 4 scale bytes (at +32) into a compact
    // 48-byte SMEM row without modulo/div-by-3 indexing.
    constexpr int FP4_CODES = Operands::FP4 ? (Shape::BM * 2 + LOADERS - 1) / LOADERS : 1;
    constexpr int FP4_SCALES = Operands::FP4 ? (Shape::BM + LOADERS - 1) / LOADERS : 1;
    const u8 *fp4_code_ptr[FP4_CODES];
    bool fp4_code_present[FP4_CODES];
    bool fp4_code_needed[FP4_CODES];
    const u8 *fp4_scale_ptr[FP4_SCALES];
    bool fp4_scale_present[FP4_SCALES];
    bool fp4_scale_needed[FP4_SCALES];
    if constexpr (Operands::FP4) {
#pragma unroll
        for (int i = 0; i < FP4_CODES; ++i) {
            const int c = (int)loader + i * LOADERS;
            const u32 local_row = (u32)(c >> 1);
            const u64 row = m0 + local_row;
            fp4_code_present[i] = c < Shape::BM * 2 && row < M;
            fp4_code_needed[i] = c < Shape::BM * 2 && local_row < block_live_padded;
            fp4_code_ptr[i] = source.row(fp4_code_present[i] ? row : 0) + (c & 1) * 16;
        }
#pragma unroll
        for (int i = 0; i < FP4_SCALES; ++i) {
            const int c = (int)loader + i * LOADERS;
            const u64 row = m0 + (u32)c;
            fp4_scale_present[i] = c < Shape::BM && row < M;
            fp4_scale_needed[i] = c < Shape::BM && (u32)c < block_live_padded;
            fp4_scale_ptr[i] = source.row(fp4_scale_present[i] ? row : 0) + PackedRows::scales(K);
        }
    }
    // Packed MXFP8 operand rows (`Mxfp8GemmOperands`): each quad of 4 lanes
    // sharing a row deduplicates `source.row()` via warp shuffle, stages 64
    // XOR-swizzled code bytes (`A_PITCH=64`) and batches 8 k-blocks of 2B
    // activation scales via 16-byte `cp.async` into double-buffered `a_scales`.
    constexpr int MXFP8_CHUNKS = Operands::MXFP8 ? (Shape::BM * 4 + LOADERS - 1) / LOADERS : 1;
    const u8 *mxfp8_code_ptr[MXFP8_CHUNKS];
    bool mxfp8_code_present[MXFP8_CHUNKS];
    bool mxfp8_code_needed[MXFP8_CHUNKS];
    if constexpr (Operands::MXFP8) {
        static_assert(LOADERS % 32 == 0 && (LOADERS & 3u) == 0u,
                      "loader warp size aligns with MXFP8 activation chunks per row");
#pragma unroll
        for (int i = 0; i < MXFP8_CHUNKS; ++i) {
            const int c = (int)loader + i * LOADERS;
            const u32 local_row = (u32)c >> 2;
            const u64 row = m0 + local_row;
            mxfp8_code_present[i] = c < Shape::BM * 4 && row < M;
            mxfp8_code_needed[i] = c < Shape::BM * 4 && local_row < block_live_padded;
            const u64 raw_ptr = ((lane & 3u) == 0u)
                                    ? reinterpret_cast<u64>(source.row(mxfp8_code_present[i] ? row : 0))
                                    : 0ull;
            const u32 lo = __shfl_sync(0xffffffffu, (u32)raw_ptr, lane & ~3u);
            const u32 hi = __shfl_sync(0xffffffffu, (u32)(raw_ptr >> 32), lane & ~3u);
            mxfp8_code_ptr[i] = reinterpret_cast<const u8 *>(((u64)hi << 32) | lo) + (c & 3) * 16;
        }
    }
    constexpr int LAYOUT_BYTES = Shape::template LAYOUT_BYTES<WA, WB, false, Operands::FP4, Operands::MXFP8>;
    constexpr bool HOIST_ROW_GLOBAL_SMEM =
        Operands::FP4 && Shape::BM <= Shape::THREADS && Shape::BM * 4 <= LAYOUT_BYTES;
    float fp4_row_global = 1.0f;
    if constexpr (HOIST_ROW_GLOBAL_SMEM) {
        if (threadIdx.x < block_live_rows)
            fp4_row_global = PackedRows::global(source.row(m0 + threadIdx.x), K);
    }
    // Packed NVFP4 / MXFP8 operand rows are owned staging, aligned as `form_row`
    // lays them out; the activation rows are a view, whose alignment is read once.
    const bool wide = Operands::FP4 || Operands::MXFP8 || source.wide();
    // Stage k-block `kb`'s activation rows into stage `base` (and MXFP8 batched scales into `scale_base`).
    auto load_rows = [&](u8 *base, u8 *scale_base, u64 kb, bool init_scales) {
        if constexpr (Operands::FP4) {
#pragma unroll
            for (int i = 0; i < FP4_CODES; ++i) {
                if (!fp4_code_needed[i])
                    continue;
                const int c = (int)loader + i * LOADERS;
                seismic_cp_async_16_zfill(base + (c >> 1) * PITCH + (c & 1) * 16, fp4_code_ptr[i] + kb * 32,
                                          fp4_code_present[i] ? 16u : 0u);
            }
#pragma unroll
            for (int i = 0; i < FP4_SCALES; ++i) {
                if (!fp4_scale_needed[i])
                    continue;
                const int c = (int)loader + i * LOADERS;
                cp_async_4_zfill(base + c * PITCH + 32u + ((c & 8u) >> 1), fp4_scale_ptr[i] + kb * 4,
                                 fp4_scale_present[i] ? 4u : 0u);
            }
        } else if constexpr (Operands::MXFP8) {
#pragma unroll
            for (int i = 0; i < MXFP8_CHUNKS; ++i) {
                if (!mxfp8_code_needed[i])
                    continue;
                const u32 c = loader + (u32)(i * LOADERS);
                const u32 r = c >> 2;
                const u32 swiz = (c & 3u) ^ ((r >> 1) & 3u);
                seismic_cp_async_16_zfill(base + r * PITCH + swiz * 16u, mxfp8_code_ptr[i] + kb * 64ull,
                                          mxfp8_code_present[i] ? 16u : 0u);
            }
            if (init_scales || (kb & 7ull) == 0ull) {
                const u64 scales_off = PackedMxfp8Rows::scales(K);
                const u64 batch_kb = kb & ~7ull;
                const u32 rem_bytes = (u32)(weights.ktotal - batch_kb) * 2u;
                const u32 src_bytes = rem_bytes < 16u ? rem_bytes : 16u;
#pragma unroll
                for (int i = 0; i < MXFP8_CHUNKS; ++i) {
                    if ((loader & 3u) != 0u || !mxfp8_code_needed[i])
                        continue;
                    const u32 r = (loader + (u32)(i * LOADERS)) >> 2;
                    seismic_cp_async_16_zfill(scale_base + r * 16u,
                                              mxfp8_code_ptr[i] + scales_off + batch_kb * 2ull,
                                              mxfp8_code_present[i] ? src_bytes : 0u);
                }
            }
        } else if constexpr (STRIDED_DENSE_A) {
            const u32 a_local_row0 = loader / 8;
            const u32 a_col_bytes = (loader % 8) * 16;
            const u32 a_swizzled_col_bytes = ((loader % 8) ^ (a_local_row0 & 7u)) * 16;
            const u64 a_row_step_rows = (u64)(LOADERS / 8);
            const u64 a_row_step_bytes = a_row_step_rows * source.stride * 2;
            u32 local_row = a_local_row0;
            u64 row = m0 + a_local_row0;
            u8 *dst = base + a_local_row0 * PITCH + a_swizzled_col_bytes;
            if (wide) {
                const u8 *src = source.act + row * source.stride * 2 + a_col_bytes + kb * 128;
#pragma unroll
                for (int i = 0; i < CHUNKS; ++i) {
                    if (local_row < block_live_padded) {
                        const bool ok = row < M;
                        seismic_cp_async_16_zfill(dst, ok ? src : source.act, ok ? 16u : 0u);
                    }
                    src += a_row_step_bytes;
                    dst += (LOADERS / 8) * PITCH;
                    local_row += (u32)a_row_step_rows;
                    row += a_row_step_rows;
                }
            } else {
#pragma unroll
                for (int i = 0; i < CHUNKS; ++i) {
                    if (local_row < block_live_padded) {
                        u32 w[4] = {0u, 0u, 0u, 0u};
                        if (row < M) {
                            const u16 *values =
                                reinterpret_cast<const u16 *>(source.act + row * source.stride * 2 + a_col_bytes + kb * 128);
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                w[j] = (u32)values[2 * j] | (u32)values[2 * j + 1] << 16;
                        }
                        *reinterpret_cast<uint4 *>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
                    }
                    dst += (LOADERS / 8) * PITCH;
                    local_row += (u32)a_row_step_rows;
                    row += a_row_step_rows;
                }
            }
        } else if (wide) {
#pragma unroll
            for (int i = 0; i < CHUNKS; ++i) {
                if (((chunk_mask >> i) & 1u) == 0u)
                    continue;
                const int c = (int)loader + i * LOADERS;
                const int local_row = c / 8;
                const int col_chunk = Weights::STAGE_DENSE ? ((c % 8) ^ (local_row & 7)) : (c % 8);
                seismic_cp_async_16_zfill(base + local_row * PITCH + col_chunk * 16, chunk[i] + kb * 128,
                                          ((chunk_mask >> (16 + i)) & 1u) ? 16u : 0u);
            }
        } else {
            // Rows off 16-byte alignment (a view's base or stride): each
            // chunk's eight 16-bit values, loaded singly.
#pragma unroll
            for (int i = 0; i < CHUNKS; ++i) {
                if (((chunk_mask >> i) & 1u) == 0u)
                    continue;
                const int c = (int)loader + i * LOADERS;
                const int local_row = c / 8;
                const int col_chunk = Weights::STAGE_DENSE ? ((c % 8) ^ (local_row & 7)) : (c % 8);
                u32 w[4] = {0u, 0u, 0u, 0u};
                if ((chunk_mask >> (16 + i)) & 1u) {
                    const u16 *values = reinterpret_cast<const u16 *>(chunk[i] + kb * 128);
#pragma unroll
                    for (int j = 0; j < 4; ++j)
                        w[j] = (u32)values[2 * j] | (u32)values[2 * j + 1] << 16;
                }
                *reinterpret_cast<uint4 *>(base + local_row * PITCH + col_chunk * 16) =
                    make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
    };
    // Cooperative SMEM staging for single-stream 16-bit dense weights:
    // 128 weight rows x 64 values (8 x 16-byte chunks/row) at 128-byte
    // XOR-swizzled pitch. Computed from one base pointer + constant row step
    // (saving ~20 regs vs an array of per-chunk pointers); `(LOADERS / 8)` is a
    // multiple of 8 so the XOR swizzle offset is loop-invariant.
    static_assert(!Weights::STAGE_DENSE || (LOADERS / 8) % 8 == 0,
                  "swizzled dense B loader step must preserve row mod 8");
    constexpr int B_CHUNKS = Weights::STAGE_DENSE ? (128 * 8 / LOADERS) : 1;
    bool wide_b = false;
    const u32 b_local_row0 = loader / 8;
    const u32 b_col_bytes = (loader % 8) * 16;
    const u32 b_swizzled_col_bytes = ((loader % 8) ^ (b_local_row0 & 7u)) * 16;
    const u64 b_row_step_rows = (u64)(LOADERS / 8);
    u64 b_row_step_bytes = 0;
    const u8 *b_ptr0 = nullptr;
    if constexpr (Weights::STAGE_DENSE) {
        if constexpr (IsConcatDense16<WA>::value) {
            wide_b = wa.w0.col_stride == 1 && wa.w0.stride % 8 == 0 && ((u64)wa.w0.base & 15) == 0 &&
                     (wa.rows == wa.rows0 || (wa.w1.col_stride == 1 && wa.w1.stride % 8 == 0 &&
                                              ((u64)wa.w1.base & 15) == 0));
        } else {
            wide_b = wa.col_stride == 1 && wa.stride % 8 == 0 && ((u64)wa.base & 15) == 0;
            b_row_step_bytes = b_row_step_rows * wa.stride * 2;
            b_ptr0 = wa.base + ((u64)tile0 * 16 + b_local_row0) * wa.stride * 2 + b_col_bytes;
        }
    }
    auto load_dense_b = [&](u8 *b_base, u64 kb) {
        if constexpr (Weights::STAGE_DENSE) {
            if constexpr (IsConcatDense16<WA>::value) {
                const u64 b_rows = rows < wa.rows ? rows : wa.rows;
                u64 row = (u64)tile0 * 16 + b_local_row0;
                u8 *dst = b_base + b_local_row0 * Shape::DENSE_PITCH + b_swizzled_col_bytes;
                if (wide_b) {
#pragma unroll
                    for (int i = 0; i < B_CHUNKS; ++i) {
                        const bool ok = row < b_rows;
                        const bool in0 = row < wa.rows0;
                        const u8 *src = ok ? (in0 ? (wa.w0.base + row * wa.w0.stride * 2 + kb * 128 + b_col_bytes)
                                                  : (wa.w1.base + (row - wa.rows0) * wa.w1.stride * 2 + kb * 128 + b_col_bytes))
                                           : wa.w0.base;
                        seismic_cp_async_16_zfill(dst, src, ok ? 16u : 0u);
                        dst += (LOADERS / 8) * Shape::DENSE_PITCH;
                        row += b_row_step_rows;
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < B_CHUNKS; ++i) {
                        u32 w[4] = {0u, 0u, 0u, 0u};
                        if (row < b_rows) {
                            const u64 k0 = kb * 64 + (u32)(loader % 8) * 8;
                            if (row < wa.rows0) {
                                const u8 *line = wa.w0.base + row * wa.w0.stride * 2;
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const u32 lo = *reinterpret_cast<const u16 *>(line + (k0 + 2 * j) * wa.w0.col_stride * 2);
                                    const u32 hi = *reinterpret_cast<const u16 *>(line + (k0 + 2 * j + 1) * wa.w0.col_stride * 2);
                                    w[j] = lo | (hi << 16);
                                }
                            } else {
                                const u64 r1 = row - wa.rows0;
                                const u8 *line = wa.w1.base + r1 * wa.w1.stride * 2;
#pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    const u32 lo = *reinterpret_cast<const u16 *>(line + (k0 + 2 * j) * wa.w1.col_stride * 2);
                                    const u32 hi = *reinterpret_cast<const u16 *>(line + (k0 + 2 * j + 1) * wa.w1.col_stride * 2);
                                    w[j] = lo | (hi << 16);
                                }
                            }
                        }
                        *reinterpret_cast<uint4 *>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
                        dst += (LOADERS / 8) * Shape::DENSE_PITCH;
                        row += b_row_step_rows;
                    }
                }
            } else {
                const u64 b_rows = rows < wa.rows ? rows : wa.rows;
                if (wide_b) {
                    const u8 *src = b_ptr0 + kb * 128;
                    u64 row = (u64)tile0 * 16 + b_local_row0;
                    u8 *dst = b_base + b_local_row0 * Shape::DENSE_PITCH + b_swizzled_col_bytes;
#pragma unroll
                    for (int i = 0; i < B_CHUNKS; ++i) {
                        const bool ok = row < b_rows;
                        seismic_cp_async_16_zfill(dst, ok ? src : wa.base, ok ? 16u : 0u);
                        src += b_row_step_bytes;
                        dst += (LOADERS / 8) * Shape::DENSE_PITCH;
                        row += b_row_step_rows;
                    }
                } else {
                    u64 row = (u64)tile0 * 16 + b_local_row0;
                    u8 *dst = b_base + b_local_row0 * Shape::DENSE_PITCH + b_swizzled_col_bytes;
#pragma unroll
                    for (int i = 0; i < B_CHUNKS; ++i) {
                        u32 w[4] = {0u, 0u, 0u, 0u};
                        if (row < b_rows) {
                            const u8 *line = wa.base + row * wa.stride * 2;
                            const u64 k0 = kb * 64 + (u32)(loader % 8) * 8;
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const u32 lo = *reinterpret_cast<const u16 *>(line + (k0 + 2 * j) * wa.col_stride * 2);
                                const u32 hi = *reinterpret_cast<const u16 *>(line + (k0 + 2 * j + 1) * wa.col_stride * 2);
                                w[j] = lo | (hi << 16);
                            }
                        }
                        *reinterpret_cast<uint4 *>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
                        dst += (LOADERS / 8) * Shape::DENSE_PITCH;
                        row += b_row_step_rows;
                    }
                }
            }
        }
    };
    constexpr bool DENSE_F16_ACC = Weights::STAGE_DENSE && gemm_use_f16_acc<Operands>();
    u32 dense_hacc[DENSE_F16_ACC ? NJ : 1][DENSE_F16_ACC ? MI : 1][2][2];
    if constexpr (DENSE_F16_ACC) {
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int mi = 0; mi < MI; ++mi) {
                dense_hacc[j][mi][0][0] = 0u;
                dense_hacc[j][mi][0][1] = 0u;
                dense_hacc[j][mi][1][0] = 0u;
                dense_hacc[j][mi][1][1] = 0u;
            }
    }
    typename GemmCarryOf<WA>::type carry_a[NJ];
    typename GemmCarryOf<WB>::type carry_b[NJ];
    auto multiply = [&](float (&acc)[2][NJ][MI][2][4], int stage, u64 index) {
        if constexpr (Operands::FP4)
            gemm_multiply_fp4<Shape>(acc, weights, stage, index, warp, lane, live_tiles);
        else if constexpr (Operands::MXFP8)
            gemm_multiply_mxfp8<Shape>(acc, weights, stage, index, warp, lane, live_tiles);
        else if constexpr (Weights::STAGE_DENSE) {
            gemm_multiply_dense_step<Shape, Operands>(acc, dense_hacc, weights, stage, warp, lane, live_tiles);
            if constexpr (DENSE_F16_ACC)
                gemm_widen_dense_f16_acc<Shape>(acc, dense_hacc, live_tiles);
        } else
            gemm_multiply<Shape, Operands>(acc, weights, stage, index, warp, lane, live_tiles, carry_a, carry_b);
    };
    // `index` counts k-blocks of this share.
    const auto copies = weights.template loader<LOADERS, Shape::SPAN>(loader);
    auto load = [&](int stage, u64 index, bool init_scales) {
        if (threadIdx.x / LOADERS != index % Shape::ROTATE)
            return;
        const u64 kb = kbegin + index;
        u8 *scale_base = Operands::MXFP8 ? weights.a_scales(kb) : nullptr;
        load_rows(weights.stage(stage), scale_base, kb, init_scales);
        load_dense_b(weights.stage(stage) + Weights::ROWS, kb);
        copies.load(weights, stage, index);
    };

    float acc[2][NJ][MI][2][4];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc[s][j][mi][h][e] = 0.0f;

    if constexpr (Shape::SPAN == 1) {
#pragma unroll
        for (int s = 0; s < Shape::STAGES - 1; ++s) {
            if ((u64)s < kblocks)
                load(s, s, s == 0);
            seismic_cp_async_commit();
        }
        int stage = 0;
        int next_stage = Shape::STAGES - 1;
        for (u64 kb = 0; kb < kblocks; ++kb) {
            seismic_cp_async_wait<Shape::STAGES - 2>();
            __syncthreads();
            const u64 next = kb + Shape::STAGES - 1;
            if (next < kblocks)
                load(next_stage, next, false);
            seismic_cp_async_commit();
            if (active)
                multiply(acc, stage, kb);
            if (++stage == Shape::STAGES)
                stage = 0;
            if (++next_stage == Shape::STAGES)
                next_stage = 0;
        }
    } else {
        // Spans of SPAN k-blocks rotate through STAGES / SPAN span slots: the
        // span `slots - 1` ahead is issued while one span is multiplied.
        constexpr int SPAN = Shape::SPAN;
        constexpr int SLOTS = Shape::STAGES / SPAN;
        const u64 spans = (kblocks + SPAN - 1) / SPAN;
        auto load_span = [&](int slot, u64 span) {
            const u64 index = span * SPAN;
            const u64 count = min((u64)SPAN, kblocks - index);
            for (u64 d = 0; d < count; ++d) {
                const u64 kb = kbegin + index + d;
                u8 *scale_base = Operands::MXFP8 ? weights.a_scales(kb) : nullptr;
                load_rows(weights.stage(slot * SPAN + (int)d), scale_base, kb, index + d == 0);
                load_dense_b(weights.stage(slot * SPAN + (int)d) + Weights::ROWS, kb);
            }
            copies.load(weights, slot * SPAN, index, count);
        };
#pragma unroll
        for (int s = 0; s < SLOTS - 1; ++s) {
            if ((u64)s < spans)
                load_span(s, s);
            seismic_cp_async_commit();
        }
        for (u64 span = 0; span < spans; ++span) {
            seismic_cp_async_wait<SLOTS - 2>();
            __syncthreads();
            const u64 next = span + SLOTS - 1;
            if (next < spans)
                load_span((int)(next % SLOTS), next);
            seismic_cp_async_commit();
            if (active) {
#pragma unroll
                for (int d = 0; d < SPAN; ++d) {
                    const u64 kb = span * SPAN + d;
                    if (kb < kblocks)
                        multiply(acc, (int)(span % SLOTS) * SPAN + d, kb);
                }
            }
        }
    }
    seismic_cp_async_wait<0>();
    if constexpr (Operands::FP4 && !HOIST_ROW_GLOBAL_SMEM) {
        gemm_publish(acc, m0 + wm * (MI * 16), tile0 + wn * NJ, M, rows, RowGlobal<Rows, Epi>{source, K, epi}, row_max);
    } else {
        gemm_publish_block<Shape, LAYOUT_BYTES, HOIST_ROW_GLOBAL_SMEM>(shared, fp4_row_global, block_live_rows, acc, m0,
                                                                       tile0, M, rows, epi, row_max);
    }
}

// Whether the int8 GEMM's weights W fold a bias per 16-code group: its
// activation term d_x sum q_x over each group's 16 codes, which the 32-code
// staged groups do not hold (`gemm_s8_sums`).
template <class W> __host__ __device__ constexpr bool gemm_s8_group_sums() { return W::BIAS && W::GROUP < 32; }

// d_x sum q_x of each 16-code group `part` of one 32-code half of a warp's
// activation rows (rows g, g + 8 of each m16 tile), sums[part][mi][r]: the
// exact s8 product of the group's codes with all-ones weights, under the
// half's d_x. In slot order (ENTRIES false) the group is the half's
// k 16 part..16 part + 15, one k16 MMA; in entry order it is the codes of the
// lanes whose entry is in it (`s8_holds`), a k32 MMA with the other lanes'
// ones zero. It depends on the activation rows alone, so a warp forms it once
// a half for all its weight tiles.
template <class Shape, bool ENTRIES>
__device__ __forceinline__ void gemm_s8_sums_half(float (&sums)[2][Shape::MI][2], const u32 a[Shape::MI][4],
                                                  const float2 x[Shape::MI][2], u32 live_tiles) {
    const u32 t = threadIdx.x % 4;
#pragma unroll
    for (int part = 0; part < 2; ++part)
#pragma unroll
        for (int mi = 0; mi < Shape::MI; ++mi) {
            if (mi > 0 && (u32)mi >= live_tiles)
                continue;
            int sum[4] = {GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS, GEMM_S8_BIAS};
            if constexpr (ENTRIES) {
                const u32 ones = s8_holds<true>(0, part, t) ? 0x01010101u : 0u;
                const u32 b[2] = {ones, ones};
                seismic_mma_m16n8k32_s8(sum, a[mi], b);
            } else {
                seismic_mma_m16n8k16_s8(sum, a[mi][2 * part], a[mi][2 * part + 1], 0x01010101u);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
                sums[part][mi][r] = x[mi][r].x * gemm_s8_product(sum[2 * r]);
        }
}

// Quantize 4 F32 weight values under reciprocal scale `inv_scale` into 4
// signed 8-bit integers packed in little-endian byte order.
__device__ __forceinline__ u32 pack_s8x4(float a, float b, float c, float d, float inv_scale) {
    const int q0 = __float2int_rn(a * inv_scale);
    const int q1 = __float2int_rn(b * inv_scale);
    const int q2 = __float2int_rn(c * inv_scale);
    const int q3 = __float2int_rn(d * inv_scale);
    const u32 lo = __byte_perm(static_cast<u32>(q0), static_cast<u32>(q1), 0x0040u);
    const u32 hi = __byte_perm(static_cast<u32>(q2), static_cast<u32>(q3), 0x0040u);
    return __byte_perm(lo, hi, 0x5410u);
}

// The INT8 candidate's GEMM over one 32-code half `h`: the same block tiling
// and pipeline over s8 activations staged by `stage_row_s8` (BM rows x 64
// bytes per k-block, pitch 80, plus each row's two (d, d * sum q) groups) and
// s8 weight fragments (packets.cuh virtual order), both in the rows' order
// (ENTRIES). Per 32 codes one m16n8k32 s8 MMA into an exact int32 product (for
// 16-code groups, one k16 MMA a group in slot order, one k32 MMA a group
// masked to its lanes in entry order), folded per m16 tile with the
// coefficients of its group (of 32 codes or more) as
// acc += scale * (d_x * P) - bias * (d_x * sum q_x). Weights whose local codes
// multiply their codes (`packets::int8_local`) take the s8 products of each
// register's codes and its group's local code, so each 32 codes are one MMA
// under the row's factor whatever their groups. For 16-bit dense weights
// (`W::DENSE`, BF16/F16), each 32-column half is quantized on the fly per row
// across its 4 lanes (2 warp shuffles for amax, 4 shuffles to distribute d_w)
// with zero extra VRAM or SMEM.
template <class Shape, bool ENTRIES, bool STREAM_A = false, class W>
__device__ __forceinline__ void gemm_tile_s8_half(float acc[Shape::MI][2][4], const W &w, const typename W::Raw &raw,
                                                  const float *coefficients, int j_tile, int h,
                                                  const u32 (*a)[4], const float2 (*x)[2],
                                                  const float (*sums)[Shape::MI][2], u32 live_tiles,
                                                  const u8 *base = nullptr, const float2 *staged_groups = nullptr,
                                                  u32 wm = 0) {
    constexpr int PITCH = Shape::template A_PITCH<true>;
    const u32 lane = threadIdx.x % 32;
    const u32 g = lane / 4;
    const u32 t = lane % 4;
    // A biased 16-code group takes its part's d_x sum q_x (`gemm_s8_sums_half`);
    // a group of 32 codes or more the staged d_x sum q_x of each half.
    constexpr bool SUMS = gemm_s8_group_sums<W>();
    auto fold_tile = [&](int mi, const int (&p)[2][4], const float2 (&k)[2][2], const float2 (&xm)[2], int part) {
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int c = 0; c < 2; ++c)
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    float &value = acc[mi][half][2 * r + c];
                    value = seismic_fma_rn(k[half][c].x, xm[r].x * gemm_s8_product(p[half][2 * r + c]), value);
                    if constexpr (SUMS)
                        value = seismic_fma_rn(k[half][c].y, sums[part][mi][r], value);
                    else if constexpr (W::BIAS)
                        value = seismic_fma_rn(k[half][c].y, xm[r].y, value);
                }
    };
    auto load_mi = [&](int mi, u32 (&a_mi)[4], float2 (&x_mi)[2]) {
        if constexpr (STREAM_A) {
            const u32 row = wm * (Shape::MI * 16) + mi * 16;
            seismic_ldmatrix_x4(a_mi, base + (row + lane % 16) * PITCH + h * 32 + (lane / 16) * 16);
            x_mi[0] = staged_groups[(row + g) * 2 + h];
            x_mi[1] = staged_groups[(row + g + 8) * 2 + h];
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i)
                a_mi[i] = a[mi][i];
            x_mi[0] = x[mi][0];
            x_mi[1] = x[mi][1];
        }
    };
    if constexpr (W::DENSE) {
        static_assert(W::WORDS == 1, "the INT8 GEMM only admits 16-bit dense weights (BF16/F16)");
        u32 r[4];
        float d_w_row[2];
#pragma unroll
        for (int half_row = 0; half_row < 2; ++half_row) {
            const float2 v0 = W::pair(raw, 2 * h, half_row);
            const float2 v1 = W::pair(raw, 2 * h, half_row + 2);
            const float2 v2 = W::pair(raw, 2 * h + 1, half_row);
            const float2 v3 = W::pair(raw, 2 * h + 1, half_row + 2);
            float amax = packets::peak_with(packets::peak_with(fabsf(v0.x), v0.y),
                                            packets::peak_with(fabsf(v1.x), v1.y));
            amax = packets::peak_with(amax, packets::peak_with(packets::peak_with(fabsf(v2.x), v2.y),
                                                               packets::peak_with(fabsf(v3.x), v3.y)));
            amax = packets::peak_with(amax, seismic_shfl_xor_f32(amax, 1));
            amax = packets::peak_with(amax, seismic_shfl_xor_f32(amax, 2));
            d_w_row[half_row] = amax * (1.0f / 127.0f);
            const float inv_d_w = amax > 1e-35f ? __fdividef(127.0f, amax) : 0.0f;
            r[half_row] = pack_s8x4(v0.x, v0.y, v1.x, v1.y, inv_d_w);
            r[half_row + 2] = pack_s8x4(v2.x, v2.y, v3.x, v3.y, inv_d_w);
        }
        float2 k[2][2];
        k[0][0] = make_float2(seismic_shfl_idx_f32(d_w_row[0], 8u * t), 0.0f);
        k[0][1] = make_float2(seismic_shfl_idx_f32(d_w_row[0], 8u * t + 4u), 0.0f);
        k[1][0] = make_float2(seismic_shfl_idx_f32(d_w_row[1], 8u * t), 0.0f);
        k[1][1] = make_float2(seismic_shfl_idx_f32(d_w_row[1], 8u * t + 4u), 0.0f);
        const u32 b0[2] = {r[0], r[2]};
        const u32 b1[2] = {r[1], r[3]};
#pragma unroll
        for (int mi = 0; mi < Shape::MI; ++mi) {
            if (mi > 0 && (u32)mi >= live_tiles)
                continue;
            u32 a_mi[4];
            float2 x_mi[2];
            load_mi(mi, a_mi, x_mi);
            int p[2][4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
                p[0][e] = p[1][e] = GEMM_S8_BIAS;
            seismic_mma_m16n8k32_s8(p[0], a_mi, b0);
            seismic_mma_m16n8k32_s8(p[1], a_mi, b1);
            fold_tile(mi, p, k, x_mi, 0);
        }
    } else {
        constexpr bool LOCAL = staged_multiplier<W, true>();
        // The half's registers (`s8_half`), in the rows' order: {row g low,
        // row g + 8 low, row g high, row g + 8 high}.
        u32 r[4];
        w.template s8_half<packets::points_of<>, ENTRIES>(raw, h, r);
        u32 r_lo[4];
        if constexpr (W::HAS_RESIDUAL)
            w.template s8_residual_half<packets::points_of<>>(raw, h, r_lo);
        if constexpr (LOCAL) {
            // Each register times its row's local code of the group it holds.
            const u32 row = j_tile * 16 + lane / 4;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                r[i] = s8_times(r[i], gemm_multiplier<W>(coefficients, row + 8 * (i % 2),
                                                         s8_group<ENTRIES, W::GROUP>(h, i, t)));
        }
        if constexpr (W::GROUP >= 32 || LOCAL) {
            // Half h's 32 codes, of group 32 h / GROUP (of any group, under
            // the row's factor, where LOCAL).
            const int group = 32 * h / W::GROUP;
            float2 k[2][2];
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int c = 0; c < 2; ++c)
                    k[half][c] = gemm_coefficient<W, true>(coefficients, j_tile * 16 + half * 8 + 2 * t + c, group);
            const u32 b0[2] = {r[0], r[2]};
            const u32 b1[2] = {r[1], r[3]};
            const u32 b0_lo[2] = {W::HAS_RESIDUAL ? r_lo[0] : 0u, W::HAS_RESIDUAL ? r_lo[2] : 0u};
            const u32 b1_lo[2] = {W::HAS_RESIDUAL ? r_lo[1] : 0u, W::HAS_RESIDUAL ? r_lo[3] : 0u};
            auto fold_residual = [&](int mi, const int (&p_lo)[2][4], const float2 (&xm)[2]) {
                if constexpr (W::HAS_RESIDUAL) {
#pragma unroll
                    for (int half = 0; half < 2; ++half)
#pragma unroll
                        for (int c = 0; c < 2; ++c)
#pragma unroll
                            for (int r_idx = 0; r_idx < 2; ++r_idx) {
                                float &value = acc[mi][half][2 * r_idx + c];
                                value = seismic_fma_rn(k[half][c].y, xm[r_idx].x * gemm_s8_product(p_lo[half][2 * r_idx + c]), value);
                            }
                }
            };
            if constexpr (STREAM_A) {
                // Software-pipelined double-buffered streaming of activation
                // fragments + group scales (12 live regs vs 64, hiding ldmatrix latency).
                u32 a_buf[2][4];
                float2 x_buf[2][2];
                load_mi(0, a_buf[0], x_buf[0]);
#pragma unroll
                for (int mi = 0; mi < Shape::MI; ++mi) {
                    if (mi > 0 && (u32)mi >= live_tiles)
                        continue;
                    if (mi + 1 < Shape::MI && (u32)(mi + 1) < live_tiles)
                        load_mi(mi + 1, a_buf[(mi + 1) & 1], x_buf[(mi + 1) & 1]);
                    int p[2][4];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        p[0][e] = p[1][e] = GEMM_S8_BIAS;
                    seismic_mma_m16n8k32_s8(p[0], a_buf[mi & 1], b0);
                    seismic_mma_m16n8k32_s8(p[1], a_buf[mi & 1], b1);
                    fold_tile(mi, p, k, x_buf[mi & 1], 0);
                    if constexpr (W::HAS_RESIDUAL) {
                        int p_lo[2][4];
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            p_lo[0][e] = p_lo[1][e] = GEMM_S8_BIAS;
                        seismic_mma_m16n8k32_s8(p_lo[0], a_buf[mi & 1], b0_lo);
                        seismic_mma_m16n8k32_s8(p_lo[1], a_buf[mi & 1], b1_lo);
                        fold_residual(mi, p_lo, x_buf[mi & 1]);
                    }
                }
            } else {
#pragma unroll
                for (int mi = 0; mi < Shape::MI; ++mi) {
                    if (mi > 0 && (u32)mi >= live_tiles)
                        continue;
                    int p[2][4];
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        p[0][e] = p[1][e] = GEMM_S8_BIAS;
                    seismic_mma_m16n8k32_s8(p[0], a[mi], b0);
                    seismic_mma_m16n8k32_s8(p[1], a[mi], b1);
                    fold_tile(mi, p, k, x[mi], 0);
                    if constexpr (W::HAS_RESIDUAL) {
                        int p_lo[2][4];
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            p_lo[0][e] = p_lo[1][e] = GEMM_S8_BIAS;
                        seismic_mma_m16n8k32_s8(p_lo[0], a[mi], b0_lo);
                        seismic_mma_m16n8k32_s8(p_lo[1], a[mi], b1_lo);
                        fold_residual(mi, p_lo, x[mi]);
                    }
                }
            }
        } else {
            static_assert(W::GROUP == 16 && !STREAM_A, "groups of 16 codes use preloaded activation fragments");
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int group = 2 * h + part;
                float2 k[2][2];
#pragma unroll
                for (int half = 0; half < 2; ++half)
#pragma unroll
                    for (int c = 0; c < 2; ++c)
                        k[half][c] = gemm_coefficient<W, true>(coefficients, j_tile * 16 + half * 8 + 2 * t + c, group);
                if constexpr (ENTRIES) {
                    // In entry order the 16-code group `part` is the codes of
                    // the lanes whose entry is in it, in both k halves
                    // (`s8_holds`): a k32 MMA over the half's activation
                    // fragment with the other lanes' registers zero.
                    const bool holds = s8_holds<true>(0, part, t);
                    const u32 b0[2] = {holds ? r[0] : 0u, holds ? r[2] : 0u};
                    const u32 b1[2] = {holds ? r[1] : 0u, holds ? r[3] : 0u};
#pragma unroll
                    for (int mi = 0; mi < Shape::MI; ++mi) {
                        if (mi > 0 && (u32)mi >= live_tiles)
                            continue;
                        int p[2][4];
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            p[0][e] = p[1][e] = GEMM_S8_BIAS;
                        seismic_mma_m16n8k32_s8(p[0], a[mi], b0);
                        seismic_mma_m16n8k32_s8(p[1], a[mi], b1);
                        fold_tile(mi, p, k, x[mi], part);
                    }
                } else {
                    // In slot order the group is step 2h + part (registers
                    // 2 part, 2 part + 1), one k16 MMA over its half of the 32
                    // codes' activation fragment (k 0..15: a[0], a[1]; k
                    // 16..31: a[2], a[3]).
#pragma unroll
                    for (int mi = 0; mi < Shape::MI; ++mi) {
                        if (mi > 0 && (u32)mi >= live_tiles)
                            continue;
                        const u32 a0 = a[mi][2 * part];
                        const u32 a1 = a[mi][2 * part + 1];
                        int p[2][4];
#pragma unroll
                        for (int e = 0; e < 4; ++e)
                            p[0][e] = p[1][e] = GEMM_S8_BIAS;
                        seismic_mma_m16n8k16_s8(p[0], a0, a1, r[2 * part]);
                        seismic_mma_m16n8k16_s8(p[1], a0, a1, r[2 * part + 1]);
                        fold_tile(mi, p, k, x[mi], part);
                    }
                }
            }
        }
    }
}

// Whether an INT8 GEMM weight has a single coefficient factor across the whole
// 64-code k-block (either W::GROUP >= 64 without local multipliers, e.g. q2g64,
// or unbiased local-multiplier superblocks where per-group local codes fold into
// s8 registers via s8_times under a shared superblock factor, e.g. iq4xs/q3k/q6k).
template <class W> __host__ __device__ constexpr bool s8_weight_group64() {
    if constexpr (Same<W, NoWeight>::value)
        return true;
    else if constexpr (W::DENSE)
        return false;
    else
        return (W::GROUP >= 64 && !staged_multiplier<W, true>()) || (staged_multiplier<W, true>() && !W::BIAS);
}
template <bool S8, class... Ws> __host__ __device__ constexpr bool s8_group64() {
    return S8 && (s8_weight_group64<Ws>() && ...);
}

// One 64-code k-block of a group-64 INT8 weight tile `j_tile` (single or
// paired): loads each `mi` activation fragment (`a0`, `a1`) and 64-code group
// scale once, accumulates both k32 IMMA halves directly into INT32 `p[2][4]`
// before a single FP32 fold, halving FP32 folding, coefficient loads, and
// activation group loads (and halving `ldmatrix` for paired expand).
template <class Shape, bool ENTRIES, bool PAIR, class WA, class WB>
__device__ __forceinline__ void gemm_tile_s8_k64(float acc_a[Shape::MI][2][4], float acc_b[Shape::MI][2][4],
                                                 const WA &wa, const typename WA::Raw &raw_a,
                                                 const float *coefficients_a, const WB &wb,
                                                 const typename WB::Raw &raw_b, const float *coefficients_b,
                                                 int j_tile, const u8 *base, const float2 *staged_groups, u32 wm,
                                                 u32 live_tiles) {
    constexpr int PITCH = Shape::template A_PITCH<true>;
    const u32 lane = threadIdx.x % 32;
    const u32 g = lane / 4;
    const u32 t = lane % 4;
    u32 ra0[4], ra1[4];
    wa.template s8_half<packets::points_of<>, ENTRIES>(raw_a, 0, ra0);
    wa.template s8_half<packets::points_of<>, ENTRIES>(raw_a, 1, ra1);
    u32 ra0_lo[4], ra1_lo[4];
    if constexpr (WA::HAS_RESIDUAL) {
        wa.template s8_residual_half<packets::points_of<>>(raw_a, 0, ra0_lo);
        wa.template s8_residual_half<packets::points_of<>>(raw_a, 1, ra1_lo);
    }
    if constexpr (staged_multiplier<WA, true>()) {
        const u32 row = j_tile * 16 + g;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ra0[i] = s8_times(ra0[i], gemm_multiplier<WA>(coefficients_a, row + 8 * (i % 2),
                                                          s8_group<ENTRIES, WA::GROUP>(0, i, t)));
            ra1[i] = s8_times(ra1[i], gemm_multiplier<WA>(coefficients_a, row + 8 * (i % 2),
                                                          s8_group<ENTRIES, WA::GROUP>(1, i, t)));
        }
    }
    const u32 ba0_h0[2] = {ra0[0], ra0[2]};
    const u32 ba1_h0[2] = {ra0[1], ra0[3]};
    const u32 ba0_h1[2] = {ra1[0], ra1[2]};
    const u32 ba1_h1[2] = {ra1[1], ra1[3]};
    float2 ka[2][2];
#pragma unroll
    for (int half = 0; half < 2; ++half)
#pragma unroll
        for (int c = 0; c < 2; ++c)
            ka[half][c] = gemm_coefficient<WA, true>(coefficients_a, j_tile * 16 + half * 8 + 2 * t + c, 0);

    u32 rb0[4], rb1[4];
    u32 rb0_lo[4], rb1_lo[4];
    float2 kb[2][2];
    if constexpr (PAIR) {
        wb.template s8_half<packets::points_of<>, ENTRIES>(raw_b, 0, rb0);
        wb.template s8_half<packets::points_of<>, ENTRIES>(raw_b, 1, rb1);
        if constexpr (WB::HAS_RESIDUAL) {
            wb.template s8_residual_half<packets::points_of<>>(raw_b, 0, rb0_lo);
            wb.template s8_residual_half<packets::points_of<>>(raw_b, 1, rb1_lo);
        }
        if constexpr (staged_multiplier<WB, true>()) {
            const u32 row = j_tile * 16 + g;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                rb0[i] = s8_times(rb0[i], gemm_multiplier<WB>(coefficients_b, row + 8 * (i % 2),
                                                              s8_group<ENTRIES, WB::GROUP>(0, i, t)));
                rb1[i] = s8_times(rb1[i], gemm_multiplier<WB>(coefficients_b, row + 8 * (i % 2),
                                                              s8_group<ENTRIES, WB::GROUP>(1, i, t)));
            }
        }
#pragma unroll
        for (int half = 0; half < 2; ++half)
#pragma unroll
            for (int c = 0; c < 2; ++c)
                kb[half][c] = gemm_coefficient<WB, true>(coefficients_b, j_tile * 16 + half * 8 + 2 * t + c, 0);
    }

#pragma unroll
    for (int mi = 0; mi < Shape::MI; ++mi) {
        if (mi > 0 && (u32)mi >= live_tiles)
            continue;
        const u32 row = wm * (Shape::MI * 16) + mi * 16;
        u32 a0[4], a1[4];
        seismic_ldmatrix_x4(a0, base + (row + lane % 16) * PITCH + (lane / 16) * 16);
        seismic_ldmatrix_x4(a1, base + (row + lane % 16) * PITCH + 32 + (lane / 16) * 16);
        const float2 x[2] = {staged_groups[(row + g) * 2], staged_groups[(row + g + 8) * 2]};
        float x_sum[2];
        if constexpr (WA::BIAS || (PAIR && WB::BIAS)) {
            x_sum[0] = x[0].y + staged_groups[(row + g) * 2 + 1].y;
            x_sum[1] = x[1].y + staged_groups[(row + g + 8) * 2 + 1].y;
        }
        {
            int p[2][4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
                p[0][e] = p[1][e] = GEMM_S8_BIAS;
            seismic_mma_m16n8k32_s8(p[0], a0, ba0_h0);
            seismic_mma_m16n8k32_s8(p[1], a0, ba1_h0);
            seismic_mma_m16n8k32_s8(p[0], a1, ba0_h1);
            seismic_mma_m16n8k32_s8(p[1], a1, ba1_h1);
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int c = 0; c < 2; ++c)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        float &value = acc_a[mi][half][2 * r + c];
                        value = seismic_fma_rn(ka[half][c].x, x[r].x * gemm_s8_product(p[half][2 * r + c]), value);
                        if constexpr (WA::BIAS)
                            value = seismic_fma_rn(ka[half][c].y, x_sum[r], value);
                    }
            if constexpr (WA::HAS_RESIDUAL) {
                const u32 ba0_l0[2] = {ra0_lo[0], ra0_lo[2]};
                const u32 ba1_l0[2] = {ra0_lo[1], ra0_lo[3]};
                const u32 ba0_l1[2] = {ra1_lo[0], ra1_lo[2]};
                const u32 ba1_l1[2] = {ra1_lo[1], ra1_lo[3]};
                int p_lo[2][4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    p_lo[0][e] = p_lo[1][e] = GEMM_S8_BIAS;
                seismic_mma_m16n8k32_s8(p_lo[0], a0, ba0_l0);
                seismic_mma_m16n8k32_s8(p_lo[1], a0, ba1_l0);
                seismic_mma_m16n8k32_s8(p_lo[0], a1, ba0_l1);
                seismic_mma_m16n8k32_s8(p_lo[1], a1, ba1_l1);
#pragma unroll
                for (int half = 0; half < 2; ++half)
#pragma unroll
                    for (int c = 0; c < 2; ++c)
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            float &value = acc_a[mi][half][2 * r + c];
                            value = seismic_fma_rn(ka[half][c].y, x[r].x * gemm_s8_product(p_lo[half][2 * r + c]), value);
                        }
            }
        }
        if constexpr (PAIR) {
            const u32 bb0_h0[2] = {rb0[0], rb0[2]};
            const u32 bb1_h0[2] = {rb0[1], rb0[3]};
            const u32 bb0_h1[2] = {rb1[0], rb1[2]};
            const u32 bb1_h1[2] = {rb1[1], rb1[3]};
            int p[2][4];
#pragma unroll
            for (int e = 0; e < 4; ++e)
                p[0][e] = p[1][e] = GEMM_S8_BIAS;
            seismic_mma_m16n8k32_s8(p[0], a0, bb0_h0);
            seismic_mma_m16n8k32_s8(p[1], a0, bb1_h0);
            seismic_mma_m16n8k32_s8(p[0], a1, bb0_h1);
            seismic_mma_m16n8k32_s8(p[1], a1, bb1_h1);
#pragma unroll
            for (int half = 0; half < 2; ++half)
#pragma unroll
                for (int c = 0; c < 2; ++c)
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        float &value = acc_b[mi][half][2 * r + c];
                        value = seismic_fma_rn(kb[half][c].x, x[r].x * gemm_s8_product(p[half][2 * r + c]), value);
                        if constexpr (WB::BIAS)
                            value = seismic_fma_rn(kb[half][c].y, x_sum[r], value);
                    }
            if constexpr (WB::HAS_RESIDUAL) {
                const u32 bb0_l0[2] = {rb0_lo[0], rb0_lo[2]};
                const u32 bb1_l0[2] = {rb0_lo[1], rb0_lo[3]};
                const u32 bb0_l1[2] = {rb1_lo[0], rb1_lo[2]};
                const u32 bb1_l1[2] = {rb1_lo[1], rb1_lo[3]};
                int p_lo[2][4];
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    p_lo[0][e] = p_lo[1][e] = GEMM_S8_BIAS;
                seismic_mma_m16n8k32_s8(p_lo[0], a0, bb0_l0);
                seismic_mma_m16n8k32_s8(p_lo[1], a0, bb1_l0);
                seismic_mma_m16n8k32_s8(p_lo[0], a1, bb0_l1);
                seismic_mma_m16n8k32_s8(p_lo[1], a1, bb1_l1);
#pragma unroll
                for (int half = 0; half < 2; ++half)
#pragma unroll
                    for (int c = 0; c < 2; ++c)
#pragma unroll
                        for (int r = 0; r < 2; ++r) {
                            float &value = acc_b[mi][half][2 * r + c];
                            value = seismic_fma_rn(kb[half][c].y, x[r].x * gemm_s8_product(p_lo[half][2 * r + c]), value);
                        }
            }
        }
    }
}

// One int8 GEMM block over the s8 rows of `source` (`QuantizedRows`, or any
// s8 row source), as `gemm_segment` over A rows.
template <class Shape, class Rows, class WA, class WB, class Epi>
__device__ __forceinline__ void gemm_segment_s8(u8 *shared, const Rows &source, u32 M, u64 K, u64 nblock,
                                                u64 rows, const WA &wa, const WB &wb, const Epi &epi, u64 part = 0,
                                                u64 parts = 1) {
    using Weights = GemmWeights<Shape, WA, WB, true>;
    constexpr bool PAIR = Weights::PAIR;
    constexpr int THREADS = Shape::THREADS;
    constexpr int PITCH = Shape::template A_PITCH<true>;
    // The rows' code order, which the weights' fragments follow.
    constexpr bool ENTRIES = Rows::entries();
    static_assert(s8_order_read_by<ENTRIES, WA, WB>(), "only grid weights read entry-order int8 rows");
    constexpr int MI = Shape::MI;
    constexpr int NJ = Shape::NJ;
    const u32 lane = threadIdx.x % 32;
    const u32 warp = threadIdx.x / 32;
    const u32 wm = warp % Shape::WM;
    const u32 wn = warp / Shape::WM;
    const u32 g = lane / 4;
    const u64 m0 = gemm_band<Shape>() * Shape::BM;
    const u64 tile0 = nblock * 8;
    const u64 kbegin = K / 64 * part / parts;
    const u64 kblocks = K / 64 * (part + 1) / parts - kbegin;
    const Weights weights{shared, wa, wb, tile0, (rows + 15) / 16, kbegin, K / 64};
    const float *coefficients_a = weights.area(warp, 0);
    const float *coefficients_b = weights.area(warp, 1);
    // As in `gemm_segment`: a warp whose rows all lie at or past M only loads.
    const u64 warp_m0 = m0 + wm * (MI * 16);
    const bool active = warp_m0 < M;
    const u32 live_tiles = active ? (min((u32)(M - warp_m0), (u32)(MI * 16)) + 15u) / 16u : 0u;
    const u32 block_live_rows = m0 < M ? min((u32)(M - m0), (u32)Shape::BM) : 0u;
    const u32 block_live_padded = (block_live_rows + 15u) & ~15u;

    // A thread's code chunks (16 bytes of one tile row per k-block) and
    // group rows keep their rows across k-blocks, so their addresses are
    // formed once; a chunk past M reads zeros from a valid address.
    constexpr int CHUNKS = (Shape::BM * 4 + THREADS - 1) / THREADS;
    constexpr int GROUP_ROWS = (Shape::BM + THREADS - 1) / THREADS;
    const u8 *chunk[CHUNKS];
    bool valid[CHUNKS];
    bool needed[CHUNKS];
#pragma unroll
    for (int i = 0; i < CHUNKS; ++i) {
        const int c = (int)threadIdx.x + i * THREADS;
        const u32 local_row = (u32)(c / 4);
        const u64 row = m0 + local_row;
        valid[i] = c < Shape::BM * 4 && row < M;
        needed[i] = c < Shape::BM * 4 && local_row < block_live_padded;
        chunk[i] = source.row(valid[i] ? row : 0) + (c % 4) * 16;
    }
    const float2 *group_row[GROUP_ROWS];
    bool grouped[GROUP_ROWS];
    bool group_needed[GROUP_ROWS];
#pragma unroll
    for (int i = 0; i < GROUP_ROWS; ++i) {
        const int r = (int)threadIdx.x + i * THREADS;
        const u64 row = m0 + r;
        grouped[i] = r < Shape::BM && row < M;
        group_needed[i] = r < Shape::BM && (u32)r < block_live_padded;
        group_row[i] = source.groups_of(grouped[i] ? row : 0);
    }
    const auto copies = weights.template loader<THREADS>(threadIdx.x);
    auto load = [&](int stage, u64 index) {
        const u64 kb = kbegin + index;
        u8 *base = weights.stage(stage);
#pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            if (!needed[i])
                continue;
            const int c = (int)threadIdx.x + i * THREADS;
            seismic_cp_async_16_zfill(base + (c / 4) * PITCH + (c % 4) * 16, chunk[i] + kb * 64,
                                      valid[i] ? 16u : 0u);
        }
        u8 *staged_groups = base + Shape::BM * PITCH;
#pragma unroll
        for (int i = 0; i < GROUP_ROWS; ++i) {
            if (!group_needed[i])
                continue;
            const int r = (int)threadIdx.x + i * THREADS;
            seismic_cp_async_16_zfill(staged_groups + r * 16, group_row[i] + kb * 2, grouped[i] ? 16u : 0u);
        }
        copies.load(weights, stage, index);
    };

    float acc[2][NJ][MI][2][4];
#pragma unroll
    for (int s = 0; s < 2; ++s)
#pragma unroll
        for (int j = 0; j < NJ; ++j)
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int h = 0; h < 2; ++h)
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        acc[s][j][mi][h][e] = 0.0f;

    typename GemmCarryOf<WA>::type carry_a[NJ];
    typename GemmCarryOf<WB>::type carry_b[NJ];
#pragma unroll
    for (int s = 0; s < Shape::STAGES - 1; ++s) {
        if ((u64)s < kblocks)
            load(s, s);
        seismic_cp_async_commit();
    }
    for (u64 kb = 0; kb < kblocks; ++kb) {
        seismic_cp_async_wait<Shape::STAGES - 2>();
        __syncthreads();
        const u64 next = kb + Shape::STAGES - 1;
        if (next < kblocks)
            load((int)(next % Shape::STAGES), next);
        seismic_cp_async_commit();
        if (!active)
            continue;
        const int stage = (int)(kb % Shape::STAGES);
        const u8 *base = weights.stage(stage);
        const u64 global_kb = kbegin + kb;
        const bool use_prev_carry = kb > 0ull;
        weights.decode(stage, kb, warp, wn * NJ * 16);
        const float2 *staged_groups = reinterpret_cast<const float2 *>(base + Shape::BM * PITCH);
        constexpr bool K64_FOLD = Rows::group64() && s8_group64<true, WA, WB>();
        constexpr bool STREAM_A =
            (NJ == 1 && !PAIR && (WA::DENSE || WA::GROUP >= 32 || staged_multiplier<WA, true>()));
        // On-demand SMEM load per (j, h) for Trellis weights so paired multi-plane
        // tiles (e.g. el4p3/el4p4 routed_experts) do not keep `2 * NJ` `Raw` structs
        // live across the MI MMA loop (~75 fewer registers, 0 local spills).
        constexpr bool HALF_TRELLIS_A = IsTrellisWeight<WA>::value;
        constexpr bool HALF_TRELLIS_B = PAIR && IsTrellisWeight<WB>::value;
        typename element::Select<HALF_TRELLIS_A && !K64_FOLD, u32, typename WA::Raw>::type raw_a[NJ];
        typename element::Select<HALF_TRELLIS_B && !K64_FOLD, u32, typename WB::Raw>::type raw_b[NJ];
        if constexpr (K64_FOLD || !HALF_TRELLIS_A || (PAIR && !HALF_TRELLIS_B)) {
#pragma unroll
            for (int j = 0; j < NJ; ++j) {
                const int tile_local = wn * NJ + j;
                const u32 row0 = (u32)tile_local * 16u;
                const u64 tile = tile0 + tile_local;
                if constexpr (K64_FOLD || !HALF_TRELLIS_A)
                    raw_a[j] = gemm_raw<ENTRIES>(wa, weights.codes(stage, 0, tile_local),
                                                 weights.records(global_kb, 0), Weights::RECORD_A, row0, tile,
                                                 weights.tiles, global_kb, use_prev_carry, carry_a[j], lane);
                if constexpr (PAIR && (K64_FOLD || !HALF_TRELLIS_B))
                    raw_b[j] = gemm_raw<ENTRIES>(wb, weights.codes(stage, 1, tile_local),
                                                 weights.records(global_kb, 1), Weights::RECORD_B, row0, tile,
                                                 weights.tiles, global_kb, use_prev_carry, carry_b[j], lane);
            }
        }
        if constexpr (K64_FOLD) {
#pragma unroll
            for (int j = 0; j < NJ; ++j)
                gemm_tile_s8_k64<Shape, ENTRIES, PAIR>(acc[0][j], acc[1][j], wa, raw_a[j], coefficients_a, wb, raw_b[j],
                                                       coefficients_b, j, base, staged_groups, wm, live_tiles);
        } else if constexpr (STREAM_A) {
            // Single-stream NJ==1 tile (e.g. LargeGemm BM=128 MI=8): stream
            // each `mi` activation fragment and group scale directly inside
            // `gemm_tile_s8_half` instead of holding `a[MI][4]` + `groups[MI][2]`
            // (64 live registers) across the half.
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                if constexpr (HALF_TRELLIS_A) {
                    const int tile_local = wn * NJ;
                    const u32 row0 = (u32)tile_local * 16u;
                    const auto ta = gemm_raw<ENTRIES>(wa, weights.codes(stage, 0, tile_local),
                                                      weights.records(global_kb, 0), Weights::RECORD_A, row0,
                                                      tile0 + tile_local, weights.tiles, global_kb, use_prev_carry,
                                                      carry_a[0], lane, h);
                    gemm_tile_s8_half<Shape, ENTRIES, true>(acc[0][0], wa, ta, coefficients_a, 0, h, nullptr, nullptr,
                                                            nullptr, live_tiles, base, staged_groups, wm);
                } else {
                    gemm_tile_s8_half<Shape, ENTRIES, true>(acc[0][0], wa, raw_a[0], coefficients_a, 0, h, nullptr,
                                                            nullptr, nullptr, live_tiles, base, staged_groups, wm);
                }
            }
        } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                // Activation fragments and (d, d * sum q) of half h's 32-code group.
                u32 a[MI][4];
                float2 groups[MI][2];
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    if (mi > 0 && (u32)mi >= live_tiles)
                        continue;
                    const u32 row = wm * (MI * 16) + mi * 16;
                    seismic_ldmatrix_x4(a[mi], base + (row + lane % 16) * PITCH + h * 32 + (lane / 16) * 16);
                    groups[mi][0] = staged_groups[(row + g) * 2 + h];
                    groups[mi][1] = staged_groups[(row + g + 8) * 2 + h];
                }
                float sums[2][MI][2];
                if constexpr (gemm_s8_group_sums<WA>() || gemm_s8_group_sums<WB>())
                    gemm_s8_sums_half<Shape, ENTRIES>(sums, a, groups, live_tiles);
#pragma unroll
                for (int j = 0; j < NJ; ++j) {
                    const int tile_local = wn * NJ + j;
                    const u32 row0 = (u32)tile_local * 16u;
                    const u64 tile = tile0 + tile_local;
                    if constexpr (HALF_TRELLIS_A) {
                        const auto ta = gemm_raw<ENTRIES>(wa, weights.codes(stage, 0, tile_local),
                                                          weights.records(global_kb, 0), Weights::RECORD_A, row0, tile,
                                                          weights.tiles, global_kb, use_prev_carry, carry_a[j], lane, h);
                        gemm_tile_s8_half<Shape, ENTRIES, false>(acc[0][j], wa, ta, coefficients_a, j, h, a, groups,
                                                                 sums, live_tiles);
                    } else {
                        gemm_tile_s8_half<Shape, ENTRIES, false>(acc[0][j], wa, raw_a[j], coefficients_a, j, h, a,
                                                                 groups, sums, live_tiles);
                    }
                    if constexpr (PAIR) {
                        if constexpr (HALF_TRELLIS_B) {
                            const auto tb = gemm_raw<ENTRIES>(wb, weights.codes(stage, 1, tile_local),
                                                              weights.records(global_kb, 1), Weights::RECORD_B, row0,
                                                              tile, weights.tiles, global_kb, use_prev_carry,
                                                              carry_b[j], lane, h);
                            gemm_tile_s8_half<Shape, ENTRIES, false>(acc[1][j], wb, tb, coefficients_b, j, h, a, groups,
                                                                     sums, live_tiles);
                        } else {
                            gemm_tile_s8_half<Shape, ENTRIES, false>(acc[1][j], wb, raw_b[j], coefficients_b, j, h, a,
                                                                     groups, sums, live_tiles);
                        }
                    }
                }
            }
        }
    }
    seismic_cp_async_wait<0>();
    constexpr int LAYOUT_BYTES = Shape::template LAYOUT_BYTES<WA, WB, true, false, false>;
    gemm_publish_block<Shape, LAYOUT_BYTES, false>(shared, 1.0f, block_live_rows, acc, m0, tile0, M, rows, epi);
}

// ---------------------------------------------------------------------------

// Operand eligibility is independent of row scheduling. GEMV reads semantic
// Act; either matrix tile band can consume exact semantic operands, explicitly
// admitted S8 activations, or a separately admitted materialized F16 operand
// view. The common producer owns the selected representation and its group
// metadata. S8 multiplies packed codes as int8: a configuration selects it
// (INT8 = 1) only where every weight it multiplies is admitted to the int8
// GEMM (`ADMITTED`, the slots' `form(W, INT8)`), which its declaration's
// `where` requires.
// A function, not a class's constant: a static data member takes a slot of
// the module's global constant bank, which moves every table after it.
template <unsigned INT8, bool... ADMITTED> __host__ __device__ constexpr bool int8_path() {
    static_assert(INT8 == 0 || (ADMITTED && ...), "INT8 = 1 names the int8 GEMM of weights admitted to it");
    return INT8 == 1;
}

// Segmented projections admit INT8 = 1 whenever at least one active segment is
// INT8-admitted; non-INT8 segments stay on the 16-bit path.
template <unsigned INT8, bool... ADMITTED> __host__ __device__ constexpr bool int8_path_any() {
    static_assert(INT8 == 0 || (ADMITTED || ...), "INT8 = 1 requires at least one INT8-admitted segment");
    return INT8 == 1;
}

// A selected materialized operand view owns its storage even when its type
// equals semantic Act. Its producer must write every row; in-place eligibility
// of the semantic source cannot turn that write into a no-op.
// FP4 tensor operations' views are packed rows at the 16-bit rows' pitch.
template <class Operands, class Pro>
__device__ __forceinline__ void materialize_operand_row(const Pro &pro, u32 m, u64 K, u8 *staged) {
    if constexpr (Operands::FP4)
        form_packed_row(pro, m, K, staged + m * K * 2);
    else if constexpr (Operands::MXFP8)
        form_packed_mxfp8_row(pro, m, K, staged + m * K * 2);
    else
        form_row<typename Operands::Storage>(pro, m, K, staged);
}

// Row m of the K-wide rows of element E at `rows` as quantized operands of
// recipe `RECIPE` in place (a product the next GEMM takes as `Operands`), by
// THREADS threads: packed NVFP4 / MXFP8 for SM120 tensor operations, else as
// `Operands::Storage` values, each 16-value (NVFP4) or 32-value (MXFP8) block
// read by the thread that rewrites it.
template <class Operands, int RECIPE, class E, u64 K, int THREADS>
__device__ __forceinline__ void form_operands_in_place(u8 *rows, u32 m) {
    using Raw = Plain<E, AllRows>;
    const projection::Operands<RECIPE, Raw> pro{Raw{rows, K, AllRows{}}};
    if constexpr (Operands::FP4)
        form_packed_row<(K / 16 + THREADS - 1) / THREADS>(pro, m, K, rows + m * K * 2);
    else if constexpr (Operands::MXFP8)
        form_packed_mxfp8_row<(K / 32 + THREADS - 1) / THREADS>(pro, m, K, rows + m * K * 2);
    else
        form_row<typename Operands::Storage>(pro, m, K, rows);
}

// Single-warp in-place operand formation (1 warp per row, 8 rows per 256-thread
// CTA), used when K <= 8192 so all 256 threads stay active with zero block barriers.
template <class Operands, int RECIPE, class E, u64 K>
__device__ __forceinline__ void form_operands_in_place_warp(u8 *rows, u32 m) {
    using Raw = Plain<E, AllRows>;
    const projection::Operands<RECIPE, Raw> pro{Raw{rows, K, AllRows{}}};
    if constexpr (Operands::FP4)
        form_packed_row_warp<K / 16>(pro, m, K, rows + (u64)m * K * 2);
    else if constexpr (Operands::MXFP8)
        form_packed_mxfp8_row_warp<(K / 32 + 31) / 32>(pro, m, K, rows + (u64)m * K * 2);
    else
        form_row_warp<typename Operands::Storage>(pro, m, K, rows);
}

// One producer contract for every row schedule. Under S8 the GEMM band
// (`M > GEMV_ROWS`) reads int8_rule rows (`s8_real_offset`) in `GEMM_ENTRIES`
// order (`gemm_s8_entries`), while the GEMV band (`M <= GEMV_ROWS`) always
// retains semantic Act. Plain semantic sources remain in place, while an owned
// physical view is always produced.
template <bool S8, bool GEMM_ENTRIES, class Operands, bool MIXED_S8 = false, bool GROUP64 = false, class Pro>
__device__ __forceinline__ void stage_projection_row(const Pro &pro, u32 m, u32 rows, u64 K,
                                                     u8 *staged, void *groups) {
    static_assert(!S8 || Same<Operands, SemanticGemmOperands>::value,
                  "activation quantization and coefficient conversion are distinct policies");
    if (rows <= GEMV_ROWS) {
        if constexpr (Pro::STAGED)
            form_gemv_row(pro, m, K, staged);
    } else if constexpr (S8 && MIXED_S8) {
        stage_row_s8_and_act<GEMM_ENTRIES, typename Operands::Storage, GROUP64>(
            pro, m, K, staged, staged + (u64)rows * K * 2, reinterpret_cast<float2 *>(groups));
    } else if constexpr (S8) {
        stage_row_s8<GEMM_ENTRIES, GROUP64>(pro, m, K, staged, reinterpret_cast<float2 *>(groups));
    } else if constexpr (Pro::STAGED || Operands::MATERIALIZE) {
        materialize_operand_row<Operands>(pro, m, K, staged);
    }
}

// Single-pass dual staging for mixed-RHT segmented projections: stages both
// rotated (`staged` / `groups`) and unrotated (`unrotated`) operands from one
// pass over `pro`.
template <int RHT_MODE, bool S8, bool GEMM_ENTRIES, class Operands, bool MIXED_S8 = false, bool GROUP64 = false,
          class Pro>
__device__ __forceinline__ void stage_projection_row_dual(const Pro &pro, u32 m, u32 rows, u64 K, u8 *staged,
                                                          u8 *unrotated, void *groups) {
    static_assert(!S8 || Same<Operands, SemanticGemmOperands>::value,
                  "activation quantization and coefficient conversion are distinct policies");
    if (rows <= GEMV_ROWS) {
        form_row_dual<RHT_MODE>(pro, m, K, staged, unrotated);
    } else if constexpr (S8) {
        stage_row_s8_and_dual_act<RHT_MODE, GEMM_ENTRIES, typename Operands::Storage, GROUP64>(
            pro, m, K, MIXED_S8 ? staged : nullptr, unrotated,
            MIXED_S8 ? (staged + (u64)rows * K * 2) : staged, reinterpret_cast<float2 *>(groups));
    } else {
        form_row_dual<RHT_MODE, typename Operands::Storage>(pro, m, K, staged, unrotated);
    }
}

// The rows a GEMV block of more than one row reads: a prologue read in place
// is its own source; any other prologue's rows are the staging launch's A
// rows. A one-row block reads its `shared_row` instead.
template <bool STAGED, class Pro> struct GemvSourceOf {
    using type = Pro;
    __device__ static __forceinline__ type make(const Pro &pro, u64, const u8 *) { return pro; }
};
template <class Pro> struct GemvSourceOf<true, Pro> {
    using type = typename element::Select<FP4_MMA && nvfp4_rows<Pro>::value, PackedPlain, Plain<Act, AllRows>>::type;
    __device__ static __forceinline__ type make(const Pro &, u64 K, const u8 *staged) {
        if constexpr (FP4_MMA && nvfp4_rows<Pro>::value)
            return type{staged, K};
        else
            return type{staged, K, AllRows{}};
    }
};
template <class Pro> using GemvSource = GemvSourceOf<Pro::STAGED, Pro>;
template <class Pro>
__device__ __forceinline__ auto source_after_dependency(const Pro &pro, u64 K, const u8 *staged) {
    return [=] {
        seismic_dependency_start();
        return GemvSource<Pro>::make(pro, K, staged);
    };
}
// `shared_row` once the previous launch is done.
template <u64 PAIR_BYTES = (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES, class Pro>
__device__ __forceinline__ auto shared_row_after_dependency(const Pro &pro, u64 K) {
    return [=] {
        seismic_dependency_start();
        return shared_row<PAIR_BYTES>(pro, K);
    };
}
// Whether a prologue is a `for plain` projection with `OPERANDS == 0`
// (`Plain`, `Operands<0, Plain>`, or `WithRht<RHT, Operands<0, Plain>>`),
// matching `for plain` + `OPERANDS == 0` in `dense.seismic`.
template <class Pro> struct IsPlainUnstagedPro {
    static constexpr bool value = false;
};
template <class E, class Rows> struct IsPlainUnstagedPro<Plain<E, Rows>> {
    static constexpr bool value = true;
};
template <int RHT, class Inner> struct IsPlainUnstagedPro<RhtRows<RHT, Inner>> : IsPlainUnstagedPro<Inner> {};

template <class W> __host__ __device__ constexpr bool weight_has_bias() {
    if constexpr (Same<W, NoWeight>::value)
        return false;
    else
        return W::BIAS;
}
template <class... Ws> __host__ __device__ constexpr u64 shared_row_pair_bytes() {
    return (weight_has_bias<Ws>() || ...) ? (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES : 4ull;
}
// Deduplicated static SMEM decode-table slots for CUDA GEMV CTAs. Each bit
// corresponds to one distinct __shared__ table (`block_points<GRID>`,
// `op_block_points<Op, GRID>`, or `records_block_tables<W, GROUPS>`).
// Mirrors `SHARED_ROW_TABLES_BYTES` / `SHARED_ROW_TABLE_RESERVE` in
// `dense.seismic`, `routed.seismic`, `attention.seismic`, `draft.seismic`, and
// `cuda_streaming.seismic` so host `SHARED_ROW_FITS` and device
// `*_shared_row_fits` / `CTA_SMEM` agree bit-for-bit.
enum SharedRowTableBit : u32 {
    TABLE_TRELLIS_OP   = 1u << 0,  // 8192 B: op_block_points<Op, ELASTIC_OFF8> (el4p1)
    TABLE_TRELLIS_RAW  = 1u << 1,  // 4096 B: block_points<ELASTIC_OFF8> (el4p2..4, el5..8, legacy)
    TABLE_IQ3XXS       = 1u << 2,  // 2048 B: op_block_points<Op, IQ3XXS> (2 KiB; raw is 1 KiB)
    TABLE_IQ3S         = 1u << 3,  // 4096 B: op_block_points<Op, IQ3S> (4 KiB; raw is 2 KiB)
    TABLE_IQ2S         = 1u << 4,  // 8192 B: block_points<IQ2S> (8 KiB)
    TABLE_IQ2XS_REC    = 1u << 5,  // 2048 B: Records<IQ2XS>::Table (2 KiB)
    TABLE_IQ2XS_RAW    = 1u << 6,  // 4096 B: block_points<IQ2XS> (4 KiB, mixed-pair fallback)
    TABLE_IQ2XXS_REC   = 1u << 7,  // GROUPS * 1024 B (<= 8192 B): Records<IQ2XXS>::Table[GROUPS]
    TABLE_IQ2XXS_RAW   = 1u << 8,  // 2048 B: block_points<IQ2XXS> (2 KiB, mixed-pair fallback)
    TABLE_IQ1M_REC     = 1u << 9,  // 4096 B: Records<IQ1M>::Table (4 KiB)
    TABLE_IQ1S_RAW     = 1u << 10, // 16384 B: block_points<IQ1S> (16 KiB; iq1s or mixed-pair iq1m)
    TABLE_UNKNOWN_GRID = 1u << 11, // 16384 B: conservative upper bound for any future grid
};

static_assert(packets::detail::PointsTable<SEISMIC_GRID_IQ3XXS>::SIZE * sizeof(uint2) == 2048ull,
              "TABLE_IQ3XXS must match op_block_points<Op, IQ3XXS>");
static_assert(packets::detail::PointsTable<SEISMIC_GRID_IQ3S>::SIZE * sizeof(uint2) == 4096ull,
              "TABLE_IQ3S must match op_block_points<Op, IQ3S>");
static_assert(packets::detail::PointsTable<SEISMIC_GRID_IQ2S>::SIZE *
                      sizeof(packets::detail::PointsTable<SEISMIC_GRID_IQ2S>::Element) ==
                  8192ull,
              "TABLE_IQ2S must match block_points<IQ2S>");
static_assert(packets::detail::PointsTable<SEISMIC_GRID_IQ2XS>::SIZE *
                      sizeof(packets::detail::PointsTable<SEISMIC_GRID_IQ2XS>::Element) ==
                  4096ull,
              "TABLE_IQ2XS_RAW must match block_points<IQ2XS>");
static_assert(packets::detail::PointsTable<SEISMIC_GRID_IQ2XXS>::SIZE *
                      sizeof(packets::detail::PointsTable<SEISMIC_GRID_IQ2XXS>::Element) ==
                  2048ull,
              "TABLE_IQ2XXS_RAW must match block_points<IQ2XXS>");
static_assert(packets::detail::PointsTable<SEISMIC_GRID_IQ1S>::SIZE *
                      sizeof(packets::detail::PointsTable<SEISMIC_GRID_IQ1S>::Element) ==
                  16384ull,
              "TABLE_IQ1S_RAW must match block_points<IQ1S>");
static_assert(packets::detail::PointsTable<SEISMIC_GRID_ELASTIC_OFF8>::SIZE * sizeof(uint2) == 8192ull,
              "TABLE_TRELLIS_OP must match op_block_points<Op, ELASTIC_OFF8>");
static_assert(packets::detail::PointsTable<SEISMIC_GRID_ELASTIC_OFF8>::SIZE *
                      sizeof(packets::detail::PointsTable<SEISMIC_GRID_ELASTIC_OFF8>::Element) ==
                  4096ull,
              "TABLE_TRELLIS_RAW must match block_points<ELASTIC_OFF8>");

// Table bitmask for one weight W under pairing mode `MODE`:
//   MODE == 0: unpaired or homogeneous pair (`GemvRecords` uses `Records::Table` only)
//   MODE == 1: mixed pair (`GemvRecords` falls back to raw `block_points` only)
//   MODE == 2: paired segment / routed pair where pair homogeneity is not tracked
//              per-pair (`GemvRecords` reserves both `Records::Table` and raw `block_points`)
template <class W, int MODE = 0> __host__ __device__ constexpr u32 weight_table_mask() {
    if constexpr (Same<W, NoWeight>::value) {
        return 0u;
    } else if constexpr (IsTrellisWeight<W>::value) {
        return packets::trellis_op_grid_of<W> != 0 ? TABLE_TRELLIS_OP : TABLE_TRELLIS_RAW;
    } else if constexpr (packets::grid_of<W> == 0) {
        return 0u;
    } else {
        constexpr u32 G = packets::grid_of<W>;
        if constexpr (G == SEISMIC_GRID_IQ3XXS) {
            return TABLE_IQ3XXS;
        } else if constexpr (G == SEISMIC_GRID_IQ3S) {
            return TABLE_IQ3S;
        } else if constexpr (G == SEISMIC_GRID_IQ2S) {
            return TABLE_IQ2S;
        } else if constexpr (G == SEISMIC_GRID_IQ2XS) {
            if constexpr (GemvRecords<W>::value)
                return MODE == 0 ? TABLE_IQ2XS_REC : (MODE == 1 ? TABLE_IQ2XS_RAW : (TABLE_IQ2XS_REC | TABLE_IQ2XS_RAW));
            else
                return TABLE_IQ2XS_RAW;
        } else if constexpr (G == SEISMIC_GRID_IQ2XXS) {
            if constexpr (GemvRecords<W>::value)
                return MODE == 0 ? TABLE_IQ2XXS_REC
                                 : (MODE == 1 ? TABLE_IQ2XXS_RAW : (TABLE_IQ2XXS_REC | TABLE_IQ2XXS_RAW));
            else
                return TABLE_IQ2XXS_RAW;
        } else if constexpr (G == SEISMIC_GRID_IQ1S) {
            if constexpr (GemvRecords<W>::value)
                return MODE == 0 ? TABLE_IQ1M_REC : (MODE == 1 ? TABLE_IQ1S_RAW : (TABLE_IQ1M_REC | TABLE_IQ1S_RAW));
            else
                return TABLE_IQ1S_RAW;
        } else {
            return TABLE_UNKNOWN_GRID;
        }
    }
}

__host__ __device__ constexpr u64 table_mask_bytes(u32 mask, u32 groups = 8u) {
    return ((mask & TABLE_TRELLIS_OP)   ? 8192ull : 0ull) +
           ((mask & TABLE_TRELLIS_RAW)  ? 4096ull : 0ull) +
           ((mask & TABLE_IQ3XXS)       ? 2048ull : 0ull) +
           ((mask & TABLE_IQ3S)         ? 4096ull : 0ull) +
           ((mask & TABLE_IQ2S)         ? 8192ull : 0ull) +
           ((mask & TABLE_IQ2XS_REC)    ? 2048ull : 0ull) +
           ((mask & TABLE_IQ2XS_RAW)    ? 4096ull : 0ull) +
           ((mask & TABLE_IQ2XXS_REC)   ? (u64)groups * 1024ull : 0ull) +
           ((mask & TABLE_IQ2XXS_RAW)   ? 2048ull : 0ull) +
           ((mask & TABLE_IQ1M_REC)     ? 4096ull : 0ull) +
           ((mask & TABLE_IQ1S_RAW)     ? 16384ull : 0ull) +
           ((mask & TABLE_UNKNOWN_GRID) ? 16384ull : 0ull);
}

template <class WA, class WB = NoWeight> __host__ __device__ constexpr u32 pair_table_mask() {
    if constexpr (Same<WB, NoWeight>::value || Same<WA, WB>::value)
        return weight_table_mask<WA, 0>();
    else
        return weight_table_mask<WA, 1>() | weight_table_mask<WB, 1>();
}

template <class... Ws> __host__ __device__ constexpr u64 shared_row_table_reserve() {
    return table_mask_bytes((0u | ... | weight_table_mask<Ws, 0>()));
}
template <class... Ws> __host__ __device__ constexpr u64 shared_row_paired_table_reserve() {
    return table_mask_bytes((0u | ... | weight_table_mask<Ws, 2>()));
}
template <class WA, class WB = NoWeight, u32 GROUPS = 8u>
__host__ __device__ constexpr u64 dense_shared_row_table_reserve() {
    return table_mask_bytes(pair_table_mask<WA, WB>(), GROUPS);
}
// Whether a one-row GEMV block's `shared_row` (`K * PAIR_BYTES / 2` bytes of
// dynamic shared memory) plus static shared memory fits inside `LIMIT`.
// Matches `SHARED_ROW_FITS` in `routed.seismic` (`LIMIT = shared_bytes_per_group`)
// and `dense.seismic` (`LIMIT = min(group, HALF_SM_SHARED)` for unbiased non-NVFP4
// `for plain` projections so wide-K plain GEMVs keep multi-CTA SM occupancy).
template <u64 K, u64 TABLE_RESERVE, u64 PAIR_BYTES = (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES,
          u64 LIMIT = (u64)SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP, u64 BASE_RESERVE = 8192ull + 1024ull>
__host__ __device__ constexpr bool shared_row_fits_bytes() {
    return K * PAIR_BYTES / 2ull + BASE_RESERVE + TABLE_RESERVE <= LIMIT;
}
template <u64 K, class... Ws> __host__ __device__ constexpr bool shared_row_fits() {
    return shared_row_fits_bytes<K, shared_row_table_reserve<Ws...>()>();
}
template <u64 K, class... Ws> __host__ __device__ constexpr bool shared_row_fits_paired() {
    return shared_row_fits_bytes<K, shared_row_paired_table_reserve<Ws...>()>();
}
template <class Pro, bool HAS_BIAS> __host__ __device__ constexpr u64 dense_shared_row_limit() {
    constexpr u64 group = (u64)SEISMIC_DEVICE_SHARED_BYTES_PER_GROUP;
    constexpr u64 half_sm = (u64)SEISMIC_DEVICE_SHARED_BYTES_PER_UNIT / 2ull;
    if constexpr (IsPlainUnstagedPro<Pro>::value && !HAS_BIAS)
        return group < half_sm ? group : half_sm;
    else
        return group;
}
template <u64 K, class Pro, class WA, class WB = NoWeight>
__host__ __device__ constexpr bool dense_shared_row_fits() {
    constexpr bool HAS_BIAS = weight_has_bias<WA>() || weight_has_bias<WB>();
    return shared_row_fits_bytes<K, dense_shared_row_table_reserve<WA, WB>(), shared_row_pair_bytes<WA, WB>(),
                                 dense_shared_row_limit<Pro, HAS_BIAS>()>();
}
// A one-row GEMV block's source: `shared_row` in dynamic shared memory when
// `FITS` is true, otherwise the staged or in-place `GemvSource<Pro>` directly
// (zero dynamic shared memory).
template <bool FITS, u64 PAIR_BYTES = (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES, class Pro>
__device__ __forceinline__ auto one_row_source(const Pro &pro, u64 K, const u8 *staged) {
    if constexpr (FITS)
        return shared_row<PAIR_BYTES>(pro, K);
    else
        return GemvSource<Pro>::make(pro, K, staged);
}
template <bool FITS, u64 PAIR_BYTES = (u64)SEISMIC_CONST_SHARED_ROW_PAIR_BYTES, class Pro>
__device__ __forceinline__ auto one_row_source_after_dependency(const Pro &pro, u64 K, const u8 *staged) {
    return [=] {
        seismic_dependency_start();
        return one_row_source<FITS, PAIR_BYTES>(pro, K, staged);
    };
}
// `packed_shared_row` once the previous launch is done.
__device__ __forceinline__ auto packed_shared_row_after_dependency(const u8 *src, u64 K) {
    return [=] {
        seismic_dependency_start();
        return packed_shared_row(src, K);
    };
}
// The INT8 GEMV's sources once the previous launch is done: a one-row
// block's `shared_s8_row`, or the stage launch's int8_rule rows (`staged`
// codes and `groups`, `stage_row_s8`).
template <bool ENTRIES, class Pro>
__device__ __forceinline__ auto shared_s8_row_after_dependency(const Pro &pro, u64 K) {
    return [=] {
        seismic_dependency_start();
        return shared_s8_row<ENTRIES>(pro, K);
    };
}
__device__ __forceinline__ auto s8_rows_after_dependency(const u8 *staged, const void *groups, u64 K) {
    return [=] {
        seismic_dependency_start();
        return S8Rows<false>{staged, reinterpret_cast<const float2 *>(groups), K};
    };
}

// One GEMM block on either path over the row source `source`: A rows
// (`ActivationRows`, or any source of their `row(m)`) for the 16-bit path,
// s8 rows (`QuantizedRows`, or any source of their `row(m)` and
// `groups_of(m)`) for S8. For single-stream 16-bit dense weights
// (`STAGE_DENSE`), cooperative SMEM staging shares each B tile across `WM = 2`
// warp rows, so 2x4 warp tiling halves activation `ldmatrix`/conversion work
// and register pressure while packed weights keep their declared `WM x WN`.
// Single authoritative physical GEMM tile schedule is resolved via `GemmActiveShape`.
template <class Shape, bool S8, class Operands = SemanticGemmOperands, class Rows, class WA, class WB, class Epi,
          class RowMaxT = NoRowAmax>
__device__ __forceinline__ void gemm_rows(u8 *shared, const Rows &source, u32 M, u64 K, u64 nblock, u64 rows,
                                          const WA &wa, const WB &wb, const Epi &epi, u64 part = 0, u64 parts = 1,
                                          const RowMaxT &row_max = RowMaxT{}) {
    static_assert(!S8 || Same<Operands, SemanticGemmOperands>::value,
                  "quantized activation GEMM requires the semantic operand policy");
    using ActiveShape = GemmActiveShape<Shape, WA, WB, S8, Operands>;
    // The launch declares at least this layout's bytes: the 16-bit bound, or
    // with two blocks an SM the weights' int8 layout bound
    // (`dense.seismic`'s INT8_LAYOUT, under BLOCKS).
    require_dynamic_shared(ActiveShape::template LAYOUT_BYTES<WA, WB, S8, Operands::FP4, Operands::MXFP8>);
    if constexpr (S8)
        gemm_segment_s8<ActiveShape>(shared, source, M, K, nblock, rows, wa, wb, epi, part, parts);
    else
        gemm_segment<ActiveShape, Operands>(shared, source, M, K, nblock, rows, wa, wb, epi, part, parts, row_max);
}

// The rows a GEMM reads on either path: `act` is the A rows (row stride
// `act_stride`) for the 16-bit path or the staged s8 rows (K wide, with
// their `groups`, in entry order where ENTRIES) for S8.
template <bool S8, bool ENTRIES, bool GROUP64 = false>
__device__ __forceinline__ auto gemm_source(const u8 *act, u64 act_stride, const void *groups, u64 K) {
    static_assert(S8 || (!ENTRIES && !GROUP64), "only int8 rows have a code order or group64");
    if constexpr (S8)
        return QuantizedRows<ENTRIES, GROUP64>{act, K, reinterpret_cast<const float2 *>(groups)};
    else
        return ActivationRows{act, act_stride};
}

// One GEMM block on either path over `gemm_source`'s rows.
template <class Shape, bool S8, bool ENTRIES, class Operands = SemanticGemmOperands, bool GROUP64 = false,
          class WA, class WB, class Epi>
__device__ __forceinline__ void gemm_run(u8 *shared, const u8 *act, u64 act_stride, const void *groups, u32 M,
                                         u64 K, u64 nblock, u64 rows, const WA &wa, const WB &wb, const Epi &epi,
                                         u64 part = 0, u64 parts = 1) {
    gemm_rows<Shape, S8, Operands>(shared, gemm_source<S8, ENTRIES, GROUP64>(act, act_stride, groups, K), M, K, nblock,
                                   rows, wa, wb, epi, part, parts);
}

// Block columns of a segment of `rows` rows.
__device__ __forceinline__ u64 gemm_columns(u64 rows) { return ((rows + 15) / 16 + 7) / 8; }

// Split-K: each K share stores its F32 projection into
// partials[part][stream][m][column] ([parts, STREAMS, M, columns]);
// `offset` places the segment's rows among the entry's columns.
template <int STREAMS> struct PartialStore {
    float *partials;
    u64 rows_m;
    u64 columns;
    u64 offset;
    u64 part;
    __device__ __forceinline__ void operator()(u32 m, u64 n, float first, float second) const {
        float *slice = partials + (part * STREAMS * rows_m + m) * columns + offset + n;
        slice[0] = first;
        if constexpr (STREAMS == 2)
            slice[rows_m * columns] = second;
    }
    __device__ __forceinline__ void pair(u32 m, u64 n, float first0, float first1, float second0,
                                         float second1) const {
        u8 *slice = reinterpret_cast<u8 *>(partials);
        const u64 index = (part * STREAMS * rows_m + m) * columns + offset + n;
        element::put2<element::F32>(slice, index, first0, first1);
        if constexpr (STREAMS == 2)
            element::put2<element::F32>(slice, index + rows_m * columns, second0, second1);
    }
};

// The finalize launch of a split-K GEMM: sums each (m, column) over the K
// shares in part order and hands the totals to `apply(m, column, first,
// second)`. One thread per element.
template <int STREAMS, class Apply>
__device__ __forceinline__ void split_finalize(const float *partials, u64 parts, u64 rows_m, u64 columns,
                                               const Apply &apply) {
    const u64 element = (u64)blockIdx.x * blockDim.x + threadIdx.x;
    if (element >= rows_m * columns)
        return;
    const u32 m = (u32)(element / columns);
    const u64 column = element % columns;
    float first = 0.0f, second = 0.0f;
    for (u64 part = 0; part < parts; ++part) {
        const float *slice = partials + (part * STREAMS * rows_m + m) * columns + column;
        first += slice[0];
        if constexpr (STREAMS == 2)
            second += slice[rows_m * columns];
    }
    apply(m, column, first, second);
}

// One GEMM block of a single-stream entry with few output columns: K share
// `part` of `parts`, its partials when the launch is split (SPLIT shares up
// to SPLIT_ROWS rows, summed by the finalize launch), else published through
// `epi`.
template <class Shape, bool S8, bool ENTRIES, class Operands = SemanticGemmOperands, bool GROUP64 = false,
          class W, class Epi>
__device__ __forceinline__ void gemm_run_split(u8 *shared, const u8 *act, u64 act_stride, const void *groups, u32 M,
                                               u64 K, u64 nblock, u64 rows, const W &w, const Epi &epi,
                                               float *partials, u64 part, u64 parts) {
    if (parts > 1)
        gemm_run<Shape, S8, ENTRIES, Operands, GROUP64>(shared, act, act_stride, groups, M, K, nblock, rows, w,
                                                        NoWeight{}, PartialStore<1>{partials, M, rows, 0, part}, part,
                                                        parts);
    else
        gemm_run<Shape, S8, ENTRIES, Operands, GROUP64>(shared, act, act_stride, groups, M, K, nblock, rows, w,
                                                        NoWeight{}, epi);
}
// The split over grid z (z = the K share).
template <class Shape, bool S8, bool ENTRIES, class Operands = SemanticGemmOperands, bool GROUP64 = false,
          class W, class Epi>
__device__ __forceinline__ void gemm_run_split(u8 *shared, const u8 *act, u64 act_stride, const void *groups, u32 M,
                                               u64 K, u64 nblock, u64 rows, const W &w, const Epi &epi,
                                               float *partials) {
    gemm_run_split<Shape, S8, ENTRIES, Operands, GROUP64>(shared, act, act_stride, groups, M, K, nblock, rows, w, epi,
                                                          partials, blockIdx.z, gridDim.z);
}

} // namespace projection
