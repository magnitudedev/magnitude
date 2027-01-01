// Sink logits (SK): an unsplit tile's direct store and the split merge add
// each head's sink to its denominator (`attention::normalizer`).
#define KERNEL_A SEISMIC_ELEMENT_A
#define ATTENTION_SINKS SEISMIC_DIM_SK
#define ATTENTION_SINKS_BUFFER reinterpret_cast<const float *>(SEISMIC_PTR(SEISMIC_BUFFER_SINKS))
#define ATTENTION_SINK_AT(query_head) (static_cast<attention::u64>(query_head) * SEISMIC_SINKS_STRIDE_1)
#include "lib/attention/inputs.cuh"
#define ATTENTION_QUERY_GROUP SEISMIC_DIM_G
#define ATTENTION_INTERLEAVED SEISMIC_DIM_I
#define ATTENTION_SEPARATE SEISMIC_DIM_U
// attention_prefill: flash attention on tensor cores over dense history
// (bodies in lib/attention/prefill.cuh), for the prefill row classes
// (`attention_prefill_attend`) and, where the decode entry holds no form of
// the shape, the decode row classes (`attention_prefill_attend_rows`).

#define ATTENTION_STAGES SEISMIC_TUNE_STAGES
#define ATTENTION_COLUMNS SEISMIC_TUNE_COLUMNS
#define ATTENTION_Q_REGISTERS SEISMIC_TUNE_QREG
#define ATTENTION_PRODUCER_WARPS 0
// Two or more column warps over a head wider than 256 split the scores by column span.
#define ATTENTION_SPLIT_SCORES 1
#define ATTENTION_PICKS SEISMIC_DIM_KS
#include "lib/attention/prefill.cuh"

// Dense history planes [T, KV, W] (activation element).
#define HISTORY()                                                                            \
    attention::DenseHistory {                                                                \
        SEISMIC_OUT_HISTORY_KEY,                                                             \
        SEISMIC_OUT_HISTORY_VALUE,                                                           \
            SEISMIC_HISTORY_KEY_STRIDE_0, SEISMIC_HISTORY_KEY_STRIDE_1,                      \
            SEISMIC_HISTORY_VALUE_STRIDE_0, SEISMIC_HISTORY_VALUE_STRIDE_1,                  \
            SEISMIC_PARAM_SLAB_ROWS                                                          \
    }

extern "C" __global__ void __launch_bounds__(256) attention_prefill_prepare(SEISMIC_KERNEL_PARAMS) {
    attention::prefill::prepare(
        ATTENTION_INPUTS(), HISTORY(),
        reinterpret_cast<attention::u16 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_QUERIES)),
        reinterpret_cast<attention::u16 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_KEYS)),
        reinterpret_cast<attention::u16 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_VALUES)),
        attention::key_rounding(SEISMIC_DIM_KR != 0, SEISMIC_PARAM_KEY_BLOCK, SEISMIC_PARAM_KEY_ELEMENT,
                                SEISMIC_PARAM_KEY_SCALE, SEISMIC_PARAM_KEY_AMAX_FLOOR));
}

// A launch's WorkList selection (none when B is 0) and its list scratch:
// each query tile holds the key tiles its rows read, each row at most the
// bitmap's 32 * B * BR keys in at most R + 1 runs, and at most the tiles of
// R spans of the T history rows and of the M fresh ones.
#define PREFILL_LIST_CAPACITY                                                                               \
    static_cast<attention::u32>(min(static_cast<attention::u64>(attention::prefill::QT *                    \
        ((32 * SEISMIC_DIM_B * SEISMIC_DIM_BR + attention::prefill::KEYS - 1) / attention::prefill::KEYS + SEISMIC_DIM_R + 1)), \
        static_cast<attention::u64>(SEISMIC_DIM_R * ((SEISMIC_DIM_T + attention::prefill::KEYS - 1) / attention::prefill::KEYS) + \
            (SEISMIC_DIM_M + attention::prefill::KEYS - 1) / attention::prefill::KEYS)))
// The worklist scratch: the query tiles' lists, their counts, then the rows'
// span ordinals.
#define PREFILL_LIST_TILES \
    static_cast<attention::u64>((SEISMIC_DIM_M + attention::prefill::QT - 1) / attention::prefill::QT)
#define PREFILL_LIST_INTS (PREFILL_LIST_TILES * PREFILL_LIST_CAPACITY * attention::prefill::LISTED_INTS)
#define PREFILL_WORKLIST() reinterpret_cast<int *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_WORKLIST))
#define SELECTION()                                                                                         \
    attention::prefill::Selection {                                                                         \
        reinterpret_cast<const attention::u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_SELECTION)),                    \
            PREFILL_WORKLIST() + PREFILL_LIST_INTS + PREFILL_LIST_TILES,                                    \
            PREFILL_WORKLIST(),                                                                             \
            reinterpret_cast<const attention::u32 *>(PREFILL_WORKLIST() + PREFILL_LIST_INTS),               \
            static_cast<attention::u32>(SEISMIC_DIM_B), static_cast<int>(SEISMIC_DIM_BR),                   \
            PREFILL_LIST_CAPACITY                                                                           \
    }

#define SPLIT()                                                                           \
    attention::prefill::Split {                                                           \
        reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_PARTIALS)),          \
            reinterpret_cast<float *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_STATISTICS)),    \
            reinterpret_cast<attention::u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_COUNTS)) \
    }

// The index-list source (KS > 0): each row's picks of the selected plane,
// scanned by `attend` after the fresh span.
#define PICKED()                                                                               \
    attention::prefill::Picked {                                                               \
        reinterpret_cast<const int *>(SEISMIC_PTR(SEISMIC_BUFFER_SELECTED_ROWS)),              \
            SEISMIC_SELECTED_ROWS_STRIDE_0, SEISMIC_SELECTED_ROWS_STRIDE_1,                    \
            reinterpret_cast<const attention::u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_SELECTED)),    \
            SEISMIC_PARAM_SELECTED_SLAB_ROWS, SEISMIC_SELECTED_STRIDE_0, SEISMIC_SELECTED_STRIDE_1 \
    }

#define PREFILL_ROWS(decode)                                                             \
    attention::prefill::PrefillRows<decode>{SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_QUERIES), \
                                          SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_KEYS),      \
                                          SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_VALUES),    \
                                          SEISMIC_RESULT_0_OUT, SPLIT()}
#define PREFILL_BLOCK()                                                                    \
    attention::prefill::Block{static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.y), \
                              static_cast<int>(blockIdx.z), static_cast<int>(gridDim.z)}

extern "C" __global__ void __launch_bounds__(attention::prefill::MMA_THREADS, 1)
    attention_prefill_attend(SEISMIC_KERNEL_PARAMS) {
    attention::prefill::attend(ATTENTION_INPUTS(), HISTORY().reads(), PREFILL_ROWS(false), PREFILL_BLOCK(), SELECTION(),
                               PICKED());
}

// The decode row classes (M <= VERIFY_ROWS, no WorkList): each row's keys on
// the position grid, so a row's result does not depend on the rows beside it.
extern "C" __global__ void __launch_bounds__(attention::prefill::MMA_THREADS, 1)
    attention_prefill_attend_rows(SEISMIC_KERNEL_PARAMS) {
    attention::prefill::attend(ATTENTION_INPUTS(), HISTORY().reads(), PREFILL_ROWS(true), PREFILL_BLOCK(), SELECTION(),
                               PICKED());
}

// Multi-token verify rows (2 <= M <= VERIFY_ROWS, B == 0, KS == 0) when
// G > WARPS * 8 and G % 8 == 0: tile G into head groups of H_TILE = 8 so each
// CTA batches ROWS / 8 tokens over one KV scan and G / 8 head groups
// co-schedule in L2.
extern "C" __global__ void __launch_bounds__(attention::prefill::MMA_THREADS, 1)
    attention_prefill_attend_rows_grouped(SEISMIC_KERNEL_PARAMS) {
    constexpr bool GROUPED = attention::G > attention::prefill::WARPS * 8 && attention::G % 8 == 0;
    constexpr int GROUPED_H_TILE = GROUPED ? 8 : attention::G;
    if constexpr (GROUPED) {
        attention::prefill::attend(
            ATTENTION_INPUTS(), HISTORY().reads(),
            attention::prefill::PrefillRows<true, GROUPED_H_TILE>{SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_QUERIES),
                                                                  SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_KEYS),
                                                                  SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_VALUES),
                                                                  SEISMIC_RESULT_0_OUT, SPLIT()},
            attention::prefill::Block{0, static_cast<int>(blockIdx.y), static_cast<int>(blockIdx.z),
                                      static_cast<int>(gridDim.z), static_cast<int>(blockIdx.x)},
            SELECTION(), PICKED());
    }
}

// Multi-token verify rows with per-token picks (KS > 0, 2 <= M <= VERIFY_ROWS,
// B == 0) when G > WARPS * 8: parallelize across M tokens in blockIdx.x while
// keeping all G query heads in one CTA so each token's picks are read once.
extern "C" __global__ void __launch_bounds__(attention::prefill::MMA_THREADS, 1)
    attention_prefill_attend_rows_tokens(SEISMIC_KERNEL_PARAMS) {
    attention::prefill::attend(
        ATTENTION_INPUTS(), HISTORY().reads(),
        attention::prefill::PrefillRows<true, attention::G, false>{
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_QUERIES),
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_KEYS),
            SEISMIC_PTR(SEISMIC_BUFFER_SCRATCH_VALUES),
            SEISMIC_RESULT_0_OUT, SPLIT()},
        PREFILL_BLOCK(), SELECTION(), PICKED());
}

extern "C" __global__ void __launch_bounds__(attention::W) attention_prefill_merge(SEISMIC_KERNEL_PARAMS) {
    int tile_group = 1;
    if constexpr (attention::G > attention::prefill::WARPS * 8 && attention::G % 8 == 0 &&
                  SEISMIC_DIM_B == 0 && SEISMIC_DIM_KS == 0) {
        if (SEISMIC_DIM_M >= 2 && SEISMIC_DIM_M <= SEISMIC_CONST_VERIFY_ROWS)
            tile_group = attention::prefill::ROWS / 8;
    }
    attention::prefill::merge_partitions(ATTENTION_INPUTS(), SPLIT(), SEISMIC_RESULT_0_OUT, tile_group);
}

// The output rotary (RO = 1): block (row, query head), thread per pair.
extern "C" __global__ void __launch_bounds__(attention::P > 0 ? attention::P : 1) attention_prefill_rotate(SEISMIC_KERNEL_PARAMS) {
    attention::prefill::output_rotary(ATTENTION_INPUTS(), SEISMIC_RESULT_0_OUT, blockIdx.x,
                                      static_cast<int>(blockIdx.y), static_cast<int>(threadIdx.x));
}

// The WorkList's list launch (B > 0): each query tile's read key tiles
// (`attention::prefill::list`).
extern "C" __global__ void __launch_bounds__(256) attention_prefill_list(SEISMIC_KERNEL_PARAMS) {
    attention::prefill::list(ATTENTION_INPUTS(),
                             PREFILL_WORKLIST() + PREFILL_LIST_INTS + PREFILL_LIST_TILES,
                             PREFILL_WORKLIST(),
                             reinterpret_cast<attention::u32 *>(PREFILL_WORKLIST() + PREFILL_LIST_INTS),
                             reinterpret_cast<const attention::u32 *>(SEISMIC_PTR(SEISMIC_BUFFER_SELECTION)),
                             static_cast<attention::u32>(SEISMIC_DIM_B), static_cast<int>(SEISMIC_DIM_BR),
                             PREFILL_LIST_CAPACITY, static_cast<int>(blockIdx.x));
}
