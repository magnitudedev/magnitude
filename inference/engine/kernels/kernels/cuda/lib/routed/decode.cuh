// The block of the routed projection's decode GEMVs (`choice` and `summed`,
// routed.seismic), for every entry that runs one, the per-row gathered
// entries' `gather_choice` included.
#pragma once
#include "../projection/projection.cuh"

namespace routed {

// The decode GEMV kernels' block: DECODE_WARPS warps (the declarations' 128 threads).
// Records weights (`GemvRecords`, e.g. iq2xxs), NB=1 or unpaired entry-order weights
// (`GemvEntries`, e.g. iq1m/iq2xs), and NB=1 narrow MMA weights whose single-owner
// staging mode (`projection::gemv_stage_mode` in `projection.cuh`) fits the 128-reg/thread
// residency budget (`DoubleSuper` unpaired, or `KBlockPipe` with `GemvKStage <= 96 B`
// paired, e.g. `q2g64@mma16`) run at `16 / DECODE_WARPS` = 4 blocks/SM (16 warps/SM,
// <=128 regs/thread) to hide GDDR7 latency; wide stages (including `TPW=2` exceeding
// the budget), non-k-block-pipelined paired weights, and NB>1 weights stay at 1 block/SM.
constexpr int DECODE_WARPS = 4;
constexpr int DECODE_THREADS = DECODE_WARPS * 32;
template <int NB, int TPW, bool S8, class W> __host__ __device__ constexpr bool decode_narrow_unpaired_mma() {
    if constexpr (projection::Same<W, projection::NoWeight>::value
                  || projection::GemvRecords<W>::value
                  || projection::GemvEntries<W>::value)
        return false;
    else if constexpr (projection::IsTrellisWeight<W>::value)
        // With zero-shuffle `TrellisKBlockPipe` (`current + next` <= 64 regs, no
        // `Raw` copy), unpaired Trellis up to 128 B `KStage` (`el4p1..4` TPW=1..2,
        // `el6` TPW=1..2, `el8` TPW=1) fits 4 blocks/SM (<=128 regs/thread); wider
        // `el8` TPW=2 (160 B) uses the 2 blocks/SM tier below.
        return sizeof(projection::TrellisGemvKStage<W, projection::NoWeight, TPW>) <= 128ull;
    else {
        const auto mode = projection::gemv_stage_mode<W, projection::NoWeight, TPW, S8, NB>();
        return mode == projection::GemvStageMode::DoubleSuper ||
               (mode == projection::GemvStageMode::KBlockPipe &&
                sizeof(projection::GemvKStage<W, projection::NoWeight, TPW>) <= projection::GEMV_PAIRED_KBLOCK_LIMIT &&
                sizeof(projection::GemvStage<W, projection::NoWeight, TPW, S8>) <= projection::GEMV_DOUBLE_STAGE_LIMIT);
    }
}
template <int NB, int TPW, bool S8, class W> __host__ __device__ constexpr bool decode_medium_unpaired_trellis() {
    if constexpr (projection::IsTrellisWeight<W>::value)
        return sizeof(projection::TrellisGemvKStage<W, projection::NoWeight, TPW>) > 128ull &&
               sizeof(projection::TrellisGemvKStage<W, projection::NoWeight, TPW>) <=
                   projection::GEMV_DOUBLE_STAGE_LIMIT;
    else
        return false;
}
template <int NB, int TPW, bool S8, class... W> struct DecodeNarrowPaired {
    static constexpr bool value = false;
};
template <int NB, int TPW, bool S8, class WA, class WB> struct DecodeNarrowPaired<NB, TPW, S8, WA, WB> {
    __host__ __device__ static constexpr bool eval() {
        if constexpr (projection::Same<WA, projection::NoWeight>::value
                      || projection::Same<WB, projection::NoWeight>::value
                      || projection::GemvRecords<WA>::value || projection::GemvEntries<WA>::value
                      || projection::GemvRecords<WB>::value || projection::GemvEntries<WB>::value)
            return false;
        else if constexpr (projection::IsTrellisWeight<WA>::value && projection::IsTrellisWeight<WB>::value)
            // Paired Trellis up to 96 B `KStage` (`el4p1..2`, `el6` TPW=1) runs
            // full double-buffered `TrellisKBlockPipe` at 4 blocks/SM (<=128
            // regs/thr, 16 warps/SM); wider paired Trellis (`el4p3`/`el4p4`
            // `KStage > 96 B`) uses `DoubleSuper` at 2 blocks/SM (255 regs/thr,
            // 0 spills).
            return sizeof(projection::TrellisGemvKStage<WA, WB, TPW>) <= projection::GEMV_PAIRED_KBLOCK_LIMIT;
        else
            return projection::gemv_stage_mode<WA, WB, TPW, S8, NB>() == projection::GemvStageMode::KBlockPipe
                   && sizeof(projection::GemvKStage<WA, WB, TPW>) <= projection::GEMV_PAIRED_KBLOCK_LIMIT
                   && sizeof(projection::GemvStage<WA, WB, TPW, S8>) <= projection::GEMV_DOUBLE_STAGE_LIMIT;
    }
    static constexpr bool value = eval();
};
template <int NB, int TPW, bool S8, class... W> struct DecodeMediumPairedTrellis {
    static constexpr bool value = false;
};
template <int NB, int TPW, bool S8, class WA, class WB> struct DecodeMediumPairedTrellis<NB, TPW, S8, WA, WB> {
    __host__ __device__ static constexpr bool eval() {
        if constexpr (projection::IsTrellisWeight<WA>::value && projection::IsTrellisWeight<WB>::value)
            return sizeof(projection::TrellisGemvKStage<WA, WB, TPW>) > projection::GEMV_PAIRED_KBLOCK_LIMIT &&
                   sizeof(projection::TrellisGemvKStage<WA, WB, TPW>) <= projection::GEMV_DOUBLE_STAGE_LIMIT;
        else
            return false;
    }
    static constexpr bool value = eval();
};
template <int NB, int TPW, class... W> __host__ __device__ constexpr int decode_min_blocks_tpw() {
    constexpr int LIVE_WEIGHTS = ((!projection::Same<W, projection::NoWeight>::value ? 1 : 0) + ...);
    constexpr bool HIGH_OCCUPANCY = ((projection::GemvRecords<W>::value
                                      || ((NB == 1 || LIVE_WEIGHTS == 1) && projection::GemvEntries<W>::value)
                                      || projection::Same<W, projection::NoWeight>::value)
                                     && ...);
    constexpr bool NARROW_UNPAIRED_MMA =
        (NB == 1) && (LIVE_WEIGHTS == 1) && (decode_narrow_unpaired_mma<NB, TPW, false, W>() || ...);
    constexpr bool MEDIUM_UNPAIRED_TRELLIS =
        (NB == 1) && (LIVE_WEIGHTS == 1) && (decode_medium_unpaired_trellis<NB, TPW, false, W>() || ...);
    constexpr bool NARROW_PAIRED_MMA =
        (NB == 1) && (LIVE_WEIGHTS == 2) && DecodeNarrowPaired<NB, TPW, false, W...>::value;
    constexpr bool MEDIUM_PAIRED_TRELLIS =
        (NB == 1) && (LIVE_WEIGHTS == 2) && DecodeMediumPairedTrellis<NB, TPW, false, W...>::value;
    return (HIGH_OCCUPANCY || NARROW_UNPAIRED_MMA || NARROW_PAIRED_MMA)
               ? (16 / DECODE_WARPS)
               : ((MEDIUM_UNPAIRED_TRELLIS || MEDIUM_PAIRED_TRELLIS) ? 2 : 1);
}
template <int NB, class... W> __host__ __device__ constexpr int decode_min_blocks() {
    return decode_min_blocks_tpw<NB, 1, W...>();
}
// Mutually exclusive unpaired branches (e.g. expert_down vs shared_down in
// `routed_output_streamed`): each branch runs only one weight at a time, so the
// kernel's residency is the minimum of each branch's unpaired residency at `TPW`.
template <int NB, int TPW, class WA, class WB> __host__ __device__ constexpr int decode_branch_min_blocks() {
    constexpr int a = decode_min_blocks_tpw<NB, TPW, WA>();
    constexpr int b = decode_min_blocks_tpw<NB, TPW, WB>();
    return a < b ? a : b;
}
// Mutually exclusive paired branches (e.g. expert gate/up vs shared gate/up in
// `routed_expand`): each branch runs only one pair at a time, so the kernel's
// residency is the minimum of each branch's paired residency at `TPW`.
template <int NB, int TPW, class WA0, class WB0, class WA1, class WB1>
__host__ __device__ constexpr int decode_branch_pair_min_blocks() {
    if constexpr (projection::IsTrellisWeight<WA0>::value || projection::IsTrellisWeight<WB0>::value
                  || projection::IsTrellisWeight<WA1>::value || projection::IsTrellisWeight<WB1>::value) {
        constexpr int a = decode_min_blocks_tpw<NB, TPW, WA0, WB0>();
        constexpr int b = decode_min_blocks_tpw<NB, TPW, WA1, WB1>();
        return a < b ? a : b;
    } else {
        return decode_min_blocks_tpw<NB, TPW, WA0, WB0, WA1, WB1>();
    }
}

namespace detail {
struct NarrowMmaWitness {
    static constexpr bool DENSE = false;
    struct Raw { unsigned int w[4]; };    // 16 B (matches q2g64@mma16)
    struct Super { unsigned int w[16]; }; // 64 B == 4 * sizeof(Raw) -> can_kblock_pipe
    struct Block { unsigned int w[2]; };  // 8 B
};
struct NonPipeMmaWitness {
    static constexpr bool DENSE = false;
    struct Raw { unsigned int w[4]; };    // 16 B
    struct Super { unsigned int w[12]; }; // 48 B != 4 * sizeof(Raw) -> !can_kblock_pipe; paired Stage = 112 B
    struct Block { unsigned int w[2]; };  // 8 B
};
struct WideKStagePairedWitness {
    static constexpr bool DENSE = true;   // DENSE -> can_kblock_pipe; mimics TPW=2 Planes<8,0,false>
    struct Raw { unsigned int w[8]; };    // 32 B -> paired TPW=2 KStage = 128 B (> 96 B)
    struct Super { unsigned int w[9]; };  // 36 B -> paired TPW=2 Stage = 160 B (<= 176 B)
    struct Block { unsigned int w[1]; };  // 4 B
};
struct WideTpw2Witness {
    static constexpr bool DENSE = false;
    struct Raw { unsigned int w[6]; };    // 24 B
    struct Super { unsigned int w[24]; }; // 96 B: fits unpaired at TPW=1 (<=176 B), exceeds at TPW=2 (>176 B)
    struct Block { unsigned int w[2]; };  // 8 B
};
struct Nvfp4Witness {
    static constexpr bool DENSE = false;
    static constexpr bool NVFP4_OPERANDS = true;
    struct Raw { unsigned int w[4]; };        // 16 B
    struct Super { unsigned int w[16]; };     // 64 B == 4 * sizeof(Raw) -> can_kblock_pipe
    struct Block { unsigned int w[8]; };      // 32 B
    struct SuperBlock { unsigned int w[2]; }; // 8 B -> Stage <= 176 B
};
static_assert(projection::gemv_stage_mode<NarrowMmaWitness, NarrowMmaWitness, 1, false, 1>()
                  == projection::GemvStageMode::KBlockPipe,
              "NB=1 paired narrow can_kblock_pipe MMA (q2g64) must select KBlockPipe");
static_assert(projection::gemv_stage_mode<NarrowMmaWitness, NarrowMmaWitness, 1, false, 2>()
                  == projection::GemvStageMode::DoubleSuper,
              "NB=2 (Gathered16) paired narrow MMA (144 B <= 176 B) must preserve DoubleSuper");
static_assert(decode_min_blocks_tpw<2, 1, NarrowMmaWitness, NarrowMmaWitness>() == 1,
              "NB=2 paired narrow MMA must stay at 1 block/SM");
static_assert(projection::gemv_stage_mode<NonPipeMmaWitness, NonPipeMmaWitness, 1, false>()
                  == projection::GemvStageMode::DoubleSuper,
              "non-k-block-pipelined pair (112 B <= 176 B) must preserve DoubleSuper");
static_assert(projection::gemv_stage_mode<WideKStagePairedWitness, WideKStagePairedWitness, 2, false>()
                  == projection::GemvStageMode::DoubleSuper,
              "paired TPW=2 with KStage=128 B (>96 B) and Stage=160 B (<=176 B) must preserve DoubleSuper");
static_assert(decode_min_blocks_tpw<1, 1, NarrowMmaWitness>() == 4,
              "NB=1 TPW=1 narrow unpaired MMA weight must admit 4 blocks/SM");
static_assert(decode_min_blocks_tpw<1, 1, WideTpw2Witness>() == 4,
              "NB=1 TPW=1 104-byte stage fits GEMV_DOUBLE_STAGE_LIMIT");
static_assert(decode_min_blocks_tpw<1, 2, WideTpw2Witness>() == 1,
              "NB=1 TPW=2 stage exceeding GEMV_DOUBLE_STAGE_LIMIT must be excluded (1 block/SM)");
static_assert(decode_min_blocks_tpw<1, 1, NarrowMmaWitness, NarrowMmaWitness>() == 4,
              "NB=1 TPW=1 paired narrow can_kblock_pipe MMA (q2g64) must admit 4 blocks/SM via KBLOCK_PIPE");
static_assert(decode_min_blocks_tpw<1, 2, NarrowMmaWitness, NarrowMmaWitness>() == 1,
              "NB=1 TPW=2 paired stage exceeding GEMV_DOUBLE_STAGE_LIMIT must stay at 1 block/SM");
static_assert(decode_min_blocks_tpw<1, 1, NonPipeMmaWitness, NonPipeMmaWitness>() == 1,
              "paired non-k-block-pipelined MMA weights must stay at 1 block/SM");
static_assert(decode_min_blocks_tpw<1, 2, WideKStagePairedWitness, WideKStagePairedWitness>() == 1,
              "paired TPW=2 with KStage > 96 B must stay at 1 block/SM");
static_assert(projection::gemv_stage_mode<Nvfp4Witness, projection::NoWeight, 1, false, 1>() ==
                  (projection::FP4_MMA ? projection::GemvStageMode::DoubleSuper
                                       : projection::GemvStageMode::KBlockPipe),
              "NB=1 unpaired NVFP4 must use DoubleSuper on SM120 FP4_MMA and KBlockPipe on SM86/89");
static_assert(projection::gemv_stage_mode<Nvfp4Witness, projection::NoWeight, 1, false, 2>() ==
                  (projection::FP4_MMA ? projection::GemvStageMode::DoubleSuper
                                       : projection::GemvStageMode::KBlockPipe),
              "NB=2 unpaired NVFP4 must use DoubleSuper on SM120 FP4_MMA and KBlockPipe on SM86/89");
static_assert(decode_min_blocks_tpw<1, 1, Nvfp4Witness>() == 4,
              "NB=1 TPW=1 unpaired NVFP4 must admit 4 blocks/SM on both SM120 and SM86/89");
} // namespace detail
constexpr int DECODE_BATCHES = (SEISMIC_CONST_VERIFY_ROWS + 7) / 8;
static_assert(DECODE_BATCHES * 8 >= SEISMIC_CONST_VERIFY_ROWS, "DecodeGatheredShape must cover VERIFY_ROWS");
template <int TPW, int KSPLIT, int NB = 1> using DecodeShape = projection::GemvShape<DECODE_WARPS, TPW, KSPLIT, NB>;
template <int TPW, int KSPLIT, int NB = DECODE_BATCHES>
using DecodeGatheredShape = DecodeShape<TPW, KSPLIT, NB>;

// The grid-point readers and points source of a routed decode GEMV over
// weights WA (and optional paired WB). Multi-branch kernels combine their
// branches' readers with `DecodeUnion` so `GemvShared` uses `BlockPoints` /
// `TrellisOpBlockPoints` whenever any branch reads a grid.
template <class WA, class WB = projection::NoWeight>
using DecodeReaders = typename projection::GemvPointReaders<false, WA, WB>::type;
template <class Readers> struct DecodePointsOf {
    static constexpr bool TRELLIS_OP = projection::TrellisWeightsOf<Readers>::any;
    using type = typename element::Select<
        TRELLIS_OP, typename projection::TrellisOpPointsOf<projection::Op, Readers>::type,
        typename projection::PointsOf<Readers>::type>::type;
};
template <class WA, class WB = projection::NoWeight>
using DecodePoints = typename DecodePointsOf<DecodeReaders<WA, WB>>::type;
template <class Readers> __device__ __forceinline__ void decode_stage_points(Readers readers) {
    if constexpr (projection::TrellisWeightsOf<Readers>::any)
        projection::stage_trellis_op_points<projection::Op>(readers);
    else
        projection::stage_points(readers);
}
template <class A, class B> struct DecodeUnion;
template <class... As, class... Bs> struct DecodeUnion<projection::Types<As...>, projection::Types<Bs...>> {
    using type = projection::Types<As..., Bs...>;
};

} // namespace routed
