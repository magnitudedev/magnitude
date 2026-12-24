// The bodies of the `dense` projection's forms for Vulkan (`dense.seismic`),
// once for every entry that projects: an entry states its prologue (the rows
// it projects), its epilogue and its weights, and each of its launches runs
// the body its name gives here. A projection is `single` (one weight, which
// may be grouped), `paired` (a gate and an up weight one activation row
// serves, combined by the epilogue) or `segmented` (below).
//
// The includer includes `projection.glsl` first and defines, before including
// this file, its variant (PROJECTION_SINGLE or PROJECTION_PAIR; a
// `segmented` entry's prefix defines SEISMIC_PROJECTION_SEGMENTS, the number
// of its segments) and
//   PROJECTION_M, PROJECTION_K  the rows and their columns;
//   PROJECTION_N                each weight's rows (`single`, `paired`);
//   PROJECTION_G                the groups of a `single` weight (1 where it
//                               has none): group g projects its own columns of
//                               the rows by its own N weight rows into its own
//                               N columns, at grid z (z = g * SPLIT + part in
//                               the GEMM), into its own G-th of the partials;
//   PROJECTION_NORM             PROJECTION_NORM_SHARED where the GEMV
//                               normalizes the rows while staging them (`rms`
//                               rows), else PROJECTION_NORM_NONE;
//   PROJECTION_STAGED           the stage launch's scratch (`staged`);
//   PROJECTION_SPLIT, PROJECTION_PARTIALS
//                               the GEMM's split of K (SPLIT) and its
//                               partials (`single`);
// and the functions
//   projected_input(g)          the rows the GEMV forms its operands from and
//                               the stage launch stages (group g's), as the
//                               weights' operands;
//   projected_rows(g)           the rows every GEMM reads: the staged rows, or
//                               the rows in place;
//   projected_output(g), projected_weight(g)
//                               the epilogue and the weight (`single`; group
//                               g's), or the gate weight (`paired`, g = 0),
//   projected_partner(g)        the up weight (`paired`).
// A `segmented` projection defines instead the segments' macros (below).
// Every body that decodes the weights first stages their tables
// (`packets_stage_tables`), which an includer that defines
// PACKETS_CONFIG_STAGED_TABLES before including `projection.glsl` reads from the
// end of each such launch's shared region (`dense.seismic` holds them there).

// The GEMM's shape: the declaration's tuned tile and sub-tile.
#define PROJECTION_GEMM_TM SEISMIC_TUNE_TILE_M
#define PROJECTION_GEMM_TN SEISMIC_TUNE_TILE_N
#define PROJECTION_GEMM_WM SEISMIC_TUNE_SUB_M
#define PROJECTION_GEMM_WN SEISMIC_TUNE_SUB_N
#define PROJECTION_GEMM_WIDE_K 1
#include "gemm.glsl"

#define PROJECTION_GROUP(z) (PROJECTION_G == 1 ? 0u : uint(z))

// The stage launch of `rms` and `plain` rows: one row a workgroup, the
// prologue's rows as the weights' operands into `staged` (group 0's: the
// forms that stage whole rows run only G = 1). `staged` rows are formed by the
// entry's own stage body.
#define projection_dense_stage() \
    projection_stage(projected_input(0u), gl_WorkGroupID.x, PROJECTION_STAGED, PROJECTION_K)

// ---------------------------------------------------------------------------
// `single`.

#ifdef PROJECTION_SINGLE
// The GEMV with the activation-row bound `maxm` (one bound a pipeline, so one
// launch a bound), group g at grid z.
#define projection_single_gemv(MAXM_ARG)                                                                \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _psg_g = PROJECTION_GROUP(gl_WorkGroupID.z);                                         \
        const projection_weights _psg_w = projected_weight(_psg_g);                                     \
        projection_gemv(PACKETS_W0, PACKETS_W0, false, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES,           \
            (MAXM_ARG), SEISMIC_TUNE_STAGE == 1, SEISMIC_TUNE_DECODE == 1, PROJECTION_NORM,             \
            projected_input(_psg_g), projected_output(_psg_g), _psg_w, _psg_w,                          \
            PROJECTION_M, PROJECTION_N, PROJECTION_K, gl_WorkGroupID.x);                                \
    } while (false)

// Group g's share of the split partials: SPLIT parts of M x N each.
uint64_t projection_single_partials(uint g) {
    return PROJECTION_PARTIALS
        + uint64_t(g) * PROJECTION_SPLIT * PROJECTION_M * PROJECTION_N * 4ul;
}

// The GEMM's tiles, whole or (SPLIT > 1) over K share `part` of SPLIT into
// partials that `finalize` sums in part order.
#if PROJECTION_SPLIT == 1
#define projection_single_gemm()                                                                        \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _psm_g = PROJECTION_GROUP(gl_WorkGroupID.z / PROJECTION_SPLIT);                      \
        projection_gemm(PACKETS_W0, projected_rows(_psm_g), projected_output(_psm_g),                   \
            projected_weight(_psm_g), PROJECTION_M, PROJECTION_N, PROJECTION_K,                         \
            gl_WorkGroupID.y, gl_WorkGroupID.x, 0xffffffffu);                                           \
    } while (false)
#else
#define projection_single_gemm()                                                                        \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _psm_g = PROJECTION_GROUP(gl_WorkGroupID.z / PROJECTION_SPLIT);                      \
        projection_gemm_part(PACKETS_W0, projected_rows(_psm_g), projection_single_partials(_psm_g),    \
            projected_weight(_psm_g), PROJECTION_M, PROJECTION_N, PROJECTION_K, PROJECTION_SPLIT,       \
            gl_WorkGroupID.z % PROJECTION_SPLIT, gl_WorkGroupID.y, gl_WorkGroupID.x);                   \
    } while (false)
#endif

void projection_single_finalize() {
    const uint g = PROJECTION_GROUP(gl_WorkGroupID.z);
    projection_gemm_finalize(projected_output(g), projection_single_partials(g), PROJECTION_M, PROJECTION_N,
        PROJECTION_SPLIT, gl_GlobalInvocationID.y, gl_GlobalInvocationID.x);
}

#endif

// ---------------------------------------------------------------------------
// `paired`: the gate weight is the kernel's W0, the up weight its W1.

#ifdef PROJECTION_PAIR
#define projection_paired_gemv(MAXM_ARG)                                                                \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        projection_gemv(PACKETS_W0, PACKETS_W1, true, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES,            \
            (MAXM_ARG), SEISMIC_TUNE_STAGE == 1, SEISMIC_TUNE_DECODE == 1, PROJECTION_NORM,             \
            projected_input(0u), projected_output(0u), projected_weight(0u), projected_partner(0u),     \
            PROJECTION_M, PROJECTION_N, PROJECTION_K, gl_WorkGroupID.x);                                \
    } while (false)

// A pair's tile takes TILE_N / 2 features of each weight.
#define projection_paired_gemm()                                                                        \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        projection_gemm_paired(PACKETS_W0, PACKETS_W1, projected_rows(0u), projected_output(0u),        \
            projected_weight(0u), projected_partner(0u), PROJECTION_M, PROJECTION_N, PROJECTION_K,      \
            gl_WorkGroupID.y, gl_WorkGroupID.x, 0xffffffffu);                                           \
    } while (false)
#endif

// ---------------------------------------------------------------------------
// `segmented`: SEISMIC_PROJECTION_SEGMENTS segments (1 to 4), segment s of
// PROJECTION_N<s> weight rows (possibly 0) projecting the same rows into its
// own columns of the results, its workgroups after the earlier segments' in
// every launch. The ABI prefix states the declaration's grouping
// (SEISMIC_PROJECTION_SEGMENTS, and SEISMIC_SEGMENT_WEIGHTS_<s>, the weights
// segment s serves); no entry states it. The entry defines, for each segment
// s,
//   PROJECTION_N<s>             its weight rows;
//   PROJECTION_WEIGHT<s>        its weight, PROJECTION_OUTPUT<s> its epilogue;
//   PROJECTION_KIND<s>          its packet kind (default PACKETS_W<s>);
//   PROJECTION_PARTNER<s>       where it serves a pair, and only there, its
//                               weight's partner (kind
//                               PROJECTION_PARTNER_KIND<s>), the two combined
//                               by its epilogue, a GEMM tile taking TILE_N / 2
//                               features of each;
//   PROJECTION_ZEROED(s)        whether its results are zeros in this call
//                               (default never): its workgroups store zeros;
// and projected_input(0u), projected_rows(0u). A GEMM launch runs one GEMM
// body over every unpaired segment, the segment's kind a workgroup-uniform
// value (several bodies in one launch defeat the NVIDIA proprietary compiler,
// `projection.glsl`), and a pair's paired body.

#if SEISMIC_PROJECTION_SEGMENTS
#include "segments.glsl"

#ifdef PROJECTION_SEGMENT_RHT
#define PROJECTION_SEG_GEMV_DECL_RHT int _psgv_rht = 0;
#define PROJECTION_SEG_GEMV_SET_RHT(s) _psgv_rht = PROJECTION_SEGMENT_RHT(s);
#define PROJECTION_SEG_GEMV_INPUT projection_rht(_psgv_x, _psgv_rht)
#else
#define PROJECTION_SEG_GEMV_DECL_RHT
#define PROJECTION_SEG_GEMV_SET_RHT(s)
#define PROJECTION_SEG_GEMV_INPUT _psgv_x
#endif
#ifndef PROJECTION_SEGMENT_ROWS
#define PROJECTION_SEGMENT_ROWS(s) projected_rows(0u)
#endif

// Segment s's GEMV workgroups: `tile` counts down through the segments'
// tiles of `per` weight rows each. Only collects descriptors here so the
// single unpaired (and optional paired) `projection_gemv` body is expanded
// once after `PROJECTION_EACH_SEGMENT` (#469, #473, #716).
#define PROJECTION_SEGMENT_GEMV(s)                                                                      \
    if (!_psgv_done) {                                                                                  \
        const uint _psgv_tiles = (uint(PROJECTION_N##s) + _psgv_per - 1u) / _psgv_per;                  \
        if (_psgv_tile < _psgv_tiles) {                                                                 \
            if (PROJECTION_ZEROED(s)) {                                                                 \
                projection_zero_tile(PROJECTION_OUTPUT##s, _psgv_m, uint(PROJECTION_N##s), 0u,          \
                    _psgv_m, _psgv_tile * _psgv_per, _psgv_per);                                        \
            } else if (PROJECTION_PAIRED##s) {                                                          \
                _psgv_paired = true;                                                                    \
                _psgv_kind = PROJECTION_KIND##s;                                                        \
                _psgv_partner_kind = PROJECTION_PARTNER_KIND##s;                                        \
                _psgv_w = PROJECTION_WEIGHT##s;                                                         \
                _psgv_partner = PROJECTION_PARTNER##s;                                                  \
                _psgv_out = PROJECTION_OUTPUT##s;                                                       \
                _psgv_rows = uint(PROJECTION_N##s);                                                     \
                PROJECTION_SEG_GEMV_SET_RHT(s)                                                          \
            } else {                                                                                    \
                _psgv_found = true;                                                                     \
                _psgv_kind = PROJECTION_KIND##s;                                                        \
                _psgv_w = PROJECTION_WEIGHT##s;                                                         \
                _psgv_out = PROJECTION_OUTPUT##s;                                                       \
                _psgv_rows = uint(PROJECTION_N##s);                                                     \
                PROJECTION_SEG_GEMV_SET_RHT(s)                                                          \
            }                                                                                           \
            _psgv_done = true;                                                                          \
        } else {                                                                                        \
            _psgv_tile -= _psgv_tiles;                                                                  \
        }                                                                                               \
    }

#if PROJECTION_ANY_UNPAIRED
#define PROJECTION_SEG_GEMV_RUN_UNPAIRED(MAXM_ARG)                                                      \
    if (_psgv_found)                                                                                    \
        projection_gemv(_psgv_kind, _psgv_kind, false, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES,           \
            (MAXM_ARG), SEISMIC_TUNE_STAGE == 1, SEISMIC_TUNE_DECODE == 1, PROJECTION_NORM,             \
            PROJECTION_SEG_GEMV_INPUT, _psgv_out, _psgv_w, _psgv_w, _psgv_m, _psgv_rows, PROJECTION_K,  \
            _psgv_tile);
#else
#define PROJECTION_SEG_GEMV_RUN_UNPAIRED(MAXM_ARG)
#endif

#if PROJECTION_ANY_PAIRED
#define PROJECTION_SEG_GEMV_RUN_PAIRED(MAXM_ARG)                                                        \
    if (_psgv_paired)                                                                                   \
        projection_gemv(_psgv_kind, _psgv_partner_kind, true, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES,    \
            (MAXM_ARG), SEISMIC_TUNE_STAGE == 1, SEISMIC_TUNE_DECODE == 1, PROJECTION_NORM,             \
            PROJECTION_SEG_GEMV_INPUT, _psgv_out, _psgv_w, _psgv_partner, _psgv_m, _psgv_rows,          \
            PROJECTION_K, _psgv_tile);
#else
#define PROJECTION_SEG_GEMV_RUN_PAIRED(MAXM_ARG)
#endif

#define projection_segmented_gemv(MAXM_ARG)                                                             \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _psgv_per = projection_gemv_rows(SEISMIC_TUNE_SIMDGROUPS, SEISMIC_TUNE_ROWS,         \
            SEISMIC_TUNE_LANES);                                                                        \
        const uint _psgv_m = PROJECTION_M;                                                              \
        uint _psgv_tile = gl_WorkGroupID.x;                                                             \
        const projection_prologue _psgv_x = projected_input(0u);                                        \
        bool _psgv_done = false;                                                                        \
        bool _psgv_found = false;                                                                       \
        bool _psgv_paired = false;                                                                      \
        int _psgv_kind = PROJECTION_KIND0, _psgv_partner_kind = PROJECTION_KIND0;                       \
        PROJECTION_SEG_GEMV_DECL_RHT                                                                    \
        projection_weights _psgv_w, _psgv_partner;                                                      \
        projection_epilogue _psgv_out;                                                                  \
        uint _psgv_rows = 0u;                                                                           \
        PROJECTION_EACH_SEGMENT(PROJECTION_SEGMENT_GEMV)                                                \
        PROJECTION_SEG_GEMV_RUN_UNPAIRED(MAXM_ARG)                                                      \
        PROJECTION_SEG_GEMV_RUN_PAIRED(MAXM_ARG)                                                        \
    } while (false)

// Segment s's GEMM workgroup columns: only collects descriptors here so the
// single unpaired (and optional paired) `projection_gemm` body is expanded
// once after `PROJECTION_EACH_SEGMENT` (#469, #473, #716).
#define PROJECTION_SEGMENT_GEMM(s)                                                                      \
    if (!_psgm_done) {                                                                                  \
        const uint _psgm_per = PROJECTION_PAIRED##s ? _psgm_tn / 2u : _psgm_tn;                         \
        const uint _psgm_tiles = (uint(PROJECTION_N##s) + _psgm_per - 1u) / _psgm_per;                  \
        if (_psgm_tile < _psgm_tiles) {                                                                 \
            if (PROJECTION_ZEROED(s)) {                                                                 \
                projection_zero_tile(PROJECTION_OUTPUT##s, _psgm_m, uint(PROJECTION_N##s),              \
                    gl_WorkGroupID.y * _psgm_tm, _psgm_tm, _psgm_tile * _psgm_per, _psgm_per);          \
            } else if (PROJECTION_PAIRED##s) {                                                          \
                _psgm_paired = true;                                                                    \
                _psgm_kind = PROJECTION_KIND##s;                                                        \
                _psgm_partner_kind = PROJECTION_PARTNER_KIND##s;                                        \
                _psgm_w = PROJECTION_WEIGHT##s;                                                         \
                _psgm_partner = PROJECTION_PARTNER##s;                                                  \
                _psgm_out = PROJECTION_OUTPUT##s;                                                       \
                _psgm_rows = uint(PROJECTION_N##s);                                                     \
                _psgm_x = PROJECTION_SEGMENT_ROWS(s);                                                   \
            } else {                                                                                    \
                _psgm_found = true;                                                                     \
                _psgm_kind = PROJECTION_KIND##s;                                                        \
                _psgm_w = PROJECTION_WEIGHT##s;                                                         \
                _psgm_out = PROJECTION_OUTPUT##s;                                                       \
                _psgm_rows = uint(PROJECTION_N##s);                                                     \
                _psgm_x = PROJECTION_SEGMENT_ROWS(s);                                                   \
            }                                                                                           \
            _psgm_done = true;                                                                          \
        } else {                                                                                        \
            _psgm_tile -= _psgm_tiles;                                                                  \
        }                                                                                               \
    }

#if PROJECTION_ANY_UNPAIRED
#define PROJECTION_SEG_GEMM_RUN_UNPAIRED()                                                              \
    if (_psgm_found)                                                                                    \
        projection_gemm(_psgm_kind, _psgm_x, _psgm_out, _psgm_w, _psgm_m, _psgm_rows,                   \
            PROJECTION_K, gl_WorkGroupID.y, _psgm_tile, 0xffffffffu);
#else
#define PROJECTION_SEG_GEMM_RUN_UNPAIRED()
#endif

#if PROJECTION_ANY_PAIRED
#define PROJECTION_SEG_GEMM_RUN_PAIRED()                                                                \
    if (_psgm_paired)                                                                                   \
        projection_gemm_paired(_psgm_kind, _psgm_partner_kind, _psgm_x, _psgm_out, _psgm_w,             \
            _psgm_partner, _psgm_m, _psgm_rows, PROJECTION_K, gl_WorkGroupID.y, _psgm_tile,             \
            0xffffffffu);
#else
#define PROJECTION_SEG_GEMM_RUN_PAIRED()
#endif

#define projection_segmented_gemm()                                                                     \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _psgm_tm = SEISMIC_TUNE_TILE_M, _psgm_tn = SEISMIC_TUNE_TILE_N;                      \
        const uint _psgm_m = PROJECTION_M;                                                              \
        projection_prologue _psgm_x = projected_rows(0u);                                               \
        uint _psgm_tile = gl_WorkGroupID.x;                                                             \
        bool _psgm_done = false;                                                                        \
        bool _psgm_found = false;                                                                       \
        bool _psgm_paired = false;                                                                      \
        int _psgm_kind = PROJECTION_KIND0, _psgm_partner_kind = PROJECTION_KIND0;                       \
        projection_weights _psgm_w, _psgm_partner;                                                      \
        projection_epilogue _psgm_out;                                                                  \
        uint _psgm_rows = 0u;                                                                           \
        PROJECTION_EACH_SEGMENT(PROJECTION_SEGMENT_GEMM)                                                \
        PROJECTION_SEG_GEMM_RUN_UNPAIRED()                                                              \
        PROJECTION_SEG_GEMM_RUN_PAIRED()                                                                \
    } while (false)

// Parts (PROJECTION_PARTS): K is PROJECTION_PARTS parts of PROJECTION_K /
// PROJECTION_PARTS columns, each part's rows of their own (its own norm
// group), and the GEMV splits K by part: workgroup `tile` serves part tile /
// tiles over its row tile tile % tiles of the segments (`tiles` a part's),
// into F32 partials (output n of row m from part p at PROJECTION_PARTIALS[(m
// * PARTS + p) * outputs + n], `outputs` the segments' rows in order), which
// the combine launch adds in part order through the segments' epilogues. The
// segments are unpaired. The entry defines PROJECTION_PARTS,
// PROJECTION_PARTIALS and the functions
//   projected_part(p)           part p's rows as the GEMV forms its operands;
//   projected_part_first(p, x)  what part p's first workgroup runs after its
//                               GEMV (publishing what its prologue publishes).
#ifdef PROJECTION_PARTS
#define PROJECTION_ADD_ROWS(s) + uint(PROJECTION_N##s)
#define PROJECTION_ADD_TILES(s) + (uint(PROJECTION_N##s) + _ppgv_per - 1u) / _ppgv_per

#define PROJECTION_PART_GEMV(s)                                                                         \
    if (!_ppgv_found) {                                                                                 \
        const uint _ppgv_stiles = (uint(PROJECTION_N##s) + _ppgv_per - 1u) / _ppgv_per;                 \
        if (_ppgv_tile < _ppgv_stiles) {                                                                \
            _ppgv_found = true;                                                                         \
            _ppgv_kind = PROJECTION_KIND##s;                                                            \
            _ppgv_w = PROJECTION_WEIGHT##s;                                                             \
            _ppgv_w.packet_first = _ppgv_part * (_ppgv_width / 32u);                                    \
            _ppgv_out = projection_store(out_over_scratch(ELEMENT_F32, PROJECTION_PARTIALS), _ppgv_row, \
                1ul, _ppgv_column + _ppgv_first);                                                       \
            _ppgv_rows = uint(PROJECTION_N##s);                                                         \
        } else {                                                                                        \
            _ppgv_tile -= _ppgv_stiles;                                                                 \
            _ppgv_first += uint(PROJECTION_N##s);                                                       \
        }                                                                                               \
    }

#define projection_parts_gemv(MAXM_ARG)                                                                 \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _ppgv_per = projection_gemv_rows(SEISMIC_TUNE_SIMDGROUPS, SEISMIC_TUNE_ROWS,         \
            SEISMIC_TUNE_LANES);                                                                        \
        const uint _ppgv_m = PROJECTION_M, _ppgv_parts = uint(PROJECTION_PARTS);                        \
        const uint _ppgv_width = PROJECTION_K / _ppgv_parts;                                            \
        const uint _ppgv_outputs = 0u PROJECTION_EACH_SEGMENT(PROJECTION_ADD_ROWS);                     \
        const uint _ppgv_tiles = 0u PROJECTION_EACH_SEGMENT(PROJECTION_ADD_TILES);                      \
        const uint _ppgv_part = gl_WorkGroupID.x / _ppgv_tiles, _ppgv_local = gl_WorkGroupID.x % _ppgv_tiles;\
        const projection_prologue _ppgv_x = projected_part(_ppgv_part);                                 \
        const uint64_t _ppgv_row = uint64_t(_ppgv_parts) * _ppgv_outputs;                               \
        const uint64_t _ppgv_column = uint64_t(_ppgv_part) * _ppgv_outputs;                             \
        uint _ppgv_tile = _ppgv_local, _ppgv_first = 0u;                                                \
        bool _ppgv_found = false;                                                                       \
        int _ppgv_kind = PROJECTION_KIND0;                                                              \
        projection_weights _ppgv_w;                                                                     \
        projection_epilogue _ppgv_out;                                                                  \
        uint _ppgv_rows = 0u;                                                                           \
        PROJECTION_EACH_SEGMENT(PROJECTION_PART_GEMV)                                                   \
        if (_ppgv_found)                                                                                \
            projection_gemv(_ppgv_kind, _ppgv_kind, false, SEISMIC_TUNE_ROWS, SEISMIC_TUNE_LANES,       \
                (MAXM_ARG), SEISMIC_TUNE_STAGE == 1, SEISMIC_TUNE_DECODE == 1, PROJECTION_NORM,         \
                _ppgv_x, _ppgv_out, _ppgv_w, _ppgv_w, _ppgv_m, _ppgv_rows, _ppgv_width, _ppgv_tile);    \
        if (_ppgv_local == 0u)                                                                          \
            projected_part_first(_ppgv_part, _ppgv_x);                                                  \
    } while (false)

#define PROJECTION_PART_PUT(s)                                                                          \
    if (!found) {                                                                                       \
        if (n < uint(PROJECTION_N##s)) {                                                                \
            projection_put(PROJECTION_OUTPUT##s, m, n, sum);                                            \
            found = true;                                                                               \
        } else {                                                                                        \
            n -= uint(PROJECTION_N##s);                                                                 \
        }                                                                                               \
    }

// Output n of row m: its parts added in part order, through the epilogue of
// its segment.
void projection_parts_combine() {
    const uint outputs = 0u PROJECTION_EACH_SEGMENT(PROJECTION_ADD_ROWS);
    const uint parts = uint(PROJECTION_PARTS);
    const uint item = gl_GlobalInvocationID.x;
    if (item >= PROJECTION_M * outputs)
        return;
    const uint m = item / outputs;
    uint n = item % outputs;
    float sum = 0.0;
    for (uint p = 0u; p < parts; ++p)
        sum += element_f32_at(PROJECTION_PARTIALS + (uint64_t(m * parts + p) * outputs + n) * 4ul);
    bool found = false;
    PROJECTION_EACH_SEGMENT(PROJECTION_PART_PUT)
}
#endif
#endif
