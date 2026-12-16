// Reference-ordered bodies of the `dense` projection for Vulkan (`dense.seismic`
// with `ordered (..)`), reading only the tuning parameters ordered entries
// declare (`SEISMIC_TUNE_SIMDGROUPS`, with `rows` and `lanes` passed by mixed
// segmented entries).

#if defined(SEISMIC_TUNE_DP4A) && SEISMIC_TUNE_DP4A != 0
#error "ordered projection does not support DP4A"
#endif
#ifndef PROJECTION_G
#define PROJECTION_G 1
#endif
#define PROJECTION_GROUP(z) (PROJECTION_G == 1 ? 0u : uint(z))

#ifndef PROJECTION_ORDERED_PUBLISH
#define PROJECTION_ORDERED_PUBLISH false
#endif
#ifndef PROJECTION_ORDERED_PUB_OUT
#define PROJECTION_ORDERED_PUB_OUT out_over_scratch(ELEMENT_F16, 0ul)
#define PROJECTION_ORDERED_PUB_S0 0ul
#define PROJECTION_ORDERED_PUB_S1 1ul
#endif
#ifndef PROJECTION_ORDERED_FIRST_TILE
#define PROJECTION_ORDERED_FIRST_TILE()
#endif

#ifdef PROJECTION_SINGLE
#define projection_single_ordered_gemv()                                                                \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _psog_g = PROJECTION_GROUP(gl_WorkGroupID.z);                                        \
        projection_ordered_gemv(PACKETS_W0, PROJECTION_ORDERED_PUBLISH, uint(SEISMIC_CONST_VERIFY_ROWS),\
            projected_input(_psog_g), projected_output(_psog_g), projected_weight(_psog_g),             \
            PROJECTION_ORDERED_PUB_OUT, PROJECTION_ORDERED_PUB_S0, PROJECTION_ORDERED_PUB_S1,           \
            gl_WorkGroupID.x == 0u, PROJECTION_M, PROJECTION_N, PROJECTION_K, gl_WorkGroupID.x);        \
        if (gl_WorkGroupID.x == 0u) {                                                                   \
            PROJECTION_ORDERED_FIRST_TILE()                                                             \
        }                                                                                               \
    } while (false)

#define projection_single_ordered_gemm()                                                                \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _psom_g = PROJECTION_GROUP(gl_WorkGroupID.z);                                        \
        projection_ordered_gemm(PACKETS_W0, projected_rows(_psom_g), projected_output(_psom_g),         \
            projected_weight(_psom_g), PROJECTION_M, PROJECTION_N, PROJECTION_K,                        \
            gl_WorkGroupID.y, gl_WorkGroupID.x);                                                        \
    } while (false)
#endif

#if SEISMIC_PROJECTION_SEGMENTS
#include "segments.glsl"

#ifndef PROJECTION_SEGMENT_INPUT
#define PROJECTION_SEGMENT_INPUT(s) projected_input(0u)
#endif

#define PROJECTION_ORDERED_SEG_GEMV_ALL_STEP(s)                                                         \
    if (!_posga_done) {                                                                                 \
        const uint _posga_tiles = (uint(PROJECTION_N##s) + _posga_ord_per - 1u) / _posga_ord_per;       \
        if (_posga_tile < _posga_tiles) {                                                               \
            if (PROJECTION_ZEROED(s)) {                                                                 \
                projection_zero_tile(PROJECTION_OUTPUT##s, _posga_m, uint(PROJECTION_N##s), 0u,         \
                    _posga_m, _posga_tile * _posga_ord_per, _posga_ord_per);                            \
            } else {                                                                                    \
                _posga_found = true;                                                                    \
                _posga_kind = PROJECTION_KIND##s;                                                       \
                _posga_in = PROJECTION_SEGMENT_INPUT(s);                                                \
                _posga_out = PROJECTION_OUTPUT##s;                                                      \
                _posga_w = PROJECTION_WEIGHT##s;                                                        \
                _posga_rows = uint(PROJECTION_N##s);                                                    \
            }                                                                                           \
            _posga_done = true;                                                                         \
        } else {                                                                                        \
            _posga_tile -= _posga_tiles;                                                                \
        }                                                                                               \
    }

#define projection_segmented_ordered_gemv_all()                                                         \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _posga_ord_per = 4u * SEISMIC_TUNE_SIMDGROUPS;                                       \
        const uint _posga_m = PROJECTION_M;                                                             \
        uint _posga_tile = gl_WorkGroupID.x;                                                            \
        bool _posga_done = false;                                                                       \
        bool _posga_found = false;                                                                      \
        int _posga_kind = PROJECTION_KIND0;                                                             \
        projection_prologue _posga_in;                                                                  \
        projection_epilogue _posga_out;                                                                 \
        projection_weights _posga_w;                                                                    \
        uint _posga_rows = 0u;                                                                          \
        PROJECTION_EACH_SEGMENT(PROJECTION_ORDERED_SEG_GEMV_ALL_STEP)                                   \
        if (_posga_found) {                                                                             \
            projection_ordered_gemv(_posga_kind, PROJECTION_ORDERED_PUBLISH,                            \
                uint(SEISMIC_CONST_VERIFY_ROWS), _posga_in, _posga_out, _posga_w,                       \
                PROJECTION_ORDERED_PUB_OUT, PROJECTION_ORDERED_PUB_S0, PROJECTION_ORDERED_PUB_S1,       \
                gl_WorkGroupID.x == 0u, _posga_m, _posga_rows, PROJECTION_K, _posga_tile);              \
        }                                                                                               \
        if (_posga_done && gl_WorkGroupID.x == 0u) {                                                    \
            PROJECTION_ORDERED_FIRST_TILE()                                                             \
        }                                                                                               \
    } while (false)

#if PROJECTION_ANY_ORDERED
#define PROJECTION_ORDERED_SEG_SET_ORD(s)                                                               \
            } else if (SEISMIC_SEGMENT_ORDERED_##s != 0) {                                              \
                _posgm_ord_found = true;                                                                \
                _posgm_kind = PROJECTION_KIND##s;                                                       \
                _posgm_in = PROJECTION_SEGMENT_INPUT(s);                                                \
                _posgm_out = PROJECTION_OUTPUT##s;                                                      \
                _posgm_w = PROJECTION_WEIGHT##s;                                                        \
                _posgm_rows = uint(PROJECTION_N##s);
#else
#define PROJECTION_ORDERED_SEG_SET_ORD(s)
#endif

#if PROJECTION_ANY_UNORD_PAIRED
#if SEISMIC_PROJECTION_SEGMENTS > 0 && SEISMIC_SEGMENT_ORDERED_0 == 0 && SEISMIC_SEGMENT_WEIGHTS_0 == 2
#define PROJECTION_ORD_P0 1
#else
#define PROJECTION_ORD_P0 0
#endif
#if SEISMIC_PROJECTION_SEGMENTS > 1 && SEISMIC_SEGMENT_ORDERED_1 == 0 && SEISMIC_SEGMENT_WEIGHTS_1 == 2
#define PROJECTION_ORD_P1 1
#else
#define PROJECTION_ORD_P1 0
#endif
#if SEISMIC_PROJECTION_SEGMENTS > 2 && SEISMIC_SEGMENT_ORDERED_2 == 0 && SEISMIC_SEGMENT_WEIGHTS_2 == 2
#define PROJECTION_ORD_P2 1
#else
#define PROJECTION_ORD_P2 0
#endif
#if SEISMIC_PROJECTION_SEGMENTS > 3 && SEISMIC_SEGMENT_ORDERED_3 == 0 && SEISMIC_SEGMENT_WEIGHTS_3 == 2
#define PROJECTION_ORD_P3 1
#else
#define PROJECTION_ORD_P3 0
#endif
#define PROJECTION_ORDERED_PAIRED_COUNT (PROJECTION_ORD_P0 + PROJECTION_ORD_P1 + PROJECTION_ORD_P2 + PROJECTION_ORD_P3)
#if PROJECTION_ORD_P0
#define PROJECTION_ORDERED_FIRST_PAIRED_KIND PROJECTION_KIND0
#define PROJECTION_ORDERED_FIRST_PARTNER_KIND PROJECTION_PARTNER_KIND0
#elif PROJECTION_ORD_P1
#define PROJECTION_ORDERED_FIRST_PAIRED_KIND PROJECTION_KIND1
#define PROJECTION_ORDERED_FIRST_PARTNER_KIND PROJECTION_PARTNER_KIND1
#elif PROJECTION_ORD_P2
#define PROJECTION_ORDERED_FIRST_PAIRED_KIND PROJECTION_KIND2
#define PROJECTION_ORDERED_FIRST_PARTNER_KIND PROJECTION_PARTNER_KIND2
#elif PROJECTION_ORD_P3
#define PROJECTION_ORDERED_FIRST_PAIRED_KIND PROJECTION_KIND3
#define PROJECTION_ORDERED_FIRST_PARTNER_KIND PROJECTION_PARTNER_KIND3
#else
#define PROJECTION_ORDERED_FIRST_PAIRED_KIND PROJECTION_KIND0
#define PROJECTION_ORDERED_FIRST_PARTNER_KIND PROJECTION_KIND0
#endif
#if PROJECTION_ORDERED_PAIRED_COUNT == 1
#define PROJECTION_ORDERED_SEG_SET_PAIRED(s)                                                            \
            } else if (PROJECTION_PAIRED##s) {                                                          \
                _posgm_unord_paired = true;                                                             \
                _posgm_in = PROJECTION_SEGMENT_INPUT(s);                                                \
                _posgm_out = PROJECTION_OUTPUT##s;                                                      \
                _posgm_w = PROJECTION_WEIGHT##s;                                                        \
                _posgm_partner = PROJECTION_PARTNER##s;                                                 \
                _posgm_rows = uint(PROJECTION_N##s);
#else
#define PROJECTION_ORDERED_SEG_SET_PAIRED(s)                                                            \
            } else if (PROJECTION_PAIRED##s) {                                                          \
                _posgm_unord_paired = true;                                                             \
                _posgm_paired_kind = PROJECTION_KIND##s;                                                \
                _posgm_partner_kind = PROJECTION_PARTNER_KIND##s;                                       \
                _posgm_in = PROJECTION_SEGMENT_INPUT(s);                                                \
                _posgm_out = PROJECTION_OUTPUT##s;                                                      \
                _posgm_w = PROJECTION_WEIGHT##s;                                                        \
                _posgm_partner = PROJECTION_PARTNER##s;                                                 \
                _posgm_rows = uint(PROJECTION_N##s);
#endif
#else
#define PROJECTION_ORDERED_SEG_SET_PAIRED(s)
#endif

#if PROJECTION_ANY_UNORD_UNPAIRED
#define PROJECTION_ORDERED_SEG_SET_UNORD(s)                                                             \
            } else {                                                                                    \
                _posgm_unord_found = true;                                                              \
                _posgm_unord_kind = PROJECTION_KIND##s;                                                 \
                _posgm_in = PROJECTION_SEGMENT_INPUT(s);                                                \
                _posgm_out = PROJECTION_OUTPUT##s;                                                      \
                _posgm_w = PROJECTION_WEIGHT##s;                                                        \
                _posgm_rows = uint(PROJECTION_N##s);
#else
#define PROJECTION_ORDERED_SEG_SET_UNORD(s)
#endif

#define PROJECTION_ORDERED_SEG_GEMV_MIXED_STEP(s)                                                       \
    if (!_posgm_done) {                                                                                 \
        const uint _posgm_per_s = SEISMIC_SEGMENT_ORDERED_##s != 0 ? _posgm_ord_per : _posgm_unord_per; \
        const uint _posgm_tiles = (uint(PROJECTION_N##s) + _posgm_per_s - 1u) / _posgm_per_s;           \
        if (_posgm_tile < _posgm_tiles) {                                                               \
            if (PROJECTION_ZEROED(s)) {                                                                 \
                projection_zero_tile(PROJECTION_OUTPUT##s, _posgm_m, uint(PROJECTION_N##s), 0u,         \
                    _posgm_m, _posgm_tile * _posgm_per_s, _posgm_per_s);                                \
            PROJECTION_ORDERED_SEG_SET_ORD(s)                                                           \
            PROJECTION_ORDERED_SEG_SET_PAIRED(s)                                                        \
            PROJECTION_ORDERED_SEG_SET_UNORD(s)                                                         \
            }                                                                                           \
            _posgm_done = true;                                                                         \
        } else {                                                                                        \
            _posgm_tile -= _posgm_tiles;                                                                \
        }                                                                                               \
    }

#define PROJECTION_ORDERED_SEG_RUN_UNORD(KIND_EXPR, PARTNER_EXPR, PAIRED_LIT, MAXM_ARG, ROWS_ARG, LANES_ARG) \
    for (uint _posgm_rb = 0u; _posgm_rb < _posgm_m; _posgm_rb += (MAXM_ARG)) {                          \
        const uint _posgm_sm = min((MAXM_ARG), _posgm_m - _posgm_rb);                                   \
        projection_prologue _posgm_si = _posgm_in;                                                      \
        projection_epilogue _posgm_so = _posgm_out;                                                     \
        if (_posgm_rb != 0u) {                                                                          \
            _posgm_si.x = stored_offset(_posgm_si.x, uint64_t(_posgm_rb) * _posgm_si.x0);               \
            _posgm_so.y = out_offset(_posgm_so.y, uint64_t(_posgm_rb) * _posgm_so.y0);                  \
            _posgm_so.y_f32 = out_offset(_posgm_so.y_f32, uint64_t(_posgm_rb) * _posgm_so.y0);          \
        }                                                                                               \
        projection_gemv((KIND_EXPR), (PARTNER_EXPR), (PAIRED_LIT),                                      \
            (ROWS_ARG), (LANES_ARG), (MAXM_ARG), SEISMIC_TUNE_STAGE == 1,                               \
            SEISMIC_TUNE_DECODE == 1, PROJECTION_NORM, _posgm_si, _posgm_so,                            \
            _posgm_w, (PAIRED_LIT) ? _posgm_partner : _posgm_w, _posgm_sm, _posgm_rows,                 \
            PROJECTION_K, _posgm_tile);                                                                 \
        if (_posgm_rb + (MAXM_ARG) < _posgm_m)                                                          \
            barrier();                                                                                  \
    }

#if PROJECTION_ANY_ORDERED
#if SEISMIC_PROJECTION_SEGMENTS > 0 && SEISMIC_SEGMENT_ORDERED_0 != 0
#define PROJECTION_ORD_D0 (PACKETS_IS_DENSE(PROJECTION_KIND0))
#else
#define PROJECTION_ORD_D0 true
#endif
#if SEISMIC_PROJECTION_SEGMENTS > 1 && SEISMIC_SEGMENT_ORDERED_1 != 0
#define PROJECTION_ORD_D1 (PACKETS_IS_DENSE(PROJECTION_KIND1))
#else
#define PROJECTION_ORD_D1 true
#endif
#if SEISMIC_PROJECTION_SEGMENTS > 2 && SEISMIC_SEGMENT_ORDERED_2 != 0
#define PROJECTION_ORD_D2 (PACKETS_IS_DENSE(PROJECTION_KIND2))
#else
#define PROJECTION_ORD_D2 true
#endif
#if SEISMIC_PROJECTION_SEGMENTS > 3 && SEISMIC_SEGMENT_ORDERED_3 != 0
#define PROJECTION_ORD_D3 (PACKETS_IS_DENSE(PROJECTION_KIND3))
#else
#define PROJECTION_ORD_D3 true
#endif
#define PROJECTION_ORDERED_ALL_DENSE (PROJECTION_ORD_D0 && PROJECTION_ORD_D1 && PROJECTION_ORD_D2 && PROJECTION_ORD_D3)
#define PROJECTION_ORDERED_SEG_DECL_ORD() bool _posgm_ord_found = false;
#define PROJECTION_ORDERED_SEG_RUN_ORD(MAXM_ARG)                                                        \
        if (_posgm_ord_found) {                                                                         \
            if (!(PROJECTION_ORDERED_PUBLISH)) {                                                        \
                for (uint _posgm_rb = 0u; _posgm_rb < _posgm_m; _posgm_rb += (MAXM_ARG)) {              \
                    const uint _posgm_sm = min((MAXM_ARG), _posgm_m - _posgm_rb);                       \
                    projection_prologue _posgm_si = _posgm_in;                                          \
                    projection_epilogue _posgm_so = _posgm_out;                                         \
                    if (_posgm_rb != 0u) {                                                              \
                        _posgm_si.x = stored_offset(_posgm_si.x, uint64_t(_posgm_rb) * _posgm_si.x0);   \
                        _posgm_so.y = out_offset(_posgm_so.y, uint64_t(_posgm_rb) * _posgm_so.y0);      \
                        _posgm_so.y_f32 = out_offset(_posgm_so.y_f32, uint64_t(_posgm_rb) * _posgm_so.y0); \
                    }                                                                                   \
                    projection_ordered_gemv_ex(_posgm_kind, false, (MAXM_ARG),                          \
                        PROJECTION_ORDERED_ALL_DENSE, _posgm_si, _posgm_so, _posgm_w,                   \
                        PROJECTION_ORDERED_PUB_OUT, PROJECTION_ORDERED_PUB_S0, PROJECTION_ORDERED_PUB_S1,\
                        false, _posgm_sm, _posgm_rows, PROJECTION_K, _posgm_tile);                      \
                    if (_posgm_rb + (MAXM_ARG) < _posgm_m)                                              \
                        barrier();                                                                      \
                }                                                                                       \
            } else {                                                                                    \
                projection_ordered_gemv_ex(_posgm_kind, PROJECTION_ORDERED_PUBLISH,                     \
                    ((MAXM_ARG) == 8u ? uint(SEISMIC_CONST_VERIFY_ROWS) : (MAXM_ARG)),                  \
                    PROJECTION_ORDERED_ALL_DENSE, _posgm_in, _posgm_out, _posgm_w,                      \
                    PROJECTION_ORDERED_PUB_OUT, PROJECTION_ORDERED_PUB_S0, PROJECTION_ORDERED_PUB_S1,   \
                    gl_WorkGroupID.x == 0u, _posgm_m, _posgm_rows, PROJECTION_K, _posgm_tile);          \
            }                                                                                           \
        }
#else
#define PROJECTION_ORDERED_SEG_DECL_ORD()
#define PROJECTION_ORDERED_SEG_RUN_ORD(MAXM_ARG)
#endif

#if PROJECTION_ANY_UNORD_UNPAIRED
#define PROJECTION_ORDERED_SEG_DECL_UNORD()                                                             \
        bool _posgm_unord_found = false;                                                                \
        int _posgm_unord_kind = PROJECTION_KIND0;
#define PROJECTION_ORDERED_SEG_RUN_UNORD_UNPAIRED(MAXM_ARG, ROWS_ARG, LANES_ARG)                        \
        if (_posgm_unord_found) {                                                                       \
            PROJECTION_ORDERED_SEG_RUN_UNORD(_posgm_unord_kind, _posgm_unord_kind, false, MAXM_ARG, ROWS_ARG, LANES_ARG) \
        }
#else
#define PROJECTION_ORDERED_SEG_DECL_UNORD()
#define PROJECTION_ORDERED_SEG_RUN_UNORD_UNPAIRED(MAXM_ARG, ROWS_ARG, LANES_ARG)
#endif

#if PROJECTION_ANY_UNORD_PAIRED
#if PROJECTION_ORDERED_PAIRED_COUNT == 1
#define PROJECTION_ORDERED_SEG_DECL_PAIRED()                                                            \
        bool _posgm_unord_paired = false;                                                               \
        projection_weights _posgm_partner;
#define PROJECTION_ORDERED_SEG_RUN_PAIRED(MAXM_ARG, ROWS_ARG, LANES_ARG)                                \
        if (_posgm_unord_paired) { PROJECTION_ORDERED_SEG_RUN_UNORD(PROJECTION_ORDERED_FIRST_PAIRED_KIND, PROJECTION_ORDERED_FIRST_PARTNER_KIND, true, MAXM_ARG, ROWS_ARG, LANES_ARG) }
#else
#define PROJECTION_ORDERED_SEG_DECL_PAIRED()                                                            \
        bool _posgm_unord_paired = false;                                                               \
        int _posgm_paired_kind = PROJECTION_ORDERED_FIRST_PAIRED_KIND;                                  \
        int _posgm_partner_kind = PROJECTION_ORDERED_FIRST_PARTNER_KIND;                                \
        projection_weights _posgm_partner;
#define PROJECTION_ORDERED_SEG_RUN_PAIRED(MAXM_ARG, ROWS_ARG, LANES_ARG)                                \
        if (_posgm_unord_paired) { PROJECTION_ORDERED_SEG_RUN_UNORD(_posgm_paired_kind, _posgm_partner_kind, true, MAXM_ARG, ROWS_ARG, LANES_ARG) }
#endif
#else
#define PROJECTION_ORDERED_SEG_DECL_PAIRED()
#define PROJECTION_ORDERED_SEG_RUN_PAIRED(MAXM_ARG, ROWS_ARG, LANES_ARG)
#endif

#define projection_segmented_ordered_gemv_mixed(MAXM_ARG, ROWS_ARG, LANES_ARG)                          \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _posgm_ord_per = 4u * SEISMIC_TUNE_SIMDGROUPS;                                       \
        const uint _posgm_unord_per = projection_gemv_rows(SEISMIC_TUNE_SIMDGROUPS, (ROWS_ARG), (LANES_ARG));\
        const uint _posgm_m = PROJECTION_M;                                                             \
        uint _posgm_tile = gl_WorkGroupID.x;                                                            \
        bool _posgm_done = false;                                                                       \
        PROJECTION_ORDERED_SEG_DECL_ORD()                                                               \
        PROJECTION_ORDERED_SEG_DECL_UNORD()                                                             \
        PROJECTION_ORDERED_SEG_DECL_PAIRED()                                                            \
        int _posgm_kind = PROJECTION_KIND0;                                                             \
        projection_prologue _posgm_in;                                                                  \
        projection_epilogue _posgm_out;                                                                 \
        projection_weights _posgm_w;                                                                    \
        uint _posgm_rows = 0u;                                                                          \
        PROJECTION_EACH_SEGMENT(PROJECTION_ORDERED_SEG_GEMV_MIXED_STEP)                                 \
        PROJECTION_ORDERED_SEG_RUN_ORD(MAXM_ARG)                                                        \
        PROJECTION_ORDERED_SEG_RUN_UNORD_UNPAIRED(MAXM_ARG, ROWS_ARG, LANES_ARG)                        \
        PROJECTION_ORDERED_SEG_RUN_PAIRED(MAXM_ARG, ROWS_ARG, LANES_ARG)                                \
        if (_posgm_done && gl_WorkGroupID.x == 0u) {                                                    \
            PROJECTION_ORDERED_FIRST_TILE()                                                             \
        }                                                                                               \
    } while (false)

#define PROJECTION_ORDERED_SEG_GEMM_STEP(s)                                                             \
    if (!_posg_done) {                                                                                  \
        const uint _posg_tiles = (uint(PROJECTION_N##s) + 31u) / 32u;                                   \
        if (_posg_tile < _posg_tiles) {                                                                 \
            if (PROJECTION_ZEROED(s)) {                                                                 \
                projection_zero_tile(PROJECTION_OUTPUT##s, _posg_m, uint(PROJECTION_N##s),              \
                    gl_WorkGroupID.y * 64u, 64u, _posg_tile * 32u, 32u);                                \
            } else {                                                                                    \
                _posg_found = true;                                                                     \
                _posg_kind = PROJECTION_KIND##s;                                                        \
                _posg_w = PROJECTION_WEIGHT##s;                                                         \
                _posg_out = PROJECTION_OUTPUT##s;                                                       \
                _posg_rows = uint(PROJECTION_N##s);                                                     \
            }                                                                                           \
            _posg_done = true;                                                                          \
        } else {                                                                                        \
            _posg_tile -= _posg_tiles;                                                                  \
        }                                                                                               \
    }

#define projection_segmented_ordered_gemm()                                                             \
    do {                                                                                                \
        packets_stage_tables();                                                                         \
        const uint _posg_m = PROJECTION_M;                                                              \
        const projection_prologue _posg_x = projected_rows(0u);                                         \
        uint _posg_tile = gl_WorkGroupID.x;                                                             \
        bool _posg_done = false;                                                                        \
        bool _posg_found = false;                                                                       \
        int _posg_kind = PROJECTION_KIND0;                                                              \
        projection_weights _posg_w;                                                                     \
        projection_epilogue _posg_out;                                                                  \
        uint _posg_rows = 0u;                                                                           \
        PROJECTION_EACH_SEGMENT(PROJECTION_ORDERED_SEG_GEMM_STEP)                                       \
        if (_posg_found)                                                                                \
            projection_ordered_gemm(_posg_kind, _posg_x, _posg_out, _posg_w, _posg_m, _posg_rows,       \
                PROJECTION_K, gl_WorkGroupID.y, _posg_tile);                                            \
    } while (false)
#endif
