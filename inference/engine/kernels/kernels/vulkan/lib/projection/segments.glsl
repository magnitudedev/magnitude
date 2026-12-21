// Shared segment macros and zero-tile helper for Vulkan segmented projections.
#ifndef PROJECTION_ZEROED
#define PROJECTION_ZEROED(s) false
#endif
#ifndef PROJECTION_KIND0
#define PROJECTION_KIND0 PACKETS_W0
#endif
#ifndef PROJECTION_KIND1
#define PROJECTION_KIND1 PACKETS_W1
#endif
#ifndef PROJECTION_KIND2
#define PROJECTION_KIND2 PACKETS_W2
#endif
#ifndef PROJECTION_KIND3
#define PROJECTION_KIND3 PACKETS_W3
#endif
#ifndef PROJECTION_KIND4
#define PROJECTION_KIND4 PACKETS_W4
#endif
#ifndef PROJECTION_KIND5
#define PROJECTION_KIND5 PACKETS_W5
#endif
#ifndef PROJECTION_KIND6
#define PROJECTION_KIND6 PACKETS_W6
#endif
#ifndef PROJECTION_KIND7
#define PROJECTION_KIND7 PACKETS_W7
#endif
#define PROJECTION_PAIRED0 (SEISMIC_SEGMENT_WEIGHTS_0 == 2)
#if SEISMIC_SEGMENT_WEIGHTS_0 == 2 && !defined(PROJECTION_PARTNER0)
#error "segment 0 serves a pair: its entry names the partner (PROJECTION_PARTNER0)"
#elif SEISMIC_SEGMENT_WEIGHTS_0 != 2 && defined(PROJECTION_PARTNER0)
#error "segment 0 serves one weight: its entry names no partner"
#endif
#ifndef PROJECTION_PARTNER0
#define PROJECTION_PARTNER0 PROJECTION_WEIGHT0
#define PROJECTION_PARTNER_KIND0 PROJECTION_KIND0
#endif
#define PROJECTION_PAIRED1 (SEISMIC_SEGMENT_WEIGHTS_1 == 2)
#if SEISMIC_SEGMENT_WEIGHTS_1 == 2 && !defined(PROJECTION_PARTNER1)
#error "segment 1 serves a pair: its entry names the partner (PROJECTION_PARTNER1)"
#elif SEISMIC_SEGMENT_WEIGHTS_1 != 2 && defined(PROJECTION_PARTNER1)
#error "segment 1 serves one weight: its entry names no partner"
#endif
#ifndef PROJECTION_PARTNER1
#define PROJECTION_PARTNER1 PROJECTION_WEIGHT1
#define PROJECTION_PARTNER_KIND1 PROJECTION_KIND1
#endif
#define PROJECTION_PAIRED2 (SEISMIC_SEGMENT_WEIGHTS_2 == 2)
#if SEISMIC_SEGMENT_WEIGHTS_2 == 2 && !defined(PROJECTION_PARTNER2)
#error "segment 2 serves a pair: its entry names the partner (PROJECTION_PARTNER2)"
#elif SEISMIC_SEGMENT_WEIGHTS_2 != 2 && defined(PROJECTION_PARTNER2)
#error "segment 2 serves one weight: its entry names no partner"
#endif
#ifndef PROJECTION_PARTNER2
#define PROJECTION_PARTNER2 PROJECTION_WEIGHT2
#define PROJECTION_PARTNER_KIND2 PROJECTION_KIND2
#endif
#define PROJECTION_PAIRED3 (SEISMIC_SEGMENT_WEIGHTS_3 == 2)
#if SEISMIC_SEGMENT_WEIGHTS_3 == 2 && !defined(PROJECTION_PARTNER3)
#error "segment 3 serves a pair: its entry names the partner (PROJECTION_PARTNER3)"
#elif SEISMIC_SEGMENT_WEIGHTS_3 != 2 && defined(PROJECTION_PARTNER3)
#error "segment 3 serves one weight: its entry names no partner"
#endif
#ifndef PROJECTION_PARTNER3
#define PROJECTION_PARTNER3 PROJECTION_WEIGHT3
#define PROJECTION_PARTNER_KIND3 PROJECTION_KIND3
#endif
#define PROJECTION_PAIRED4 (SEISMIC_SEGMENT_WEIGHTS_4 == 2)
#if SEISMIC_SEGMENT_WEIGHTS_4 == 2 && !defined(PROJECTION_PARTNER4)
#error "segment 4 serves a pair: its entry names the partner (PROJECTION_PARTNER4)"
#elif SEISMIC_SEGMENT_WEIGHTS_4 != 2 && defined(PROJECTION_PARTNER4)
#error "segment 4 serves one weight: its entry names no partner"
#endif
#ifndef PROJECTION_PARTNER4
#define PROJECTION_PARTNER4 PROJECTION_WEIGHT4
#define PROJECTION_PARTNER_KIND4 PROJECTION_KIND4
#endif
#define PROJECTION_PAIRED5 (SEISMIC_SEGMENT_WEIGHTS_5 == 2)
#if SEISMIC_SEGMENT_WEIGHTS_5 == 2 && !defined(PROJECTION_PARTNER5)
#error "segment 5 serves a pair: its entry names the partner (PROJECTION_PARTNER5)"
#elif SEISMIC_SEGMENT_WEIGHTS_5 != 2 && defined(PROJECTION_PARTNER5)
#error "segment 5 serves one weight: its entry names no partner"
#endif
#ifndef PROJECTION_PARTNER5
#define PROJECTION_PARTNER5 PROJECTION_WEIGHT5
#define PROJECTION_PARTNER_KIND5 PROJECTION_KIND5
#endif
#define PROJECTION_PAIRED6 (SEISMIC_SEGMENT_WEIGHTS_6 == 2)
#if SEISMIC_SEGMENT_WEIGHTS_6 == 2 && !defined(PROJECTION_PARTNER6)
#error "segment 6 serves a pair: its entry names the partner (PROJECTION_PARTNER6)"
#elif SEISMIC_SEGMENT_WEIGHTS_6 != 2 && defined(PROJECTION_PARTNER6)
#error "segment 6 serves one weight: its entry names no partner"
#endif
#ifndef PROJECTION_PARTNER6
#define PROJECTION_PARTNER6 PROJECTION_WEIGHT6
#define PROJECTION_PARTNER_KIND6 PROJECTION_KIND6
#endif
#define PROJECTION_PAIRED7 (SEISMIC_SEGMENT_WEIGHTS_7 == 2)
#if SEISMIC_SEGMENT_WEIGHTS_7 == 2 && !defined(PROJECTION_PARTNER7)
#error "segment 7 serves a pair: its entry names the partner (PROJECTION_PARTNER7)"
#elif SEISMIC_SEGMENT_WEIGHTS_7 != 2 && defined(PROJECTION_PARTNER7)
#error "segment 7 serves one weight: its entry names no partner"
#endif
#ifndef PROJECTION_PARTNER7
#define PROJECTION_PARTNER7 PROJECTION_WEIGHT7
#define PROJECTION_PARTNER_KIND7 PROJECTION_KIND7
#endif

// X(s) for every segment s, in order.
#define PROJECTION_EACH_1(X) X(0)
#define PROJECTION_EACH_2(X) PROJECTION_EACH_1(X) X(1)
#define PROJECTION_EACH_3(X) PROJECTION_EACH_2(X) X(2)
#define PROJECTION_EACH_4(X) PROJECTION_EACH_3(X) X(3)
#define PROJECTION_EACH_5(X) PROJECTION_EACH_4(X) X(4)
#define PROJECTION_EACH_6(X) PROJECTION_EACH_5(X) X(5)
#define PROJECTION_EACH_7(X) PROJECTION_EACH_6(X) X(6)
#define PROJECTION_EACH_8(X) PROJECTION_EACH_7(X) X(7)
#define PROJECTION_EACH_OF(COUNT, X) PROJECTION_EACH_##COUNT(X)
#define PROJECTION_EACH_EXPANDED(COUNT, X) PROJECTION_EACH_OF(COUNT, X)
#define PROJECTION_EACH_SEGMENT(X) PROJECTION_EACH_EXPANDED(SEISMIC_PROJECTION_SEGMENTS, X)

#define PROJECTION_ANY_PAIRED ( \
    (SEISMIC_PROJECTION_SEGMENTS > 0 && SEISMIC_SEGMENT_WEIGHTS_0 == 2) || \
    (SEISMIC_PROJECTION_SEGMENTS > 1 && SEISMIC_SEGMENT_WEIGHTS_1 == 2) || \
    (SEISMIC_PROJECTION_SEGMENTS > 2 && SEISMIC_SEGMENT_WEIGHTS_2 == 2) || \
    (SEISMIC_PROJECTION_SEGMENTS > 3 && SEISMIC_SEGMENT_WEIGHTS_3 == 2) || \
    (SEISMIC_PROJECTION_SEGMENTS > 4 && SEISMIC_SEGMENT_WEIGHTS_4 == 2) || \
    (SEISMIC_PROJECTION_SEGMENTS > 5 && SEISMIC_SEGMENT_WEIGHTS_5 == 2) || \
    (SEISMIC_PROJECTION_SEGMENTS > 6 && SEISMIC_SEGMENT_WEIGHTS_6 == 2) || \
    (SEISMIC_PROJECTION_SEGMENTS > 7 && SEISMIC_SEGMENT_WEIGHTS_7 == 2))

// Zeros into `out_`'s rows row_start .. row_start + row_count and columns
// column_start .. column_start + column_count, within its rows x columns.
// Steered by a workgroup-uniform `base` so segmented entries (e.g.
// `attention_project_gemv*`) whose post-merge path invokes subgroup shuffles
// never see a lane-varying loop before `OpGroupNonUniformShuffleXor`.
void projection_zero_tile(projection_epilogue out_, uint rows, uint columns, uint row_start, uint row_count,
    uint column_start, uint column_count) {
    const uint total = row_count * column_count;
    for (uint base = 0u; base < total; base += gl_WorkGroupSize.x) {
        const uint item = base + gl_LocalInvocationIndex;
        if (item < total) {
            const uint row = row_start + item / column_count;
            const uint column = column_start + item % column_count;
            if (row < rows && column < columns)
                projection_put(out_, row, column, 0.0);
        }
    }
}
