// The packed projection family (K1): y[m, n] = epilogue(sum_k x[m, k] * W[n, k])
// where x is produced by a prologue from the entry's inputs. The counterpart
// of `metal/lib/projection/projection.h` and `cuda/lib/projection/projection.cuh`, with the
// same vocabulary (organization spec §B3), prefixed `projection_` in GLSL.
//
// Row maps: AllRows (table 0) or SelectedRows (an `out_rows` i32 table).
//
// Prologues (`projection_prologue`, kind PROJECTION_{PLAIN,RMS,GROUPED})
// produce one activation value x[m, k], already rounded to the activation
// type A exactly as the entry's portable body publishes it:
//   Plain     x = A[row(m), k]
//   Rms       x = round_A(r[row(m), k] * inverse(m) * norm[k])
//   Grouped   x = A[order[m], k], zero for a padding row (order -1)
// In the GEMV row class (M <= 8) every workgroup computes its rows' norm
// inverses and applies the prologue while staging, so a decode projection is
// one launch. The GEMM class (M > 8) runs a pre-pass launch
// (`projection_stage`) that writes the whole prologue output in A to scratch,
// read by the GEMM as a Plain operand: no GEMM tile repeats the prologue.
// Over NVFP4 weights the rows enter as NVFP4 operands (`projection_operands`,
// the portable `operand_rows`): the GEMV forms them while staging, the stage
// launches form them into the scratch the GEMM reads.
//
// Epilogues (`projection_epilogue`, kind PROJECTION_{STORE,RESIDUAL,SILU_MUL})
// receive the F32 dot product:
//   Store<E>  y = round_E(acc) (logits are Store<f32>)
//   Residual  y = residual[row(m), n] + round_A(acc)                    (F32)
//   SiluMul   y = round_A(round_A(silu(round_A(gate))) * round_A(up))
//
// A segmented projection is one launch over several weight tensors (each
// with its own packet kind and destination). Every workgroup belongs to one
// segment; entries map their workgroup index to a segment and call the GEMV
// or GEMM body with that segment's weights and epilogue. A GEMM launch calls
// the GEMM body once, with the segment's kind as a workgroup-uniform value:
// only the weight staging branches on it, over the kinds the entry's slots
// bind, each a preprocessor group (<seismic/packets.glsl>). Instantiating the
// body once per segment instead defeats the NVIDIA proprietary compiler
// (580.159.03): a launch holding two or more GEMM bodies ran about 100x slower
// than the same tiles through one body.
//
// Row classes pick the launch:
// - GEMV (M <= 8): lane groups own weight rows, lanes own packets, and each
//   weight packet is decoded once and applied to every activation row with F32
//   FMAs. The activations are staged once per workgroup in the shared region
//   (A storage) with per-16-element sums for the factored biases.
// - GEMM (M > 8): TM x TN output tiles over subgroups of 32 x 32, stepping K
//   by 32. Activations are staged as f16 and weights decoded to f16 once per
//   tile. Under SEISMIC_HAS_MATRIX (cooperative-matrix devices) 16x16x16
//   multiplies accumulate in F32; otherwise every lane runs a 4 x 8 register
//   tile of F32 FMAs over the same staged operands. Small-N outputs may split
//   K.
//
// GLSL has no templates. Operands are structs whose kind fields are
// compile-time constants at every construction, and the bodies take their
// shape (rows per lane group, lanes, activation-row bound, tile) as constant
// arguments: the driver inlines each call and folds every kind switch and
// constant loop, which instantiates the body exactly as a template would.
//
// Shared region use (bytes; entries size `shared_bytes` from these):
//   GEMV   PROJECTION_GEMV_SQUARES_BYTES (row-norm partial squares), the
//          NVFP4 operand rows' global scales (PROJECTION_GEMV_GLOBALS_BYTES,
//          only when the weights take NVFP4 operands), then the staging:
//          min(8 * ceil_div(K, 32), 288) * 72, or, staged as F32,
//          min(8 * ceil_div(K, 32), 144) * 136
//   GEMM   (TM + TN) * 80 (the f16 A and B tiles, rows padded to 40)
//   stage pre-pass: 128 (one partial per subgroup)
//
// This file is independent of any entry ABI.
#include <seismic/packets.glsl>
#include <seismic/activation.glsl>
#include "../core/reduce.glsl"
#include "../core/functions.glsl"
#include "../core/matrix.glsl"
#include "../core/staging.glsl"

// The workgroup's invocations, which `SEISMIC_THREAD` (the prelude's) numbers
// 0 .. PROJECTION_THREADS - 1 for work that reaches a subgroup operation or
// memory read in lane order.
#define PROJECTION_THREADS (gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z)

#include "stage.glsl"
#include "join.glsl"


#define PROJECTION_STORE 0
#define PROJECTION_RESIDUAL 1
#define PROJECTION_SILU_MUL 2
#define PROJECTION_GLU 3
#define PROJECTION_ACTIVATED 4
#define PROJECTION_MUL 5
#define PROJECTION_ACTIVATED_MUL 6
#define PROJECTION_LOGITS 7
#define PROJECTION_SCATTER 8
#define PROJECTION_MIX_LOW 9
#define PROJECTION_MIX_INJECT 10
#define PROJECTION_MIX 11
#define PROJECTION_SCATTER_COMBED 12

// Further epilogues (the Metal and CUDA vocabulary):
//   Glu           y = round_A(round_A(act(round_A(gate))) * round_A(up))  (paired;
//                 `glu`, functions.seismic: clamped where the entry's LB
//                 states a limit, as `projection_put_pair` says)
//   Activated     y = round_A(act(round_A(acc)))                  (up-only, ReLU²)
//   Mul           y = gate * up                           (paired; F32, unrounded)
//   ActivatedMul  y = round_A(round_A(act(round_A(acc))) * external[m, n])
//   Logits        y = acc, or cap * tanh(acc / cap) when cap > 0              (F32)
// with `act` a FUNCTIONS_* code (`../core/functions.glsl`).
struct projection_epilogue {
    int kind;
    int act;            // Residual, Scatter*, SiluMul, Glu, Activated*: ELEMENT_* of A
    Out y;              // the result's owner handle
    Out y_f32;          // F32-result epilogues' owner handle (`y` when unsegmented)
    uint64_t y0;
    uint64_t y1;
    uint64_t column;    // Store: first destination column; Mix: the norm weights
    uint64_t residual;  // Residual: F32 residual rows; ActivatedMul: F32 multipliers; Mix: F32 streams
    uint64_t r0;
    uint64_t r1;
    uint64_t rows;      // Residual: row map of the residual (0: AllRows)
    int function;       // Glu, Activated, ActivatedMul: FUNCTIONS_* code; Mix: the norm's ELEMENT_*
    float cap;          // Logits: the softcap (0: none)
    float scale;        // a weight's second-level scale on the accumulator (paired: the gate stream's)
    float scale2;       // paired: the up stream's second-level scale
    uint64_t inject;    // Scatter: F32 inject rows [M, streams]; Mix: F32 inverses [M, streams]
    uint64_t inject0;
    uint streams;       // Scatter, Mix*: hyper-connection streams of `width` columns
    uint width;
    uint64_t outputs;   // the rows' outputs: 0, row m's at m y0; else row m's at the element offset
                        // outputs[m] (I32, `projection_gathered`)
    bool unrounded;     // skip `element_round(act, value)` when publishing Residual/Scatter F32 partials
};

// A weight's second-level scale (NVFP4 `.scale`, per tensor or per expert)
// on the F32 accumulator, before the epilogue. The library applies it only
// in entries that define PROJECTION_SCALED before including this file (an
// entry with a scale port of static extent 1), so an unscaled entry
// compiles as before.
projection_epilogue projection_scaled(projection_epilogue out_, float first, float second) {
    out_.scale = first;
    out_.scale2 = second;
    return out_;
}

projection_epilogue projection_unrounded(projection_epilogue out_, bool unrounded) {
    out_.unrounded = unrounded;
    return out_;
}

// A scale port's value at `index` along its expert axis (0 for a
// per-tensor port; `stride` that axis' stride), or 1 for an absent port
// (static `extent` 0: the port is never read).
float projection_scale_factor(uint64_t scale, uint64_t extent, uint64_t stride, uint64_t index) {
    return extent == 0ul ? 1.0 : element_f32_at(scale + index * stride * 4ul);
}

projection_epilogue projection_store(Out y, uint64_t stride0, uint64_t stride1, uint64_t column) {
    return projection_epilogue(PROJECTION_STORE, 0, y, y, stride0, stride1, column, 0ul, 0ul, 0ul, 0ul, 0, 0.0, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, false);
}

projection_epilogue projection_residual(const int act, Out y, uint64_t stride0, uint64_t stride1,
    uint64_t residual, uint64_t residual0, uint64_t residual1, uint64_t rows) {
    return projection_epilogue(PROJECTION_RESIDUAL, act, y, y, stride0, stride1, 0ul, residual, residual0, residual1,
        rows, 0, 0.0, 1.0, 1.0, 0ul, 0ul, 1u, 0u, 0ul, false);
}

// `scatter`: `streams` hyper-connection streams of `width` columns, each the
// residual plus the output times the stream's inject value (`inject` rows of
// stride `inject0`); `combed`, each target stream d the residual streams
// mixed by the comb after the inject values (sum_s comb[s, d] residual[s],
// sources ascending) plus y inject[d].
projection_epilogue projection_scatter(const int act, Out y, uint64_t stride0, uint64_t stride1,
    uint64_t residual, uint64_t residual0, uint64_t residual1, uint64_t rows, uint64_t inject, uint64_t inject0,
    uint streams, uint width, const bool combed) {
    return projection_epilogue(combed ? PROJECTION_SCATTER_COMBED : PROJECTION_SCATTER, act, y, y, stride0, stride1,
        0ul, residual, residual0, residual1, rows, 0, 0.0, 1.0, 1.0, inject, inject0, streams, width, 0ul, false);
}

// An output entry's epilogue by its inject extent `inject_extent`: the
// residual, or the scatter into `streams` streams of `width` columns (combed
// when the inject row carries a comb after its `streams` values).
projection_epilogue projection_output(const int act, Out y, uint64_t stride0, uint64_t stride1,
    uint64_t residual, uint64_t residual0, uint64_t residual1, uint64_t rows, uint64_t inject, uint64_t inject0,
    const uint inject_extent, const uint streams, uint width) {
    return inject_extent != 0u
        ? projection_scatter(act, y, stride0, stride1, residual, residual0, residual1, rows, inject, inject0,
            streams, width, inject_extent > streams)
        : projection_residual(act, y, stride0, stride1, residual, residual0, residual1, rows);
}

// A mix site's low-rank rows (`stream_mix_down`): round_A(silu(v / streams)).
// Carries both result handles so the segmented GEMM keeps both `Out` kinds
// constant across its branches.
projection_epilogue projection_mix_low(Out low_y, Out inject_y, uint64_t stride0, uint64_t stride1, uint streams) {
    return projection_epilogue(PROJECTION_MIX_LOW, 0, low_y, inject_y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0,
        0.0, 1.0, 1.0, 0ul, 0ul, streams, 0u, 0ul, false);
}

// A mix site's inject values (`stream_mix_down`): 2 sigmoid(v / streams), F32.
projection_epilogue projection_mix_inject(Out low_y, Out inject_y, uint64_t stride0, uint64_t stride1, uint streams) {
    return projection_epilogue(PROJECTION_MIX_INJECT, 0, low_y, inject_y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0,
        0.0, 1.0, 1.0, 0ul, 0ul, streams, 0u, 0ul, false);
}

// A mix site's per-stream partials (`stream_mix_up`): column n of stream
// n / width, sigmoid(v) * x[m, n] * inverse[m, n / width] * norm[n] / streams,
// F32 (`x` the streams' rows, `inverse` their [M, streams] inverses).
projection_epilogue projection_mix(Out y, uint64_t stride0, uint64_t stride1, uint64_t x, uint64_t x0,
    uint64_t x1, uint64_t inverse, uint64_t inverse0, uint64_t norm, const int norm_kind, uint streams, uint width) {
    return projection_epilogue(PROJECTION_MIX, 0, y, y, stride0, stride1, norm, x, x0, x1, 0ul, norm_kind,
        0.0, 1.0, 1.0, inverse, inverse0, streams, width, 0ul, false);
}

projection_epilogue projection_silu_mul(const int act, Out y, uint64_t stride0, uint64_t stride1) {
    return projection_epilogue(PROJECTION_SILU_MUL, act, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0, 0.0, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, false);
}

projection_epilogue projection_glu(const int act, Out y, uint64_t stride0, uint64_t stride1, int function) {
    return projection_epilogue(PROJECTION_GLU, act, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, function, 0.0, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, false);
}

projection_epilogue projection_activated(const int act, Out y, uint64_t stride0, uint64_t stride1, int function) {
    return projection_epilogue(PROJECTION_ACTIVATED, act, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, function,
        0.0, 1.0, 1.0, 0ul, 0ul, 1u, 0u, 0ul, false);
}

projection_epilogue projection_mul(Out y, uint64_t stride0, uint64_t stride1) {
    return projection_epilogue(PROJECTION_MUL, 0, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0, 0.0, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, false);
}

projection_epilogue projection_activated_mul(const int act, Out y, uint64_t stride0, uint64_t stride1,
    uint64_t multiplier, uint64_t multiplier0, uint64_t multiplier1, int function) {
    return projection_epilogue(PROJECTION_ACTIVATED_MUL, act, y, y, stride0, stride1, 0ul, multiplier, multiplier0,
        multiplier1, 0ul, function, 0.0, 1.0, 1.0, 0ul, 0ul, 1u, 0u, 0ul, false);
}

projection_epilogue projection_logits(Out y, uint64_t stride0, uint64_t stride1, float cap) {
    return projection_epilogue(PROJECTION_LOGITS, 0, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0, cap, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, false);
}

// Where row m's outputs start (element offset): m y0, or where the
// epilogue's outputs are gathered (`projection_gathered`), outputs[m].
uint64_t projection_out_row(projection_epilogue out_, uint m) {
    return out_.outputs == 0ul ? uint64_t(m) * out_.y0 : uint64_t(element_i32_at(out_.outputs + uint64_t(m) * 4ul));
}

// `out_` with GEMV row m's outputs at element offset `outputs[m]` (I32 a
// row) instead of m y0: a gathered GEMV's rows publish into the choices they
// were gathered for.
projection_epilogue projection_gathered(projection_epilogue out_, uint64_t outputs) {
    out_.outputs = outputs;
    return out_;
}

// Publishes one output of an unpaired epilogue, with compile-time `unrounded`
// so `element_round(out_.act, value)` keeps `out_.act` constant when `unrounded` is false.
void projection_put_as(projection_epilogue out_, const bool unrounded, uint m, uint n, float value) {
#if defined(PROJECTION_SCALED)
    value *= out_.scale;
#endif
    const uint64_t at = projection_out_row(out_, m) + uint64_t(n) * out_.y1;
    if (out_.kind == PROJECTION_STORE) {
        out_put(out_.y, projection_out_row(out_, m) + (out_.column + uint64_t(n)) * out_.y1, value);
    } else if (out_.kind == PROJECTION_ACTIVATED) {
        out_put(out_.y, at, functions_activate(out_.function, element_round(out_.act, value)));
    } else if (out_.kind == PROJECTION_ACTIVATED_MUL) {
        const float activated = element_round(out_.act,
            functions_activate(out_.function, element_round(out_.act, value)));
        const uint64_t source = uint64_t(m) * out_.r0 + uint64_t(n) * out_.r1;
        out_put(out_.y, at, activated * element_f32_at(out_.residual + source * 4ul));
    } else if (out_.kind == PROJECTION_LOGITS) {
        out_put(out_.y_f32, at, out_.cap > 0.0 ? functions_softcap(out_.cap, value) : value);
    } else if (out_.kind == PROJECTION_SCATTER || out_.kind == PROJECTION_SCATTER_COMBED) {
        const float published = unrounded ? value : element_round(out_.act, value);
        join_scatter(out_offset(out_.y, projection_out_row(out_, m)), out_.y1,
            out_.residual + uint64_t(projection_row(out_.rows, m)) * out_.r0 * 4ul, out_.r1,
            out_.inject + uint64_t(m) * out_.inject0 * 4ul, out_.streams, out_.width,
            out_.kind == PROJECTION_SCATTER_COMBED, uint64_t(n), published);
    } else if (out_.kind == PROJECTION_MIX_LOW) {
        const float v = seismic_div_rn(value, float(out_.streams));
        out_put(out_.y, at, seismic_div_rn(v, 1.0 + exp(-v)));
    } else if (out_.kind == PROJECTION_MIX_INJECT) {
        out_put(out_.y_f32, at,
            seismic_div_rn(2.0, 1.0 + exp(-seismic_div_rn(value, float(out_.streams)))));
    } else if (out_.kind == PROJECTION_MIX) {
        const float normalized = element_f32_at(out_.residual + (uint64_t(m) * out_.r0 + uint64_t(n) * out_.r1) * 4ul)
            * element_f32_at(out_.inject + (uint64_t(m) * out_.inject0 + uint64_t(n / out_.width)) * 4ul)
            * element_at(out_.function, out_.column, uint64_t(n));
        const float gate = seismic_div_rn(1.0, 1.0 + exp(-value));
        out_put(out_.y_f32, at, seismic_div_rn(gate * normalized, float(out_.streams)));
    } else {
        const float published = unrounded ? value : element_round(out_.act, value);
        const uint64_t source = uint64_t(projection_row(out_.rows, m)) * out_.r0 + uint64_t(n) * out_.r1;
        out_put(out_.y, at, element_f32_at(out_.residual + source * 4ul) + published);
    }
}

void projection_put(projection_epilogue out_, uint m, uint n, float value) {
    projection_put_as(out_, out_.unrounded, m, n, value);
}

// Publishes one paired feature from its gate and up sums.
void projection_put_pair(projection_epilogue out_, uint m, uint n, float gate_sum, float up_sum) {
#if defined(PROJECTION_SCALED)
    gate_sum *= out_.scale;
    up_sum *= out_.scale2;
#endif
    const uint64_t at = projection_out_row(out_, m) + uint64_t(n) * out_.y1;
    if (out_.kind == PROJECTION_MUL) {
        out_put(out_.y_f32, at, gate_sum * up_sum);
        return;
    }
#if defined(PROJECTION_GLU_LIMIT)
    // PROJECTION_GLU_LIMIT, the entry's nonzero LB: for function 0/1/2 the F32
    // bits of its clamp limit L; for function 3 (SITU) two packed BF16 caps
    // `(gate_cap_bf16 << 16) | up_cap_bf16`.
    float gate = element_round(out_.act, gate_sum);
    float up = element_round(out_.act, up_sum);
    if (out_.kind == PROJECTION_GLU) {
        if (out_.function == FUNCTIONS_SITU) {
            const uint bits = uint(PROJECTION_GLU_LIMIT);
            const float gate_cap = uintBitsToFloat(bits & 0xFFFF0000u);
            const float up_cap = uintBitsToFloat((bits & 0x0000FFFFu) << 16u);
            const float sig = seismic_div_rn(1.0, 1.0 + exp(-gate));
            out_put(out_.y, at, functions_softcap(gate_cap, gate) * sig * functions_softcap(up_cap, up));
            return;
        }
        const float limit = uintBitsToFloat(uint(PROJECTION_GLU_LIMIT));
        gate = gate > limit ? limit : gate;
        up = up > limit ? limit : up;
        up = up < -limit ? -limit : up;
    }
#else
    const float gate = element_round(out_.act, gate_sum);
    const float up = element_round(out_.act, up_sum);
#endif
    const float activated = out_.kind == PROJECTION_GLU
        ? element_round(out_.act, functions_activate(out_.function, gate))
        : projection_silu_rounded(out_.act, gate);
    out_put(out_.y, at, activated * up);
}

// Rows of one weight tensor from row `first` (expert-stacked weights start
// at their expert's first row), optionally gathered through a row table.
struct projection_weights {
    uint64_t base;
    packets_rows16 geometry;
    uint k;
    uint64_t table;     // 0: rows in order
    uint64_t table_stride;
    uint packet_first;  // the stored packet of packet 0 (a window of whole packets; `k` stays the row's)
};

// An entry whose table may select past the tensor's rows states them
// (`PROJECTION_TABLE_ROWS`): such a row reads row 0, whose results the entry
// masks.
uint64_t projection_weights_row(projection_weights w, uint n) {
    uint64_t r = w.table == 0ul ? uint64_t(n) : uint64_t(element_i32_at(w.table + uint64_t(n) * w.table_stride * 4ul));
#ifdef PROJECTION_TABLE_ROWS
    r = r < uint64_t(PROJECTION_TABLE_ROWS) ? r : 0ul;
#endif
    return packets_row(w.base, w.geometry, r);
}

packets_packet projection_packet(const int kind, projection_weights w, uint n, uint p) {
    return packets_load(kind, projection_weights_row(w, n), w.geometry, w.packet_first + p, w.k);
}

// ---------------------------------------------------------------------------
// The stage pre-pass of the GEMM class.

// The Rms norm inverse of columns first .. first + width of row m, reduced
// across the workgroup (shared: one u32 word per subgroup at word 0, storing
// F32 bits so `projection_stage` keeps a single `seismic_shared_u32` block).
#define PROJECTION_STAGE_INVERSE_INLINE(IN_ARG, M_ARG, FIRST_ARG, WIDTH_ARG, OUT_INV) \
    do { \
        const projection_prologue _psi_in = (IN_ARG); \
        const uint _psi_m = (M_ARG), _psi_first = (FIRST_ARG), _psi_width = (WIDTH_ARG); \
        const uint _psi_thread = SEISMIC_THREAD, _psi_threads = PROJECTION_THREADS; \
        float _psi_sq = 0.0; \
        seismic_strided(uint, _psi_i, _psi_thread, _psi_width, _psi_threads) { \
            const float _psi_v = projection_norm_input(_psi_in, _psi_m, _psi_first + _psi_i); \
            _psi_sq = seismic_fma_rn(_psi_v, _psi_v, _psi_sq); \
        } \
        float _psi_total; \
        REDUCE_GROUP_SUM_U32_INLINE(_psi_sq, 0u, _psi_total); \
        OUT_INV = inversesqrt(seismic_div_rn(_psi_total, float(_psi_width)) + _psi_in.eps); \
    } while (false)

// The largest magnitude of row m's prologue output under its norm inverse
// (NaN wins: `nvfp4_peak`), reduced across the workgroup over
// `seismic_shared_u32`.
#define PROJECTION_ROW_MAXIMUM_INLINE(IN_ARG, M_ARG, INV_ARG, OUT_MAX) \
    do { \
        const projection_prologue _prm_in = (IN_ARG); \
        const uint _prm_m = (M_ARG); \
        const float _prm_inv = (INV_ARG); \
        const uint _prm_thread = SEISMIC_THREAD, _prm_threads = PROJECTION_THREADS; \
        uint _prm_amax = 0u; \
        seismic_strided(uint, _prm_i, 8u * _prm_thread, _prm_in.columns, 8u * _prm_threads) { \
            vec4 _prm_e, _prm_o; \
            projection_load8(_prm_in, _prm_m, _prm_i, _prm_inv, _prm_e, _prm_o); \
            _prm_amax = nvfp4_peak(_prm_amax, _prm_e, _prm_o); \
        } \
        uint _prm_peak; \
        REDUCE_GROUP_MAX_U32_INLINE(_prm_amax, 0u, _prm_peak); \
        OUT_MAX = uintBitsToFloat(_prm_peak); \
    } while (false)

// Store up to eight staged activation values at `x` element offset `row + i`.
void projection_stage_store8(const int act, uint64_t x, uint64_t row, uint i, uint width, bool vector,
    vec4 even, vec4 odd) {
    if (vector && i + 8u <= width) {
        element_uvec4_put(x + (row + i) * 2ul, element_pack8(act, even, odd));
    } else {
        if (i + 0u < width) element_put(act, x, row + i + 0u, even.x);
        if (i + 1u < width) element_put(act, x, row + i + 1u, odd.x);
        if (i + 2u < width) element_put(act, x, row + i + 2u, even.y);
        if (i + 3u < width) element_put(act, x, row + i + 3u, odd.y);
        if (i + 4u < width) element_put(act, x, row + i + 4u, even.z);
        if (i + 5u < width) element_put(act, x, row + i + 5u, odd.z);
        if (i + 6u < width) element_put(act, x, row + i + 6u, even.w);
        if (i + 7u < width) element_put(act, x, row + i + 7u, odd.w);
    }
}

#if PACKETS_ANY_OPERAND_RECIPE(3)
#define PROJECTION_STAGE_MXFP8_PASS(IN_VAR, M_VAR, X_VAR, ROW_VAR, WIDTH_VAR, INV_VAR, VEC_VAR, THREAD_VAR, THREADS_VAR, HANDLED_VAR) \
    if ((IN_VAR).operands == PROJECTION_OPERANDS_MXFP8) { \
        for (uint _psm_blk = 32u * (THREAD_VAR); _psm_blk < (WIDTH_VAR); _psm_blk += 32u * (THREADS_VAR)) { \
            vec4 _psm_e0, _psm_o0, _psm_e1, _psm_o1, _psm_e2, _psm_o2, _psm_e3, _psm_o3; \
            projection_load8((IN_VAR), (M_VAR), _psm_blk, (INV_VAR), _psm_e0, _psm_o0); \
            projection_load8((IN_VAR), (M_VAR), _psm_blk + 8u, (INV_VAR), _psm_e1, _psm_o1); \
            projection_load8((IN_VAR), (M_VAR), _psm_blk + 16u, (INV_VAR), _psm_e2, _psm_o2); \
            projection_load8((IN_VAR), (M_VAR), _psm_blk + 24u, (INV_VAR), _psm_e3, _psm_o3); \
            uint _psm_amax = nvfp4_peak(0u, _psm_e0, _psm_o0); \
            _psm_amax = nvfp4_peak(_psm_amax, _psm_e1, _psm_o1); \
            _psm_amax = nvfp4_peak(_psm_amax, _psm_e2, _psm_o2); \
            _psm_amax = nvfp4_peak(_psm_amax, _psm_e3, _psm_o3); \
            const float _psm_s = mxfp8_block_scale(_psm_amax); \
            projection_stage_store8((IN_VAR).act, (X_VAR), (ROW_VAR), _psm_blk, (WIDTH_VAR), (VEC_VAR), \
                mxfp8_values(_psm_e0, _psm_s), mxfp8_values(_psm_o0, _psm_s)); \
            if (_psm_blk + 8u < (WIDTH_VAR)) \
                projection_stage_store8((IN_VAR).act, (X_VAR), (ROW_VAR), _psm_blk + 8u, (WIDTH_VAR), (VEC_VAR), \
                    mxfp8_values(_psm_e1, _psm_s), mxfp8_values(_psm_o1, _psm_s)); \
            if (_psm_blk + 16u < (WIDTH_VAR)) \
                projection_stage_store8((IN_VAR).act, (X_VAR), (ROW_VAR), _psm_blk + 16u, (WIDTH_VAR), (VEC_VAR), \
                    mxfp8_values(_psm_e2, _psm_s), mxfp8_values(_psm_o2, _psm_s)); \
            if (_psm_blk + 24u < (WIDTH_VAR)) \
                projection_stage_store8((IN_VAR).act, (X_VAR), (ROW_VAR), _psm_blk + 24u, (WIDTH_VAR), (VEC_VAR), \
                    mxfp8_values(_psm_e3, _psm_s), mxfp8_values(_psm_o3, _psm_s)); \
        } \
        HANDLED_VAR = true; \
    }
#else
#define PROJECTION_STAGE_MXFP8_PASS(IN_VAR, M_VAR, X_VAR, ROW_VAR, WIDTH_VAR, INV_VAR, VEC_VAR, THREAD_VAR, THREADS_VAR, HANDLED_VAR)
#endif

#if PACKETS_ANY_OPERAND_RECIPE(2)
#define PROJECTION_STAGE_NVFP4_D(RECIPE_VAL, E0, O0, E1, O1, G_VAL, OUT_D) \
    if ((RECIPE_VAL) == PROJECTION_OPERANDS_NVFP4_FOUROVERSIX_MAE) \
        OUT_D = nvfp4_fouroversix_scale((E0), (O0), (E1), (O1), (G_VAL)); \
    else \
        OUT_D = nvfp4_scale(max(nvfp4_magnitude((E0), (O0)), nvfp4_magnitude((E1), (O1))), (G_VAL));
#else
#define PROJECTION_STAGE_NVFP4_D(RECIPE_VAL, E0, O0, E1, O1, G_VAL, OUT_D) \
    OUT_D = nvfp4_scale(max(nvfp4_magnitude((E0), (O0)), nvfp4_magnitude((E1), (O1))), (G_VAL));
#endif

#if PACKETS_ANY_OPERAND_RECIPE(1) || PACKETS_ANY_OPERAND_RECIPE(2)
#define PROJECTION_STAGE_NVFP4_PASS(IN_VAR, M_VAR, X_VAR, ROW_VAR, WIDTH_VAR, INV_VAR, VEC_VAR, THREAD_VAR, THREADS_VAR, HANDLED_VAR) \
    if (!(HANDLED_VAR) && projection_operands_need_global((IN_VAR).operands)) { \
        float _psn_amax; \
        PROJECTION_ROW_MAXIMUM_INLINE((IN_VAR), (M_VAR), (INV_VAR), _psn_amax); \
        const float _psn_g = (IN_VAR).operands == PROJECTION_OPERANDS_NVFP4_FOUROVERSIX_MAE \
            ? nvfp4_global_scale_46(_psn_amax) \
            : nvfp4_global_scale(_psn_amax); \
        for (uint _psn_blk = 16u * (THREAD_VAR); _psn_blk < (WIDTH_VAR); _psn_blk += 16u * (THREADS_VAR)) { \
            vec4 _psn_e0, _psn_o0, _psn_e1, _psn_o1; \
            projection_load8((IN_VAR), (M_VAR), _psn_blk, (INV_VAR), _psn_e0, _psn_o0); \
            projection_load8((IN_VAR), (M_VAR), _psn_blk + 8u, (INV_VAR), _psn_e1, _psn_o1); \
            float _psn_d; \
            PROJECTION_STAGE_NVFP4_D((IN_VAR).operands, _psn_e0, _psn_o0, _psn_e1, _psn_o1, _psn_g, _psn_d); \
            projection_stage_store8((IN_VAR).act, (X_VAR), (ROW_VAR), _psn_blk, (WIDTH_VAR), (VEC_VAR), \
                nvfp4_values(_psn_e0, _psn_d), nvfp4_values(_psn_o0, _psn_d)); \
            if (_psn_blk + 8u < (WIDTH_VAR)) \
                projection_stage_store8((IN_VAR).act, (X_VAR), (ROW_VAR), _psn_blk + 8u, (WIDTH_VAR), (VEC_VAR), \
                    nvfp4_values(_psn_e1, _psn_d), nvfp4_values(_psn_o1, _psn_d)); \
        } \
        HANDLED_VAR = true; \
    }
#else
#define PROJECTION_STAGE_NVFP4_PASS(IN_VAR, M_VAR, X_VAR, ROW_VAR, WIDTH_VAR, INV_VAR, VEC_VAR, THREAD_VAR, THREADS_VAR, HANDLED_VAR)
#endif

// Workgroup `m` stores row m's prologue output as its weights' operands in A
// at x[m * columns ..]. Expanded via macro so `barrier()` and subgroup ops
// stay in the entry function under `inline_calls = false` (Issue #716).
#define projection_stage(IN_ARG, M_ARG, X_ARG, COLUMNS_ARG) \
    do { \
        const projection_prologue _pst_in = (IN_ARG); \
        const uint _pst_m = (M_ARG); \
        const uint64_t _pst_x = (X_ARG); \
        const uint _pst_columns = (COLUMNS_ARG); \
        const uint _pst_thread = SEISMIC_THREAD, _pst_threads = PROJECTION_THREADS; \
        const uint _pst_width = _pst_in.columns; \
        float _pst_inv = 0.0; \
        if (_pst_in.kind == PROJECTION_RMS) \
            PROJECTION_STAGE_INVERSE_INLINE(_pst_in, _pst_m, 0u, _pst_width, _pst_inv); \
        const uint64_t _pst_row = uint64_t(_pst_m) * _pst_columns; \
        const bool _pst_vec = (_pst_columns & 7u) == 0u && (_pst_x & 15ul) == 0ul; \
        bool _pst_handled = false; \
        PROJECTION_STAGE_MXFP8_PASS(_pst_in, _pst_m, _pst_x, _pst_row, _pst_width, _pst_inv, _pst_vec, _pst_thread, _pst_threads, _pst_handled) \
        PROJECTION_STAGE_NVFP4_PASS(_pst_in, _pst_m, _pst_x, _pst_row, _pst_width, _pst_inv, _pst_vec, _pst_thread, _pst_threads, _pst_handled) \
        if (!_pst_handled) { \
            for (uint _pst_i = 8u * _pst_thread; _pst_i < _pst_width; _pst_i += 8u * _pst_threads) { \
                vec4 _pst_e, _pst_o; \
                projection_load8(_pst_in, _pst_m, _pst_i, _pst_inv, _pst_e, _pst_o); \
                projection_stage_store8(_pst_in.act, _pst_x, _pst_row, _pst_i, _pst_width, _pst_vec, _pst_e, _pst_o); \
            } \
        } \
    } while (false)

// `projection_stage` over one hyper-connection stream (`group_rms`).
#define PROJECTION_STAGE_STREAM_INLINE(IN_ARG, M_ARG, STREAM_ARG, WIDTH_ARG, X_ARG, COLUMNS_ARG, OUT_INV) \
    do { \
        const projection_prologue _pss_in = (IN_ARG); \
        const uint _pss_m = (M_ARG), _pss_stream = (STREAM_ARG), _pss_width = (WIDTH_ARG); \
        const uint64_t _pss_x = (X_ARG); \
        const uint _pss_columns = (COLUMNS_ARG); \
        const uint _pss_thread = gl_LocalInvocationIndex, _pss_threads = gl_WorkGroupSize.x; \
        const uint _pss_first = _pss_stream * _pss_width; \
        float _pss_inv; \
        PROJECTION_STAGE_INVERSE_INLINE(_pss_in, _pss_m, _pss_first, _pss_width, _pss_inv); \
        const uint64_t _pss_row = uint64_t(_pss_m) * _pss_columns + _pss_first; \
        const bool _pss_vec = (_pss_columns & 7u) == 0u && (_pss_first & 7u) == 0u; \
        for (uint _pss_i = 8u * _pss_thread; _pss_i < _pss_width; _pss_i += 8u * _pss_threads) { \
            vec4 _pss_e, _pss_o; \
            projection_load8(_pss_in, _pss_m, _pss_first + _pss_i, _pss_inv, _pss_e, _pss_o); \
            projection_stage_store8(_pss_in.act, _pss_x, _pss_row, _pss_i, _pss_width, _pss_vec, _pss_e, _pss_o); \
        } \
        OUT_INV = _pss_inv; \
    } while (false)

// The A row (of element kind `act`) at `row`, `columns` values, formed in
// place as `recipe` operands by the workgroup. Expanded via macro so
// `barrier()` and subgroup ops stay in the entry function under `inline_calls = false`.
#define projection_form_in_place(ACT_ARG, ROW_ARG, COLUMNS_ARG, RECIPE_ARG) \
    do { \
        const int _pfip_act = (ACT_ARG), _pfip_recipe = (RECIPE_ARG); \
        const uint64_t _pfip_row = (ROW_ARG); \
        const uint _pfip_cols = (COLUMNS_ARG); \
        const uint _pfip_thread = SEISMIC_THREAD, _pfip_threads = PROJECTION_THREADS; \
        const projection_prologue _pfip_in = projection_operands( \
            projection_plain(_pfip_act, _pfip_row, 0ul, 1ul, _pfip_cols, 0ul), _pfip_recipe); \
        const bool _pfip_vec = (_pfip_cols & 7u) == 0u && (_pfip_row & 15ul) == 0ul; \
        bool _pfip_handled = false; \
        PROJECTION_STAGE_MXFP8_PASS(_pfip_in, 0u, _pfip_row, 0ul, _pfip_cols, 0.0, _pfip_vec, _pfip_thread, _pfip_threads, _pfip_handled) \
        PROJECTION_STAGE_NVFP4_PASS(_pfip_in, 0u, _pfip_row, 0ul, _pfip_cols, 0.0, _pfip_vec, _pfip_thread, _pfip_threads, _pfip_handled) \
    } while (false)

// ---------------------------------------------------------------------------
// GEMV (M <= 8).
//
// A workgroup of SG subgroups; a subgroup is 32 / LANES lane groups; lane
// group g of subgroup sg owns the R weight rows from
// ((tile * SG + sg) * (32 / LANES) + g) * R, and its lanes own the packets
// sub, sub + LANES, ... of those rows. The prologue output is staged per
// workgroup in chunks of at most 288 / maxm packets (a multiple of LANES):
// the eight values of chunk-local packet p, step s and row m as one uvec4 in
// A storage, and the packet's two 16-column sums. Unpaired projections and
// the bound 1 double-buffer weight packets in registers: a lane loads its next
// packet before accumulating the current one, and its first packet before the
// staging. A paired projection under a larger bound gives those registers to
// its 2 * R * maxm accumulators and loads each packet before accumulating it:
// on an RTX 3090 (NVIDIA 595), double-buffering paired weights under bounds
// 2 to 8 spilled accumulators or doubled the registers per invocation, costing
// dense_expand up to 26%, while single-buffering cost up to 5% on unpaired
// projections and 4% under the bound 1.
//
// Norms: PROJECTION_NORM_NONE (Plain), PROJECTION_NORM_SHARED (Rms: the rows'
// square sums are reduced first into PROJECTION_RMS_PARTS parts in the shared
// region, each by one subgroup, and summed in a fixed tree, so the inverses do
// not depend on the workgroup shape).

#define PROJECTION_NORM_NONE 0
#define PROJECTION_NORM_SHARED 1

#define PROJECTION_GEMV_STAGE_PACKETS 288u
// Row-norm partial squares at float 0: 8 rows x PROJECTION_RMS_PARTS.
#define PROJECTION_GEMV_SQUARES_BYTES 256
// NVFP4 operand rows' global scales after the squares, one float a row
// (`projection_gemv_globals`), in PROJECTION_GEMV_GLOBALS_BYTES.
#define PROJECTION_GEMV_GLOBALS 64u
#define PROJECTION_GEMV_GLOBALS_BYTES 32

// The first uvec4 of the staging: after the squares, and the global scales
// of NVFP4 operand rows (recipes 1 and 2).
uint projection_gemv_stage_word(projection_prologue in_) {
    return (PROJECTION_GEMV_SQUARES_BYTES
               + (projection_operands_need_global(in_.operands) ? PROJECTION_GEMV_GLOBALS_BYTES : 0)) / 16u;
}

// A staged packet's bytes a row: its values in A storage, or as F32 where
// `f32`, and its two 16-column sums.
uint projection_gemv_packet_bytes(const bool f32) {
    return f32 ? 136u : 72u;
}

// The packets of every activation row the GEMV stages at once:
// PROJECTION_GEMV_STAGE_PACKETS (half of them where `f32`), or, where the
// launch holds its weights' tables at its region's end
// (`packets_reserved_words`), what the region holds before them, which its
// declaration sizes to at least 8 * LANES (`dense.seismic`).
uint projection_gemv_stage_packets(projection_prologue in_, const bool f32) {
    const uint most = f32 ? PROJECTION_GEMV_STAGE_PACKETS / 2u : PROJECTION_GEMV_STAGE_PACKETS;
#if defined(PACKETS_STAGING)
    if (packets_reserved_words() != 0u)
        return min(most, (4u * (SEISMIC_SHARED_U32 - packets_reserved_words()) - 16u * projection_gemv_stage_word(in_))
            / projection_gemv_packet_bytes(f32));
#endif
    return most;
}

// The staging's uvec4 of activation row m's eight values at step `step` of
// chunk-local packet `local`: in A storage, or, where `f32`, the even values
// as F32 there and the odd ones `chunk` on.
uint projection_gemv_x_word(const bool f32, uint word, uint m, uint step, uint chunk, uint local) {
    return word + (f32 ? 2u : 1u) * (m * 4u + step) * chunk + local;
}

// The staging's float of the first of the packets' 16-column sums.
uint projection_gemv_sums_float(const bool f32, uint word, const uint maxm, uint chunk) {
    return 4u * (word + (f32 ? 8u : 4u) * maxm * chunk);
}

// The eight staged values at `at` (`projection_gemv_x_word`), read through
// the unified `seismic_shared_u32` block.
void projection_gemv_x8(const int act, const bool f32, uint at, uint chunk, out vec4 xe, out vec4 xo) {
    if (f32) {
        xe = uintBitsToFloat(PROJECTION_SH_UVEC4_LOAD(at));
        xo = uintBitsToFloat(PROJECTION_SH_UVEC4_LOAD(at + chunk));
    } else {
        element_split8(act, PROJECTION_SH_UVEC4_LOAD(at), xe, xo);
    }
}
// The register arrays are sized for the largest R and bound; every loop over
// weight rows runs to `r_rows` and every loop over activation rows to `maxm`,
// both literals in each pipeline, so the driver unrolls only the iterations
// that run (its compile time grows with the unrolled body).
#define PROJECTION_GEMV_MAX_R 4
#define PROJECTION_GEMV_MAX_M 8
#ifndef SEISMIC_CONST_PROJECTION_GEMV_MAX_M
#error "projection.glsl needs SEISMIC_CONST_PROJECTION_GEMV_MAX_M"
#endif
#if SEISMIC_CONST_PROJECTION_GEMV_MAX_M > PROJECTION_GEMV_MAX_M
#error "the GEMV classes serve at most PROJECTION_GEMV_MAX_M rows"
#endif
#define PROJECTION_GEMV_SUMS (PROJECTION_GEMV_MAX_R * PROJECTION_GEMV_MAX_M)

// Weight rows of one GEMV workgroup (segmented entries map workgroups to
// segments by it).
uint projection_gemv_rows(const uint sg_count, const uint r_rows, const uint lanes) {
    return sg_count * r_rows * (32u / lanes);
}

// The first weight row of this invocation's lane group.
uint projection_gemv_first_row(const uint r_rows, const uint lanes, uint tile) {
    return ((tile * SEISMIC_SUBGROUPS + SEISMIC_SUBGROUP) * (32u / lanes) + SEISMIC_LANE / lanes) * r_rows;
}

// Row-norm square sums of the workgroup's rows into the unified
// `seismic_shared_u32` region (as F32 bits). Expanded via macro so
// `projection_ordered_inverses` barriers and subgroup sums stay in the entry
// function under `inline_calls = false` (`AMD_PROPRIETARY` LLPC, Issue #716).
#define projection_gemv_squares(IN_ARG, M_ROWS_ARG) \
    do { \
        const projection_prologue _pgsq_in = (IN_ARG); \
        const uint _pgsq_m_rows = (M_ROWS_ARG); \
        const uint _pgsq_slots = PROJECTION_RMS_PARTS; \
        if (_pgsq_in.kind == PROJECTION_ORDERED_RMS || _pgsq_in.kind == PROJECTION_ORDERED_SUMMED) { \
            projection_ordered_inverses(_pgsq_in, _pgsq_m_rows, 0u, _pgsq_slots, 0u, _pgsq_m_rows * _pgsq_slots <= 64u, 64u); \
        } else { \
            bool _pgsq_held; \
            for (uint _pgsq_item = SEISMIC_SUBGROUP; seismic_steer(_pgsq_held, _pgsq_item < _pgsq_m_rows * _pgsq_slots); _pgsq_item += SEISMIC_SUBGROUPS) { \
                const uint _pgsq_at = _pgsq_held ? _pgsq_item : _pgsq_m_rows * _pgsq_slots - 1u; \
                float _pgsq_sum; \
                REDUCE_SUBGROUP_SUM_F32_INLINE(projection_rms_squares(_pgsq_in, _pgsq_at / _pgsq_slots, _pgsq_at % _pgsq_slots, SEISMIC_LANE), _pgsq_sum); \
                if (_pgsq_held && SEISMIC_LANE == 0u) \
                    PROJECTION_SH_F32_STORE(_pgsq_item, _pgsq_sum); \
            } \
        } \
    } while (false)

float projection_gemv_inverse(projection_prologue in_, uint m) {
    const uint at = m * PROJECTION_RMS_PARTS;
    if (in_.kind == PROJECTION_ORDERED_RMS || in_.kind == PROJECTION_ORDERED_SUMMED)
        return PROJECTION_SH_F32_LOAD(at);
    const float sum = ((PROJECTION_SH_F32_LOAD(at) + PROJECTION_SH_F32_LOAD(at + 1u))
                          + (PROJECTION_SH_F32_LOAD(at + 2u) + PROJECTION_SH_F32_LOAD(at + 3u)))
        + ((PROJECTION_SH_F32_LOAD(at + 4u) + PROJECTION_SH_F32_LOAD(at + 5u))
            + (PROJECTION_SH_F32_LOAD(at + 6u) + PROJECTION_SH_F32_LOAD(at + 7u)));
    return inversesqrt(seismic_div_rn(sum, float(in_.columns)) + in_.eps);
}

// The norm inverse of row m (0 without a norm).
float projection_gemv_norm_inverse(projection_prologue in_, const int norm, uint m) {
    return norm == PROJECTION_NORM_SHARED ? projection_gemv_inverse(in_, m) : 0.0;
}

// The global scales of the workgroup's NVFP4 operand rows (recipes 1 and 2).
#if PACKETS_ANY_OPERAND_RECIPE(1) || PACKETS_ANY_OPERAND_RECIPE(2)
#define projection_gemv_globals(IN_ARG, NORM_ARG, M_ROWS_ARG) \
    do { \
        const projection_prologue _pgg_in = (IN_ARG); \
        const int _pgg_norm = (NORM_ARG); \
        const uint _pgg_m_rows = (M_ROWS_ARG); \
        barrier(); \
        bool _pgg_held; \
        for (uint _pgg_m = SEISMIC_SUBGROUP; seismic_steer(_pgg_held, _pgg_m < _pgg_m_rows); _pgg_m += SEISMIC_SUBGROUPS) { \
            const uint _pgg_row = _pgg_held ? _pgg_m : _pgg_m_rows - 1u; \
            const float _pgg_inv = projection_gemv_norm_inverse(_pgg_in, _pgg_norm, _pgg_row); \
            uint _pgg_amax = 0u; \
            seismic_strided(uint, _pgg_k, 8u * SEISMIC_LANE, _pgg_in.columns, 8u * 32u) { \
                vec4 _pgg_e, _pgg_o; \
                projection_load8(_pgg_in, _pgg_row, _pgg_k, _pgg_inv, _pgg_e, _pgg_o); \
                _pgg_amax = nvfp4_peak(_pgg_amax, _pgg_e, _pgg_o); \
            } \
            _pgg_amax = seismic_subgroup_max(_pgg_amax); \
            if (_pgg_held && SEISMIC_LANE == 0u) { \
                const float _pgg_peak = uintBitsToFloat(_pgg_amax); \
                PROJECTION_SH_F32_STORE(PROJECTION_GEMV_GLOBALS + _pgg_m, \
                    _pgg_in.operands == PROJECTION_OPERANDS_NVFP4_FOUROVERSIX_MAE \
                        ? nvfp4_global_scale_46(_pgg_peak) \
                        : nvfp4_global_scale(_pgg_peak)); \
            } \
        } \
    } while (false)
#else
#define projection_gemv_globals(IN_ARG, NORM_ARG, M_ROWS_ARG) do {} while (false)
#endif

// The staged prologue output of x[m, k..k+8), as the prologue's operands.
void projection_gemv_prologue8(projection_prologue in_, const int norm, uint m, uint k, out vec4 even, out vec4 odd) {
    const float g = projection_operands_need_global(in_.operands) ? PROJECTION_SH_F32_LOAD(PROJECTION_GEMV_GLOBALS + m) : 0.0;
    projection_operand_load8(in_, m, k, projection_gemv_norm_inverse(in_, norm, m), g, even, odd);
}

#if PACKETS_ANY_OPERAND_RECIPE(3)
#define PROJECTION_GEMV_STAGE_MXFP8(IN_VAR, NORM_VAR, ITEM_VAR, ITEMS_VAR, M_VAR, FIRST_VAR, LOCAL_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
    if ((IN_VAR).operands == PROJECTION_OPERANDS_MXFP8) { \
        uint _pgst_peak = 0u; \
        if ((ITEM_VAR) < (ITEMS_VAR)) { \
            projection_load8((IN_VAR), (M_VAR), 32u * ((FIRST_VAR) + (LOCAL_VAR)) + 8u * (STEP_VAR), \
                projection_gemv_norm_inverse((IN_VAR), (NORM_VAR), (M_VAR)), EVEN_VAR, ODD_VAR); \
            _pgst_peak = nvfp4_peak(0u, EVEN_VAR, ODD_VAR); \
        } \
        _pgst_peak = max(_pgst_peak, subgroupShuffleXor(_pgst_peak, 1u)); \
        _pgst_peak = max(_pgst_peak, subgroupShuffleXor(_pgst_peak, 2u)); \
        if ((ITEM_VAR) < (ITEMS_VAR)) { \
            const float _pgst_s = mxfp8_block_scale(_pgst_peak); \
            EVEN_VAR = mxfp8_values(EVEN_VAR, _pgst_s); \
            ODD_VAR = mxfp8_values(ODD_VAR, _pgst_s); \
        } \
    } else
#else
#define PROJECTION_GEMV_STAGE_MXFP8(IN_VAR, NORM_VAR, ITEM_VAR, ITEMS_VAR, M_VAR, FIRST_VAR, LOCAL_VAR, STEP_VAR, EVEN_VAR, ODD_VAR)
#endif

// Stage packets first .. first + count of every activation row into the
// unified `seismic_shared_u32` region. `NORM_ARG`, `MAXM_ARG`, and `F32_ARG`
// are kept as raw macro arguments (never copied to local `const` vars) so
// `glslang` constant-folds dead branches at parse time without `CCP`.
#define projection_gemv_stage(IN_ARG, NORM_ARG, MAXM_ARG, F32_ARG, M_ROWS_ARG, FIRST_ARG, COUNT_ARG, CHUNK_ARG) \
    do { \
        const projection_prologue _pgst_in = (IN_ARG); \
        const uint _pgst_m_rows = (M_ROWS_ARG), _pgst_first = (FIRST_ARG); \
        const uint _pgst_count = (COUNT_ARG), _pgst_chunk = (CHUNK_ARG); \
        const uint _pgst_word = projection_gemv_stage_word(_pgst_in); \
        const uint _pgst_sums = projection_gemv_sums_float((F32_ARG), _pgst_word, (MAXM_ARG), _pgst_chunk); \
        const uint _pgst_items = 4u * _pgst_m_rows * _pgst_count; \
        bool _pgst_held; \
        for (uint _pgst_base = 32u * SEISMIC_SUBGROUP; seismic_steer(_pgst_held, _pgst_base < _pgst_items); _pgst_base += 32u * SEISMIC_SUBGROUPS) { \
            const uint _pgst_item = _pgst_base + SEISMIC_LANE; \
            const uint _pgst_step = _pgst_item & 3u, _pgst_packet = _pgst_item >> 2; \
            const uint _pgst_m = (MAXM_ARG) == 1u ? 0u : _pgst_packet / _pgst_count; \
            const uint _pgst_local = (MAXM_ARG) == 1u ? _pgst_packet : _pgst_packet - _pgst_m * _pgst_count; \
            vec4 _pgst_even = vec4(0.0), _pgst_odd = vec4(0.0); \
            PROJECTION_GEMV_STAGE_MXFP8(_pgst_in, (NORM_ARG), _pgst_item, _pgst_items, _pgst_m, _pgst_first, _pgst_local, _pgst_step, _pgst_even, _pgst_odd) \
            if (_pgst_item < _pgst_items) { \
                projection_gemv_prologue8(_pgst_in, (NORM_ARG), _pgst_m, 32u * (_pgst_first + _pgst_local) + 8u * _pgst_step, _pgst_even, _pgst_odd); \
            } \
            float _pgst_sum = 0.0; \
            if (_pgst_item < _pgst_items) { \
                const uint _pgst_at = projection_gemv_x_word((F32_ARG), _pgst_word, _pgst_m, _pgst_step, _pgst_chunk, _pgst_local); \
                if (F32_ARG) { \
                    vec4 _pgst_e, _pgst_o; \
                    element_split8(_pgst_in.act, element_pack8(_pgst_in.act, _pgst_even, _pgst_odd), _pgst_e, _pgst_o); \
                    PROJECTION_SH_UVEC4_STORE(_pgst_at, floatBitsToUint(_pgst_e)); \
                    PROJECTION_SH_UVEC4_STORE(_pgst_at + _pgst_chunk, floatBitsToUint(_pgst_o)); \
                } else { \
                    PROJECTION_SH_UVEC4_STORE(_pgst_at, element_pack8(_pgst_in.act, _pgst_even, _pgst_odd)); \
                } \
                const vec4 _pgst_pair = _pgst_even + _pgst_odd; \
                _pgst_sum = (_pgst_pair.x + _pgst_pair.y) + (_pgst_pair.z + _pgst_pair.w); \
            } \
            _pgst_sum += subgroupShuffleXor(_pgst_sum, 1u); \
            if (_pgst_item < _pgst_items && (_pgst_step & 1u) == 0u) \
                PROJECTION_SH_F32_STORE(_pgst_sums + 2u * (_pgst_m * _pgst_chunk + _pgst_local) + (_pgst_step >> 1), _pgst_sum); \
        } \
    } while (false)

// The dot product of eight codes (even, odd) with eight activations, in
// column order: one multiply, then fused multiply-adds (`dot()` under
// NoContraction would lower to separate multiplies and adds).
float projection_dot8(vec4 ce, vec4 co, vec4 xe, vec4 xo) {
    float sum = ce.x * xe.x;
    sum = seismic_fma_rn(co.x, xo.x, sum);
    sum = seismic_fma_rn(ce.y, xe.y, sum);
    sum = seismic_fma_rn(co.y, xo.y, sum);
    sum = seismic_fma_rn(ce.z, xe.z, sum);
    sum = seismic_fma_rn(co.z, xo.z, sum);
    sum = seismic_fma_rn(ce.w, xe.w, sum);
    return seismic_fma_rn(co.w, xo.w, sum);
}

// The dot product of sub-step `step` of `packet`'s codes with eight
// activations: the codes decoded (`packets_codes`, `arithmetic` where asked)
// into projection_dot8, or, for codes that are signs decoded by
// `arithmetic`, the activations with their signs flipped where a code is -1
// and added in the same order: a sign's product is exact, so the roundings
// are projection_dot8's.
float projection_code_dot8(const int kind, packets_packet packet, uint step, const bool arithmetic, vec4 xe, vec4 xo) {
    if (arithmetic && packets_signs(kind)) {
        uvec4 me, mo;
        packets_sign_masks(packet, step, me, mo);
        const vec4 e = uintBitsToFloat(floatBitsToUint(xe) ^ me), o = uintBitsToFloat(floatBitsToUint(xo) ^ mo);
        return ((((((e.x + o.x) + e.y) + o.y) + e.z) + o.z) + e.w) + o.w;
    }
    vec4 ce, co;
    packets_codes(kind, packet, step, arithmetic, ce, co);
    return projection_dot8(ce, co, xe, xo);
}

// Register-only GEMV accumulator (up to 4 weight rows x 8 activation rows),
// stored as `vec4` fields rather than a `Function`-class array so Windows
// `AMD_PROPRIETARY` LLPC (`inline_calls = false`) never sees a dynamic
// `OpAccessChain` into a `Function` array (#500, #716) AND `projection_gemv_step`
// stays a single compact leaf helper (zero barriers, zero subgroup ops) instead
// of macro-duplicating across R x M (#469, #473).
struct projection_gemv_acc {
    vec4 lo0, hi0;
    vec4 lo1, hi1;
    vec4 lo2, hi2;
    vec4 lo3, hi3;
};

projection_gemv_acc projection_gemv_acc_zero() {
    return projection_gemv_acc(
        vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0),
        vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0));
}

float projection_gemv_acc_get(projection_gemv_acc a, uint r, uint m) {
    const vec4 v = (r == 0u) ? (m < 4u ? a.lo0 : a.hi0)
        : (r == 1u) ? (m < 4u ? a.lo1 : a.hi1)
        : (r == 2u) ? (m < 4u ? a.lo2 : a.hi2)
        : (m < 4u ? a.lo3 : a.hi3);
    const uint k = m & 3u;
    return k == 0u ? v.x : (k == 1u ? v.y : (k == 2u ? v.z : v.w));
}

void projection_gemv_row_step(const int kind, const uint maxm, const bool f32, const bool arithmetic,
    const int act, projection_weights w, uint n, uint p, uint local, uint m_rows, uint chunk, uint word,
    uint sums, inout vec4 acc_lo, inout vec4 acc_hi) {
    const packets_packet pkt = projection_packet(kind, w, n, p);
    [[unroll]] for (uint step = 0u; step < 4u; ++step) {
        const float scale = packets_scale(kind, pkt, step);
        if (maxm == 1u) {
            if (m_rows > 0u) {
                vec4 xe, xo;
                projection_gemv_x8(act, f32, projection_gemv_x_word(f32, word, 0u, step, chunk, local), chunk, xe, xo);
                acc_lo.x = seismic_fma_rn(scale, projection_code_dot8(kind, pkt, step, arithmetic, xe, xo), acc_lo.x);
            }
        } else {
            vec4 ce, co;
            packets_codes(kind, pkt, step, arithmetic, ce, co);
#define PROJECTION_GEMV_ROW_M(M_LIT, COMP) \
            if ((M_LIT) < maxm && (M_LIT) < m_rows) { \
                vec4 xe, xo; \
                projection_gemv_x8(act, f32, projection_gemv_x_word(f32, word, (M_LIT), step, chunk, local), chunk, xe, xo); \
                COMP = seismic_fma_rn(scale, projection_dot8(ce, co, xe, xo), COMP); \
            }
            PROJECTION_GEMV_ROW_M(0u, acc_lo.x)
            PROJECTION_GEMV_ROW_M(1u, acc_lo.y)
            PROJECTION_GEMV_ROW_M(2u, acc_lo.z)
            PROJECTION_GEMV_ROW_M(3u, acc_lo.w)
            PROJECTION_GEMV_ROW_M(4u, acc_hi.x)
            PROJECTION_GEMV_ROW_M(5u, acc_hi.y)
            PROJECTION_GEMV_ROW_M(6u, acc_hi.z)
            PROJECTION_GEMV_ROW_M(7u, acc_hi.w)
#undef PROJECTION_GEMV_ROW_M
        }
    }
#if PACKETS_ANY_BIASED
    if (packets_biased(kind)) {
        const bool single = packets_groups(kind) == 1u;
        const float b0 = packets_bias(kind, pkt, 0u);
        const float b1 = single ? b0 : packets_bias(kind, pkt, 1u);
#define PROJECTION_GEMV_ROW_BIAS(M_LIT, COMP) \
        if ((M_LIT) < maxm && (M_LIT) < m_rows) { \
            const float sx = PROJECTION_SH_F32_LOAD(sums + 2u * ((M_LIT) * chunk + local)); \
            const float sy = PROJECTION_SH_F32_LOAD(sums + 2u * ((M_LIT) * chunk + local) + 1u); \
            if (single) { \
                COMP = seismic_fma_rn(b0, sx + sy, COMP); \
            } else { \
                COMP = seismic_fma_rn(b0, sx, COMP); \
                COMP = seismic_fma_rn(b1, sy, COMP); \
            } \
        }
        PROJECTION_GEMV_ROW_BIAS(0u, acc_lo.x)
        PROJECTION_GEMV_ROW_BIAS(1u, acc_lo.y)
        PROJECTION_GEMV_ROW_BIAS(2u, acc_lo.z)
        PROJECTION_GEMV_ROW_BIAS(3u, acc_lo.w)
        PROJECTION_GEMV_ROW_BIAS(4u, acc_hi.x)
        PROJECTION_GEMV_ROW_BIAS(5u, acc_hi.y)
        PROJECTION_GEMV_ROW_BIAS(6u, acc_hi.z)
        PROJECTION_GEMV_ROW_BIAS(7u, acc_hi.w)
#undef PROJECTION_GEMV_ROW_BIAS
    }
#endif
}

void projection_gemv_step(const int kind, const uint r_rows, const uint maxm, const bool f32, const bool arithmetic,
    const int act, projection_weights w, uint first_row, uint rows, uint p, uint local, uint m_rows, uint chunk,
    uint word, inout projection_gemv_acc acc) {
    const uint sums = projection_gemv_sums_float(f32, word, maxm, chunk);
    if (0u < r_rows) projection_gemv_row_step(kind, maxm, f32, arithmetic, act, w, min(first_row + 0u, rows - 1u), p, local, m_rows, chunk, word, sums, acc.lo0, acc.hi0);
    if (1u < r_rows) projection_gemv_row_step(kind, maxm, f32, arithmetic, act, w, min(first_row + 1u, rows - 1u), p, local, m_rows, chunk, word, sums, acc.lo1, acc.hi1);
    if (2u < r_rows) projection_gemv_row_step(kind, maxm, f32, arithmetic, act, w, min(first_row + 2u, rows - 1u), p, local, m_rows, chunk, word, sums, acc.lo2, acc.hi2);
    if (3u < r_rows) projection_gemv_row_step(kind, maxm, f32, arithmetic, act, w, min(first_row + 3u, rows - 1u), p, local, m_rows, chunk, word, sums, acc.lo3, acc.hi3);
}

#define PROJECTION_GEMV_REDUCE_VEC4(V, M_OFF, MAXM, M_ROWS, LANES) \
    do { \
        if ((M_OFF) + 0u < (MAXM)) { if ((M_OFF) + 0u < (M_ROWS)) { REDUCE_LANES_SUM_INLINE((V).x, (LANES), (V).x); } else { (V).x = 0.0; } } \
        if ((M_OFF) + 1u < (MAXM)) { if ((M_OFF) + 1u < (M_ROWS)) { REDUCE_LANES_SUM_INLINE((V).y, (LANES), (V).y); } else { (V).y = 0.0; } } \
        if ((M_OFF) + 2u < (MAXM)) { if ((M_OFF) + 2u < (M_ROWS)) { REDUCE_LANES_SUM_INLINE((V).z, (LANES), (V).z); } else { (V).z = 0.0; } } \
        if ((M_OFF) + 3u < (MAXM)) { if ((M_OFF) + 3u < (M_ROWS)) { REDUCE_LANES_SUM_INLINE((V).w, (LANES), (V).w); } else { (V).w = 0.0; } } \
    } while (false)

#define PROJECTION_GEMV_REDUCE_ROW(R_LIT, R_ROWS, MAXM, M_ROWS, LANES, PAIRED, LO1, HI1, LO2, HI2) \
    if ((R_LIT) < (R_ROWS)) { \
        PROJECTION_GEMV_REDUCE_VEC4(LO1, 0u, MAXM, M_ROWS, LANES); \
        if ((MAXM) > 4u) { PROJECTION_GEMV_REDUCE_VEC4(HI1, 4u, MAXM, M_ROWS, LANES); } \
        if (PAIRED) { \
            PROJECTION_GEMV_REDUCE_VEC4(LO2, 0u, MAXM, M_ROWS, LANES); \
            if ((MAXM) > 4u) { PROJECTION_GEMV_REDUCE_VEC4(HI2, 4u, MAXM, M_ROWS, LANES); } \
        } \
    }

// The sums of one GEMV workgroup with the activation-row bound `MAXM_ARG`.
// Staging, `barrier()`s, and subgroup reductions stay in the entry function
// while `projection_gemv_step` stays a single compact leaf helper (#469, #716).
#define projection_gemv_sums(WK_ARG, UK_ARG, PAIRED_ARG, R_ROWS_ARG, LANES_ARG, MAXM_ARG, F32_ARG, ARITHMETIC_ARG, \
    NORM_ARG, IN_ARG, W_ARG, U_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, TILE_ARG, TOTALS_ACC, TOTALS2_ACC) \
    do { \
        const int _pgsu_wk = (WK_ARG), _pgsu_uk = (UK_ARG); \
        const projection_prologue _pgsu_in = (IN_ARG); \
        const projection_weights _pgsu_w = (W_ARG), _pgsu_u = (U_ARG); \
        const uint _pgsu_m_rows = (M_ROWS_ARG), _pgsu_rows = (ROWS_ARG), _pgsu_k = (K_ARG), _pgsu_tile = (TILE_ARG); \
        const uint _pgsu_sub = SEISMIC_LANE % (LANES_ARG); \
        const uint _pgsu_packets = (_pgsu_k + 31u) / 32u; \
        const uint _pgsu_staged = projection_gemv_stage_packets(_pgsu_in, (F32_ARG)) / (MAXM_ARG); \
        const uint _pgsu_chunk = _pgsu_staged >= _pgsu_packets ? _pgsu_packets : _pgsu_staged / (LANES_ARG) * (LANES_ARG); \
        if (projection_operands_need_global(_pgsu_in.operands)) \
            projection_gemv_globals(_pgsu_in, (NORM_ARG), _pgsu_m_rows); \
        TOTALS_ACC = projection_gemv_acc_zero(); \
        if (PAIRED_ARG) TOTALS2_ACC = projection_gemv_acc_zero(); \
        const uint _pgsu_word = projection_gemv_stage_word(_pgsu_in); \
        for (uint _pgsu_first = 0u; _pgsu_first < _pgsu_packets; _pgsu_first += _pgsu_chunk) { \
            const uint _pgsu_count = min(_pgsu_chunk, _pgsu_packets - _pgsu_first); \
            barrier(); \
            projection_gemv_stage(_pgsu_in, (NORM_ARG), (MAXM_ARG), (F32_ARG), _pgsu_m_rows, _pgsu_first, _pgsu_count, _pgsu_chunk); \
            barrier(); \
            const uint _pgsu_first_row = projection_gemv_first_row((R_ROWS_ARG), (LANES_ARG), _pgsu_tile); \
            if (_pgsu_first_row < _pgsu_rows) { \
                [[dont_unroll]] for (uint _pgsu_base = 0u; _pgsu_base < _pgsu_count; _pgsu_base += (LANES_ARG)) { \
                    const uint _pgsu_local = _pgsu_base + _pgsu_sub; \
                    if (_pgsu_packets % (LANES_ARG) == 0u || _pgsu_local < _pgsu_count) { \
                        projection_gemv_step(_pgsu_wk, (R_ROWS_ARG), (MAXM_ARG), (F32_ARG), (ARITHMETIC_ARG), _pgsu_in.act, _pgsu_w, _pgsu_first_row, _pgsu_rows, \
                            _pgsu_first + _pgsu_local, _pgsu_local, _pgsu_m_rows, _pgsu_chunk, _pgsu_word, TOTALS_ACC); \
                    } \
                } \
                if (PAIRED_ARG) { \
                    [[dont_unroll]] for (uint _pgsu_base = 0u; _pgsu_base < _pgsu_count; _pgsu_base += (LANES_ARG)) { \
                        const uint _pgsu_local = _pgsu_base + _pgsu_sub; \
                        if (_pgsu_packets % (LANES_ARG) == 0u || _pgsu_local < _pgsu_count) { \
                            projection_gemv_step(_pgsu_uk, (R_ROWS_ARG), (MAXM_ARG), (F32_ARG), (ARITHMETIC_ARG), _pgsu_in.act, _pgsu_u, _pgsu_first_row, _pgsu_rows, \
                                _pgsu_first + _pgsu_local, _pgsu_local, _pgsu_m_rows, _pgsu_chunk, _pgsu_word, TOTALS2_ACC); \
                        } \
                    } \
                } \
            } \
        } \
        PROJECTION_GEMV_REDUCE_ROW(0u, (R_ROWS_ARG), (MAXM_ARG), _pgsu_m_rows, (LANES_ARG), (PAIRED_ARG), (TOTALS_ACC).lo0, (TOTALS_ACC).hi0, (TOTALS2_ACC).lo0, (TOTALS2_ACC).hi0) \
        PROJECTION_GEMV_REDUCE_ROW(1u, (R_ROWS_ARG), (MAXM_ARG), _pgsu_m_rows, (LANES_ARG), (PAIRED_ARG), (TOTALS_ACC).lo1, (TOTALS_ACC).hi1, (TOTALS2_ACC).lo1, (TOTALS2_ACC).hi1) \
        PROJECTION_GEMV_REDUCE_ROW(2u, (R_ROWS_ARG), (MAXM_ARG), _pgsu_m_rows, (LANES_ARG), (PAIRED_ARG), (TOTALS_ACC).lo2, (TOTALS_ACC).hi2, (TOTALS2_ACC).lo2, (TOTALS2_ACC).hi2) \
        PROJECTION_GEMV_REDUCE_ROW(3u, (R_ROWS_ARG), (MAXM_ARG), _pgsu_m_rows, (LANES_ARG), (PAIRED_ARG), (TOTALS_ACC).lo3, (TOTALS_ACC).hi3, (TOTALS2_ACC).lo3, (TOTALS2_ACC).hi3) \
    } while (false)

// The GEMV of one segment.
#define projection_gemv(WK_ARG, UK_ARG, PAIRED_ARG, R_ROWS_ARG, LANES_ARG, MAXM_ARG, F32_ARG, ARITHMETIC_ARG, \
    NORM_ARG, IN_ARG, OUT_ARG, W_ARG, U_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, TILE_ARG) \
    do { \
        const projection_prologue _pgv_in = (IN_ARG); \
        const projection_epilogue _pgv_out = (OUT_ARG); \
        const projection_weights _pgv_w = (W_ARG), _pgv_u = (U_ARG); \
        const uint _pgv_m_rows = (M_ROWS_ARG), _pgv_rows = (ROWS_ARG), _pgv_k = (K_ARG), _pgv_tile = (TILE_ARG); \
        if ((NORM_ARG) == PROJECTION_NORM_SHARED) \
            projection_gemv_squares(_pgv_in, _pgv_m_rows); \
        projection_gemv_acc _pgv_totals, _pgv_totals2; \
        projection_gemv_sums((WK_ARG), (UK_ARG), (PAIRED_ARG), (R_ROWS_ARG), (LANES_ARG), (MAXM_ARG), (F32_ARG), (ARITHMETIC_ARG), \
            (NORM_ARG), _pgv_in, _pgv_w, _pgv_u, _pgv_m_rows, _pgv_rows, _pgv_k, _pgv_tile, _pgv_totals, _pgv_totals2); \
        const uint _pgv_sub = SEISMIC_LANE % (LANES_ARG); \
        const uint _pgv_first_row = projection_gemv_first_row((R_ROWS_ARG), (LANES_ARG), _pgv_tile); \
        const uint _pgv_count = (R_ROWS_ARG) * (MAXM_ARG); \
        [[dont_unroll]] for (uint _pgv_base = 0u; _pgv_base < _pgv_count; _pgv_base += (LANES_ARG)) { \
            const uint _pgv_idx = _pgv_base + _pgv_sub; \
            if (_pgv_idx < _pgv_count) { \
                const uint _pgv_r = _pgv_idx / (MAXM_ARG); \
                const uint _pgv_m = _pgv_idx % (MAXM_ARG); \
                if (_pgv_m < _pgv_m_rows && _pgv_first_row + _pgv_r < _pgv_rows) { \
                    const float _pgv_first = projection_gemv_acc_get(_pgv_totals, _pgv_r, _pgv_m); \
                    if (PAIRED_ARG) \
                        projection_put_pair(_pgv_out, _pgv_m, _pgv_first_row + _pgv_r, _pgv_first, projection_gemv_acc_get(_pgv_totals2, _pgv_r, _pgv_m)); \
                    else \
                        projection_put(_pgv_out, _pgv_m, _pgv_first_row + _pgv_r, _pgv_first); \
                } \
            } \
        } \
    } while (false)



// ---------------------------------------------------------------------------
// Reference-order (`ordered`) forms (`projection_ordered_stage_row`,
// `projection_ordered_gemv`, `projection_ordered_gemm`): 8-lane dot products
// matching the CPU reference order bit for bit.

#define PROJECTION_ORD_STAGE_LOAD_CH(CH_LIT, R0_VAR, R1_VAR) \
    do { \
        R0_VAR = vec4(0.0); \
        R1_VAR = vec4(0.0); \
        const uint _posl_c = ((CH_LIT) * 256u + _pos_tid) * 8u; \
        if (_posl_c + 8u <= _pos_in.columns) { \
            R0_VAR = stored_vec4_at(_pos_in.x, _pos_row + uint64_t(_posl_c)); \
            R1_VAR = stored_vec4_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 4u)); \
        } else if (_posl_c < _pos_in.columns) { \
            if (_posl_c + 4u <= _pos_in.columns) { \
                R0_VAR = stored_vec4_at(_pos_in.x, _pos_row + uint64_t(_posl_c)); \
            } else { \
                R0_VAR = vec4( \
                    _posl_c + 0u < _pos_in.columns ? stored_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 0u)) : 0.0, \
                    _posl_c + 1u < _pos_in.columns ? stored_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 1u)) : 0.0, \
                    _posl_c + 2u < _pos_in.columns ? stored_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 2u)) : 0.0, \
                    _posl_c + 3u < _pos_in.columns ? stored_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 3u)) : 0.0); \
            } \
            R1_VAR = vec4( \
                _posl_c + 4u < _pos_in.columns ? stored_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 4u)) : 0.0, \
                _posl_c + 5u < _pos_in.columns ? stored_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 5u)) : 0.0, \
                _posl_c + 6u < _pos_in.columns ? stored_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 6u)) : 0.0, \
                _posl_c + 7u < _pos_in.columns ? stored_at(_pos_in.x, _pos_row + uint64_t(_posl_c + 7u)) : 0.0); \
        } \
    } while (false)

#define PROJECTION_ORD_STAGE_SH_CH(CH_LIT, R0_VAR, R1_VAR) \
    do { \
        const uint _poss_slot = (CH_LIT) * 256u + _pos_tid; \
        if (_poss_slot >= _pos_bs && _poss_slot < _pos_bs + 64u) { \
            const uint _poss_off = 4u + (_poss_slot - _pos_bs) * 8u; \
            PROJECTION_SH_F32_STORE(_poss_off + 0u, (R0_VAR).x); \
            PROJECTION_SH_F32_STORE(_poss_off + 1u, (R0_VAR).y); \
            PROJECTION_SH_F32_STORE(_poss_off + 2u, (R0_VAR).z); \
            PROJECTION_SH_F32_STORE(_poss_off + 3u, (R0_VAR).w); \
            PROJECTION_SH_F32_STORE(_poss_off + 4u, (R1_VAR).x); \
            PROJECTION_SH_F32_STORE(_poss_off + 5u, (R1_VAR).y); \
            PROJECTION_SH_F32_STORE(_poss_off + 6u, (R1_VAR).z); \
            PROJECTION_SH_F32_STORE(_poss_off + 7u, (R1_VAR).w); \
        } \
    } while (false)

#define PROJECTION_ORD_STAGE_PUT_CH(CH_LIT, R0_VAR, R1_VAR) \
    do { \
        const uint _posp_c = ((CH_LIT) * 256u + _pos_tid) * 8u; \
        if (_posp_c + 8u <= _pos_in.columns && _pos_fast_put) { \
            vec4 _posp_ne, _posp_no; \
            if (_pos_fast_norm) { \
                element_load8(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c), _posp_ne, _posp_no); \
            } else { \
                _posp_ne = vec4( \
                    element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 0u) * _pos_in.norm_stride), \
                    element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 2u) * _pos_in.norm_stride), \
                    element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 4u) * _pos_in.norm_stride), \
                    element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 6u) * _pos_in.norm_stride)); \
                _posp_no = vec4( \
                    element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 1u) * _pos_in.norm_stride), \
                    element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 3u) * _pos_in.norm_stride), \
                    element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 5u) * _pos_in.norm_stride), \
                    element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 7u) * _pos_in.norm_stride)); \
            } \
            const vec4 _posp_e = vec4((R0_VAR).x, (R0_VAR).z, (R1_VAR).x, (R1_VAR).z) * _pos_inv * _posp_ne; \
            const vec4 _posp_o = vec4((R0_VAR).y, (R0_VAR).w, (R1_VAR).y, (R1_VAR).w) * _pos_inv * _posp_no; \
            const vec4 _posp_even = vec4( \
                element_round(_pos_in.act, _posp_e.x), element_round(_pos_in.act, _posp_e.y), \
                element_round(_pos_in.act, _posp_e.z), element_round(_pos_in.act, _posp_e.w)); \
            const vec4 _posp_odd = vec4( \
                element_round(_pos_in.act, _posp_o.x), element_round(_pos_in.act, _posp_o.y), \
                element_round(_pos_in.act, _posp_o.z), element_round(_pos_in.act, _posp_o.w)); \
            out_put8(_pos_out, _pos_out_row + uint64_t(_posp_c), _posp_even, _posp_odd); \
        } else if (_posp_c < _pos_in.columns) { \
            if (_posp_c + 0u < _pos_in.columns) out_put(_pos_out, _pos_out_row + uint64_t(_posp_c + 0u) * _pos_s1, element_round(_pos_in.act, (R0_VAR).x * _pos_inv * element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 0u) * _pos_in.norm_stride))); \
            if (_posp_c + 1u < _pos_in.columns) out_put(_pos_out, _pos_out_row + uint64_t(_posp_c + 1u) * _pos_s1, element_round(_pos_in.act, (R0_VAR).y * _pos_inv * element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 1u) * _pos_in.norm_stride))); \
            if (_posp_c + 2u < _pos_in.columns) out_put(_pos_out, _pos_out_row + uint64_t(_posp_c + 2u) * _pos_s1, element_round(_pos_in.act, (R0_VAR).z * _pos_inv * element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 2u) * _pos_in.norm_stride))); \
            if (_posp_c + 3u < _pos_in.columns) out_put(_pos_out, _pos_out_row + uint64_t(_posp_c + 3u) * _pos_s1, element_round(_pos_in.act, (R0_VAR).w * _pos_inv * element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 3u) * _pos_in.norm_stride))); \
            if (_posp_c + 4u < _pos_in.columns) out_put(_pos_out, _pos_out_row + uint64_t(_posp_c + 4u) * _pos_s1, element_round(_pos_in.act, (R1_VAR).x * _pos_inv * element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 4u) * _pos_in.norm_stride))); \
            if (_posp_c + 5u < _pos_in.columns) out_put(_pos_out, _pos_out_row + uint64_t(_posp_c + 5u) * _pos_s1, element_round(_pos_in.act, (R1_VAR).y * _pos_inv * element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 5u) * _pos_in.norm_stride))); \
            if (_posp_c + 6u < _pos_in.columns) out_put(_pos_out, _pos_out_row + uint64_t(_posp_c + 6u) * _pos_s1, element_round(_pos_in.act, (R1_VAR).z * _pos_inv * element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 6u) * _pos_in.norm_stride))); \
            if (_posp_c + 7u < _pos_in.columns) out_put(_pos_out, _pos_out_row + uint64_t(_posp_c + 7u) * _pos_s1, element_round(_pos_in.act, (R1_VAR).w * _pos_inv * element_at(_pos_in.norm_kind, _pos_in.norm, uint64_t(_posp_c + 7u) * _pos_in.norm_stride))); \
        } \
    } while (false)

#define projection_ordered_stage_row(IN_ARG, M_ARG, OUT_ARG, S0_ARG, S1_ARG) \
    do { \
        const projection_prologue _pos_in = (IN_ARG); \
        const uint _pos_m = (M_ARG); \
        const Out _pos_out = (OUT_ARG); \
        const uint64_t _pos_s0 = (S0_ARG), _pos_s1 = (S1_ARG); \
        const uint _pos_tid = SEISMIC_THREAD, _pos_threads = SEISMIC_SUBGROUPS * 32u; \
        const uint64_t _pos_out_row = uint64_t(_pos_m) * _pos_s0; \
        bool _pos_done = false; \
        if (_pos_in.kind == PROJECTION_ORDERED_RMS && _pos_in.columns > 0u && _pos_in.columns <= 8192u \
            && _pos_in.x1 == 1ul && _pos_threads == 256u) { \
            const uint64_t _pos_row = uint64_t(projection_row(_pos_in.rows, _pos_m)) * _pos_in.x0; \
            if (stored_aligned16(stored_offset(_pos_in.x, _pos_row))) { \
                vec4 _pos_r00, _pos_r01, _pos_r02, _pos_r03; \
                vec4 _pos_r10, _pos_r11, _pos_r12, _pos_r13; \
                PROJECTION_ORD_STAGE_LOAD_CH(0u, _pos_r00, _pos_r10); \
                PROJECTION_ORD_STAGE_LOAD_CH(1u, _pos_r01, _pos_r11); \
                PROJECTION_ORD_STAGE_LOAD_CH(2u, _pos_r02, _pos_r12); \
                PROJECTION_ORD_STAGE_LOAD_CH(3u, _pos_r03, _pos_r13); \
                const uint _pos_gid = _pos_tid >> 3u, _pos_u = _pos_tid & 7u; \
                float _pos_sum = 0.0; \
                for (uint _pos_bs = 0u; _pos_bs * 8u < _pos_in.columns; _pos_bs += 64u) { \
                    if (_pos_bs > 0u) \
                        barrier(); \
                    PROJECTION_ORD_STAGE_SH_CH(0u, _pos_r00, _pos_r10); \
                    PROJECTION_ORD_STAGE_SH_CH(1u, _pos_r01, _pos_r11); \
                    PROJECTION_ORD_STAGE_SH_CH(2u, _pos_r02, _pos_r12); \
                    PROJECTION_ORD_STAGE_SH_CH(3u, _pos_r03, _pos_r13); \
                    barrier(); \
                    if (_pos_gid == 0u) { \
                        const uint _pos_lim = min(_pos_in.columns - _pos_bs * 8u, 512u); \
                        _pos_sum = projection_ordered_accumulate_sram8(4u, _pos_lim, _pos_u, _pos_sum); \
                    } \
                } \
                float _pos_total_sq; \
                PROJECTION_ORDERED_COMBINE8_INLINE(_pos_sum, _pos_total_sq); \
                if (_pos_tid == 0u) \
                    PROJECTION_SH_F32_STORE(0u, seismic_div_rn(1.0, sqrt(seismic_div_rn(_pos_total_sq, float(_pos_in.columns)) + _pos_in.eps))); \
                barrier(); \
                const float _pos_inv = PROJECTION_SH_F32_LOAD(0u); \
                const bool _pos_fast_put = _pos_s1 == 1ul && stored_aligned16(out_stored(_pos_out, _pos_out_row)); \
                const bool _pos_fast_norm = _pos_in.norm_stride == 1ul && (_pos_in.norm & 15ul) == 0ul; \
                PROJECTION_ORD_STAGE_PUT_CH(0u, _pos_r00, _pos_r10); \
                PROJECTION_ORD_STAGE_PUT_CH(1u, _pos_r01, _pos_r11); \
                PROJECTION_ORD_STAGE_PUT_CH(2u, _pos_r02, _pos_r12); \
                PROJECTION_ORD_STAGE_PUT_CH(3u, _pos_r03, _pos_r13); \
                _pos_done = true; \
            } \
        } \
        if (!_pos_done) { \
            projection_ordered_inverses(_pos_in, 1u, 0u, 1u, _pos_m, true, 4u); \
            const float _pos_inv = PROJECTION_SH_F32_LOAD(0u); \
            if (_pos_s1 == 1ul && stored_aligned16(out_stored(_pos_out, _pos_out_row))) { \
                const uint _pos_k8 = _pos_in.columns & ~7u; \
                for (uint _pos_c = _pos_tid * 8u; _pos_c < _pos_k8; _pos_c += _pos_threads * 8u) { \
                    vec4 _pos_e, _pos_o; \
                    projection_load8(_pos_in, _pos_m, _pos_c, _pos_inv, _pos_e, _pos_o); \
                    out_put8(_pos_out, _pos_out_row + uint64_t(_pos_c), _pos_e, _pos_o); \
                } \
                for (uint _pos_c = _pos_k8 + _pos_tid; _pos_c < _pos_in.columns; _pos_c += _pos_threads) \
                    out_put(_pos_out, _pos_out_row + uint64_t(_pos_c), projection_ordered_at(_pos_in, _pos_m, _pos_c, _pos_inv)); \
            } else { \
                for (uint _pos_c = _pos_tid; _pos_c < _pos_in.columns; _pos_c += _pos_threads) \
                    out_put(_pos_out, _pos_out_row + uint64_t(_pos_c) * _pos_s1, projection_ordered_at(_pos_in, _pos_m, _pos_c, _pos_inv)); \
            } \
        } \
    } while (false)

#define PROJECTION_ORD_SWAP(A_VAR, B_VAR, COND, MASK) \
    do { \
        const float _posw_send = (COND) ? (A_VAR) : (B_VAR); \
        const float _posw_recv = subgroupShuffleXor(_posw_send, (MASK)); \
        if (COND) A_VAR = _posw_recv; else B_VAR = _posw_recv; \
    } while (false)

#define PROJECTION_ORDERED_TRANSPOSE8_INLINE(V0, V1, V2, V3, V4, V5, V6, V7, U) \
    do { \
        const bool _pot_b0 = ((U) & 1u) != 0u; \
        PROJECTION_ORD_SWAP(V0, V1, _pot_b0, 1u); \
        PROJECTION_ORD_SWAP(V2, V3, _pot_b0, 1u); \
        PROJECTION_ORD_SWAP(V4, V5, _pot_b0, 1u); \
        PROJECTION_ORD_SWAP(V6, V7, _pot_b0, 1u); \
        const bool _pot_b1 = ((U) & 2u) != 0u; \
        PROJECTION_ORD_SWAP(V0, V2, _pot_b1, 2u); \
        PROJECTION_ORD_SWAP(V1, V3, _pot_b1, 2u); \
        PROJECTION_ORD_SWAP(V4, V6, _pot_b1, 2u); \
        PROJECTION_ORD_SWAP(V5, V7, _pot_b1, 2u); \
        const bool _pot_b2 = ((U) & 4u) != 0u; \
        PROJECTION_ORD_SWAP(V0, V4, _pot_b2, 4u); \
        PROJECTION_ORD_SWAP(V1, V5, _pot_b2, 4u); \
        PROJECTION_ORD_SWAP(V2, V6, _pot_b2, 4u); \
        PROJECTION_ORD_SWAP(V3, V7, _pot_b2, 4u); \
    } while (false)

#if SEISMIC_CONST_VERIFY_ROWS > 16
#error "projection_ordered_gemv supports at most 16 VERIFY_ROWS"
#endif

struct projection_ord_acc {
    vec4 r0, r1, r2, r3;
};

void projection_ord_fma_step(uint m, uint maxm, uint col, float w_val, inout projection_ord_acc acc) {
    if (0u < maxm && 0u < m) acc.r0.x = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 0u * 256u + col), w_val, acc.r0.x);
    if (1u < maxm && 1u < m) acc.r0.y = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 1u * 256u + col), w_val, acc.r0.y);
    if (2u < maxm && 2u < m) acc.r0.z = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 2u * 256u + col), w_val, acc.r0.z);
    if (3u < maxm && 3u < m) acc.r0.w = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 3u * 256u + col), w_val, acc.r0.w);
    if (4u < maxm && 4u < m) acc.r1.x = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 4u * 256u + col), w_val, acc.r1.x);
    if (5u < maxm && 5u < m) acc.r1.y = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 5u * 256u + col), w_val, acc.r1.y);
    if (6u < maxm && 6u < m) acc.r1.z = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 6u * 256u + col), w_val, acc.r1.z);
    if (7u < maxm && 7u < m) acc.r1.w = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 7u * 256u + col), w_val, acc.r1.w);
    if (8u < maxm && 8u < m) acc.r2.x = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 8u * 256u + col), w_val, acc.r2.x);
    if (9u < maxm && 9u < m) acc.r2.y = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 9u * 256u + col), w_val, acc.r2.y);
    if (10u < maxm && 10u < m) acc.r2.z = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 10u * 256u + col), w_val, acc.r2.z);
    if (11u < maxm && 11u < m) acc.r2.w = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 11u * 256u + col), w_val, acc.r2.w);
    if (12u < maxm && 12u < m) acc.r3.x = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 12u * 256u + col), w_val, acc.r3.x);
    if (13u < maxm && 13u < m) acc.r3.y = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 13u * 256u + col), w_val, acc.r3.y);
    if (14u < maxm && 14u < m) acc.r3.z = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 14u * 256u + col), w_val, acc.r3.z);
    if (15u < maxm && 15u < m) acc.r3.w = seismic_fma_rn(PROJECTION_SH_F32_LOAD(64u + 15u * 256u + col), w_val, acc.r3.w);
}

#define PROJECTION_ORD_STEP_S_TAIL(S_LIT, MAXM_EXPR, W_VAL) \
    do { \
        const uint _pog_col = _pog_sub + 8u * (S_LIT) + _pog_u; \
        if (_pog_col < _pog_chunk) \
            projection_ord_fma_step(_pog_m, (MAXM_EXPR), _pog_col, (W_VAL), _pog_acc); \
    } while (false)

#define PROJECTION_ORD_PUT_ONE(R_LIT, MAXM_EXPR, VAL_EXPR) \
    if ((R_LIT) < (MAXM_EXPR) && (R_LIT) < uint(SEISMIC_CONST_VERIFY_ROWS)) { \
        if ((R_LIT) < _pog_m) { \
            float _pog_sum; \
            PROJECTION_ORDERED_COMBINE8_INLINE((VAL_EXPR), _pog_sum); \
            if (_pog_w_row < _pog_n && _pog_u == 0u) \
                projection_put(_pog_out, (R_LIT), _pog_w_row, _pog_sum); \
        } \
    }

#define projection_ordered_gemv(KIND_ARG, PUBLISH_ARG, MAXM_ARG, IN_ARG, OUT_ARG, W_ARG, PUB_OUT_ARG, PUB_S0_ARG, \
    PUB_S1_ARG, PUB_ROWS_ARG, M_ARG, N_ARG, K_ARG, LOCAL_TILE_ARG) \
    do { \
        const int _pog_kind = (KIND_ARG); \
        const bool _pog_pub_rows = (PUB_ROWS_ARG); \
        const projection_prologue _pog_in = (IN_ARG); \
        const projection_epilogue _pog_out = (OUT_ARG); \
        const projection_weights _pog_w = (W_ARG); \
        const Out _pog_pub_out = (PUB_OUT_ARG); \
        const uint64_t _pog_pub_s0 = (PUB_S0_ARG), _pog_pub_s1 = (PUB_S1_ARG); \
        const uint _pog_m = (M_ARG), _pog_n = (N_ARG), _pog_k = (K_ARG), _pog_tile = (LOCAL_TILE_ARG); \
        const uint _pog_sg = SEISMIC_SUBGROUP, _pog_lane = SEISMIC_LANE; \
        const uint _pog_tid = _pog_sg * 32u + _pog_lane, _pog_threads = SEISMIC_SUBGROUPS * 32u; \
        const uint _pog_q = _pog_lane >> 3u, _pog_u = _pog_lane & 7u; \
        const uint _pog_groups = SEISMIC_SUBGROUPS * 4u; \
        projection_ordered_inverses(_pog_in, _pog_m, 0u, 1u, 0u, true, 64u); \
        const uint _pog_w_row = _pog_tile * _pog_groups + _pog_sg * 4u + _pog_q; \
        const uint _pog_hw_first_row = _pog_tile * _pog_groups + 4u * SEISMIC_HARDWARE_SUBGROUP; \
        projection_ord_acc _pog_acc = projection_ord_acc(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0)); \
        for (uint _pog_k0 = 0u; _pog_k0 < _pog_k; _pog_k0 += 256u) { \
            const uint _pog_chunk = min(256u, _pog_k - _pog_k0); \
            for (uint _pog_idx = _pog_tid; _pog_idx < _pog_m * _pog_chunk; _pog_idx += _pog_threads) { \
                const uint _pog_r = _pog_chunk == 256u ? (_pog_idx >> 8u) : (_pog_idx / _pog_chunk); \
                const uint _pog_c = _pog_chunk == 256u ? (_pog_idx & 255u) : (_pog_idx % _pog_chunk); \
                const float _pog_val = projection_ordered_at(_pog_in, _pog_r, _pog_k0 + _pog_c, PROJECTION_SH_F32_LOAD(_pog_r)); \
                PROJECTION_SH_F32_STORE(64u + _pog_r * 256u + _pog_c, _pog_val); \
                if ((PUBLISH_ARG) && _pog_pub_rows) \
                    out_put(_pog_pub_out, uint64_t(_pog_r) * _pog_pub_s0 + uint64_t(_pog_k0 + _pog_c) * _pog_pub_s1, _pog_val); \
            } \
            barrier(); \
            if (_pog_hw_first_row < _pog_n) { \
                for (uint _pog_sub = 0u; _pog_sub < _pog_chunk; _pog_sub += 64u) { \
                    const uint _pog_p_own = (_pog_k0 + _pog_sub) / 32u + (_pog_u >> 2u); \
                    const uint _pog_s_own = _pog_u & 3u; \
                    const uint _pog_base_col = _pog_k0 + _pog_sub + 8u * _pog_u; \
                    float _pog_wt0 = 0.0, _pog_wt1 = 0.0, _pog_wt2 = 0.0, _pog_wt3 = 0.0; \
                    float _pog_wt4 = 0.0, _pog_wt5 = 0.0, _pog_wt6 = 0.0, _pog_wt7 = 0.0; \
                    if (_pog_w_row < _pog_n && _pog_base_col < _pog_k) { \
                        const packets_packet _pog_pkt = projection_packet(_pog_kind, _pog_w, _pog_w_row, _pog_p_own); \
                        vec4 _pog_even, _pog_odd; \
                        packets_exact_values(_pog_kind, _pog_pkt, _pog_s_own, _pog_even, _pog_odd); \
                        _pog_wt0 = (_pog_base_col + 0u < _pog_k) ? _pog_even.x : 0.0; \
                        _pog_wt1 = (_pog_base_col + 1u < _pog_k) ? _pog_odd.x  : 0.0; \
                        _pog_wt2 = (_pog_base_col + 2u < _pog_k) ? _pog_even.y : 0.0; \
                        _pog_wt3 = (_pog_base_col + 3u < _pog_k) ? _pog_odd.y  : 0.0; \
                        _pog_wt4 = (_pog_base_col + 4u < _pog_k) ? _pog_even.z : 0.0; \
                        _pog_wt5 = (_pog_base_col + 5u < _pog_k) ? _pog_odd.z  : 0.0; \
                        _pog_wt6 = (_pog_base_col + 6u < _pog_k) ? _pog_even.w : 0.0; \
                        _pog_wt7 = (_pog_base_col + 7u < _pog_k) ? _pog_odd.w  : 0.0; \
                    } \
                    PROJECTION_ORDERED_TRANSPOSE8_INLINE(_pog_wt0, _pog_wt1, _pog_wt2, _pog_wt3, _pog_wt4, _pog_wt5, _pog_wt6, _pog_wt7, _pog_u); \
                    if (_pog_w_row < _pog_n) { \
                        if (_pog_sub + 64u <= _pog_chunk) { \
                            projection_ord_fma_step(_pog_m, (MAXM_ARG), _pog_sub + 0u + _pog_u, _pog_wt0, _pog_acc); \
                            projection_ord_fma_step(_pog_m, (MAXM_ARG), _pog_sub + 8u + _pog_u, _pog_wt1, _pog_acc); \
                            projection_ord_fma_step(_pog_m, (MAXM_ARG), _pog_sub + 16u + _pog_u, _pog_wt2, _pog_acc); \
                            projection_ord_fma_step(_pog_m, (MAXM_ARG), _pog_sub + 24u + _pog_u, _pog_wt3, _pog_acc); \
                            projection_ord_fma_step(_pog_m, (MAXM_ARG), _pog_sub + 32u + _pog_u, _pog_wt4, _pog_acc); \
                            projection_ord_fma_step(_pog_m, (MAXM_ARG), _pog_sub + 40u + _pog_u, _pog_wt5, _pog_acc); \
                            projection_ord_fma_step(_pog_m, (MAXM_ARG), _pog_sub + 48u + _pog_u, _pog_wt6, _pog_acc); \
                            projection_ord_fma_step(_pog_m, (MAXM_ARG), _pog_sub + 56u + _pog_u, _pog_wt7, _pog_acc); \
                        } else { \
                            PROJECTION_ORD_STEP_S_TAIL(0u, (MAXM_ARG), _pog_wt0); \
                            PROJECTION_ORD_STEP_S_TAIL(1u, (MAXM_ARG), _pog_wt1); \
                            PROJECTION_ORD_STEP_S_TAIL(2u, (MAXM_ARG), _pog_wt2); \
                            PROJECTION_ORD_STEP_S_TAIL(3u, (MAXM_ARG), _pog_wt3); \
                            PROJECTION_ORD_STEP_S_TAIL(4u, (MAXM_ARG), _pog_wt4); \
                            PROJECTION_ORD_STEP_S_TAIL(5u, (MAXM_ARG), _pog_wt5); \
                            PROJECTION_ORD_STEP_S_TAIL(6u, (MAXM_ARG), _pog_wt6); \
                            PROJECTION_ORD_STEP_S_TAIL(7u, (MAXM_ARG), _pog_wt7); \
                        } \
                    } \
                } \
            } \
            barrier(); \
        } \
        PROJECTION_ORD_PUT_ONE(0u, (MAXM_ARG), _pog_acc.r0.x) PROJECTION_ORD_PUT_ONE(1u, (MAXM_ARG), _pog_acc.r0.y) \
        PROJECTION_ORD_PUT_ONE(2u, (MAXM_ARG), _pog_acc.r0.z) PROJECTION_ORD_PUT_ONE(3u, (MAXM_ARG), _pog_acc.r0.w) \
        PROJECTION_ORD_PUT_ONE(4u, (MAXM_ARG), _pog_acc.r1.x) PROJECTION_ORD_PUT_ONE(5u, (MAXM_ARG), _pog_acc.r1.y) \
        PROJECTION_ORD_PUT_ONE(6u, (MAXM_ARG), _pog_acc.r1.z) PROJECTION_ORD_PUT_ONE(7u, (MAXM_ARG), _pog_acc.r1.w) \
        PROJECTION_ORD_PUT_ONE(8u, (MAXM_ARG), _pog_acc.r2.x) PROJECTION_ORD_PUT_ONE(9u, (MAXM_ARG), _pog_acc.r2.y) \
        PROJECTION_ORD_PUT_ONE(10u, (MAXM_ARG), _pog_acc.r2.z) PROJECTION_ORD_PUT_ONE(11u, (MAXM_ARG), _pog_acc.r2.w) \
        PROJECTION_ORD_PUT_ONE(12u, (MAXM_ARG), _pog_acc.r3.x) PROJECTION_ORD_PUT_ONE(13u, (MAXM_ARG), _pog_acc.r3.y) \
        PROJECTION_ORD_PUT_ONE(14u, (MAXM_ARG), _pog_acc.r3.z) PROJECTION_ORD_PUT_ONE(15u, (MAXM_ARG), _pog_acc.r3.w) \
    } while (false)

#define PROJECTION_ORD_GEMM_FMA_ROW(ACC_LO, ACC_HI, XVAL, WC0, WC1) \
    do { \
        ACC_LO = vec4( \
            seismic_fma_rn((XVAL), (WC0).x, (ACC_LO).x), \
            seismic_fma_rn((XVAL), (WC0).y, (ACC_LO).y), \
            seismic_fma_rn((XVAL), (WC0).z, (ACC_LO).z), \
            seismic_fma_rn((XVAL), (WC0).w, (ACC_LO).w)); \
        ACC_HI = vec4( \
            seismic_fma_rn((XVAL), (WC1).x, (ACC_HI).x), \
            seismic_fma_rn((XVAL), (WC1).y, (ACC_HI).y), \
            seismic_fma_rn((XVAL), (WC1).z, (ACC_HI).z), \
            seismic_fma_rn((XVAL), (WC1).w, (ACC_HI).w)); \
    } while (false)

#define PROJECTION_ORD_GEMM_STEP_S(S_LIT, CX0_COMP, CX1_COMP) \
    do { \
        const float _pom_x0 = seismic_shuffle((CX0_COMP), _pom_u); \
        const float _pom_x1 = seismic_shuffle((CX0_COMP), 8u + _pom_u); \
        const float _pom_x2 = seismic_shuffle((CX0_COMP), 16u + _pom_u); \
        const float _pom_x3 = seismic_shuffle((CX0_COMP), 24u + _pom_u); \
        float _pom_y0 = 0.0, _pom_y1 = 0.0, _pom_y2 = 0.0, _pom_y3 = 0.0; \
        bool _pom_hi; \
        if (seismic_steer(_pom_hi, _pom_has_hi)) { \
            _pom_y0 = seismic_shuffle((CX1_COMP), _pom_u); \
            _pom_y1 = seismic_shuffle((CX1_COMP), 8u + _pom_u); \
            _pom_y2 = seismic_shuffle((CX1_COMP), 16u + _pom_u); \
            _pom_y3 = seismic_shuffle((CX1_COMP), 24u + _pom_u); \
        } \
        if (_pom_lo && _pom_has_cols && (_pom_k0 + 32u <= _pom_k || _pom_k0 + 8u * (S_LIT) + _pom_u < _pom_k)) { \
            const uint _pom_roff = _pom_cur_buf + (8u * (S_LIT) + _pom_u) * 36u + 8u * _pom_gn; \
            const vec4 _pom_wc0 = vec4( \
                PROJECTION_SH_F32_LOAD(_pom_roff + 0u), PROJECTION_SH_F32_LOAD(_pom_roff + 1u), \
                PROJECTION_SH_F32_LOAD(_pom_roff + 2u), PROJECTION_SH_F32_LOAD(_pom_roff + 3u)); \
            const vec4 _pom_wc1 = vec4( \
                PROJECTION_SH_F32_LOAD(_pom_roff + 4u), PROJECTION_SH_F32_LOAD(_pom_roff + 5u), \
                PROJECTION_SH_F32_LOAD(_pom_roff + 6u), PROJECTION_SH_F32_LOAD(_pom_roff + 7u)); \
            PROJECTION_ORD_GEMM_FMA_ROW(_pom_a0_0l, _pom_a0_0h, _pom_x0, _pom_wc0, _pom_wc1); \
            PROJECTION_ORD_GEMM_FMA_ROW(_pom_a0_1l, _pom_a0_1h, _pom_x1, _pom_wc0, _pom_wc1); \
            PROJECTION_ORD_GEMM_FMA_ROW(_pom_a0_2l, _pom_a0_2h, _pom_x2, _pom_wc0, _pom_wc1); \
            PROJECTION_ORD_GEMM_FMA_ROW(_pom_a0_3l, _pom_a0_3h, _pom_x3, _pom_wc0, _pom_wc1); \
            if (_pom_has_hi) { \
                PROJECTION_ORD_GEMM_FMA_ROW(_pom_a1_0l, _pom_a1_0h, _pom_y0, _pom_wc0, _pom_wc1); \
                PROJECTION_ORD_GEMM_FMA_ROW(_pom_a1_1l, _pom_a1_1h, _pom_y1, _pom_wc0, _pom_wc1); \
                PROJECTION_ORD_GEMM_FMA_ROW(_pom_a1_2l, _pom_a1_2h, _pom_y2, _pom_wc0, _pom_wc1); \
                PROJECTION_ORD_GEMM_FMA_ROW(_pom_a1_3l, _pom_a1_3h, _pom_y3, _pom_wc0, _pom_wc1); \
            } \
        } \
    } while (false)

#define PROJECTION_ORD_GEMM_PUB_ONE(OUT_R, J_LIT, VAL) \
    do { \
        float _pomp_sum; \
        PROJECTION_ORDERED_COMBINE8_INLINE((VAL), _pomp_sum); \
        const uint _pomp_c = _pom_tn * 32u + 8u * _pom_gn + (J_LIT); \
        if (_pom_u == 0u && (OUT_R) < _pom_m && _pomp_c < _pom_n) \
            projection_put(_pom_out, (OUT_R), _pomp_c, _pomp_sum); \
    } while (false)

#define PROJECTION_ORD_GEMM_PUB_ROW(OUT_R, ACC_LO, ACC_HI) \
    do { \
        PROJECTION_ORD_GEMM_PUB_ONE((OUT_R), 0u, (ACC_LO).x); \
        PROJECTION_ORD_GEMM_PUB_ONE((OUT_R), 1u, (ACC_LO).y); \
        PROJECTION_ORD_GEMM_PUB_ONE((OUT_R), 2u, (ACC_LO).z); \
        PROJECTION_ORD_GEMM_PUB_ONE((OUT_R), 3u, (ACC_LO).w); \
        PROJECTION_ORD_GEMM_PUB_ONE((OUT_R), 4u, (ACC_HI).x); \
        PROJECTION_ORD_GEMM_PUB_ONE((OUT_R), 5u, (ACC_HI).y); \
        PROJECTION_ORD_GEMM_PUB_ONE((OUT_R), 6u, (ACC_HI).z); \
        PROJECTION_ORD_GEMM_PUB_ONE((OUT_R), 7u, (ACC_HI).w); \
    } while (false)

#define projection_ordered_gemm(KIND_ARG, IN_ARG, OUT_ARG, W_ARG, M_ARG, N_ARG, K_ARG, TILE_M_ARG, TILE_N_ARG) \
    do { \
        const int _pom_kind = (KIND_ARG); \
        const projection_prologue _pom_in = (IN_ARG); \
        const projection_epilogue _pom_out = (OUT_ARG); \
        const projection_weights _pom_w = (W_ARG); \
        const uint _pom_m = (M_ARG), _pom_n = (N_ARG), _pom_k = (K_ARG); \
        const uint _pom_tm = (TILE_M_ARG), _pom_tn = (TILE_N_ARG); \
        const uint _pom_sg = SEISMIC_SUBGROUP, _pom_lane = SEISMIC_LANE; \
        const uint _pom_gn = _pom_lane >> 3u, _pom_u = _pom_lane & 7u; \
        const uint _pom_act_lo = _pom_tm * 64u + _pom_sg * 4u; \
        const uint _pom_act_hi = _pom_act_lo + 32u; \
        const bool _pom_has_lo = _pom_act_lo < _pom_m; \
        const bool _pom_has_hi = _pom_act_hi < _pom_m; \
        const bool _pom_has_cols = (_pom_tn * 32u + 8u * _pom_gn) < _pom_n; \
        const uint _pom_my_row0 = _pom_act_lo + _pom_gn; \
        const uint _pom_my_row1 = _pom_act_hi + _pom_gn; \
        const uint _pom_c_dec = _pom_lane, _pom_s_dec = _pom_sg; \
        const uint _pom_dec_row = _pom_tn * 32u + _pom_c_dec; \
        vec4 _pom_a0_0l = vec4(0.0), _pom_a0_0h = vec4(0.0); \
        vec4 _pom_a0_1l = vec4(0.0), _pom_a0_1h = vec4(0.0); \
        vec4 _pom_a0_2l = vec4(0.0), _pom_a0_2h = vec4(0.0); \
        vec4 _pom_a0_3l = vec4(0.0), _pom_a0_3h = vec4(0.0); \
        vec4 _pom_a1_0l = vec4(0.0), _pom_a1_0h = vec4(0.0); \
        vec4 _pom_a1_1l = vec4(0.0), _pom_a1_1h = vec4(0.0); \
        vec4 _pom_a1_2l = vec4(0.0), _pom_a1_2h = vec4(0.0); \
        vec4 _pom_a1_3l = vec4(0.0), _pom_a1_3h = vec4(0.0); \
        const uint _pom_packets = (_pom_k + 31u) / 32u; \
        if (_pom_packets != 0u) { \
            const uint64_t _pom_src0 = _pom_my_row0 < _pom_m ? uint64_t(projection_row(_pom_in.rows, _pom_my_row0)) * _pom_in.x0 : 0ul; \
            const uint64_t _pom_src1 = _pom_my_row1 < _pom_m ? uint64_t(projection_row(_pom_in.rows, _pom_my_row1)) * _pom_in.x0 : 0ul; \
            if (_pom_sg < 4u) { \
                const uint _pom_bc = 8u * _pom_s_dec; \
                if (_pom_dec_row < _pom_n && _pom_bc < _pom_k) { \
                    const packets_packet _pom_pkt = projection_packet(_pom_kind, _pom_w, _pom_dec_row, 0u); \
                    vec4 _pom_e, _pom_o; \
                    packets_exact_values(_pom_kind, _pom_pkt, _pom_s_dec, _pom_e, _pom_o); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 0u) * 36u + _pom_c_dec, (_pom_bc + 0u < _pom_k) ? _pom_e.x : 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 1u) * 36u + _pom_c_dec, (_pom_bc + 1u < _pom_k) ? _pom_o.x : 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 2u) * 36u + _pom_c_dec, (_pom_bc + 2u < _pom_k) ? _pom_e.y : 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 3u) * 36u + _pom_c_dec, (_pom_bc + 3u < _pom_k) ? _pom_o.y : 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 4u) * 36u + _pom_c_dec, (_pom_bc + 4u < _pom_k) ? _pom_e.z : 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 5u) * 36u + _pom_c_dec, (_pom_bc + 5u < _pom_k) ? _pom_o.z : 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 6u) * 36u + _pom_c_dec, (_pom_bc + 6u < _pom_k) ? _pom_e.w : 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 7u) * 36u + _pom_c_dec, (_pom_bc + 7u < _pom_k) ? _pom_o.w : 0.0); \
                } else { \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 0u) * 36u + _pom_c_dec, 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 1u) * 36u + _pom_c_dec, 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 2u) * 36u + _pom_c_dec, 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 3u) * 36u + _pom_c_dec, 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 4u) * 36u + _pom_c_dec, 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 5u) * 36u + _pom_c_dec, 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 6u) * 36u + _pom_c_dec, 0.0); \
                    PROJECTION_SH_F32_STORE((8u * _pom_s_dec + 7u) * 36u + _pom_c_dec, 0.0); \
                } \
            } \
            for (uint _pom_p = 0u; _pom_p < _pom_packets; ++_pom_p) { \
                const uint _pom_k0 = 32u * _pom_p; \
                vec4 _pom_cx0 = vec4(0.0), _pom_cx1 = vec4(0.0); \
                if (_pom_has_lo && _pom_my_row0 < _pom_m) { \
                    _pom_cx0 = vec4( \
                        (_pom_k0 + 0u + _pom_u < _pom_k) ? stored_at(_pom_in.x, _pom_src0 + uint64_t(_pom_k0 + 0u + _pom_u) * _pom_in.x1) : 0.0, \
                        (_pom_k0 + 8u + _pom_u < _pom_k) ? stored_at(_pom_in.x, _pom_src0 + uint64_t(_pom_k0 + 8u + _pom_u) * _pom_in.x1) : 0.0, \
                        (_pom_k0 + 16u + _pom_u < _pom_k) ? stored_at(_pom_in.x, _pom_src0 + uint64_t(_pom_k0 + 16u + _pom_u) * _pom_in.x1) : 0.0, \
                        (_pom_k0 + 24u + _pom_u < _pom_k) ? stored_at(_pom_in.x, _pom_src0 + uint64_t(_pom_k0 + 24u + _pom_u) * _pom_in.x1) : 0.0); \
                } \
                if (_pom_has_hi && _pom_my_row1 < _pom_m) { \
                    _pom_cx1 = vec4( \
                        (_pom_k0 + 0u + _pom_u < _pom_k) ? stored_at(_pom_in.x, _pom_src1 + uint64_t(_pom_k0 + 0u + _pom_u) * _pom_in.x1) : 0.0, \
                        (_pom_k0 + 8u + _pom_u < _pom_k) ? stored_at(_pom_in.x, _pom_src1 + uint64_t(_pom_k0 + 8u + _pom_u) * _pom_in.x1) : 0.0, \
                        (_pom_k0 + 16u + _pom_u < _pom_k) ? stored_at(_pom_in.x, _pom_src1 + uint64_t(_pom_k0 + 16u + _pom_u) * _pom_in.x1) : 0.0, \
                        (_pom_k0 + 24u + _pom_u < _pom_k) ? stored_at(_pom_in.x, _pom_src1 + uint64_t(_pom_k0 + 24u + _pom_u) * _pom_in.x1) : 0.0); \
                } \
                barrier(); \
                const uint _pom_cur_buf = (_pom_p & 1u) * 1152u; \
                vec4 _pom_nw0 = vec4(0.0), _pom_nw1 = vec4(0.0); \
                if (_pom_p + 1u < _pom_packets && _pom_sg < 4u) { \
                    const uint _pom_bc = _pom_k0 + 32u + 8u * _pom_s_dec; \
                    if (_pom_dec_row < _pom_n && _pom_bc < _pom_k) { \
                        const packets_packet _pom_pkt = projection_packet(_pom_kind, _pom_w, _pom_dec_row, _pom_p + 1u); \
                        vec4 _pom_e, _pom_o; \
                        packets_exact_values(_pom_kind, _pom_pkt, _pom_s_dec, _pom_e, _pom_o); \
                        _pom_nw0 = vec4( \
                            (_pom_bc + 0u < _pom_k) ? _pom_e.x : 0.0, (_pom_bc + 1u < _pom_k) ? _pom_o.x : 0.0, \
                            (_pom_bc + 2u < _pom_k) ? _pom_e.y : 0.0, (_pom_bc + 3u < _pom_k) ? _pom_o.y : 0.0); \
                        _pom_nw1 = vec4( \
                            (_pom_bc + 4u < _pom_k) ? _pom_e.z : 0.0, (_pom_bc + 5u < _pom_k) ? _pom_o.z : 0.0, \
                            (_pom_bc + 6u < _pom_k) ? _pom_e.w : 0.0, (_pom_bc + 7u < _pom_k) ? _pom_o.w : 0.0); \
                    } \
                } \
                bool _pom_lo; \
                if (seismic_steer(_pom_lo, _pom_has_lo)) { \
                    PROJECTION_ORD_GEMM_STEP_S(0u, _pom_cx0.x, _pom_cx1.x); \
                    PROJECTION_ORD_GEMM_STEP_S(1u, _pom_cx0.y, _pom_cx1.y); \
                    PROJECTION_ORD_GEMM_STEP_S(2u, _pom_cx0.z, _pom_cx1.z); \
                    PROJECTION_ORD_GEMM_STEP_S(3u, _pom_cx0.w, _pom_cx1.w); \
                } \
                if (_pom_p + 1u < _pom_packets && _pom_sg < 4u) { \
                    const uint _pom_dst = ((_pom_p + 1u) & 1u) * 1152u; \
                    PROJECTION_SH_F32_STORE(_pom_dst + (8u * _pom_s_dec + 0u) * 36u + _pom_c_dec, _pom_nw0.x); \
                    PROJECTION_SH_F32_STORE(_pom_dst + (8u * _pom_s_dec + 1u) * 36u + _pom_c_dec, _pom_nw0.y); \
                    PROJECTION_SH_F32_STORE(_pom_dst + (8u * _pom_s_dec + 2u) * 36u + _pom_c_dec, _pom_nw0.z); \
                    PROJECTION_SH_F32_STORE(_pom_dst + (8u * _pom_s_dec + 3u) * 36u + _pom_c_dec, _pom_nw0.w); \
                    PROJECTION_SH_F32_STORE(_pom_dst + (8u * _pom_s_dec + 4u) * 36u + _pom_c_dec, _pom_nw1.x); \
                    PROJECTION_SH_F32_STORE(_pom_dst + (8u * _pom_s_dec + 5u) * 36u + _pom_c_dec, _pom_nw1.y); \
                    PROJECTION_SH_F32_STORE(_pom_dst + (8u * _pom_s_dec + 6u) * 36u + _pom_c_dec, _pom_nw1.z); \
                    PROJECTION_SH_F32_STORE(_pom_dst + (8u * _pom_s_dec + 7u) * 36u + _pom_c_dec, _pom_nw1.w); \
                } \
            } \
            bool _pom_lo_pub; \
            if (seismic_steer(_pom_lo_pub, _pom_has_lo)) { \
                PROJECTION_ORD_GEMM_PUB_ROW(_pom_act_lo + 0u, _pom_a0_0l, _pom_a0_0h); \
                PROJECTION_ORD_GEMM_PUB_ROW(_pom_act_lo + 1u, _pom_a0_1l, _pom_a0_1h); \
                PROJECTION_ORD_GEMM_PUB_ROW(_pom_act_lo + 2u, _pom_a0_2l, _pom_a0_2h); \
                PROJECTION_ORD_GEMM_PUB_ROW(_pom_act_lo + 3u, _pom_a0_3l, _pom_a0_3h); \
            } \
            bool _pom_hi_pub; \
            if (seismic_steer(_pom_hi_pub, _pom_has_hi)) { \
                PROJECTION_ORD_GEMM_PUB_ROW(_pom_act_hi + 0u, _pom_a1_0l, _pom_a1_0h); \
                PROJECTION_ORD_GEMM_PUB_ROW(_pom_act_hi + 1u, _pom_a1_1l, _pom_a1_1h); \
                PROJECTION_ORD_GEMM_PUB_ROW(_pom_act_hi + 2u, _pom_a1_2l, _pom_a1_2h); \
                PROJECTION_ORD_GEMM_PUB_ROW(_pom_act_hi + 3u, _pom_a1_3l, _pom_a1_3h); \
            } \
        } \
    } while (false)
