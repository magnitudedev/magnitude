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
#include "../core/rht.glsl"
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
    uint unrounded;     // skip `element_round(act, value)` when publishing Residual/Scatter F32 partials (0u / 1u)
    uint64_t scale_ptr;    // per-row scale base address (0ul: use scalar `scale`)
    uint64_t scale_stride; // per-row scale element stride
    uint64_t scale2_ptr;   // paired: up per-row scale base address (0ul: use scalar `scale2`)
    uint64_t scale2_stride;// paired: up per-row scale element stride
};

// A weight's second-level scale (`.scale` and/or `.row_scale`) on the F32
// accumulator, before the epilogue. The library applies it only in entries
// that define PROJECTION_SCALED before including this file, so an unscaled
// entry compiles as before.
projection_epilogue projection_scaled(projection_epilogue out_, float first, float second) {
    out_.scale = first;
    out_.scale2 = second;
    out_.scale_ptr = 0ul;
    out_.scale2_ptr = 0ul;
    return out_;
}

projection_epilogue projection_scaled_routed(projection_epilogue out_,
    uint64_t scale1, uint64_t extent1, uint64_t stride1_0, uint64_t rows1, uint64_t stride1_1, uint64_t expert1,
    uint64_t scale2, uint64_t extent2, uint64_t stride2_0, uint64_t rows2, uint64_t stride2_1, uint64_t expert2) {
    if (rows1 > 1ul) {
        out_.scale_ptr = scale1 + expert1 * stride1_0 * 4ul;
        out_.scale_stride = stride1_1;
    } else {
        out_.scale = extent1 == 0ul ? 1.0 : element_f32_at(scale1 + expert1 * stride1_0 * 4ul);
        out_.scale_ptr = 0ul;
    }
    if (rows2 > 1ul) {
        out_.scale2_ptr = scale2 + expert2 * stride2_0 * 4ul;
        out_.scale2_stride = stride2_1;
    } else {
        out_.scale2 = extent2 == 0ul ? 1.0 : element_f32_at(scale2 + expert2 * stride2_0 * 4ul);
        out_.scale2_ptr = 0ul;
    }
    return out_;
}

projection_epilogue projection_scaled_dense(projection_epilogue out_,
    uint64_t scale1, uint64_t extent1, uint64_t stride1, uint64_t offset1,
    uint64_t scale2, uint64_t extent2, uint64_t stride2, uint64_t offset2) {
    if (extent1 > 1ul) {
        out_.scale_ptr = scale1 + offset1 * stride1 * 4ul;
        out_.scale_stride = stride1;
    } else {
        out_.scale = extent1 == 0ul ? 1.0 : element_f32_at(scale1);
        out_.scale_ptr = 0ul;
    }
    if (extent2 > 1ul) {
        out_.scale2_ptr = scale2 + offset2 * stride2 * 4ul;
        out_.scale2_stride = stride2;
    } else {
        out_.scale2 = extent2 == 0ul ? 1.0 : element_f32_at(scale2);
        out_.scale2_ptr = 0ul;
    }
    return out_;
}

projection_epilogue projection_unrounded(projection_epilogue out_, bool unrounded) {
    out_.unrounded = unrounded ? 1u : 0u;
    return out_;
}

// A scale port's value at `index` along its expert axis (0 for a
// per-tensor port; `stride` that axis' stride), or 1 for an absent port
// (static `extent` 0: the port is never read).
float projection_scale_factor(uint64_t scale, uint64_t extent, uint64_t stride, uint64_t index) {
    return extent == 0ul ? 1.0 : element_f32_at(scale + index * stride * 4ul);
}

// Epilogue constructors and `projection_put_as` / `projection_put_pair` are
// specialized per shader via `PROJECTION_EPILOGUE_*` macros defined before
// including `projection.glsl`: `PROJECTION_STORE` (`projection_store`) is
// always available, while each heavier epilogue gates both its constructor and
// its dispatch branch so forgetting a macro is a compile error and shaders
// under `inline_calls = true` (RADV, ANV, Adreno) never inline dead epilogue
// trees (`seismic_div_rn`, `precise_exp`, `join_scatter`, `functions_activate`).
projection_epilogue projection_store(Out y, uint64_t stride0, uint64_t stride1, uint64_t column) {
    return projection_epilogue(PROJECTION_STORE, 0, y, y, stride0, stride1, column, 0ul, 0ul, 0ul, 0ul, 0, 0.0, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}

#if defined(PROJECTION_EPILOGUE_OUTPUT)
projection_epilogue projection_residual(const int act, Out y, uint64_t stride0, uint64_t stride1,
    uint64_t residual, uint64_t residual0, uint64_t residual1, uint64_t rows) {
    return projection_epilogue(PROJECTION_RESIDUAL, act, y, y, stride0, stride1, 0ul, residual, residual0, residual1,
        rows, 0, 0.0, 1.0, 1.0, 0ul, 0ul, 1u, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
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
        0ul, residual, residual0, residual1, rows, 0, 0.0, 1.0, 1.0, inject, inject0, streams, width, 0ul, 0u,
        0ul, 0ul, 0ul, 0ul);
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
#endif

#if defined(PROJECTION_EPILOGUE_MIX_DOWN)
// A mix site's low-rank rows (`stream_mix_down`): round_A(silu(v / streams)).
// Carries both result handles so the segmented GEMM keeps both `Out` kinds
// constant across its branches.
projection_epilogue projection_mix_low(Out low_y, Out inject_y, uint64_t stride0, uint64_t stride1, uint streams) {
    return projection_epilogue(PROJECTION_MIX_LOW, 0, low_y, inject_y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0,
        0.0, 1.0, 1.0, 0ul, 0ul, streams, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}

// A mix site's inject values (`stream_mix_down`): 2 sigmoid(v / streams), F32.
projection_epilogue projection_mix_inject(Out low_y, Out inject_y, uint64_t stride0, uint64_t stride1, uint streams) {
    return projection_epilogue(PROJECTION_MIX_INJECT, 0, low_y, inject_y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0,
        0.0, 1.0, 1.0, 0ul, 0ul, streams, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}
#endif

#if defined(PROJECTION_EPILOGUE_MIX_UP)
// A mix site's per-stream partials (`stream_mix_up`): column n of stream
// n / width, sigmoid(v) * x[m, n] * inverse[m, n / width] * norm[n] / streams,
// F32 (`x` the streams' rows, `inverse` their [M, streams] inverses).
projection_epilogue projection_mix(Out y, uint64_t stride0, uint64_t stride1, uint64_t x, uint64_t x0,
    uint64_t x1, uint64_t inverse, uint64_t inverse0, uint64_t norm, const int norm_kind, uint streams, uint width) {
    return projection_epilogue(PROJECTION_MIX, 0, y, y, stride0, stride1, norm, x, x0, x1, 0ul, norm_kind,
        0.0, 1.0, 1.0, inverse, inverse0, streams, width, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}
#endif

#if defined(PROJECTION_EPILOGUE_SILU_MUL)
projection_epilogue projection_silu_mul(const int act, Out y, uint64_t stride0, uint64_t stride1) {
    return projection_epilogue(PROJECTION_SILU_MUL, act, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0, 0.0, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}
#endif

#if defined(PROJECTION_EPILOGUE_GLU)
projection_epilogue projection_glu(const int act, Out y, uint64_t stride0, uint64_t stride1, int function) {
    return projection_epilogue(PROJECTION_GLU, act, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, function, 0.0, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}
#endif

#if defined(PROJECTION_EPILOGUE_ACTIVATED)
projection_epilogue projection_activated(const int act, Out y, uint64_t stride0, uint64_t stride1, int function) {
    return projection_epilogue(PROJECTION_ACTIVATED, act, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, function,
        0.0, 1.0, 1.0, 0ul, 0ul, 1u, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}
#endif

#if defined(PROJECTION_EPILOGUE_MUL)
projection_epilogue projection_mul(Out y, uint64_t stride0, uint64_t stride1) {
    return projection_epilogue(PROJECTION_MUL, 0, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0, 0.0, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}
#endif

#if defined(PROJECTION_EPILOGUE_ACTIVATED_MUL)
projection_epilogue projection_activated_mul(const int act, Out y, uint64_t stride0, uint64_t stride1,
    uint64_t multiplier, uint64_t multiplier0, uint64_t multiplier1, int function) {
    return projection_epilogue(PROJECTION_ACTIVATED_MUL, act, y, y, stride0, stride1, 0ul, multiplier, multiplier0,
        multiplier1, 0ul, function, 0.0, 1.0, 1.0, 0ul, 0ul, 1u, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}
#endif

#if defined(PROJECTION_EPILOGUE_LOGITS)
projection_epilogue projection_logits(Out y, uint64_t stride0, uint64_t stride1, float cap) {
    return projection_epilogue(PROJECTION_LOGITS, 0, y, y, stride0, stride1, 0ul, 0ul, 0ul, 0ul, 0ul, 0, cap, 1.0,
        1.0, 0ul, 0ul, 1u, 0u, 0ul, 0u, 0ul, 0ul, 0ul, 0ul);
}
#endif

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
    const float _ps = out_.scale_ptr != 0ul
        ? element_f32_at(out_.scale_ptr + uint64_t(n) * out_.scale_stride * 4ul)
        : out_.scale;
    value *= _ps;
#endif
#if !defined(PROJECTION_EPILOGUE_ACTIVATED) && !defined(PROJECTION_EPILOGUE_ACTIVATED_MUL)     && !defined(PROJECTION_EPILOGUE_LOGITS) && !defined(PROJECTION_EPILOGUE_OUTPUT)     && !defined(PROJECTION_EPILOGUE_MIX_DOWN) && !defined(PROJECTION_EPILOGUE_MIX_UP)
    out_put(out_.y, projection_out_row(out_, m) + (out_.column + uint64_t(n)) * out_.y1, value);
#else
    if (out_.kind == PROJECTION_STORE) {
        out_put(out_.y, projection_out_row(out_, m) + (out_.column + uint64_t(n)) * out_.y1, value);
    } else {
        const uint64_t at = projection_out_row(out_, m) + uint64_t(n) * out_.y1;
#if defined(PROJECTION_EPILOGUE_ACTIVATED)
        if (out_.kind == PROJECTION_ACTIVATED) {
            out_put(out_.y, at, functions_activate(out_.function, element_round(out_.act, value)));
        } else
#endif
#if defined(PROJECTION_EPILOGUE_ACTIVATED_MUL)
        if (out_.kind == PROJECTION_ACTIVATED_MUL) {
            const float activated = element_round(out_.act,
                functions_activate(out_.function, element_round(out_.act, value)));
            const uint64_t source = uint64_t(m) * out_.r0 + uint64_t(n) * out_.r1;
            out_put(out_.y, at, activated * element_f32_at(out_.residual + source * 4ul));
        } else
#endif
#if defined(PROJECTION_EPILOGUE_LOGITS)
        if (out_.kind == PROJECTION_LOGITS) {
            out_put(out_.y_f32, at, out_.cap > 0.0 ? functions_softcap(out_.cap, value) : value);
        } else
#endif
#if defined(PROJECTION_EPILOGUE_OUTPUT)
        if (out_.kind == PROJECTION_SCATTER || out_.kind == PROJECTION_SCATTER_COMBED) {
            const float published = unrounded ? value : element_round(out_.act, value);
            join_scatter(out_offset(out_.y, projection_out_row(out_, m)), out_.y1,
                out_.residual + uint64_t(projection_row(out_.rows, m)) * out_.r0 * 4ul, out_.r1,
                out_.inject + uint64_t(m) * out_.inject0 * 4ul, out_.streams, out_.width,
                out_.kind == PROJECTION_SCATTER_COMBED, uint64_t(n), published);
        } else if (out_.kind == PROJECTION_RESIDUAL) {
            const float published = unrounded ? value : element_round(out_.act, value);
            const uint64_t source = uint64_t(projection_row(out_.rows, m)) * out_.r0 + uint64_t(n) * out_.r1;
            out_put(out_.y, at, element_f32_at(out_.residual + source * 4ul) + published);
        } else
#endif
#if defined(PROJECTION_EPILOGUE_MIX_DOWN)
        if (out_.kind == PROJECTION_MIX_LOW) {
            const float v = seismic_div_rn(value, float(out_.streams));
            out_put(out_.y, at, seismic_div_rn(v, 1.0 + exp(-v)));
        } else if (out_.kind == PROJECTION_MIX_INJECT) {
            out_put(out_.y_f32, at,
                seismic_div_rn(2.0, 1.0 + exp(-seismic_div_rn(value, float(out_.streams)))));
        } else
#endif
#if defined(PROJECTION_EPILOGUE_MIX_UP)
        if (out_.kind == PROJECTION_MIX) {
            const float normalized = element_f32_at(out_.residual + (uint64_t(m) * out_.r0 + uint64_t(n) * out_.r1) * 4ul)
                * element_f32_at(out_.inject + (uint64_t(m) * out_.inject0 + uint64_t(n / out_.width)) * 4ul)
                * element_at(out_.function, out_.column, uint64_t(n));
            const float gate = seismic_div_rn(1.0, 1.0 + exp(-value));
            out_put(out_.y_f32, at, seismic_div_rn(gate * normalized, float(out_.streams)));
        } else
#endif
        {}
    }
#endif
}

void projection_put(projection_epilogue out_, uint m, uint n, float value) {
    projection_put_as(out_, out_.unrounded != 0u, m, n, value);
}

// Publishes one paired feature from its gate and up sums.
void projection_put_pair(projection_epilogue out_, uint m, uint n, float gate_sum, float up_sum) {
#if defined(PROJECTION_EPILOGUE_MUL) || defined(PROJECTION_EPILOGUE_GLU) || defined(PROJECTION_EPILOGUE_SILU_MUL)
#if defined(PROJECTION_SCALED)
    const float _ps1 = out_.scale_ptr != 0ul
        ? element_f32_at(out_.scale_ptr + uint64_t(n) * out_.scale_stride * 4ul)
        : out_.scale;
    const float _ps2 = out_.scale2_ptr != 0ul
        ? element_f32_at(out_.scale2_ptr + uint64_t(n) * out_.scale2_stride * 4ul)
        : out_.scale2;
    gate_sum *= _ps1;
    up_sum *= _ps2;
#endif
    const uint64_t at = projection_out_row(out_, m) + uint64_t(n) * out_.y1;
#if defined(PROJECTION_EPILOGUE_MUL)
#if !defined(PROJECTION_EPILOGUE_GLU) && !defined(PROJECTION_EPILOGUE_SILU_MUL)
    out_put(out_.y_f32, at, gate_sum * up_sum);
#else
    if (out_.kind == PROJECTION_MUL) {
        out_put(out_.y_f32, at, gate_sum * up_sum);
        return;
    }
#endif
#endif
#if defined(PROJECTION_EPILOGUE_GLU) || defined(PROJECTION_EPILOGUE_SILU_MUL)
#if defined(PROJECTION_EPILOGUE_GLU) && defined(PROJECTION_GLU_LIMIT)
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
#if defined(PROJECTION_EPILOGUE_GLU) && defined(PROJECTION_EPILOGUE_SILU_MUL)
    const float activated = out_.kind == PROJECTION_GLU
        ? element_round(out_.act, functions_activate(out_.function, gate))
        : projection_silu_rounded(out_.act, gate);
#elif defined(PROJECTION_EPILOGUE_GLU)
    const float activated = element_round(out_.act, functions_activate(out_.function, gate));
#else
    const float activated = projection_silu_rounded(out_.act, gate);
#endif
    out_put(out_.y, at, activated * up);
#endif
#endif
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

#if PACKETS_ANY_TRELLIS
packets_packet projection_packet_trellis(const int kind, projection_weights w, uint n, uint p,
    const bool skip_prev_carry, const bool skip_scale) {
    return packets_load_trellis(kind, projection_weights_row(w, n), w.geometry, w.packet_first + p,
        skip_prev_carry, skip_scale);
}
#endif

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
#ifndef PROJECTION_HAS_STATIC_RHT
#define PROJECTION_HAS_STATIC_RHT 0
#endif

#if PROJECTION_HAS_STATIC_RHT
#define PROJECTION_STAGE_RHT_PASS(IN_VAR, M_VAR, X_VAR, ROW_VAR, WIDTH_VAR, INV_VAR, VEC_VAR) \
    if ((IN_VAR).rht != 0) { \
        const uint _pst_lane = SEISMIC_LANE; \
        const uint _pst_warps = PROJECTION_THREADS >> 5u; \
        const uint _pst_warp = SEISMIC_SUBGROUP; \
        bool _pst_valid; \
        for (uint _pst_blk = _pst_warp * 256u; seismic_steer(_pst_valid, _pst_blk < (WIDTH_VAR)); _pst_blk += _pst_warps * 256u) { \
            const uint _pst_i = _pst_blk + _pst_lane * 8u; \
            vec4 _pst_e = vec4(0.0), _pst_o = vec4(0.0); \
            if (_pst_valid) \
                projection_load8((IN_VAR), (M_VAR), _pst_i, (INV_VAR), _pst_e, _pst_o); \
            RHT_FWHT_256_WARP_MODE(_pst_e, _pst_o, (IN_VAR).rht, _pst_lane); \
            if (_pst_valid) \
                projection_stage_store8((IN_VAR).act, (X_VAR), (ROW_VAR), _pst_i, (WIDTH_VAR), (VEC_VAR), _pst_e, _pst_o); \
        } \
    } else
#define PROJECTION_STAGE_STREAM_RHT_PASS(IN_VAR, M_VAR, FIRST_VAR, X_VAR, ROW_VAR, WIDTH_VAR, INV_VAR, VEC_VAR, THREADS_VAR) \
    if ((IN_VAR).rht != 0) { \
        const uint _pss_lane = SEISMIC_LANE; \
        const uint _pss_warp = SEISMIC_SUBGROUP; \
        const uint _pss_warps = (THREADS_VAR) >> 5u; \
        bool _pss_valid; \
        for (uint _pss_blk = _pss_warp * 256u; seismic_steer(_pss_valid, _pss_blk < (WIDTH_VAR)); _pss_blk += _pss_warps * 256u) { \
            const uint _pss_i = _pss_blk + _pss_lane * 8u; \
            vec4 _pss_e = vec4(0.0), _pss_o = vec4(0.0); \
            if (_pss_valid) \
                projection_load8((IN_VAR), (M_VAR), (FIRST_VAR) + _pss_i, (INV_VAR), _pss_e, _pss_o); \
            RHT_FWHT_256_WARP_MODE(_pss_e, _pss_o, (IN_VAR).rht, _pss_lane); \
            if (_pss_valid) \
                projection_stage_store8((IN_VAR).act, (X_VAR), (ROW_VAR), _pss_i, (WIDTH_VAR), (VEC_VAR), _pss_e, _pss_o); \
        } \
    } else
#define PROJECTION_GEMV_STAGE_RHT(IN_VAR, EVEN_VAR, ODD_VAR) \
    if ((IN_VAR).rht != 0) { \
        RHT_FWHT_256_WARP_MODE(EVEN_VAR, ODD_VAR, (IN_VAR).rht, SEISMIC_LANE); \
    }
#else
#define PROJECTION_STAGE_RHT_PASS(IN_VAR, M_VAR, X_VAR, ROW_VAR, WIDTH_VAR, INV_VAR, VEC_VAR)
#define PROJECTION_STAGE_STREAM_RHT_PASS(IN_VAR, M_VAR, FIRST_VAR, X_VAR, ROW_VAR, WIDTH_VAR, INV_VAR, VEC_VAR, THREADS_VAR)
#define PROJECTION_GEMV_STAGE_RHT(IN_VAR, EVEN_VAR, ODD_VAR)
#endif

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
            PROJECTION_STAGE_RHT_PASS(_pst_in, _pst_m, _pst_x, _pst_row, _pst_width, _pst_inv, _pst_vec) { \
                for (uint _pst_i = 8u * _pst_thread; _pst_i < _pst_width; _pst_i += 8u * _pst_threads) { \
                    vec4 _pst_e, _pst_o; \
                    projection_load8(_pst_in, _pst_m, _pst_i, _pst_inv, _pst_e, _pst_o); \
                    projection_stage_store8(_pst_in.act, _pst_x, _pst_row, _pst_i, _pst_width, _pst_vec, _pst_e, _pst_o); \
                } \
            } \
        } \
    } while (false)

// Single-pass dual staging for mixed-RHT segmented projections: computes the
// norm inverse once, stores the unrotated row in `UNROT_X_ARG`, and stores the
// static-RHT rotated row in `ROT_X_ARG`.
#define projection_stage_dual(IN_ARG, M_ARG, ROT_X_ARG, UNROT_X_ARG, COLUMNS_ARG, RHT_MODE_ARG) \
    do { \
        const projection_prologue _psd_in = (IN_ARG); \
        const uint _psd_m = (M_ARG); \
        const uint64_t _psd_rot_x = (ROT_X_ARG), _psd_unrot_x = (UNROT_X_ARG); \
        const uint _psd_columns = (COLUMNS_ARG); \
        const int _psd_rht = (RHT_MODE_ARG); \
        const uint _psd_width = _psd_in.columns; \
        float _psd_inv = 0.0; \
        if (_psd_in.kind == PROJECTION_RMS) \
            PROJECTION_STAGE_INVERSE_INLINE(_psd_in, _psd_m, 0u, _psd_width, _psd_inv); \
        const uint64_t _psd_row = uint64_t(_psd_m) * _psd_columns; \
        const bool _psd_rot_vec = (_psd_columns & 7u) == 0u && (_psd_rot_x & 15ul) == 0ul; \
        const bool _psd_unrot_vec = (_psd_columns & 7u) == 0u && (_psd_unrot_x & 15ul) == 0ul; \
        const uint _psd_lane = SEISMIC_LANE; \
        const uint _psd_warps = PROJECTION_THREADS >> 5u; \
        const uint _psd_warp = SEISMIC_SUBGROUP; \
        bool _psd_valid; \
        for (uint _psd_blk = _psd_warp * 256u; seismic_steer(_psd_valid, _psd_blk < _psd_width); _psd_blk += _psd_warps * 256u) { \
            const uint _psd_i = _psd_blk + _psd_lane * 8u; \
            vec4 _psd_e = vec4(0.0), _psd_o = vec4(0.0); \
            if (_psd_valid) { \
                projection_load8(_psd_in, _psd_m, _psd_i, _psd_inv, _psd_e, _psd_o); \
                projection_stage_store8(_psd_in.act, _psd_unrot_x, _psd_row, _psd_i, _psd_width, _psd_unrot_vec, _psd_e, _psd_o); \
            } \
            RHT_FWHT_256_WARP_MODE(_psd_e, _psd_o, _psd_rht, _psd_lane); \
            if (_psd_valid) \
                projection_stage_store8(_psd_in.act, _psd_rot_x, _psd_row, _psd_i, _psd_width, _psd_rot_vec, _psd_e, _psd_o); \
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
        PROJECTION_STAGE_STREAM_RHT_PASS(_pss_in, _pss_m, _pss_first, _pss_x, _pss_row, _pss_width, _pss_inv, _pss_vec, _pss_threads) { \
            for (uint _pss_i = 8u * _pss_thread; _pss_i < _pss_width; _pss_i += 8u * _pss_threads) { \
                vec4 _pss_e, _pss_o; \
                projection_load8(_pss_in, _pss_m, _pss_first + _pss_i, _pss_inv, _pss_e, _pss_o); \
                projection_stage_store8(_pss_in.act, _pss_x, _pss_row, _pss_i, _pss_width, _pss_vec, _pss_e, _pss_o); \
            } \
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
// `f32`, plus its two 16-column sums only when a bound weight slot is biased.
uint projection_gemv_packet_bytes(const bool f32) {
#if PACKETS_ANY_BIASED
    return f32 ? 136u : 72u;
#else
    return f32 ? 128u : 64u;
#endif
}

// The packets of every activation row the GEMV stages at once: bounded by
// PROJECTION_GEMV_STAGE_PACKETS (half where `f32`) AND by what the launch's
// shared memory actually holds before any staged tables (`SEISMIC_SHARED_U32`),
// so per-MAXM launches (`gemv1`, `gemv2`, `gemv4`, `gemv8`, `choice`,
// `gathered*`) size their LDS tightly without risking overrun.
uint projection_gemv_stage_packets(projection_prologue in_, const bool f32) {
    const uint most = f32 ? PROJECTION_GEMV_STAGE_PACKETS / 2u : PROJECTION_GEMV_STAGE_PACKETS;
#if defined(PACKETS_STAGING)
    const uint avail = 4u * (SEISMIC_SHARED_U32 - packets_reserved_words());
#else
    const uint avail = 4u * SEISMIC_SHARED_U32;
#endif
    const uint head = 16u * projection_gemv_stage_word(in_);
    return min(most, (avail > head ? avail - head : 0u) / projection_gemv_packet_bytes(f32));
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

// The eight staged values at `AT_ARG` (`projection_gemv_x_word`), read directly
// inside the entry function through the unified `seismic_shared_u32` block so
// no non-inlined helper touches Workgroup LDS under `inline_calls = false`
// (`AMD_PROPRIETARY` LLPC, Issue #716).
#define PROJECTION_GEMV_X8_INLINE(ACT_ARG, F32_ARG, AT_ARG, CHUNK_ARG, XE_OUT, XO_OUT) \
    do { \
        const uint _pgx_at = (AT_ARG); \
        if (F32_ARG) { \
            (XE_OUT) = uintBitsToFloat(PROJECTION_SH_UVEC4_LOAD(_pgx_at)); \
            (XO_OUT) = uintBitsToFloat(PROJECTION_SH_UVEC4_LOAD(_pgx_at + (CHUNK_ARG))); \
        } else { \
            const uvec4 _pgx_raw = PROJECTION_SH_UVEC4_LOAD(_pgx_at); \
            PROJECTION_GEMV_UNPACK8_INLINE((ACT_ARG), _pgx_raw, _pgx_e, _pgx_o) \
            (XE_OUT) = _pgx_e; \
            (XO_OUT) = _pgx_o; \
        } \
    } while (false)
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

// The norm inverse of row `M_ARG` read directly from the unified
// `seismic_shared_u32` block inside the entry function (zero non-entry
// Workgroup LDS loads under `inline_calls = false`, Issue #716).
#define PROJECTION_GEMV_INVERSE_INLINE(IN_ARG, M_ARG, OUT_INV) \
    do { \
        const projection_prologue _pgi_in = (IN_ARG); \
        const uint _pgi_at = (M_ARG) * PROJECTION_RMS_PARTS; \
        if (_pgi_in.kind == PROJECTION_ORDERED_RMS || _pgi_in.kind == PROJECTION_ORDERED_SUMMED) { \
            (OUT_INV) = PROJECTION_SH_F32_LOAD(_pgi_at); \
        } else { \
            const float _pgi_sum = ((PROJECTION_SH_F32_LOAD(_pgi_at) + PROJECTION_SH_F32_LOAD(_pgi_at + 1u)) \
                                      + (PROJECTION_SH_F32_LOAD(_pgi_at + 2u) + PROJECTION_SH_F32_LOAD(_pgi_at + 3u))) \
                + ((PROJECTION_SH_F32_LOAD(_pgi_at + 4u) + PROJECTION_SH_F32_LOAD(_pgi_at + 5u)) \
                    + (PROJECTION_SH_F32_LOAD(_pgi_at + 6u) + PROJECTION_SH_F32_LOAD(_pgi_at + 7u))); \
            (OUT_INV) = inversesqrt(seismic_div_rn(_pgi_sum, float(_pgi_in.columns)) + _pgi_in.eps); \
        } \
    } while (false)

// The norm inverse of row `M_ARG` (0 without a norm).
#define PROJECTION_GEMV_NORM_INVERSE_INLINE(IN_ARG, NORM_ARG, M_ARG, OUT_INV) \
    do { \
        if ((NORM_ARG) == PROJECTION_NORM_SHARED) { \
            PROJECTION_GEMV_INVERSE_INLINE((IN_ARG), (M_ARG), (OUT_INV)); \
        } else { \
            (OUT_INV) = 0.0; \
        } \
    } while (false)

// The global scales of the workgroup's NVFP4 operand rows (recipes 1 and 2).
#if PACKETS_ANY_OPERAND_RECIPE(1) || PACKETS_ANY_OPERAND_RECIPE(2)
#define projection_gemv_globals(IN_ARG, NORM_ARG, M_ROWS_ARG) \
    do { \
        const projection_prologue _pgg_in = (IN_ARG); \
        const uint _pgg_m_rows = (M_ROWS_ARG); \
        barrier(); \
        bool _pgg_held; \
        for (uint _pgg_m = SEISMIC_SUBGROUP; seismic_steer(_pgg_held, _pgg_m < _pgg_m_rows); _pgg_m += SEISMIC_SUBGROUPS) { \
            const uint _pgg_row = _pgg_held ? _pgg_m : _pgg_m_rows - 1u; \
            float _pgg_inv; \
            PROJECTION_GEMV_NORM_INVERSE_INLINE(_pgg_in, (NORM_ARG), _pgg_row, _pgg_inv); \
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

// The staged prologue output of x[m, k..k+8), as the prologue's operands,
// reading any Workgroup LDS inverse/global scale directly in the entry body.
#define PROJECTION_GEMV_PROLOGUE8_INLINE(IN_ARG, NORM_ARG, M_ARG, K_ARG, EVEN_OUT, ODD_OUT) \
    do { \
        const uint _pgp_m = (M_ARG); \
        const float _pgp_g = projection_operands_need_global((IN_ARG).operands) \
            ? PROJECTION_SH_F32_LOAD(PROJECTION_GEMV_GLOBALS + _pgp_m) : 0.0; \
        float _pgp_inv; \
        PROJECTION_GEMV_NORM_INVERSE_INLINE((IN_ARG), (NORM_ARG), _pgp_m, _pgp_inv); \
        projection_operand_load8((IN_ARG), _pgp_m, (K_ARG), _pgp_inv, _pgp_g, (EVEN_OUT), (ODD_OUT)); \
    } while (false)

#if PACKETS_ANY_OPERAND_RECIPE(3)
#define PROJECTION_GEMV_STAGE_MXFP8(IN_VAR, NORM_VAR, ITEM_VAR, ITEMS_VAR, M_VAR, FIRST_VAR, LOCAL_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
    if ((IN_VAR).operands == PROJECTION_OPERANDS_MXFP8) { \
        uint _pgst_peak = 0u; \
        if ((ITEM_VAR) < (ITEMS_VAR)) { \
            float _pgst_inv; \
            PROJECTION_GEMV_NORM_INVERSE_INLINE((IN_VAR), (NORM_VAR), (M_VAR), _pgst_inv); \
            projection_load8((IN_VAR), (M_VAR), 32u * ((FIRST_VAR) + (LOCAL_VAR)) + 8u * (STEP_VAR), \
                _pgst_inv, EVEN_VAR, ODD_VAR); \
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

#if PACKETS_ANY_BIASED
#define PROJECTION_GEMV_STAGE_SUMS(ITEM_VAR, ITEMS_VAR, EVEN_VAR, ODD_VAR, SUMS_VAR, M_VAR, CHUNK_VAR, LOCAL_VAR, STEP_VAR) \
    do { \
        float _pgst_sum = 0.0; \
        if ((ITEM_VAR) < (ITEMS_VAR)) { \
            const vec4 _pgst_pair = (EVEN_VAR) + (ODD_VAR); \
            _pgst_sum = (_pgst_pair.x + _pgst_pair.y) + (_pgst_pair.z + _pgst_pair.w); \
        } \
        _pgst_sum += subgroupShuffleXor(_pgst_sum, 1u); \
        if ((ITEM_VAR) < (ITEMS_VAR) && ((STEP_VAR) & 1u) == 0u) \
            PROJECTION_SH_F32_STORE((SUMS_VAR) + 2u * ((M_VAR) * (CHUNK_VAR) + (LOCAL_VAR)) + ((STEP_VAR) >> 1), _pgst_sum); \
    } while (false);
#else
#define PROJECTION_GEMV_STAGE_SUMS(ITEM_VAR, ITEMS_VAR, EVEN_VAR, ODD_VAR, SUMS_VAR, M_VAR, CHUNK_VAR, LOCAL_VAR, STEP_VAR)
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
                PROJECTION_GEMV_PROLOGUE8_INLINE(_pgst_in, (NORM_ARG), _pgst_m, 32u * (_pgst_first + _pgst_local) + 8u * _pgst_step, _pgst_even, _pgst_odd); \
            } \
            PROJECTION_GEMV_STAGE_RHT(_pgst_in, _pgst_even, _pgst_odd) \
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
            } \
            PROJECTION_GEMV_STAGE_SUMS(_pgst_item, _pgst_items, _pgst_even, _pgst_odd, _pgst_sums, _pgst_m, _pgst_chunk, _pgst_local, _pgst_step) \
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
// `OpAccessChain` into a `Function` array (#500, #716).
struct projection_gemv_acc {
    vec4 lo0, hi0;
    vec4 lo1, hi1;
    vec4 lo2, hi2;
    vec4 lo3, hi3;
};

#define projection_gemv_acc_zero() \
    projection_gemv_acc( \
        vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0), \
        vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0))

// Inline accumulator element extraction: avoids passing the 128-byte
// `projection_gemv_acc` struct by value into a non-inlined helper and
// constant-folds to a single field load when `R_EXPR` and `M_EXPR` are
// literals (`output.glsl`, `down.glsl`, `readout_project_rows.comp`).
#define PROJECTION_GEMV_ACC_GET(ACC, R_EXPR, M_EXPR, OUT_VAL) \
    do { \
        const vec4 _pgag_v = ((R_EXPR) == 0u) ? ((M_EXPR) < 4u ? (ACC).lo0 : (ACC).hi0) \
            : ((R_EXPR) == 1u) ? ((M_EXPR) < 4u ? (ACC).lo1 : (ACC).hi1) \
            : ((R_EXPR) == 2u) ? ((M_EXPR) < 4u ? (ACC).lo2 : (ACC).hi2) \
            : ((M_EXPR) < 4u ? (ACC).lo3 : (ACC).hi3); \
        const uint _pgag_k = (M_EXPR) & 3u; \
        (OUT_VAL) = _pgag_k == 0u ? _pgag_v.x : (_pgag_k == 1u ? _pgag_v.y : (_pgag_k == 2u ? _pgag_v.z : _pgag_v.w)); \
    } while (false)

// Entry-inlined activation unpack and 8-wide dot-FMA: eliminates per-row
// `OpFunctionCall` overhead and by-value struct copies under
// `inline_calls = false` (NVIDIA GB10 and AMD_PROPRIETARY LLPC) while keeping
// the `step = 0..3` loop rolled for `MAXM > 1` so SPIR-V word count and
// register pressure stay minimal.
#define PROJECTION_GEMV_DOT8_FMA(SCALE_VAR, CE_VAR, CO_VAR, XE_VAR, XO_VAR, ACC_VAR) \
    do { \
        float _pgd_s = (CE_VAR).x * (XE_VAR).x; \
        _pgd_s = seismic_fma_rn((CO_VAR).x, (XO_VAR).x, _pgd_s); \
        _pgd_s = seismic_fma_rn((CE_VAR).y, (XE_VAR).y, _pgd_s); \
        _pgd_s = seismic_fma_rn((CO_VAR).y, (XO_VAR).y, _pgd_s); \
        _pgd_s = seismic_fma_rn((CE_VAR).z, (XE_VAR).z, _pgd_s); \
        _pgd_s = seismic_fma_rn((CO_VAR).z, (XO_VAR).z, _pgd_s); \
        _pgd_s = seismic_fma_rn((CE_VAR).w, (XE_VAR).w, _pgd_s); \
        _pgd_s = seismic_fma_rn((CO_VAR).w, (XO_VAR).w, _pgd_s); \
        (ACC_VAR) = seismic_fma_rn((SCALE_VAR), _pgd_s, (ACC_VAR)); \
    } while (false)

#if defined(ACTIVATION_A_KIND)
#if ACTIVATION_A_KIND == ELEMENT_BF16
#define PROJECTION_GEMV_UNPACK8_INLINE(ACT_EXPR, RAW_VAR, XE_OUT, XO_OUT) \
    const vec4 XE_OUT = uintBitsToFloat((RAW_VAR) << 16u); \
    const vec4 XO_OUT = uintBitsToFloat((RAW_VAR) & 0xffff0000u);
#else
#define PROJECTION_GEMV_UNPACK8_INLINE(ACT_EXPR, RAW_VAR, XE_OUT, XO_OUT) \
    const vec2 _pgu_a = seismic_unpack_f16x2((RAW_VAR).x), _pgu_b = seismic_unpack_f16x2((RAW_VAR).y); \
    const vec2 _pgu_c = seismic_unpack_f16x2((RAW_VAR).z), _pgu_d = seismic_unpack_f16x2((RAW_VAR).w); \
    const vec4 XE_OUT = vec4(_pgu_a.x, _pgu_b.x, _pgu_c.x, _pgu_d.x); \
    const vec4 XO_OUT = vec4(_pgu_a.y, _pgu_b.y, _pgu_c.y, _pgu_d.y);
#endif
#else
#define PROJECTION_GEMV_UNPACK8_INLINE(ACT_EXPR, RAW_VAR, XE_OUT, XO_OUT) \
    vec4 XE_OUT, XO_OUT; \
    if ((ACT_EXPR) == ELEMENT_BF16) { \
        XE_OUT = uintBitsToFloat((RAW_VAR) << 16u); \
        XO_OUT = uintBitsToFloat((RAW_VAR) & 0xffff0000u); \
    } else { \
        const vec2 _pgu_a = seismic_unpack_f16x2((RAW_VAR).x), _pgu_b = seismic_unpack_f16x2((RAW_VAR).y); \
        const vec2 _pgu_c = seismic_unpack_f16x2((RAW_VAR).z), _pgu_d = seismic_unpack_f16x2((RAW_VAR).w); \
        XE_OUT = vec4(_pgu_a.x, _pgu_b.x, _pgu_c.x, _pgu_d.x); \
        XO_OUT = vec4(_pgu_a.y, _pgu_b.y, _pgu_c.y, _pgu_d.y); \
    }
#endif

#if PACKETS_ALL_TRELLIS
#define PROJECTION_GEMV_CODES(KIND_VAR, PKT_VAR, STEP_VAR, ARITH_ARG, CE_OUT, CO_OUT) \
    PACKETS_TRELLIS_CODES_INLINE((KIND_VAR), (PKT_VAR), (STEP_VAR), (CE_OUT), (CO_OUT))
#define PROJECTION_GEMV_SCALE(KIND_VAR, PKT_VAR, STEP_VAR, SCALE_OUT) \
    (SCALE_OUT) = (PKT_VAR).scale0
#define PROJECTION_GEMV_CODE_DOT8_FMA(KIND_VAR, PKT_VAR, STEP_VAR, ARITH_ARG, SCALE_VAR, XE_VAR, XO_VAR, ACC_VAR) \
    do { \
        vec4 _pgcd_ce, _pgcd_co; \
        PACKETS_TRELLIS_CODES_INLINE((KIND_VAR), (PKT_VAR), (STEP_VAR), _pgcd_ce, _pgcd_co); \
        PROJECTION_GEMV_DOT8_FMA((SCALE_VAR), _pgcd_ce, _pgcd_co, (XE_VAR), (XO_VAR), (ACC_VAR)); \
    } while (false)
#elif PACKETS_MIXED_TRELLIS_DENSE
#define PROJECTION_GEMV_CODES(KIND_VAR, PKT_VAR, STEP_VAR, ARITH_ARG, CE_OUT, CO_OUT) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
            PACKETS_TRELLIS_CODES_INLINE((KIND_VAR), (PKT_VAR), (STEP_VAR), (CE_OUT), (CO_OUT)); \
        } else { \
            PACKETS_DENSE_CODES_INLINE((KIND_VAR), (PKT_VAR), (STEP_VAR), (CE_OUT), (CO_OUT)); \
        } \
    } while (false)
#define PROJECTION_GEMV_SCALE(KIND_VAR, PKT_VAR, STEP_VAR, SCALE_OUT) \
    (SCALE_OUT) = PACKETS_IS_TRELLIS(KIND_VAR) ? (PKT_VAR).scale0 : 1.0
#define PROJECTION_GEMV_CODE_DOT8_FMA(KIND_VAR, PKT_VAR, STEP_VAR, ARITH_ARG, SCALE_VAR, XE_VAR, XO_VAR, ACC_VAR) \
    do { \
        vec4 _pgcd_ce, _pgcd_co; \
        PROJECTION_GEMV_CODES((KIND_VAR), (PKT_VAR), (STEP_VAR), (ARITH_ARG), _pgcd_ce, _pgcd_co); \
        PROJECTION_GEMV_DOT8_FMA((SCALE_VAR), _pgcd_ce, _pgcd_co, (XE_VAR), (XO_VAR), (ACC_VAR)); \
    } while (false)
#elif PACKETS_ANY_TRELLIS
#define PROJECTION_GEMV_CODES(KIND_VAR, PKT_VAR, STEP_VAR, ARITH_ARG, CE_OUT, CO_OUT) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
            PACKETS_TRELLIS_CODES_INLINE((KIND_VAR), (PKT_VAR), (STEP_VAR), (CE_OUT), (CO_OUT)); \
        } else { \
            packets_codes((KIND_VAR), (PKT_VAR), (STEP_VAR), (ARITH_ARG), (CE_OUT), (CO_OUT)); \
        } \
    } while (false)
#define PROJECTION_GEMV_SCALE(KIND_VAR, PKT_VAR, STEP_VAR, SCALE_OUT) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
            (SCALE_OUT) = (PKT_VAR).scale0; \
        } else { \
            (SCALE_OUT) = packets_scale((KIND_VAR), (PKT_VAR), (STEP_VAR)); \
        } \
    } while (false)
#define PROJECTION_GEMV_CODE_DOT8_FMA(KIND_VAR, PKT_VAR, STEP_VAR, ARITH_ARG, SCALE_VAR, XE_VAR, XO_VAR, ACC_VAR) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
            vec4 _pgcd_ce, _pgcd_co; \
            PACKETS_TRELLIS_CODES_INLINE((KIND_VAR), (PKT_VAR), (STEP_VAR), _pgcd_ce, _pgcd_co); \
            PROJECTION_GEMV_DOT8_FMA((SCALE_VAR), _pgcd_ce, _pgcd_co, (XE_VAR), (XO_VAR), (ACC_VAR)); \
        } else { \
            (ACC_VAR) = seismic_fma_rn((SCALE_VAR), projection_code_dot8((KIND_VAR), (PKT_VAR), (STEP_VAR), (ARITH_ARG), (XE_VAR), (XO_VAR)), (ACC_VAR)); \
        } \
    } while (false)
#else
#define PROJECTION_GEMV_CODES(KIND_VAR, PKT_VAR, STEP_VAR, ARITH_ARG, CE_OUT, CO_OUT) \
    packets_codes((KIND_VAR), (PKT_VAR), (STEP_VAR), (ARITH_ARG), (CE_OUT), (CO_OUT))
#define PROJECTION_GEMV_SCALE(KIND_VAR, PKT_VAR, STEP_VAR, SCALE_OUT) \
    (SCALE_OUT) = packets_scale((KIND_VAR), (PKT_VAR), (STEP_VAR))
#define PROJECTION_GEMV_CODE_DOT8_FMA(KIND_VAR, PKT_VAR, STEP_VAR, ARITH_ARG, SCALE_VAR, XE_VAR, XO_VAR, ACC_VAR) \
    (ACC_VAR) = seismic_fma_rn((SCALE_VAR), projection_code_dot8((KIND_VAR), (PKT_VAR), (STEP_VAR), (ARITH_ARG), (XE_VAR), (XO_VAR)), (ACC_VAR))
#endif

#if PACKETS_ANY_BIASED
struct projection_gemv_bias_info {
    uint flags;
    float b0, b1;
};

projection_gemv_bias_info projection_gemv_bias_setup(const int kind, packets_packet pkt) {
    if (!packets_biased(kind))
        return projection_gemv_bias_info(0u, 0.0, 0.0);
    const bool single = packets_groups(kind) == 1u;
    const float b0 = packets_bias(kind, pkt, 0u);
    return projection_gemv_bias_info(single ? 3u : 1u, b0, single ? b0 : packets_bias(kind, pkt, 1u));
}

vec4 projection_gemv_bias_fma4(const bool single, float b0, float b1, vec4 sx, vec4 sy, vec4 acc) {
    if (single) {
        const vec4 s = sx + sy;
        return vec4(
            seismic_fma_rn(b0, s.x, acc.x),
            seismic_fma_rn(b0, s.y, acc.y),
            seismic_fma_rn(b0, s.z, acc.z),
            seismic_fma_rn(b0, s.w, acc.w));
    }
    return vec4(
        seismic_fma_rn(b1, sy.x, seismic_fma_rn(b0, sx.x, acc.x)),
        seismic_fma_rn(b1, sy.y, seismic_fma_rn(b0, sx.y, acc.y)),
        seismic_fma_rn(b1, sy.z, seismic_fma_rn(b0, sx.z, acc.z)),
        seismic_fma_rn(b1, sy.w, seismic_fma_rn(b0, sx.w, acc.w)));
}
#endif

#if !PACKETS_ANY_TRELLIS
// Compact pure-value FMA helpers for non-Trellis formats: keep SPIR-V word
// counts and Wave64 Vega LLPC function bounds identical to baseline.
struct projection_gemv_pair_codes {
    float sw;
    vec4 cew, cow;
    float su;
    vec4 ceu, cou;
};

float projection_gemv_fma_packed(const int act, float scale, vec4 ce, vec4 co, uvec4 raw, float acc) {
    vec4 xe, xo;
    element_split8(act, raw, xe, xo);
    return seismic_fma_rn(scale, projection_dot8(ce, co, xe, xo), acc);
}

vec2 projection_gemv_fma_packed_pair(const int act, projection_gemv_pair_codes c, uvec4 raw, vec2 acc) {
    vec4 xe, xo;
    element_split8(act, raw, xe, xo);
    return vec2(
        seismic_fma_rn(c.sw, projection_dot8(c.cew, c.cow, xe, xo), acc.x),
        seismic_fma_rn(c.su, projection_dot8(c.ceu, c.cou, xe, xo), acc.y));
}

float projection_gemv_fma_f32(float scale, vec4 ce, vec4 co, uvec4 raw_e, uvec4 raw_o, float acc) {
    return seismic_fma_rn(scale, projection_dot8(ce, co, uintBitsToFloat(raw_e), uintBitsToFloat(raw_o)), acc);
}

vec2 projection_gemv_fma_f32_pair(projection_gemv_pair_codes c, uvec4 raw_e, uvec4 raw_o, vec2 acc) {
    const vec4 xe = uintBitsToFloat(raw_e), xo = uintBitsToFloat(raw_o);
    return vec2(
        seismic_fma_rn(c.sw, projection_dot8(c.cew, c.cow, xe, xo), acc.x),
        seismic_fma_rn(c.su, projection_dot8(c.ceu, c.cou, xe, xo), acc.y));
}
#endif

// Explicit `4u * (...)` byte-aligned base computed as an immutable local in
// the same basic block as the four adjacent `seismic_shared_u32` reads so Mesa
// NIR/ACO proves 16-byte alignment (`ds_load_b128`) without repeating `4u *`
// four times in SPIR-V.
#define PROJECTION_GEMV_SH_UVEC4_AT(BASE4) \
    uvec4(seismic_shared_u32[(BASE4)], seismic_shared_u32[(BASE4) + 1u], \
          seismic_shared_u32[(BASE4) + 2u], seismic_shared_u32[(BASE4) + 3u])

#if PACKETS_ANY_TRELLIS
#define PROJECTION_GEMV_STEP_M_AT(PAIRED_ARG, ACT_EXPR, F32_ARG, AT_EXPR, COMP, COMP2) \
    { \
        const uint _pgs_b4 = 4u * (AT_EXPR); \
        vec4 _pgs_xe, _pgs_xo; \
        if (F32_ARG) { \
            const uint _pgs_bo4 = 4u * ((AT_EXPR) + _pgs_chunk); \
            _pgs_xe = uintBitsToFloat(PROJECTION_GEMV_SH_UVEC4_AT(_pgs_b4)); \
            _pgs_xo = uintBitsToFloat(PROJECTION_GEMV_SH_UVEC4_AT(_pgs_bo4)); \
        } else { \
            const uvec4 _pgs_raw = PROJECTION_GEMV_SH_UVEC4_AT(_pgs_b4); \
            PROJECTION_GEMV_UNPACK8_INLINE((ACT_EXPR), _pgs_raw, _pgs_ue, _pgs_uo) \
            _pgs_xe = _pgs_ue; \
            _pgs_xo = _pgs_uo; \
        } \
        PROJECTION_GEMV_DOT8_FMA(_pgs_scale, _pgs_ce, _pgs_co, _pgs_xe, _pgs_xo, COMP); \
        if (PAIRED_ARG) { \
            PROJECTION_GEMV_DOT8_FMA(_pgs_scale2, _pgs_ce2, _pgs_co2, _pgs_xe, _pgs_xo, COMP2); \
        } \
    }
#define PROJECTION_GEMV_STEP_FUSE2(PAIRED_ARG, R_ROWS_ARG) (!(PAIRED_ARG) && (((R_ROWS_ARG) & 1u) == 0u))
#else
#define PROJECTION_GEMV_STEP_M_AT(PAIRED_ARG, ACT_EXPR, F32_ARG, AT_EXPR, COMP, COMP2) \
    { \
        const uint _pgs_b4 = 4u * (AT_EXPR); \
        if (PAIRED_ARG) { \
            const projection_gemv_pair_codes _pgs_pc = projection_gemv_pair_codes( \
                _pgs_scale, _pgs_ce, _pgs_co, _pgs_scale2, _pgs_ce2, _pgs_co2); \
            vec2 _pgs_p; \
            if (F32_ARG) { \
                const uint _pgs_bo4 = 4u * ((AT_EXPR) + _pgs_chunk); \
                _pgs_p = projection_gemv_fma_f32_pair(_pgs_pc, \
                    PROJECTION_GEMV_SH_UVEC4_AT(_pgs_b4), PROJECTION_GEMV_SH_UVEC4_AT(_pgs_bo4), vec2((COMP), (COMP2))); \
            } else { \
                _pgs_p = projection_gemv_fma_packed_pair((ACT_EXPR), _pgs_pc, \
                    PROJECTION_GEMV_SH_UVEC4_AT(_pgs_b4), vec2((COMP), (COMP2))); \
            } \
            (COMP) = _pgs_p.x; \
            (COMP2) = _pgs_p.y; \
        } else { \
            if (F32_ARG) { \
                const uint _pgs_bo4 = 4u * ((AT_EXPR) + _pgs_chunk); \
                (COMP) = projection_gemv_fma_f32(_pgs_scale, _pgs_ce, _pgs_co, \
                    PROJECTION_GEMV_SH_UVEC4_AT(_pgs_b4), PROJECTION_GEMV_SH_UVEC4_AT(_pgs_bo4), (COMP)); \
            } else { \
                (COMP) = projection_gemv_fma_packed((ACT_EXPR), _pgs_scale, _pgs_ce, _pgs_co, \
                    PROJECTION_GEMV_SH_UVEC4_AT(_pgs_b4), (COMP)); \
            } \
        } \
    }
#define PROJECTION_GEMV_STEP_FUSE2(PAIRED_ARG, R_ROWS_ARG) false
#endif

#define PROJECTION_GEMV_STEP_M(PAIRED_ARG, ACT_EXPR, F32_ARG, MAXM_ARG, M_LIT, COMP, COMP2) \
    if ((M_LIT) < (MAXM_ARG)) { \
        if ((M_LIT) < _pgs_m_rows) { \
            PROJECTION_GEMV_STEP_M_AT(PAIRED_ARG, ACT_EXPR, F32_ARG, _pgs_at0 + (M_LIT) * _pgs_ms, COMP, COMP2) \
        } \
    }

#if PACKETS_ANY_BIASED
#define PROJECTION_GEMV_BIAS_LOAD_M(MAXM_ARG, M_LIT, SX_COMP, SY_COMP) \
    if ((M_LIT) < (MAXM_ARG)) { \
        if ((M_LIT) < _pgs_m_rows) { \
            const uint _pgs_so = _pgs_so0 + (M_LIT) * _pgs_so_stride; \
            (SX_COMP) = PROJECTION_SH_F32_LOAD(_pgs_so); \
            (SY_COMP) = PROJECTION_SH_F32_LOAD(_pgs_so + 1u); \
        } \
    }

#define PROJECTION_GEMV_STEP_BIAS(TWO_EXPR, MAXM_ARG) \
    { \
        const projection_gemv_bias_info _pgs_bi = projection_gemv_bias_setup(_pgs_wk, _pgs_pkt); \
        projection_gemv_bias_info _pgs_bi2 = projection_gemv_bias_info(0u, 0.0, 0.0); \
        if (TWO_EXPR) { \
            _pgs_bi2 = projection_gemv_bias_setup(_pgs_k2, _pgs_pkt2); \
        } \
        if ((_pgs_bi.flags | _pgs_bi2.flags) != 0u) { \
            const uint _pgs_so0 = _pgs_sums + 2u * _pgs_local; \
            const uint _pgs_so_stride = 2u * _pgs_chunk; \
            vec4 _pgs_sx = vec4(PROJECTION_SH_F32_LOAD(_pgs_so0), 0.0, 0.0, 0.0); \
            vec4 _pgs_sy = vec4(PROJECTION_SH_F32_LOAD(_pgs_so0 + 1u), 0.0, 0.0, 0.0); \
            PROJECTION_GEMV_BIAS_LOAD_M(MAXM_ARG, 1u, _pgs_sx.y, _pgs_sy.y) \
            PROJECTION_GEMV_BIAS_LOAD_M(MAXM_ARG, 2u, _pgs_sx.z, _pgs_sy.z) \
            PROJECTION_GEMV_BIAS_LOAD_M(MAXM_ARG, 3u, _pgs_sx.w, _pgs_sy.w) \
            if (_pgs_bi.flags != 0u) \
                _pgs_lo = projection_gemv_bias_fma4((_pgs_bi.flags & 2u) != 0u, _pgs_bi.b0, _pgs_bi.b1, _pgs_sx, _pgs_sy, _pgs_lo); \
            if (TWO_EXPR) { \
                if (_pgs_bi2.flags != 0u) \
                    _pgs_lo2 = projection_gemv_bias_fma4((_pgs_bi2.flags & 2u) != 0u, _pgs_bi2.b0, _pgs_bi2.b1, _pgs_sx, _pgs_sy, _pgs_lo2); \
            } \
            if ((MAXM_ARG) > 4u) { \
                if (_pgs_m_rows > 4u) { \
                    const uint _pgs_so4 = _pgs_so0 + 4u * _pgs_so_stride; \
                    _pgs_sx = vec4(PROJECTION_SH_F32_LOAD(_pgs_so4), 0.0, 0.0, 0.0); \
                    _pgs_sy = vec4(PROJECTION_SH_F32_LOAD(_pgs_so4 + 1u), 0.0, 0.0, 0.0); \
                    PROJECTION_GEMV_BIAS_LOAD_M(MAXM_ARG, 5u, _pgs_sx.y, _pgs_sy.y) \
                    PROJECTION_GEMV_BIAS_LOAD_M(MAXM_ARG, 6u, _pgs_sx.z, _pgs_sy.z) \
                    PROJECTION_GEMV_BIAS_LOAD_M(MAXM_ARG, 7u, _pgs_sx.w, _pgs_sy.w) \
                    if (_pgs_bi.flags != 0u) \
                        _pgs_hi = projection_gemv_bias_fma4((_pgs_bi.flags & 2u) != 0u, _pgs_bi.b0, _pgs_bi.b1, _pgs_sx, _pgs_sy, _pgs_hi); \
                    if (TWO_EXPR) { \
                        if (_pgs_bi2.flags != 0u) \
                            _pgs_hi2 = projection_gemv_bias_fma4((_pgs_bi2.flags & 2u) != 0u, _pgs_bi2.b0, _pgs_bi2.b1, _pgs_sx, _pgs_sy, _pgs_hi2); \
                    } \
                } \
            } \
        } \
    }
#else
#define PROJECTION_GEMV_STEP_BIAS(PAIRED_ARG, MAXM_ARG)
#endif

#if PACKETS_ANY_TRELLIS
#if PACKETS_ANY_TRELLIS_RESIDUAL
#define PROJECTION_GEMV_SHUFFLE_TRELLIS_REL(PKT_OUT, BCAST_COND) \
    do { \
        const float _pglp_rs = seismic_shuffle((PKT_OUT).trellis_rel_scale, SEISMIC_LANE & ~7u); \
        if (BCAST_COND) (PKT_OUT).trellis_rel_scale = _pglp_rs; \
    } while (false)
#else
#define PROJECTION_GEMV_SHUFFLE_TRELLIS_REL(PKT_OUT, BCAST_COND) do {} while (false)
#endif

#if PACKETS_ANY_TRELLIS_PLANES_1
#define PROJECTION_GEMV_SHUFFLE_CARRY_1(PL, WORDS_V, CARRY_V, SHUF) else if ((PL) == 1u) { const uint _pglp_c = subgroupShuffleUp((WORDS_V).x, 1u); if (SHUF) (CARRY_V).x = _pglp_c & 0x3ffu; }
#else
#define PROJECTION_GEMV_SHUFFLE_CARRY_1(PL, WORDS_V, CARRY_V, SHUF)
#endif
#if PACKETS_ANY_TRELLIS_PLANES_2
#define PROJECTION_GEMV_SHUFFLE_CARRY_2(PL, WORDS_V, CARRY_V, SHUF) else if ((PL) == 2u) { const uvec2 _pglp_c = subgroupShuffleUp((WORDS_V).xy, 1u); if (SHUF) (CARRY_V).xy = _pglp_c & 0x3ffu; }
#else
#define PROJECTION_GEMV_SHUFFLE_CARRY_2(PL, WORDS_V, CARRY_V, SHUF)
#endif
#if PACKETS_ANY_TRELLIS_PLANES_3
#define PROJECTION_GEMV_SHUFFLE_CARRY_3(PL, WORDS_V, CARRY_V, SHUF) else if ((PL) == 3u) { const uvec3 _pglp_c = subgroupShuffleUp((WORDS_V).xyz, 1u); if (SHUF) (CARRY_V).xyz = _pglp_c & 0x3ffu; }
#else
#define PROJECTION_GEMV_SHUFFLE_CARRY_3(PL, WORDS_V, CARRY_V, SHUF)
#endif
#if PACKETS_ANY_TRELLIS_PLANES_4
#define PROJECTION_GEMV_SHUFFLE_CARRY_4(PL, WORDS_V, CARRY_V, SHUF) else if ((PL) == 4u) { const uvec4 _pglp_c = subgroupShuffleUp((WORDS_V), 1u); if (SHUF) (CARRY_V) = _pglp_c & 0x3ffu; }
#else
#define PROJECTION_GEMV_SHUFFLE_CARRY_4(PL, WORDS_V, CARRY_V, SHUF)
#endif

#if PACKETS_ANY_TRELLIS_DUAL_BANK && !defined(PACKETS_CONFIG_TRELLIS_COARSE)
#define PROJECTION_GEMV_SHUFFLE_TRELLIS_BANK1(KIND_VAR, PKT_OUT, SHUF) \
    do { \
        const uint _pglp_q = PACKETS_TRELLIS_BANK1_PLANES(KIND_VAR); \
        if (_pglp_q > 0u) { \
            if (false) {} \
            PROJECTION_GEMV_SHUFFLE_CARRY_1(_pglp_q, (PKT_OUT).trellis_res, (PKT_OUT).trellis_res_carry, (SHUF)) \
            PROJECTION_GEMV_SHUFFLE_CARRY_2(_pglp_q, (PKT_OUT).trellis_res, (PKT_OUT).trellis_res_carry, (SHUF)) \
            PROJECTION_GEMV_SHUFFLE_CARRY_3(_pglp_q, (PKT_OUT).trellis_res, (PKT_OUT).trellis_res_carry, (SHUF)) \
            PROJECTION_GEMV_SHUFFLE_CARRY_4(_pglp_q, (PKT_OUT).trellis_res, (PKT_OUT).trellis_res_carry, (SHUF)) \
        } \
    } while (false)
#else
#define PROJECTION_GEMV_SHUFFLE_TRELLIS_BANK1(KIND_VAR, PKT_OUT, SHUF) do {} while (false)
#endif

#define PROJECTION_GEMV_LOAD_TRELLIS_CORE(KIND_VAR, W_EXPR, ROW_VAR, P_VAR, SUB_EXPR, PKT_OUT) \
    do { \
        const uint _pglp_abs = (W_EXPR).packet_first + (P_VAR); \
        const bool _pglp_shuf = ((SUB_EXPR) != 0u) && ((_pglp_abs & 7u) != 0u); \
        const bool _pglp_bcast = (((W_EXPR).packet_first & 7u) == 0u) && (((SUB_EXPR) & 7u) != 0u) && ((_pglp_abs & 7u) != 0u); \
        PACKETS_LOAD_TRELLIS_INLINE((KIND_VAR), \
            projection_weights_row((W_EXPR), (ROW_VAR)), \
            (W_EXPR).geometry, _pglp_abs, _pglp_shuf, _pglp_bcast, (PKT_OUT)); \
        const uint _pglp_pl = PACKETS_TRELLIS_PLANES(KIND_VAR); \
        if (false) {} \
        PROJECTION_GEMV_SHUFFLE_CARRY_1(_pglp_pl, (PKT_OUT).low, (PKT_OUT).trellis_carry, _pglp_shuf) \
        PROJECTION_GEMV_SHUFFLE_CARRY_2(_pglp_pl, (PKT_OUT).low, (PKT_OUT).trellis_carry, _pglp_shuf) \
        PROJECTION_GEMV_SHUFFLE_CARRY_3(_pglp_pl, (PKT_OUT).low, (PKT_OUT).trellis_carry, _pglp_shuf) \
        PROJECTION_GEMV_SHUFFLE_CARRY_4(_pglp_pl, (PKT_OUT).low, (PKT_OUT).trellis_carry, _pglp_shuf) \
        PROJECTION_GEMV_SHUFFLE_TRELLIS_BANK1((KIND_VAR), (PKT_OUT), _pglp_shuf); \
        const float _pglp_s0 = seismic_shuffle((PKT_OUT).scale0, SEISMIC_LANE & ~7u); \
        if (_pglp_bcast) (PKT_OUT).scale0 = _pglp_s0; \
        PROJECTION_GEMV_SHUFFLE_TRELLIS_REL((PKT_OUT), _pglp_bcast); \
    } while (false)

#if PACKETS_ALL_TRELLIS
#define PROJECTION_GEMV_LOAD_PACKET(KIND_VAR, W_EXPR, ROW_VAR, P_VAR, SUB_EXPR, PKT_OUT) \
    PROJECTION_GEMV_LOAD_TRELLIS_CORE((KIND_VAR), (W_EXPR), (ROW_VAR), (P_VAR), (SUB_EXPR), (PKT_OUT))
#elif PACKETS_MIXED_TRELLIS_DENSE
#define PROJECTION_GEMV_LOAD_PACKET(KIND_VAR, W_EXPR, ROW_VAR, P_VAR, SUB_EXPR, PKT_OUT) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
            PROJECTION_GEMV_LOAD_TRELLIS_CORE((KIND_VAR), (W_EXPR), (ROW_VAR), (P_VAR), (SUB_EXPR), (PKT_OUT)); \
        } else { \
            PACKETS_LOAD_DENSE_INLINE((KIND_VAR), projection_weights_row((W_EXPR), (ROW_VAR)), \
                (W_EXPR).geometry, (W_EXPR).packet_first + (P_VAR), (W_EXPR).k, (PKT_OUT)); \
        } \
    } while (false)
#else
#define PROJECTION_GEMV_LOAD_PACKET(KIND_VAR, W_EXPR, ROW_VAR, P_VAR, SUB_EXPR, PKT_OUT) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
            PROJECTION_GEMV_LOAD_TRELLIS_CORE((KIND_VAR), (W_EXPR), (ROW_VAR), (P_VAR), (SUB_EXPR), (PKT_OUT)); \
        } else { \
            (PKT_OUT) = projection_packet((KIND_VAR), (W_EXPR), (ROW_VAR), (P_VAR)); \
        } \
    } while (false)
#endif
#else
#define PROJECTION_GEMV_LOAD_PACKET(KIND_VAR, W_EXPR, ROW_VAR, P_VAR, SUB_EXPR, PKT_OUT) \
    (PKT_OUT) = projection_packet((KIND_VAR), (W_EXPR), (ROW_VAR), (P_VAR))
#endif

#if PACKETS_ANY_SIGNS
#define PROJECTION_GEMV_STEP_SIGNS(MAXM_ARG, ARITHMETIC_ARG, ACT_EXPR, F32_ARG) \
    if ((MAXM_ARG) == 1u && (ARITHMETIC_ARG) && (packets_signs(_pgs_wk) || (_pgs_two && packets_signs(_pgs_k2)))) { \
        vec4 _pgs_xe, _pgs_xo; \
        PROJECTION_GEMV_X8_INLINE((ACT_EXPR), (F32_ARG), \
            projection_gemv_x_word((F32_ARG), _pgs_word, 0u, _pgs_step, _pgs_chunk, _pgs_local), \
            _pgs_chunk, _pgs_xe, _pgs_xo); \
        _pgs_lo.x = seismic_fma_rn(_pgs_scale, projection_code_dot8(_pgs_wk, _pgs_pkt, _pgs_step, (ARITHMETIC_ARG), _pgs_xe, _pgs_xo), _pgs_lo.x); \
        if (_pgs_two) { \
            _pgs_lo2.x = seismic_fma_rn(_pgs_scale2, projection_code_dot8(_pgs_k2, _pgs_pkt2, _pgs_step, (ARITHMETIC_ARG), _pgs_xe, _pgs_xo), _pgs_lo2.x); \
        } \
    } else
#else
#define PROJECTION_GEMV_STEP_SIGNS(MAXM_ARG, ARITHMETIC_ARG, ACT_EXPR, F32_ARG)
#endif
// up to `MAXM_ARG` activation rows: a single loop handles both paired
// `(W[r], U[r])` and unpaired even-`R_ROWS` `(W[r], W[r+1])` two-row fusion
// (`_pgs_fuse2`), issuing both packet loads back-to-back for 2x MLP and
// reading/unpacking each staged activation vector once for both weight rows
// without duplicating the step body in SPIR-V.
#define PROJECTION_GEMV_STEP_INLINE(WK_EXPR, UK_EXPR, PAIRED_ARG, R_ROWS_ARG, MAXM_ARG, F32_ARG, ARITHMETIC_ARG, \
    ACT_EXPR, W_EXPR, U_EXPR, FIRST_ROW_EXPR, ROWS_EXPR, P_EXPR, LOCAL_EXPR, SUB_EXPR, M_ROWS_EXPR, CHUNK_EXPR, WORD_EXPR, \
    SUMS_EXPR, LIVE_EXPR, ACC_VAR, ACC2_VAR) \
    do { \
        const int _pgs_wk = (WK_EXPR), _pgs_uk = (UK_EXPR); \
        const bool _pgs_fuse2 = PROJECTION_GEMV_STEP_FUSE2(PAIRED_ARG, R_ROWS_ARG); \
        const bool _pgs_two = (PAIRED_ARG) || _pgs_fuse2; \
        const uint _pgs_rstep = _pgs_fuse2 ? 2u : 1u; \
        const int _pgs_k2 = (PAIRED_ARG) ? _pgs_uk : _pgs_wk; \
        const uint _pgs_first_row = (FIRST_ROW_EXPR), _pgs_rows = (ROWS_EXPR); \
        const uint _pgs_p = (P_EXPR), _pgs_local = (LOCAL_EXPR), _pgs_sub = (SUB_EXPR); \
        const uint _pgs_m_rows = (M_ROWS_EXPR), _pgs_chunk = (CHUNK_EXPR); \
        const uint _pgs_word = (WORD_EXPR), _pgs_sums = (SUMS_EXPR); \
        const bool _pgs_live = (LIVE_EXPR); \
        for (uint _pgs_r = 0u; _pgs_r < (R_ROWS_ARG); _pgs_r += _pgs_rstep) { \
            const uint _pgs_row = min(_pgs_first_row + _pgs_r, _pgs_rows - 1u); \
            packets_packet _pgs_pkt; \
            PROJECTION_GEMV_LOAD_PACKET(_pgs_wk, (W_EXPR), _pgs_row, _pgs_p, _pgs_sub, _pgs_pkt); \
            packets_packet _pgs_pkt2; \
            if (_pgs_two) { \
                const projection_weights _pgs_w2 = (PAIRED_ARG) ? (U_EXPR) : (W_EXPR); \
                const uint _pgs_row2 = (PAIRED_ARG) ? _pgs_row : min(_pgs_first_row + _pgs_r + 1u, _pgs_rows - 1u); \
                PROJECTION_GEMV_LOAD_PACKET(_pgs_k2, _pgs_w2, _pgs_row2, _pgs_p, _pgs_sub, _pgs_pkt2); \
            } \
            if (_pgs_live) { \
                vec4 _pgs_lo = ((R_ROWS_ARG) == 1u || _pgs_r == 0u) ? (ACC_VAR).lo0 \
                    : (_pgs_r == 1u ? (ACC_VAR).lo1 : (_pgs_r == 2u ? (ACC_VAR).lo2 : (ACC_VAR).lo3)); \
                vec4 _pgs_hi = vec4(0.0); \
                if ((MAXM_ARG) > 4u) { \
                    _pgs_hi = ((R_ROWS_ARG) == 1u || _pgs_r == 0u) ? (ACC_VAR).hi0 \
                        : (_pgs_r == 1u ? (ACC_VAR).hi1 : (_pgs_r == 2u ? (ACC_VAR).hi2 : (ACC_VAR).hi3)); \
                } \
                vec4 _pgs_lo2 = vec4(0.0), _pgs_hi2 = vec4(0.0); \
                if (_pgs_two) { \
                    if (PAIRED_ARG) { \
                        _pgs_lo2 = ((R_ROWS_ARG) == 1u || _pgs_r == 0u) ? (ACC2_VAR).lo0 \
                            : (_pgs_r == 1u ? (ACC2_VAR).lo1 : (_pgs_r == 2u ? (ACC2_VAR).lo2 : (ACC2_VAR).lo3)); \
                        if ((MAXM_ARG) > 4u) { \
                            _pgs_hi2 = ((R_ROWS_ARG) == 1u || _pgs_r == 0u) ? (ACC2_VAR).hi0 \
                                : (_pgs_r == 1u ? (ACC2_VAR).hi1 : (_pgs_r == 2u ? (ACC2_VAR).hi2 : (ACC2_VAR).hi3)); \
                        } \
                    } else { \
                        _pgs_lo2 = _pgs_r == 0u ? (ACC_VAR).lo1 : (ACC_VAR).lo3; \
                        if ((MAXM_ARG) > 4u) { \
                            _pgs_hi2 = _pgs_r == 0u ? (ACC_VAR).hi1 : (ACC_VAR).hi3; \
                        } \
                    } \
                } \
                [[dont_unroll]] for (uint _pgs_step = 0u; _pgs_step < 4u; ++_pgs_step) { \
                    float _pgs_scale, _pgs_scale2 = 0.0; \
                    PROJECTION_GEMV_SCALE(_pgs_wk, _pgs_pkt, _pgs_step, _pgs_scale); \
                    if (_pgs_two) { PROJECTION_GEMV_SCALE(_pgs_k2, _pgs_pkt2, _pgs_step, _pgs_scale2); } \
                    PROJECTION_GEMV_STEP_SIGNS(MAXM_ARG, ARITHMETIC_ARG, ACT_EXPR, F32_ARG) \
                    { \
                        vec4 _pgs_ce, _pgs_co, _pgs_ce2 = vec4(0.0), _pgs_co2 = vec4(0.0); \
                        PROJECTION_GEMV_CODES(_pgs_wk, _pgs_pkt, _pgs_step, (ARITHMETIC_ARG), _pgs_ce, _pgs_co); \
                        if (_pgs_two) { PROJECTION_GEMV_CODES(_pgs_k2, _pgs_pkt2, _pgs_step, (ARITHMETIC_ARG), _pgs_ce2, _pgs_co2); } \
                        const uint _pgs_at0 = projection_gemv_x_word((F32_ARG), _pgs_word, 0u, _pgs_step, _pgs_chunk, _pgs_local); \
                        const uint _pgs_ms = ((F32_ARG) ? 8u : 4u) * _pgs_chunk; \
                        PROJECTION_GEMV_STEP_M_AT(_pgs_two, ACT_EXPR, F32_ARG, _pgs_at0, _pgs_lo.x, _pgs_lo2.x) \
                        if ((MAXM_ARG) > 1u && _pgs_m_rows > 1u) { \
                            PROJECTION_GEMV_STEP_M(_pgs_two, ACT_EXPR, F32_ARG, MAXM_ARG, 1u, _pgs_lo.y, _pgs_lo2.y) \
                            PROJECTION_GEMV_STEP_M(_pgs_two, ACT_EXPR, F32_ARG, MAXM_ARG, 2u, _pgs_lo.z, _pgs_lo2.z) \
                            PROJECTION_GEMV_STEP_M(_pgs_two, ACT_EXPR, F32_ARG, MAXM_ARG, 3u, _pgs_lo.w, _pgs_lo2.w) \
                            PROJECTION_GEMV_STEP_M(_pgs_two, ACT_EXPR, F32_ARG, MAXM_ARG, 4u, _pgs_hi.x, _pgs_hi2.x) \
                            PROJECTION_GEMV_STEP_M(_pgs_two, ACT_EXPR, F32_ARG, MAXM_ARG, 5u, _pgs_hi.y, _pgs_hi2.y) \
                            PROJECTION_GEMV_STEP_M(_pgs_two, ACT_EXPR, F32_ARG, MAXM_ARG, 6u, _pgs_hi.z, _pgs_hi2.z) \
                            PROJECTION_GEMV_STEP_M(_pgs_two, ACT_EXPR, F32_ARG, MAXM_ARG, 7u, _pgs_hi.w, _pgs_hi2.w) \
                        } \
                    } \
                } \
                PROJECTION_GEMV_STEP_BIAS(_pgs_two, MAXM_ARG) \
                if ((R_ROWS_ARG) == 1u) { \
                    (ACC_VAR).lo0 = _pgs_lo; \
                    if ((MAXM_ARG) > 4u) (ACC_VAR).hi0 = _pgs_hi; \
                    if (PAIRED_ARG) { \
                        (ACC2_VAR).lo0 = _pgs_lo2; \
                        if ((MAXM_ARG) > 4u) (ACC2_VAR).hi0 = _pgs_hi2; \
                    } \
                } else if (_pgs_fuse2) { \
                    if (_pgs_r == 0u) { \
                        (ACC_VAR).lo0 = _pgs_lo; (ACC_VAR).lo1 = _pgs_lo2; \
                        if ((MAXM_ARG) > 4u) { (ACC_VAR).hi0 = _pgs_hi; (ACC_VAR).hi1 = _pgs_hi2; } \
                    } else { \
                        (ACC_VAR).lo2 = _pgs_lo; (ACC_VAR).lo3 = _pgs_lo2; \
                        if ((MAXM_ARG) > 4u) { (ACC_VAR).hi2 = _pgs_hi; (ACC_VAR).hi3 = _pgs_hi2; } \
                    } \
                } else { \
                    if (_pgs_r == 0u) { \
                        (ACC_VAR).lo0 = _pgs_lo; \
                        if ((MAXM_ARG) > 4u) (ACC_VAR).hi0 = _pgs_hi; \
                        if (PAIRED_ARG) { (ACC2_VAR).lo0 = _pgs_lo2; if ((MAXM_ARG) > 4u) (ACC2_VAR).hi0 = _pgs_hi2; } \
                    } else if (_pgs_r == 1u) { \
                        (ACC_VAR).lo1 = _pgs_lo; \
                        if ((MAXM_ARG) > 4u) (ACC_VAR).hi1 = _pgs_hi; \
                        if (PAIRED_ARG) { (ACC2_VAR).lo1 = _pgs_lo2; if ((MAXM_ARG) > 4u) (ACC2_VAR).hi1 = _pgs_hi2; } \
                    } else if (_pgs_r == 2u) { \
                        (ACC_VAR).lo2 = _pgs_lo; \
                        if ((MAXM_ARG) > 4u) (ACC_VAR).hi2 = _pgs_hi; \
                        if (PAIRED_ARG) { (ACC2_VAR).lo2 = _pgs_lo2; if ((MAXM_ARG) > 4u) (ACC2_VAR).hi2 = _pgs_hi2; } \
                    } else { \
                        (ACC_VAR).lo3 = _pgs_lo; \
                        if ((MAXM_ARG) > 4u) (ACC_VAR).hi3 = _pgs_hi; \
                        if (PAIRED_ARG) { (ACC2_VAR).lo3 = _pgs_lo2; if ((MAXM_ARG) > 4u) (ACC2_VAR).hi3 = _pgs_hi2; } \
                    } \
                } \
            } \
        } \
    } while (false)

// Scalar literal-mask subgroup butterfly over active components `0..MAXM` of
// `V` (`REDUCE_LANES_SUM_INLINE`: masks `16u, 8u, 4u, 2u, 1u` gated by
// `LANES >= 32u..2u`, since Seismic logical subgroups are always <= 32 lanes).
// Keeps every `OpGroupNonUniformShuffleXor` scalar with a compile-time
// `OpConstant` mask (avoiding vector/dynamic-mask shuffles that Qualcomm QGLC
// miscompiles on Adreno X2-90, #688) and directly in the entry function under
// `inline_calls = false` (AMD LLPC, #716) with zero runtime branches.
#define PROJECTION_GEMV_REDUCE_VEC4(V, M_OFF, MAXM, LANES) \
    do { \
        if ((M_OFF) + 0u < (MAXM)) { REDUCE_LANES_SUM_INLINE((V).x, (LANES), (V).x); } \
        if ((M_OFF) + 1u < (MAXM)) { REDUCE_LANES_SUM_INLINE((V).y, (LANES), (V).y); } \
        if ((M_OFF) + 2u < (MAXM)) { REDUCE_LANES_SUM_INLINE((V).z, (LANES), (V).z); } \
        if ((M_OFF) + 3u < (MAXM)) { REDUCE_LANES_SUM_INLINE((V).w, (LANES), (V).w); } \
    } while (false)

#define PROJECTION_GEMV_REDUCE_ROW(R_LIT, R_ROWS, MAXM, M_ROWS, LANES, PAIRED, LO1, HI1, LO2, HI2) \
    if ((R_LIT) < (R_ROWS)) { \
        PROJECTION_GEMV_REDUCE_VEC4(LO1, 0u, MAXM, LANES); \
        if ((MAXM) > 4u) { PROJECTION_GEMV_REDUCE_VEC4(HI1, 4u, MAXM, LANES); } \
        if (PAIRED) { \
            PROJECTION_GEMV_REDUCE_VEC4(LO2, 0u, MAXM, LANES); \
            if ((MAXM) > 4u) { PROJECTION_GEMV_REDUCE_VEC4(HI2, 4u, MAXM, LANES); } \
        } \
    }

#if PACKETS_ANY_TRELLIS
#define PROJECTION_GEMV_SUMS_LOOP(WK_VAR, UK_VAR, PAIRED_ARG, R_ROWS_ARG, LANES_ARG, MAXM_ARG, F32_ARG, ARITHMETIC_ARG, \
    IN_VAR, W_VAR, U_VAR, FIRST_ROW_VAR, ROWS_VAR, FIRST_VAR, COUNT_VAR, PACKETS_VAR, SUB_VAR, M_ROWS_VAR, CHUNK_VAR, \
    WORD_VAR, SUMS_VAR, TOTALS_ACC, TOTALS2_ACC) \
    [[dont_unroll]] for (uint _pgsu_base = 0u; _pgsu_base < (COUNT_VAR); _pgsu_base += (LANES_ARG)) { \
        const uint _pgsu_local = _pgsu_base + (SUB_VAR); \
        const bool _pgsu_live = ((FIRST_ROW_VAR) < (ROWS_VAR)) && ((PACKETS_VAR) % (LANES_ARG) == 0u || _pgsu_local < (COUNT_VAR)); \
        const uint _pgsu_clamped = min(_pgsu_local, (COUNT_VAR) - 1u); \
        PROJECTION_GEMV_STEP_INLINE((WK_VAR), (UK_VAR), (PAIRED_ARG), (R_ROWS_ARG), (MAXM_ARG), (F32_ARG), (ARITHMETIC_ARG), \
            (IN_VAR).act, (W_VAR), (U_VAR), (FIRST_ROW_VAR), (ROWS_VAR), (FIRST_VAR) + _pgsu_clamped, _pgsu_clamped, (SUB_VAR), \
            (M_ROWS_VAR), (CHUNK_VAR), (WORD_VAR), (SUMS_VAR), _pgsu_live, TOTALS_ACC, TOTALS2_ACC); \
    }
#else
#define PROJECTION_GEMV_SUMS_LOOP(WK_VAR, UK_VAR, PAIRED_ARG, R_ROWS_ARG, LANES_ARG, MAXM_ARG, F32_ARG, ARITHMETIC_ARG, \
    IN_VAR, W_VAR, U_VAR, FIRST_ROW_VAR, ROWS_VAR, FIRST_VAR, COUNT_VAR, PACKETS_VAR, SUB_VAR, M_ROWS_VAR, CHUNK_VAR, \
    WORD_VAR, SUMS_VAR, TOTALS_ACC, TOTALS2_ACC) \
    if ((FIRST_ROW_VAR) < (ROWS_VAR)) { \
        [[dont_unroll]] for (uint _pgsu_base = 0u; _pgsu_base < (COUNT_VAR); _pgsu_base += (LANES_ARG)) { \
            const uint _pgsu_local = _pgsu_base + (SUB_VAR); \
            if ((PACKETS_VAR) % (LANES_ARG) == 0u || _pgsu_local < (COUNT_VAR)) { \
                PROJECTION_GEMV_STEP_INLINE((WK_VAR), (UK_VAR), (PAIRED_ARG), (R_ROWS_ARG), (MAXM_ARG), (F32_ARG), (ARITHMETIC_ARG), \
                    (IN_VAR).act, (W_VAR), (U_VAR), (FIRST_ROW_VAR), (ROWS_VAR), (FIRST_VAR) + _pgsu_local, _pgsu_local, (SUB_VAR), \
                    (M_ROWS_VAR), (CHUNK_VAR), (WORD_VAR), (SUMS_VAR), true, TOTALS_ACC, TOTALS2_ACC); \
            } \
        } \
    }
#endif

// The sums of one GEMV workgroup with the activation-row bound `MAXM_ARG`.
// Staging, `barrier()`s, Workgroup LDS reads, and subgroup reductions stay in
// the entry function while packet decode/dot math stays in compact pure leaf
// helpers (#469, #716).
#define projection_gemv_sums(WK_ARG, UK_ARG, PAIRED_ARG, R_ROWS_ARG, LANES_ARG, MAXM_ARG, F32_ARG, ARITHMETIC_ARG, \
    NORM_ARG, IN_ARG, W_ARG, U_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, TILE_ARG, TOTALS_ACC, TOTALS2_ACC) \
    do { \
        const int _pgsu_wk = (WK_ARG), _pgsu_uk = (UK_ARG); \
        const projection_prologue _pgsu_in = (IN_ARG); \
        const projection_weights _pgsu_w = (W_ARG), _pgsu_u = (U_ARG); \
        const uint _pgsu_m_rows = (M_ROWS_ARG), _pgsu_rows = (ROWS_ARG), _pgsu_k = (K_ARG), _pgsu_tile = (TILE_ARG); \
        const uint _pgsu_sub = SEISMIC_LANE % (LANES_ARG); \
        const uint _pgsu_packets = (_pgsu_k + 31u) / 32u; \
        const uint _pgsu_div = (PACKETS_ANY_TRELLIS && !PACKETS_ANY_BIASED) ? max(1u, _pgsu_m_rows) : (MAXM_ARG); \
        const uint _pgsu_staged = projection_gemv_stage_packets(_pgsu_in, (F32_ARG)) / _pgsu_div; \
        const uint _pgsu_align = _pgsu_in.rht != 0 ? max((LANES_ARG), 8u) : (LANES_ARG); \
        const uint _pgsu_chunk = _pgsu_staged >= _pgsu_packets ? _pgsu_packets : _pgsu_staged / _pgsu_align * _pgsu_align; \
        if (projection_operands_need_global(_pgsu_in.operands)) \
            projection_gemv_globals(_pgsu_in, (NORM_ARG), _pgsu_m_rows); \
        TOTALS_ACC = projection_gemv_acc_zero(); \
        if (PAIRED_ARG) TOTALS2_ACC = projection_gemv_acc_zero(); \
        const uint _pgsu_word = projection_gemv_stage_word(_pgsu_in); \
        const uint _pgsu_sums = projection_gemv_sums_float((F32_ARG), _pgsu_word, (MAXM_ARG), _pgsu_chunk); \
        for (uint _pgsu_first = 0u; _pgsu_first < _pgsu_packets; _pgsu_first += _pgsu_chunk) { \
            const uint _pgsu_count = min(_pgsu_chunk, _pgsu_packets - _pgsu_first); \
            barrier(); \
            projection_gemv_stage(_pgsu_in, (NORM_ARG), (MAXM_ARG), (F32_ARG), _pgsu_m_rows, _pgsu_first, _pgsu_count, _pgsu_chunk); \
            barrier(); \
            const uint _pgsu_first_row = projection_gemv_first_row((R_ROWS_ARG), (LANES_ARG), _pgsu_tile); \
            if (_pgsu_m_rows > 0u) { \
                PROJECTION_GEMV_SUMS_LOOP(_pgsu_wk, _pgsu_uk, (PAIRED_ARG), (R_ROWS_ARG), (LANES_ARG), (MAXM_ARG), (F32_ARG), (ARITHMETIC_ARG), \
                    _pgsu_in, _pgsu_w, _pgsu_u, _pgsu_first_row, _pgsu_rows, _pgsu_first, _pgsu_count, _pgsu_packets, _pgsu_sub, \
                    _pgsu_m_rows, _pgsu_chunk, _pgsu_word, _pgsu_sums, TOTALS_ACC, TOTALS2_ACC) \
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
                    float _pgv_first; \
                    PROJECTION_GEMV_ACC_GET(_pgv_totals, _pgv_r, _pgv_m, _pgv_first); \
                    if (PAIRED_ARG) { \
                        float _pgv_second; \
                        PROJECTION_GEMV_ACC_GET(_pgv_totals2, _pgv_r, _pgv_m, _pgv_second); \
                        projection_put_pair(_pgv_out, _pgv_m, _pgv_first_row + _pgv_r, _pgv_first, _pgv_second); \
                    } else { \
                        projection_put(_pgv_out, _pgv_m, _pgv_first_row + _pgv_r, _pgv_first); \
                    } \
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

#if PROJECTION_HAS_STATIC_RHT
#define PROJECTION_ORD_STAGE_RHT_PUT(CH_LIT, C_VAR, EVEN_VAR, ODD_VAR, RHT_PTR_ARG, RHT_MODE_ARG) \
    if ((RHT_MODE_ARG) != 0 && _pos_fast_put) { \
        bool _posp_rl; \
        if (seismic_steer(_posp_rl, ((CH_LIT) * 8u + SEISMIC_SUBGROUP) < (_pos_in.columns >> 8u))) { \
            vec4 _posp_re = (EVEN_VAR), _posp_ro = (ODD_VAR); \
            RHT_FWHT_256_WARP_MODE(_posp_re, _posp_ro, (RHT_MODE_ARG), SEISMIC_LANE); \
            if (_posp_rl) { \
                projection_stage_store8(_pos_in.act, (RHT_PTR_ARG), \
                    uint64_t(_pos_m) * uint64_t(_pos_in.columns), (C_VAR), _pos_in.columns, \
                    ((RHT_PTR_ARG) & 15ul) == 0ul, _posp_re, _posp_ro); \
            } \
        } \
    }
#define PROJECTION_ORD_STAGE_RHT_FALLBACK(RHT_PTR_ARG, RHT_MODE_ARG) \
    if ((RHT_MODE_ARG) != 0 && (!_pos_done || !_pos_fast_put)) { \
        const float _pos_fb_inv = PROJECTION_SH_F32_LOAD(0u); \
        const uint _pos_blks = _pos_in.columns >> 8u; \
        for (uint _pos_b0 = 0u; _pos_b0 < _pos_blks; _pos_b0 += 8u) { \
            const uint _pos_blk = _pos_b0 + SEISMIC_SUBGROUP; \
            bool _pos_rl; \
            if (seismic_steer(_pos_rl, _pos_blk < _pos_blks)) { \
                const uint _pos_rc = _pos_blk * 256u + SEISMIC_LANE * 8u; \
                vec4 _pos_re = vec4(0.0), _pos_ro = vec4(0.0); \
                if (_pos_rl) \
                    projection_load8(_pos_in, _pos_m, _pos_rc, _pos_fb_inv, _pos_re, _pos_ro); \
                RHT_FWHT_256_WARP_MODE(_pos_re, _pos_ro, (RHT_MODE_ARG), SEISMIC_LANE); \
                if (_pos_rl) { \
                    projection_stage_store8(_pos_in.act, (RHT_PTR_ARG), \
                        uint64_t(_pos_m) * uint64_t(_pos_in.columns), _pos_rc, _pos_in.columns, \
                        ((RHT_PTR_ARG) & 15ul) == 0ul, _pos_re, _pos_ro); \
                } \
            } \
        } \
    }
#else
#define PROJECTION_ORD_STAGE_RHT_PUT(CH_LIT, C_VAR, EVEN_VAR, ODD_VAR, RHT_PTR_ARG, RHT_MODE_ARG)
#define PROJECTION_ORD_STAGE_RHT_FALLBACK(RHT_PTR_ARG, RHT_MODE_ARG)
#endif

#define PROJECTION_ORD_STAGE_PUT_CH_EX(CH_LIT, R0_VAR, R1_VAR, RHT_PTR_ARG, RHT_MODE_ARG) \
    do { \
        const uint _posp_c = ((CH_LIT) * 256u + _pos_tid) * 8u; \
        vec4 _posp_even = vec4(0.0), _posp_odd = vec4(0.0); \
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
            _posp_even = vec4( \
                element_round(_pos_in.act, _posp_e.x), element_round(_pos_in.act, _posp_e.y), \
                element_round(_pos_in.act, _posp_e.z), element_round(_pos_in.act, _posp_e.w)); \
            _posp_odd = vec4( \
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
        PROJECTION_ORD_STAGE_RHT_PUT(CH_LIT, _posp_c, _posp_even, _posp_odd, RHT_PTR_ARG, RHT_MODE_ARG) \
    } while (false)

#define projection_ordered_stage_row_rht(IN_ARG, M_ARG, OUT_ARG, S0_ARG, S1_ARG, RHT_PTR_ARG, RHT_MODE_ARG) \
    do { \
        const projection_prologue _pos_in = (IN_ARG); \
        const uint _pos_m = (M_ARG); \
        const Out _pos_out = (OUT_ARG); \
        const uint64_t _pos_s0 = (S0_ARG), _pos_s1 = (S1_ARG); \
        const uint _pos_tid = SEISMIC_THREAD, _pos_threads = SEISMIC_SUBGROUPS * 32u; \
        const uint64_t _pos_out_row = uint64_t(_pos_m) * _pos_s0; \
        bool _pos_done = false; \
        bool _pos_fast_put = false; \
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
                        PROJECTION_ORDERED_ACCUMULATE_SRAM8_INLINE(4u, _pos_lim, _pos_u, _pos_sum); \
                    } \
                } \
                float _pos_total_sq; \
                PROJECTION_ORDERED_COMBINE8_INLINE(_pos_sum, _pos_total_sq); \
                if (_pos_tid == 0u) \
                    PROJECTION_SH_F32_STORE(0u, seismic_div_rn(1.0, sqrt(seismic_div_rn(_pos_total_sq, float(_pos_in.columns)) + _pos_in.eps))); \
                barrier(); \
                const float _pos_inv = PROJECTION_SH_F32_LOAD(0u); \
                _pos_fast_put = _pos_s1 == 1ul && stored_aligned16(out_stored(_pos_out, _pos_out_row)); \
                const bool _pos_fast_norm = _pos_in.norm_stride == 1ul && (_pos_in.norm & 15ul) == 0ul; \
                PROJECTION_ORD_STAGE_PUT_CH_EX(0u, _pos_r00, _pos_r10, RHT_PTR_ARG, RHT_MODE_ARG); \
                PROJECTION_ORD_STAGE_PUT_CH_EX(1u, _pos_r01, _pos_r11, RHT_PTR_ARG, RHT_MODE_ARG); \
                PROJECTION_ORD_STAGE_PUT_CH_EX(2u, _pos_r02, _pos_r12, RHT_PTR_ARG, RHT_MODE_ARG); \
                PROJECTION_ORD_STAGE_PUT_CH_EX(3u, _pos_r03, _pos_r13, RHT_PTR_ARG, RHT_MODE_ARG); \
                _pos_done = true; \
            } \
        } \
        if (!_pos_done) { \
            projection_ordered_inverses(_pos_in, 1u, 0u, 1u, _pos_m, true, 4u); \
            const float _pos_inv = PROJECTION_SH_F32_LOAD(0u); \
            if (_pos_s1 == 1ul && stored_aligned16(out_stored(_pos_out, _pos_out_row))) { \
                const uint _pos_k8 = _pos_in.columns & ~7u; \
                for (uint _pos_b = 0u; _pos_b < _pos_k8; _pos_b += _pos_threads * 8u) { \
                    const uint _pos_c = _pos_b + _pos_tid * 8u; \
                    if (_pos_c < _pos_k8) { \
                        vec4 _pos_e, _pos_o; \
                        projection_load8(_pos_in, _pos_m, _pos_c, _pos_inv, _pos_e, _pos_o); \
                        out_put8(_pos_out, _pos_out_row + uint64_t(_pos_c), _pos_e, _pos_o); \
                    } \
                } \
                if (_pos_k8 + _pos_tid < _pos_in.columns) \
                    out_put(_pos_out, _pos_out_row + uint64_t(_pos_k8 + _pos_tid), projection_ordered_at(_pos_in, _pos_m, _pos_k8 + _pos_tid, _pos_inv)); \
            } else { \
                for (uint _pos_b = 0u; _pos_b < _pos_in.columns; _pos_b += _pos_threads) { \
                    const uint _pos_c = _pos_b + _pos_tid; \
                    if (_pos_c < _pos_in.columns) \
                        out_put(_pos_out, _pos_out_row + uint64_t(_pos_c) * _pos_s1, projection_ordered_at(_pos_in, _pos_m, _pos_c, _pos_inv)); \
                } \
            } \
        } \
        PROJECTION_ORD_STAGE_RHT_FALLBACK(RHT_PTR_ARG, RHT_MODE_ARG) \
    } while (false)

#define projection_ordered_stage_row(IN_ARG, M_ARG, OUT_ARG, S0_ARG, S1_ARG) \
    projection_ordered_stage_row_rht((IN_ARG), (M_ARG), (OUT_ARG), (S0_ARG), (S1_ARG), 0ul, 0)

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

// Entry-inlined ordered FMA step reading Workgroup LDS directly inside the
// entry function (eliminating non-entry LDS loads and `inout projection_ord_acc`
// pointer calls under `inline_calls = false`, Issue #716). Straight-line
// compile-time-gated rows emit fewer SPIR-V basic blocks than a 16-way `if/else`
// loop while targeting each scalar accumulator component directly (#469, #473).
#define PROJECTION_ORD_FMA_ONE(R_LIT, MAXM_EXPR, W_VAR, COMP) \
    if ((R_LIT) < (MAXM_EXPR)) { \
        if ((R_LIT) < _pog_m) \
            (COMP) = seismic_fma_rn(PROJECTION_SH_F32_LOAD(_pof_base + (R_LIT) * 256u), (W_VAR), (COMP)); \
    }

#define PROJECTION_ORD_FMA_INLINE(MAXM_EXPR, COL_VAR, W_VAR, ACC_VAR) \
    do { \
        const uint _pof_base = 64u + (COL_VAR); \
        PROJECTION_ORD_FMA_ONE(0u,  MAXM_EXPR, W_VAR, (ACC_VAR).r0.x) \
        PROJECTION_ORD_FMA_ONE(1u,  MAXM_EXPR, W_VAR, (ACC_VAR).r0.y) \
        PROJECTION_ORD_FMA_ONE(2u,  MAXM_EXPR, W_VAR, (ACC_VAR).r0.z) \
        PROJECTION_ORD_FMA_ONE(3u,  MAXM_EXPR, W_VAR, (ACC_VAR).r0.w) \
        PROJECTION_ORD_FMA_ONE(4u,  MAXM_EXPR, W_VAR, (ACC_VAR).r1.x) \
        PROJECTION_ORD_FMA_ONE(5u,  MAXM_EXPR, W_VAR, (ACC_VAR).r1.y) \
        PROJECTION_ORD_FMA_ONE(6u,  MAXM_EXPR, W_VAR, (ACC_VAR).r1.z) \
        PROJECTION_ORD_FMA_ONE(7u,  MAXM_EXPR, W_VAR, (ACC_VAR).r1.w) \
        PROJECTION_ORD_FMA_ONE(8u,  MAXM_EXPR, W_VAR, (ACC_VAR).r2.x) \
        PROJECTION_ORD_FMA_ONE(9u,  MAXM_EXPR, W_VAR, (ACC_VAR).r2.y) \
        PROJECTION_ORD_FMA_ONE(10u, MAXM_EXPR, W_VAR, (ACC_VAR).r2.z) \
        PROJECTION_ORD_FMA_ONE(11u, MAXM_EXPR, W_VAR, (ACC_VAR).r2.w) \
        PROJECTION_ORD_FMA_ONE(12u, MAXM_EXPR, W_VAR, (ACC_VAR).r3.x) \
        PROJECTION_ORD_FMA_ONE(13u, MAXM_EXPR, W_VAR, (ACC_VAR).r3.y) \
        PROJECTION_ORD_FMA_ONE(14u, MAXM_EXPR, W_VAR, (ACC_VAR).r3.z) \
        PROJECTION_ORD_FMA_ONE(15u, MAXM_EXPR, W_VAR, (ACC_VAR).r3.w) \
    } while (false)


#define projection_ordered_gemv_ex(KIND_ARG, PUBLISH_ARG, MAXM_ARG, DENSE_ONLY_ARG, IN_ARG, OUT_ARG, W_ARG, \
    PUB_OUT_ARG, PUB_S0_ARG, PUB_S1_ARG, PUB_ROWS_ARG, M_ARG, N_ARG, K_ARG, LOCAL_TILE_ARG) \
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
        const uint64_t _pog_row_base = _pog_w_row < _pog_n ? projection_weights_row(_pog_w, _pog_w_row) : 0ul; \
        const bool _pog_fast_plain = !(PUBLISH_ARG) && _pog_in.kind == PROJECTION_PLAIN && _pog_in.x1 == 1ul \
            && _pog_in.rows == 0ul && (_pog_in.x0 & 7ul) == 0ul && stored_aligned16(_pog_in.x); \
        projection_ord_acc _pog_acc = projection_ord_acc(vec4(0.0), vec4(0.0), vec4(0.0), vec4(0.0)); \
        for (uint _pog_k0 = 0u; _pog_k0 < _pog_k; _pog_k0 += 256u) { \
            const uint _pog_chunk = min(256u, _pog_k - _pog_k0); \
            if (_pog_fast_plain && _pog_chunk == 256u) { \
                const uint _pog_total8 = _pog_m << 5u; \
                for (uint _pog_idx8 = _pog_tid; _pog_idx8 < _pog_total8; _pog_idx8 += _pog_threads) { \
                    const uint _pog_r = _pog_idx8 >> 5u; \
                    const uint _pog_c = (_pog_idx8 & 31u) << 3u; \
                    const uvec4 _pog_raw = stored_uvec4_at(_pog_in.x, \
                        (uint64_t(_pog_r) * _pog_in.x0 + uint64_t(_pog_k0 + _pog_c)) >> 3ul); \
                    PROJECTION_GEMV_UNPACK8_INLINE(_pog_in.act, _pog_raw, _pog_ae, _pog_ao) \
                    const uint _pog_dst = 64u + (_pog_r << 8u) + _pog_c; \
                    PROJECTION_SH_F32_STORE(_pog_dst + 0u, _pog_ae.x); \
                    PROJECTION_SH_F32_STORE(_pog_dst + 1u, _pog_ao.x); \
                    PROJECTION_SH_F32_STORE(_pog_dst + 2u, _pog_ae.y); \
                    PROJECTION_SH_F32_STORE(_pog_dst + 3u, _pog_ao.y); \
                    PROJECTION_SH_F32_STORE(_pog_dst + 4u, _pog_ae.z); \
                    PROJECTION_SH_F32_STORE(_pog_dst + 5u, _pog_ao.z); \
                    PROJECTION_SH_F32_STORE(_pog_dst + 6u, _pog_ae.w); \
                    PROJECTION_SH_F32_STORE(_pog_dst + 7u, _pog_ao.w); \
                } \
            } else { \
                for (uint _pog_idx = _pog_tid; _pog_idx < _pog_m * _pog_chunk; _pog_idx += _pog_threads) { \
                    const uint _pog_r = _pog_chunk == 256u ? (_pog_idx >> 8u) : (_pog_idx / _pog_chunk); \
                    const uint _pog_c = _pog_chunk == 256u ? (_pog_idx & 255u) : (_pog_idx % _pog_chunk); \
                    const float _pog_inv = _pog_in.kind == PROJECTION_PLAIN ? 1.0 : PROJECTION_SH_F32_LOAD(_pog_r); \
                    const float _pog_val = projection_ordered_at(_pog_in, _pog_r, _pog_k0 + _pog_c, _pog_inv); \
                    PROJECTION_SH_F32_STORE(64u + _pog_r * 256u + _pog_c, _pog_val); \
                    if ((PUBLISH_ARG) && _pog_pub_rows) \
                        out_put(_pog_pub_out, uint64_t(_pog_r) * _pog_pub_s0 + uint64_t(_pog_k0 + _pog_c) * _pog_pub_s1, _pog_val); \
                } \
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
                        if ((DENSE_ONLY_ARG) || PACKETS_IS_DENSE(KIND_ARG)) { \
                            PACKETS_DENSE_LOAD8_CONTIGUOUS((KIND_ARG), _pog_row_base, \
                                _pog_w.geometry, _pog_base_col, _pog_k, \
                                _pog_wt0, _pog_wt1, _pog_wt2, _pog_wt3, _pog_wt4, _pog_wt5, _pog_wt6, _pog_wt7); \
                        } else { \
                            vec4 _pog_even, _pog_odd; \
                            const packets_packet _pog_pkt = projection_packet(_pog_kind, _pog_w, _pog_w_row, _pog_p_own); \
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
                    } \
                    PROJECTION_ORDERED_TRANSPOSE8_INLINE(_pog_wt0, _pog_wt1, _pog_wt2, _pog_wt3, _pog_wt4, _pog_wt5, _pog_wt6, _pog_wt7, _pog_u); \
                    if (_pog_w_row < _pog_n) { \
                        [[unroll]] for (uint _pog_s = 0u; _pog_s < 8u; ++_pog_s) { \
                            const uint _pog_col = _pog_sub + 8u * _pog_s + _pog_u; \
                            if (_pog_sub + 64u <= _pog_chunk || _pog_col < _pog_chunk) { \
                                const float _pog_wval = _pog_s == 0u ? _pog_wt0 : (_pog_s == 1u ? _pog_wt1 \
                                    : (_pog_s == 2u ? _pog_wt2 : (_pog_s == 3u ? _pog_wt3 \
                                    : (_pog_s == 4u ? _pog_wt4 : (_pog_s == 5u ? _pog_wt5 \
                                    : (_pog_s == 6u ? _pog_wt6 : _pog_wt7)))))); \
                                PROJECTION_ORD_FMA_INLINE((MAXM_ARG), _pog_col, _pog_wval, _pog_acc); \
                            } \
                        } \
                    } \
                } \
            } \
            barrier(); \
        } \
        for (uint _pog_r = 0u; _pog_r < _pog_m; ++_pog_r) { \
            const vec4 _pog_rv = _pog_r < 4u ? _pog_acc.r0 : (_pog_r < 8u ? _pog_acc.r1 : (_pog_r < 12u ? _pog_acc.r2 : _pog_acc.r3)); \
            const uint _pog_rc = _pog_r & 3u; \
            const float _pog_rval = _pog_rc == 0u ? _pog_rv.x : (_pog_rc == 1u ? _pog_rv.y : (_pog_rc == 2u ? _pog_rv.z : _pog_rv.w)); \
            float _pog_sum; \
            PROJECTION_ORDERED_COMBINE8_INLINE(_pog_rval, _pog_sum); \
            if (_pog_w_row < _pog_n && _pog_u == 0u) \
                projection_put(_pog_out, _pog_r, _pog_w_row, _pog_sum); \
        } \
    } while (false)

#define projection_ordered_gemv(KIND_ARG, PUBLISH_ARG, MAXM_ARG, IN_ARG, OUT_ARG, W_ARG, PUB_OUT_ARG, PUB_S0_ARG, \
    PUB_S1_ARG, PUB_ROWS_ARG, M_ARG, N_ARG, K_ARG, LOCAL_TILE_ARG) \
    projection_ordered_gemv_ex((KIND_ARG), (PUBLISH_ARG), (MAXM_ARG), PACKETS_IS_DENSE(KIND_ARG), \
        (IN_ARG), (OUT_ARG), (W_ARG), (PUB_OUT_ARG), (PUB_S0_ARG), (PUB_S1_ARG), (PUB_ROWS_ARG), \
        (M_ARG), (N_ARG), (K_ARG), (LOCAL_TILE_ARG))

void projection_ord_gemm_fma_row(inout vec4 acc_lo, inout vec4 acc_hi, float xval, vec4 wc0, vec4 wc1) {
    acc_lo = vec4(
        seismic_fma_rn(xval, wc0.x, acc_lo.x),
        seismic_fma_rn(xval, wc0.y, acc_lo.y),
        seismic_fma_rn(xval, wc0.z, acc_lo.z),
        seismic_fma_rn(xval, wc0.w, acc_lo.w));
    acc_hi = vec4(
        seismic_fma_rn(xval, wc1.x, acc_hi.x),
        seismic_fma_rn(xval, wc1.y, acc_hi.y),
        seismic_fma_rn(xval, wc1.z, acc_hi.z),
        seismic_fma_rn(xval, wc1.w, acc_hi.w));
}

#define PROJECTION_ORD_GEMM_FMA_ROW(ACC_LO, ACC_HI, XVAL, WC0, WC1) \
    projection_ord_gemm_fma_row((ACC_LO), (ACC_HI), (XVAL), (WC0), (WC1))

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
            [[dont_unroll]] for (uint _pom_h = 0u; _pom_h < 2u; ++_pom_h) { \
                bool _pom_pub; \
                if (seismic_steer(_pom_pub, _pom_h == 0u ? _pom_has_lo : _pom_has_hi)) { \
                    const uint _pomp_base_r = _pom_h == 0u ? _pom_act_lo : _pom_act_hi; \
                    [[dont_unroll]] for (uint _pom_r = 0u; _pom_r < 4u; ++_pom_r) { \
                        const vec4 _pomp_lo = _pom_h == 0u \
                            ? (_pom_r == 0u ? _pom_a0_0l : _pom_r == 1u ? _pom_a0_1l : _pom_r == 2u ? _pom_a0_2l : _pom_a0_3l) \
                            : (_pom_r == 0u ? _pom_a1_0l : _pom_r == 1u ? _pom_a1_1l : _pom_r == 2u ? _pom_a1_2l : _pom_a1_3l); \
                        const vec4 _pomp_hi = _pom_h == 0u \
                            ? (_pom_r == 0u ? _pom_a0_0h : _pom_r == 1u ? _pom_a0_1h : _pom_r == 2u ? _pom_a0_2h : _pom_a0_3h) \
                            : (_pom_r == 0u ? _pom_a1_0h : _pom_r == 1u ? _pom_a1_1h : _pom_r == 2u ? _pom_a1_2h : _pom_a1_3h); \
                        const uint _pomp_out_r = _pomp_base_r + _pom_r; \
                        [[dont_unroll]] for (uint _pom_j = 0u; _pom_j < 8u; ++_pom_j) { \
                            const vec4 _pomp_v = (_pom_j < 4u) ? _pomp_lo : _pomp_hi; \
                            const uint _pomp_k = _pom_j & 3u; \
                            const float _pomp_val = _pomp_k == 0u ? _pomp_v.x : _pomp_k == 1u ? _pomp_v.y : _pomp_k == 2u ? _pomp_v.z : _pomp_v.w; \
                            float _pomp_sum; \
                            PROJECTION_ORDERED_COMBINE8_INLINE(_pomp_val, _pomp_sum); \
                            const uint _pomp_c = _pom_tn * 32u + 8u * _pom_gn + _pom_j; \
                            if (_pom_pub && _pom_u == 0u && _pomp_out_r < _pom_m && _pomp_c < _pom_n) \
                                projection_put(_pom_out, _pomp_out_r, _pomp_c, _pomp_sum); \
                        } \
                    } \
                } \
            } \
        } \
    } while (false)

// ---------------------------------------------------------------------------
// Cooperative-matrix (`VK_KHR_cooperative_matrix`) GEMV8 for M in 5..=8 over
// Trellis projections (`device.matrix == 1` and `TRELLIS_ANY == 1`).
// Each workgroup owns `TM = 16` (<= 8 live rows) x `TN = 64` weight rows
// (`128` threads = 4 warps, 16 rows/warp), stepping K by 128 (`4` packets/row).
// Within each warp, 32 lanes map as `8` rows x `4` consecutive packets
// (2 batches = 16 rows/warp), delivering full 32-byte sector coalescing on
// `el6` residuals, 75% carry/scale sharing via subgroup shuffles, 2x fewer
// barriers, and single-buffered register efficiency across 8 `coopMatMulAdd`s.
#if SEISMIC_HAS_MATRIX

#define PROJECTION_CM8_PACK_F16X8(EVEN_V, ODD_V) \
    uvec4( \
        packHalf2x16(vec2((EVEN_V).x, (ODD_V).x)), \
        packHalf2x16(vec2((EVEN_V).y, (ODD_V).y)), \
        packHalf2x16(vec2((EVEN_V).z, (ODD_V).z)), \
        packHalf2x16(vec2((EVEN_V).w, (ODD_V).w)))

#define PROJECTION_CM8_LOAD_STORE_A(IN_VAR, M_ROWS_VAR, K_VAR, K0_EXPR, SCALED_VAR, MAX_BITS_VAR) \
    do { \
        const uint _cm8_ar = _cm8_tid >> 4u; \
        const uint _cm8_ac_v4 = _cm8_tid & 15u; \
        if (_cm8_ar < (M_ROWS_VAR)) { \
            const uint _cm8_ac = (K0_EXPR) + 8u * _cm8_ac_v4; \
            uvec4 _cm8_av = uvec4(0u); \
            if (_cm8_ac < (K_VAR)) { \
                vec4 _cm8_ae, _cm8_ao; \
                if ((IN_VAR).kind == PROJECTION_PLAIN && (IN_VAR).x1 == 1ul && (IN_VAR).rows == 0ul \
                    && ((IN_VAR).x0 & 7ul) == 0ul && _cm8_ac + 8u <= (IN_VAR).columns \
                    && stored_aligned16((IN_VAR).x)) { \
                    const uvec4 _cm8_raw = stored_uvec4_at((IN_VAR).x, \
                        (uint64_t(_cm8_ar) * (IN_VAR).x0 + uint64_t(_cm8_ac)) >> 3ul); \
                    PROJECTION_GEMV_UNPACK8_INLINE((IN_VAR).act, _cm8_raw, _cm8_ue, _cm8_uo) \
                    _cm8_ae = _cm8_ue; \
                    _cm8_ao = _cm8_uo; \
                } else { \
                    projection_load8((IN_VAR), _cm8_ar, _cm8_ac, 0.0, _cm8_ae, _cm8_ao); \
                } \
                if (SCALED_VAR) { \
                    const float _cm8_inv = PROJECTION_SH_F32_LOAD(4u * (_cm8_ar * 17u + 16u) + 1u); \
                    _cm8_ae *= _cm8_inv; \
                    _cm8_ao *= _cm8_inv; \
                } else if ((IN_VAR).act == ELEMENT_BF16) { \
                    const uvec4 _cm8_ab = max(floatBitsToUint(_cm8_ae) & 0x7fffffffu, floatBitsToUint(_cm8_ao) & 0x7fffffffu); \
                    (MAX_BITS_VAR) = max((MAX_BITS_VAR), max(max(_cm8_ab.x, _cm8_ab.y), max(_cm8_ab.z, _cm8_ab.w))); \
                } \
                _cm8_av = PROJECTION_CM8_PACK_F16X8(_cm8_ae, _cm8_ao); \
            } \
            PROJECTION_SH_UVEC4_STORE(_cm8_ar * 17u + _cm8_ac_v4, _cm8_av); \
        } \
    } while (false)

#if PACKETS_ANY_TRELLIS
#if PACKETS_ANY_TRELLIS_RESIDUAL
#define PROJECTION_CM8_SHUFFLE_REL(PKT_OUT, BCAST) \
    do { \
        const float _cm8_rs = seismic_shuffle((PKT_OUT).trellis_rel_scale, SEISMIC_LANE & ~3u); \
        if (BCAST) (PKT_OUT).trellis_rel_scale = _cm8_rs; \
    } while (false)
#else
#define PROJECTION_CM8_SHUFFLE_REL(PKT_OUT, BCAST) do {} while (false)
#endif

#define PROJECTION_CM8_LOAD_B_TRELLIS(KIND_VAR, ROW_BASE_VAR, WT_VAR, P_VAR, PKT_LOCAL_VAR, PKT_OUT) \
    do { \
        const uint _cm8_abs_p = (WT_VAR).packet_first + (P_VAR); \
        const bool _cm8_shuf = ((PKT_LOCAL_VAR) != 0u) && ((_cm8_abs_p & 7u) != 0u); \
        const bool _cm8_bcast = (((WT_VAR).packet_first & 3u) == 0u) && ((PKT_LOCAL_VAR) != 0u); \
        PACKETS_LOAD_TRELLIS_INLINE((KIND_VAR), (ROW_BASE_VAR), \
            (WT_VAR).geometry, _cm8_abs_p, _cm8_shuf, _cm8_bcast, (PKT_OUT)); \
        const uint _cm8_pl = PACKETS_TRELLIS_PLANES(KIND_VAR); \
        if (false) {} \
        PROJECTION_GEMV_SHUFFLE_CARRY_1(_cm8_pl, (PKT_OUT).low, (PKT_OUT).trellis_carry, _cm8_shuf) \
        PROJECTION_GEMV_SHUFFLE_CARRY_2(_cm8_pl, (PKT_OUT).low, (PKT_OUT).trellis_carry, _cm8_shuf) \
        PROJECTION_GEMV_SHUFFLE_CARRY_3(_cm8_pl, (PKT_OUT).low, (PKT_OUT).trellis_carry, _cm8_shuf) \
        PROJECTION_GEMV_SHUFFLE_CARRY_4(_cm8_pl, (PKT_OUT).low, (PKT_OUT).trellis_carry, _cm8_shuf) \
        PROJECTION_GEMV_SHUFFLE_TRELLIS_BANK1((KIND_VAR), (PKT_OUT), _cm8_shuf); \
        const float _cm8_s0 = seismic_shuffle((PKT_OUT).scale0, SEISMIC_LANE & ~3u); \
        if (_cm8_bcast) (PKT_OUT).scale0 = _cm8_s0; \
        PROJECTION_CM8_SHUFFLE_REL((PKT_OUT), _cm8_bcast); \
    } while (false)

#if PACKETS_ALL_TRELLIS
#define PROJECTION_CM8_LOAD_B_PKT(KIND_VAR, ROW_BASE_VAR, WT_VAR, ROW_VAR, P_VAR, PKT_LOCAL_VAR, PKT_OUT) \
    PROJECTION_CM8_LOAD_B_TRELLIS((KIND_VAR), (ROW_BASE_VAR), (WT_VAR), (P_VAR), (PKT_LOCAL_VAR), (PKT_OUT))
#define PROJECTION_CM8_STORE_B_PKT(KIND_VAR, PKT_VAR, VALID_VAR, DST_EXPR) \
    do { \
        const uint _cm8_dst = (DST_EXPR); \
        if (VALID_VAR) { \
            [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                vec4 _cm8_ce, _cm8_co; \
                PACKETS_TRELLIS_CODES_INLINE((KIND_VAR), (PKT_VAR), _cm8_s, _cm8_ce, _cm8_co); \
                PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, \
                    PROJECTION_CM8_PACK_F16X8(_cm8_ce * (PKT_VAR).scale0, _cm8_co * (PKT_VAR).scale0)); \
            } \
        } else { \
            [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, uvec4(0u)); \
            } \
        } \
    } while (false)
#elif PACKETS_MIXED_TRELLIS_DENSE
#define PROJECTION_CM8_LOAD_B_PKT(KIND_VAR, ROW_BASE_VAR, WT_VAR, ROW_VAR, P_VAR, PKT_LOCAL_VAR, PKT_OUT) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
            PROJECTION_CM8_LOAD_B_TRELLIS((KIND_VAR), (ROW_BASE_VAR), (WT_VAR), (P_VAR), (PKT_LOCAL_VAR), (PKT_OUT)); \
        } else { \
            PACKETS_LOAD_DENSE_INLINE((KIND_VAR), (ROW_BASE_VAR), (WT_VAR).geometry, \
                (WT_VAR).packet_first + (P_VAR), (WT_VAR).k, (PKT_OUT)); \
        } \
    } while (false)
#define PROJECTION_CM8_STORE_B_PKT(KIND_VAR, PKT_VAR, VALID_VAR, DST_EXPR) \
    do { \
        const uint _cm8_dst = (DST_EXPR); \
        if (VALID_VAR) { \
            if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
                [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                    vec4 _cm8_ce, _cm8_co; \
                    PACKETS_TRELLIS_CODES_INLINE((KIND_VAR), (PKT_VAR), _cm8_s, _cm8_ce, _cm8_co); \
                    PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, \
                        PROJECTION_CM8_PACK_F16X8(_cm8_ce * (PKT_VAR).scale0, _cm8_co * (PKT_VAR).scale0)); \
                } \
            } else { \
                [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                    vec4 _cm8_ve, _cm8_vo; \
                    PACKETS_DENSE_CODES_INLINE((KIND_VAR), (PKT_VAR), _cm8_s, _cm8_ve, _cm8_vo); \
                    PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, PROJECTION_CM8_PACK_F16X8(_cm8_ve, _cm8_vo)); \
                } \
            } \
        } else { \
            [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, uvec4(0u)); \
            } \
        } \
    } while (false)
#else
#define PROJECTION_CM8_LOAD_B_PKT(KIND_VAR, ROW_BASE_VAR, WT_VAR, ROW_VAR, P_VAR, PKT_LOCAL_VAR, PKT_OUT) \
    do { \
        if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
            PROJECTION_CM8_LOAD_B_TRELLIS((KIND_VAR), (ROW_BASE_VAR), (WT_VAR), (P_VAR), (PKT_LOCAL_VAR), (PKT_OUT)); \
        } else { \
            (PKT_OUT) = projection_packet((KIND_VAR), (WT_VAR), (ROW_VAR), (P_VAR)); \
        } \
    } while (false)

#define PROJECTION_CM8_STORE_B_PKT(KIND_VAR, PKT_VAR, VALID_VAR, DST_EXPR) \
    do { \
        const uint _cm8_dst = (DST_EXPR); \
        if (VALID_VAR) { \
            if (PACKETS_IS_TRELLIS(KIND_VAR)) { \
                [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                    vec4 _cm8_ce, _cm8_co; \
                    PACKETS_TRELLIS_CODES_INLINE((KIND_VAR), (PKT_VAR), _cm8_s, _cm8_ce, _cm8_co); \
                    PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, \
                        PROJECTION_CM8_PACK_F16X8(_cm8_ce * (PKT_VAR).scale0, _cm8_co * (PKT_VAR).scale0)); \
                } \
            } else { \
                [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                    vec4 _cm8_ve, _cm8_vo; \
                    packets_values((KIND_VAR), (PKT_VAR), _cm8_s, _cm8_ve, _cm8_vo); \
                    PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, PROJECTION_CM8_PACK_F16X8(_cm8_ve, _cm8_vo)); \
                } \
            } \
        } else { \
            [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, uvec4(0u)); \
            } \
        } \
    } while (false)
#endif
#else
#define PROJECTION_CM8_LOAD_B_PKT(KIND_VAR, ROW_BASE_VAR, WT_VAR, ROW_VAR, P_VAR, PKT_LOCAL_VAR, PKT_OUT) \
    (PKT_OUT) = projection_packet((KIND_VAR), (WT_VAR), (ROW_VAR), (P_VAR))
#define PROJECTION_CM8_STORE_B_PKT(KIND_VAR, PKT_VAR, VALID_VAR, DST_EXPR) \
    do { \
        const uint _cm8_dst = (DST_EXPR); \
        if (VALID_VAR) { \
            [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                vec4 _cm8_ve, _cm8_vo; \
                packets_values((KIND_VAR), (PKT_VAR), _cm8_s, _cm8_ve, _cm8_vo); \
                PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, PROJECTION_CM8_PACK_F16X8(_cm8_ve, _cm8_vo)); \
            } \
        } else { \
            [[unroll]] for (uint _cm8_s = 0u; _cm8_s < 4u; ++_cm8_s) { \
                PROJECTION_SH_UVEC4_STORE(_cm8_dst + _cm8_s, uvec4(0u)); \
            } \
        } \
    } while (false)
#endif

#define PROJECTION_COOPMAT_GEMV8_BODY(WK_ARG, UK_ARG, PAIRED_ARG, IN_ARG, W_ARG, U_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, \
    STEP_BEGIN_ARG, STEP_END_ARG, TN_IDX_ARG, OUT_FIRST, OUT_COL0, OUT_SCRATCH, OUT_SCALED) \
    do { \
        const int _cm8_wk = (WK_ARG), _cm8_uk = (UK_ARG); \
        const projection_prologue _cm8_in = (IN_ARG); \
        const projection_weights _cm8_w = (W_ARG), _cm8_u = (U_ARG); \
        const uint _cm8_m_rows = (M_ROWS_ARG), _cm8_rows = (ROWS_ARG), _cm8_k = (K_ARG); \
        const uint _cm8_sb = (STEP_BEGIN_ARG), _cm8_se = (STEP_END_ARG); \
        const uint _cm8_sgs = SEISMIC_SUBGROUPS; \
        const uint _cm8_tn = 16u * _cm8_sgs; \
        const uint _cm8_threads = 32u * _cm8_sgs; \
        const uint _cm8_tid = SEISMIC_THREAD; \
        (OUT_FIRST) = (PAIRED_ARG) ? ((TN_IDX_ARG) * (_cm8_tn >> 1u)) : ((TN_IDX_ARG) * _cm8_tn); \
        const uint _cm8_b_v4 = 16u * 17u; \
        const uint _cm8_b_f16 = 16u * 136u; \
        const uint _cm8_max_p = _cm8_k > 0u ? ((_cm8_k - 1u) >> 5u) : 0u; \
        const uint _cm8_sub_r = SEISMIC_LANE >> 2u; \
        const uint _cm8_bpkt = SEISMIC_LANE & 3u; \
        const uint _cm8_wrow0 = (PAIRED_ARG) \
            ? min((OUT_FIRST) + SEISMIC_SUBGROUP * 8u + _cm8_sub_r, _cm8_rows - 1u) \
            : min((OUT_FIRST) + SEISMIC_SUBGROUP * 16u + _cm8_sub_r, _cm8_rows - 1u); \
        const uint _cm8_wrow1 = (PAIRED_ARG) \
            ? _cm8_wrow0 \
            : min((OUT_FIRST) + SEISMIC_SUBGROUP * 16u + 8u + _cm8_sub_r, _cm8_rows - 1u); \
        const uint _cm8_trow0 = (PAIRED_ARG) \
            ? (SEISMIC_SUBGROUP * 16u + 2u * _cm8_sub_r) \
            : (SEISMIC_SUBGROUP * 16u + _cm8_sub_r); \
        const uint _cm8_trow1 = (PAIRED_ARG) \
            ? (_cm8_trow0 + 1u) \
            : (SEISMIC_SUBGROUP * 16u + 8u + _cm8_sub_r); \
        const int _cm8_bkind1 = (PAIRED_ARG) ? _cm8_uk : _cm8_wk; \
        const projection_weights _cm8_bwt1 = (PAIRED_ARG) ? _cm8_u : _cm8_w; \
        const uint64_t _cm8_row_base0 = projection_weights_row(_cm8_w, _cm8_wrow0); \
        const uint64_t _cm8_row_base1 = projection_weights_row(_cm8_bwt1, _cm8_wrow1); \
        const uint _cm8_bdst0 = _cm8_b_v4 + _cm8_trow0 * 17u + _cm8_bpkt * 4u; \
        const uint _cm8_bdst1 = _cm8_b_v4 + _cm8_trow1 * 17u + _cm8_bpkt * 4u; \
        MATRIX_FRAGMENT_C _cm8_acc = matrix_zero(); \
        bool _cm8_scaled = false; \
        if (_cm8_sb < _cm8_se && _cm8_m_rows > 0u) { \
            for (uint _cm8_pass = 0u; _cm8_pass < 2u; ++_cm8_pass) { \
                _cm8_acc = matrix_zero(); \
                if (_cm8_scaled) { \
                    const uint _cm8_pieces = (_cm8_in.columns + 7u) / 8u; \
                    for (uint _cm8_rb = 0u; _cm8_rb < _cm8_m_rows; _cm8_rb += _cm8_sgs) { \
                        const uint _cm8_row = _cm8_rb + SEISMIC_SUBGROUP; \
                        float _cm8_lmax = 0.0; \
                        if (_cm8_row < _cm8_m_rows) { \
                            for (uint _cm8_p = SEISMIC_LANE; _cm8_p < _cm8_pieces; _cm8_p += 32u) { \
                                vec4 _cm8_se_v, _cm8_so_v; \
                                projection_load8(_cm8_in, _cm8_row, 8u * _cm8_p, 0.0, _cm8_se_v, _cm8_so_v); \
                                const vec4 _cm8_big = max(abs(_cm8_se_v), abs(_cm8_so_v)); \
                                _cm8_lmax = max(_cm8_lmax, max(max(_cm8_big.x, _cm8_big.y), max(_cm8_big.z, _cm8_big.w))); \
                            } \
                        } \
                        const float _cm8_rmax = seismic_subgroup_max(_cm8_lmax); \
                        if (_cm8_row < _cm8_m_rows && SEISMIC_LANE == 0u) { \
                            const int _cm8_e = staging_f16_exponent(_cm8_rmax); \
                            const uint _cm8_pad = 4u * (_cm8_row * 17u + 16u); \
                            PROJECTION_SH_F32_STORE(_cm8_pad, ldexp(1.0, _cm8_e)); \
                            PROJECTION_SH_F32_STORE(_cm8_pad + 1u, ldexp(1.0, -_cm8_e)); \
                        } \
                    } \
                    barrier(); \
                } \
                for (uint _cm8_z = _cm8_tid; _cm8_z < 16u * 16u; _cm8_z += _cm8_threads) { \
                    const uint _cm8_zr = _cm8_z >> 4u, _cm8_zc = _cm8_z & 15u; \
                    if (_cm8_zr >= _cm8_m_rows) \
                        PROJECTION_SH_UVEC4_STORE(_cm8_zr * 17u + _cm8_zc, uvec4(0u)); \
                } \
                uint _cm8_max_bits = 0u; \
                for (uint _cm8_t = _cm8_sb; _cm8_t < _cm8_se; ++_cm8_t) { \
                    const uint _cm8_k0 = _cm8_t << 7u; \
                    const uint _cm8_p0 = (_cm8_k0 >> 5u) + _cm8_bpkt; \
                    const bool _cm8_bvalid = (32u * _cm8_p0) < _cm8_k; \
                    const uint _cm8_pc = min(_cm8_p0, _cm8_max_p); \
                    PROJECTION_CM8_LOAD_STORE_A(_cm8_in, _cm8_m_rows, _cm8_k, _cm8_k0, _cm8_scaled, _cm8_max_bits); \
                    packets_packet _cm8_pkt; \
                    PROJECTION_CM8_LOAD_B_PKT(_cm8_wk, _cm8_row_base0, _cm8_w, _cm8_wrow0, _cm8_pc, _cm8_bpkt, _cm8_pkt); \
                    PROJECTION_CM8_STORE_B_PKT(_cm8_wk, _cm8_pkt, _cm8_bvalid, _cm8_bdst0); \
                    PROJECTION_CM8_LOAD_B_PKT(_cm8_bkind1, _cm8_row_base1, _cm8_bwt1, _cm8_wrow1, _cm8_pc, _cm8_bpkt, _cm8_pkt); \
                    PROJECTION_CM8_STORE_B_PKT(_cm8_bkind1, _cm8_pkt, _cm8_bvalid, _cm8_bdst1); \
                    barrier(); \
                    [[unroll]] for (uint _cm8_kk = 0u; _cm8_kk < 128u; _cm8_kk += 16u) { \
                        MATRIX_FRAGMENT_A _cm8_fa; \
                        MATRIX_FRAGMENT_B _cm8_fb; \
                        coopMatLoad(_cm8_fa, seismic_shared_f16, _cm8_kk, 136u, gl_CooperativeMatrixLayoutRowMajor); \
                        coopMatLoad(_cm8_fb, seismic_shared_f16, _cm8_b_f16 + (SEISMIC_SUBGROUP * 16u) * 136u + _cm8_kk, \
                            136u, gl_CooperativeMatrixLayoutColumnMajor); \
                        _cm8_acc = coopMatMulAdd(_cm8_fa, _cm8_fb, _cm8_acc); \
                    } \
                    barrier(); \
                } \
                if (_cm8_scaled || _cm8_in.act != ELEMENT_BF16) \
                    break; \
                const bool _cm8_sg_ovf = seismic_uniform_any(_cm8_max_bits >= 0x47000000u); \
                if (SEISMIC_LANE == 0u) \
                    seismic_shared_u32[SEISMIC_SUBGROUP] = _cm8_sg_ovf ? 1u : 0u; \
                barrier(); \
                uint _cm8_any_ovf = 0u; \
                for (uint _cm8_sg = 0u; _cm8_sg < _cm8_sgs; ++_cm8_sg) \
                    _cm8_any_ovf |= seismic_shared_u32[_cm8_sg]; \
                barrier(); \
                if (_cm8_any_ovf == 0u) \
                    break; \
                _cm8_scaled = true; \
            } \
        } \
        if (_cm8_scaled && _cm8_tid < _cm8_m_rows) { \
            PROJECTION_SH_F32_STORE(1024u + _cm8_tid, PROJECTION_SH_F32_LOAD(4u * (_cm8_tid * 17u + 16u))); \
        } \
        barrier(); \
        (OUT_SCRATCH) = 256u * SEISMIC_SUBGROUP; \
        coopMatStore(_cm8_acc, seismic_shared_f32, (OUT_SCRATCH), 16u, gl_CooperativeMatrixLayoutRowMajor); \
        subgroupMemoryBarrierShared(); \
        subgroupBarrier(); \
        (OUT_COL0) = SEISMIC_SUBGROUP * 16u; \
        (OUT_SCALED) = _cm8_scaled; \
    } while (false)

#define PROJECTION_COOPMAT_GEMV8_RANGE(WK_ARG, UK_ARG, PAIRED_ARG, IN_ARG, OUT_ARG, PARTIALS_ARG, WRITE_PARTIALS_ARG, \
    W_ARG, U_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, STEP_BEGIN_ARG, STEP_END_ARG, PART_ARG, TN_IDX_ARG) \
    do { \
        const projection_epilogue _cm8r_out = (OUT_ARG); \
        const uint64_t _cm8r_partials = (PARTIALS_ARG); \
        const uint _cm8r_m_rows = (M_ROWS_ARG), _cm8r_rows = (ROWS_ARG), _cm8r_part = (PART_ARG); \
        uint _cm8r_first, _cm8r_col0, _cm8r_scratch; \
        bool _cm8r_scaled; \
        PROJECTION_COOPMAT_GEMV8_BODY((WK_ARG), (UK_ARG), (PAIRED_ARG), (IN_ARG), (W_ARG), (U_ARG), \
            _cm8r_m_rows, _cm8r_rows, (K_ARG), (STEP_BEGIN_ARG), (STEP_END_ARG), (TN_IDX_ARG), \
            _cm8r_first, _cm8r_col0, _cm8r_scratch, _cm8r_scaled); \
        const uint64_t _cm8r_pown = _cm8r_partials + uint64_t(_cm8r_part) * _cm8r_m_rows * _cm8r_rows * 4ul; \
        [[unroll]] for (uint _cm8r_p = 0u; _cm8r_p < 4u; ++_cm8r_p) { \
            const uint _cm8r_pair = 4u * SEISMIC_LANE + _cm8r_p; \
            const uint _cm8r_m = _cm8r_pair >> 3u; \
            const uint _cm8r_c = 2u * (_cm8r_pair & 7u); \
            if (_cm8r_m < _cm8r_m_rows) { \
                const float _cm8r_sc = _cm8r_scaled ? PROJECTION_SH_F32_LOAD(1024u + _cm8r_m) : 1.0; \
                const vec2 _cm8r_v = _cm8r_sc * vec2(seismic_shared_f32[_cm8r_scratch + 2u * _cm8r_pair], \
                    seismic_shared_f32[_cm8r_scratch + 2u * _cm8r_pair + 1u]); \
                if (WRITE_PARTIALS_ARG) { \
                    const uint _cm8r_n = _cm8r_first + _cm8r_col0 + _cm8r_c; \
                    if (_cm8r_n < _cm8r_rows) \
                        element_f32_put(_cm8r_pown + (uint64_t(_cm8r_m) * _cm8r_rows + _cm8r_n) * 4ul, _cm8r_v.x); \
                    if (_cm8r_n + 1u < _cm8r_rows) \
                        element_f32_put(_cm8r_pown + (uint64_t(_cm8r_m) * _cm8r_rows + _cm8r_n + 1u) * 4ul, _cm8r_v.y); \
                } else if (PAIRED_ARG) { \
                    const uint _cm8r_n = _cm8r_first + ((_cm8r_col0 + _cm8r_c) >> 1u); \
                    if (_cm8r_n < _cm8r_rows) \
                        projection_put_pair(_cm8r_out, _cm8r_m, _cm8r_n, _cm8r_v.x, _cm8r_v.y); \
                } else { \
                    const uint _cm8r_n = _cm8r_first + _cm8r_col0 + _cm8r_c; \
                    if (_cm8r_n < _cm8r_rows) \
                        projection_put(_cm8r_out, _cm8r_m, _cm8r_n, _cm8r_v.x); \
                    if (_cm8r_n + 1u < _cm8r_rows) \
                        projection_put(_cm8r_out, _cm8r_m, _cm8r_n + 1u, _cm8r_v.y); \
                } \
            } \
        } \
    } while (false)

#define PROJECTION_COOPMAT_GEMV8(WK_ARG, UK_ARG, PAIRED_ARG, IN_ARG, OUT_ARG, W_ARG, U_ARG, M_ROWS_ARG, ROWS_ARG, \
    K_ARG, TN_IDX_ARG) \
    PROJECTION_COOPMAT_GEMV8_RANGE((WK_ARG), (UK_ARG), (PAIRED_ARG), (IN_ARG), (OUT_ARG), 0ul, false, \
        (W_ARG), (U_ARG), (M_ROWS_ARG), (ROWS_ARG), (K_ARG), 0u, ((K_ARG) + 127u) >> 7u, 0u, (TN_IDX_ARG))

#define PROJECTION_COOPMAT_GEMV8_PART(WK_ARG, IN_ARG, PARTIALS_ARG, W_ARG, M_ROWS_ARG, ROWS_ARG, K_ARG, SPLIT_ARG, \
    PART_ARG, TN_IDX_ARG) \
    do { \
        const uint _cm8p_steps = ((K_ARG) + 127u) >> 7u; \
        const uint _cm8p_sb = (PART_ARG) * _cm8p_steps / (SPLIT_ARG); \
        const uint _cm8p_se = ((PART_ARG) + 1u) * _cm8p_steps / (SPLIT_ARG); \
        PROJECTION_COOPMAT_GEMV8_RANGE((WK_ARG), (WK_ARG), false, (IN_ARG), \
            projection_store(out_over_scratch(ELEMENT_F32, 0ul), 1ul, 1ul, 0ul), (PARTIALS_ARG), true, \
            (W_ARG), (W_ARG), (M_ROWS_ARG), (ROWS_ARG), (K_ARG), _cm8p_sb, _cm8p_se, (PART_ARG), (TN_IDX_ARG)); \
    } while (false)

#endif
