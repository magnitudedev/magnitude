// Seismic native library (Vulkan): packet decoders for weights stored in the
// `rows16` layout (the Vulkan resident layout). `#include <seismic/packets.glsl>`.
// The counterpart of <seismic/packets.h> (Metal).
//
// A packet is 32 consecutive logical elements of one weight row: its slice of
// each row plane (its codes in the low code plane, their high bits in the
// high plane, or its four grid entries; its local coefficient codes and its
// factors). A packet is consumed in four 8-element sub-steps. Each sub-step
// decodes its codes as exact small integers in two vec4s, `even` (elements
// 0,2,4,6) and `odd` (1,3,5,7), by splitting code bytes on nibble (or 2-
// or 1-bit) boundaries: every decoded code is an exact integer, so the
// decode has no rounding or subnormal case.
//
// A packet's logical value is `scale(g) * (code - offset)`, plus a stored
// bias(g), for its coefficient group g, with one F32 rounding
// (`packets_values`). Dot products are factored:
// `scale * dot(code, x) + bias * sum(x)` (`packets_bias`),
// where the activation sums per 16 elements are computed once per staged
// activation and reused by every weight row.
//
// GLSL has no templates: a weight's decoder is composed from its slot's axes,
// the ABI's `<T>(F)`, the registry's decode axes as one tuple (seismic/runtime
// native ABI `render_axes_tuple`), read with its selectors
// `SEISMIC_AXIS_<AXIS>`. A slot's kind is its representation's identity (two
// slots of one representation share a kind), passed as the first argument of
// every operation; operations read the kind's axes as constants
// (`PACKETS_DETAIL_AXIS`). Weight tensors are bound to slots before this file is
// included, as on Metal and CUDA:
//     #define KERNEL_W0 SEISMIC_GATE_WEIGHT
// which defines `PACKETS_W0` (the slot's kind), `PACKETS_W0_ROWS` (its
// `packets_rows16`, a dense tensor's rows its axis 0) and
// `PACKETS_W0_STACKED_ROWS` (that of one matrix of a stacked [B, N, K]
// tensor, such as one expert's). Slots W0..W7 exist. The operand recipe of
// products over a weight `P` is `PACKETS_OPERAND_RECIPE(P)`
// (<seismic/producers.glsl>), a preprocessor integer (0..3) over its prefix.
// Names with the prefix `packets_detail_`/`PACKETS_DETAIL_` are this file's
// own, which no kernel names. Code that loads or
// decodes an axis value, here and in the libraries over this file, is a
// preprocessor group of the bound slots' values (`PACKETS_DETAIL_ANY`; the
// kernels' `PACKETS_ANY_BIASED`), so an
// entry's pipelines hold its own forms' paths alone: drivers compile code a
// constant makes dead at full cost. RADV took 9.8 s and 1.96 GB to create a
// projection GEMM pipeline staging every kind instead of 0.5 s and 213 MB
// (seismic/hardware/rdna3-vulkan.md), and an RTX 3090's NVIDIA compiler
// 4.4 s instead of 2.4 s for one staging two. The axes reach `#if` through
// the prefix's expansion alone: glslang pastes no tokens there. The weights
// the decoder reads, its code kinds and planes and the limits of its
// components, are its producer's (`producers.decl`, rendered as
// <seismic/producers.glsl>), which admission reads too (`DECODED`).
//
// This file is independent of any entry ABI.
#include <seismic/element.glsl>
#include <seismic/producers.glsl>

#define PACKETS_DETAIL_CAT_(a, b) a##b
#define PACKETS_DETAIL_CAT(a, b) PACKETS_DETAIL_CAT_(a, b)
// The `packets_rows16` of a packed tensor (its row planes by role) and of a
// dense one (its rows its axis AXIS, each of its elements' bytes).
#define PACKETS_DETAIL_ROWS_PACKED(T) packets_rows16(PACKETS_DETAIL_CAT(T, _ROW_STRIDE_BYTES), PACKETS_DETAIL_CAT(T, _ROW_CODES), \
    PACKETS_DETAIL_CAT(T, _ROW_HIGH), PACKETS_DETAIL_CAT(T, _ROW_SCALES), PACKETS_DETAIL_CAT(T, _ROW_SUPERS))
#define PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(T) \
    packets_rows16(((PACKETS_DETAIL_CAT(T, _RANK) == 1) \
        ? (PACKETS_DETAIL_CAT(T, _EXTENT_0) * PACKETS_DETAIL_CAT(T, _STRIDE_0)) \
        : PACKETS_DETAIL_CAT(T, _STRIDE_0)) * uint64_t(PACKETS_DETAIL_CAT(T, _PACKET_SIZE)), 0ul, 0ul, 0ul, 0ul)
#define PACKETS_DETAIL_ROWS_DENSE(T, AXIS) \
    packets_rows16(PACKETS_DETAIL_CAT(T, _STRIDE_##AXIS) * uint64_t(PACKETS_DETAIL_CAT(T, _PACKET_SIZE)), 0ul, 0ul, 0ul, 0ul)

// Slot bindings: each slot's axes (`PACKETS_Wn_AXES`), kind and rows.
#if defined(KERNEL_W0)
#define PACKETS_DETAIL_W0_AXES KERNEL_W0
#else
#define PACKETS_DETAIL_W0_AXES SEISMIC_AXES_NONE
#endif
#define PACKETS_W0 PACKETS_DETAIL_W0_AXES(SEISMIC_AXIS_ID)
#if defined(KERNEL_W0) && PACKETS_DETAIL_W0_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE
#define PACKETS_W0_ROWS PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(KERNEL_W0)
#define PACKETS_W0_STACKED_ROWS PACKETS_DETAIL_ROWS_DENSE(KERNEL_W0, 1)
#elif defined(KERNEL_W0) && PACKETS_DETAIL_W0_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
#define PACKETS_W0_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W0)
#define PACKETS_W0_STACKED_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W0)
#elif defined(KERNEL_W0)
#error "weight slot W0 binds a representation with neither dense nor packed rows"
#endif
#if defined(KERNEL_W1)
#define PACKETS_DETAIL_W1_AXES KERNEL_W1
#else
#define PACKETS_DETAIL_W1_AXES SEISMIC_AXES_NONE
#endif
#define PACKETS_W1 PACKETS_DETAIL_W1_AXES(SEISMIC_AXIS_ID)
#if defined(KERNEL_W1) && PACKETS_DETAIL_W1_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE
#define PACKETS_W1_ROWS PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(KERNEL_W1)
#define PACKETS_W1_STACKED_ROWS PACKETS_DETAIL_ROWS_DENSE(KERNEL_W1, 1)
#elif defined(KERNEL_W1) && PACKETS_DETAIL_W1_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
#define PACKETS_W1_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W1)
#define PACKETS_W1_STACKED_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W1)
#elif defined(KERNEL_W1)
#error "weight slot W1 binds a representation with neither dense nor packed rows"
#endif
#if defined(KERNEL_W2)
#define PACKETS_DETAIL_W2_AXES KERNEL_W2
#else
#define PACKETS_DETAIL_W2_AXES SEISMIC_AXES_NONE
#endif
#define PACKETS_W2 PACKETS_DETAIL_W2_AXES(SEISMIC_AXIS_ID)
#if defined(KERNEL_W2) && PACKETS_DETAIL_W2_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE
#define PACKETS_W2_ROWS PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(KERNEL_W2)
#define PACKETS_W2_STACKED_ROWS PACKETS_DETAIL_ROWS_DENSE(KERNEL_W2, 1)
#elif defined(KERNEL_W2) && PACKETS_DETAIL_W2_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
#define PACKETS_W2_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W2)
#define PACKETS_W2_STACKED_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W2)
#elif defined(KERNEL_W2)
#error "weight slot W2 binds a representation with neither dense nor packed rows"
#endif
#if defined(KERNEL_W3)
#define PACKETS_DETAIL_W3_AXES KERNEL_W3
#else
#define PACKETS_DETAIL_W3_AXES SEISMIC_AXES_NONE
#endif
#define PACKETS_W3 PACKETS_DETAIL_W3_AXES(SEISMIC_AXIS_ID)
#if defined(KERNEL_W3) && PACKETS_DETAIL_W3_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE
#define PACKETS_W3_ROWS PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(KERNEL_W3)
#define PACKETS_W3_STACKED_ROWS PACKETS_DETAIL_ROWS_DENSE(KERNEL_W3, 1)
#elif defined(KERNEL_W3) && PACKETS_DETAIL_W3_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
#define PACKETS_W3_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W3)
#define PACKETS_W3_STACKED_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W3)
#elif defined(KERNEL_W3)
#error "weight slot W3 binds a representation with neither dense nor packed rows"
#endif
#if defined(KERNEL_W4)
#define PACKETS_DETAIL_W4_AXES KERNEL_W4
#else
#define PACKETS_DETAIL_W4_AXES SEISMIC_AXES_NONE
#endif
#define PACKETS_W4 PACKETS_DETAIL_W4_AXES(SEISMIC_AXIS_ID)
#if defined(KERNEL_W4) && PACKETS_DETAIL_W4_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE
#define PACKETS_W4_ROWS PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(KERNEL_W4)
#define PACKETS_W4_STACKED_ROWS PACKETS_DETAIL_ROWS_DENSE(KERNEL_W4, 1)
#elif defined(KERNEL_W4) && PACKETS_DETAIL_W4_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
#define PACKETS_W4_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W4)
#define PACKETS_W4_STACKED_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W4)
#elif defined(KERNEL_W4)
#error "weight slot W4 binds a representation with neither dense nor packed rows"
#endif
#if defined(KERNEL_W5)
#define PACKETS_DETAIL_W5_AXES KERNEL_W5
#else
#define PACKETS_DETAIL_W5_AXES SEISMIC_AXES_NONE
#endif
#define PACKETS_W5 PACKETS_DETAIL_W5_AXES(SEISMIC_AXIS_ID)
#if defined(KERNEL_W5) && PACKETS_DETAIL_W5_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE
#define PACKETS_W5_ROWS PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(KERNEL_W5)
#define PACKETS_W5_STACKED_ROWS PACKETS_DETAIL_ROWS_DENSE(KERNEL_W5, 1)
#elif defined(KERNEL_W5) && PACKETS_DETAIL_W5_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
#define PACKETS_W5_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W5)
#define PACKETS_W5_STACKED_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W5)
#elif defined(KERNEL_W5)
#error "weight slot W5 binds a representation with neither dense nor packed rows"
#endif
#if defined(KERNEL_W6)
#define PACKETS_DETAIL_W6_AXES KERNEL_W6
#else
#define PACKETS_DETAIL_W6_AXES SEISMIC_AXES_NONE
#endif
#define PACKETS_W6 PACKETS_DETAIL_W6_AXES(SEISMIC_AXIS_ID)
#if defined(KERNEL_W6) && PACKETS_DETAIL_W6_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE
#define PACKETS_W6_ROWS PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(KERNEL_W6)
#define PACKETS_W6_STACKED_ROWS PACKETS_DETAIL_ROWS_DENSE(KERNEL_W6, 1)
#elif defined(KERNEL_W6) && PACKETS_DETAIL_W6_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
#define PACKETS_W6_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W6)
#define PACKETS_W6_STACKED_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W6)
#elif defined(KERNEL_W6)
#error "weight slot W6 binds a representation with neither dense nor packed rows"
#endif
#if defined(KERNEL_W7)
#define PACKETS_DETAIL_W7_AXES KERNEL_W7
#else
#define PACKETS_DETAIL_W7_AXES SEISMIC_AXES_NONE
#endif
#define PACKETS_W7 PACKETS_DETAIL_W7_AXES(SEISMIC_AXIS_ID)
#if defined(KERNEL_W7) && PACKETS_DETAIL_W7_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE
#define PACKETS_W7_ROWS PACKETS_DETAIL_ROWS_DENSE_UNSTACKED(KERNEL_W7)
#define PACKETS_W7_STACKED_ROWS PACKETS_DETAIL_ROWS_DENSE(KERNEL_W7, 1)
#elif defined(KERNEL_W7) && PACKETS_DETAIL_W7_AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
#define PACKETS_W7_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W7)
#define PACKETS_W7_STACKED_ROWS PACKETS_DETAIL_ROWS_PACKED(KERNEL_W7)
#elif defined(KERNEL_W7)
#error "weight slot W7 binds a representation with neither dense nor packed rows"
#endif

// A kind's axis `SEL` (a selector `SEISMIC_AXIS_*`; a constant: `kind` is one
// of the slots').
#define PACKETS_DETAIL_AXIS(kind, SEL) ((kind) == PACKETS_W0 ? PACKETS_DETAIL_W0_AXES(SEL) : (kind) == PACKETS_W1 \
    ? PACKETS_DETAIL_W1_AXES(SEL) : (kind) == PACKETS_W2 ? PACKETS_DETAIL_W2_AXES(SEL) : (kind) == PACKETS_W3 \
    ? PACKETS_DETAIL_W3_AXES(SEL) : (kind) == PACKETS_W4 ? PACKETS_DETAIL_W4_AXES(SEL) : (kind) == PACKETS_W5 \
    ? PACKETS_DETAIL_W5_AXES(SEL) : (kind) == PACKETS_W6 ? PACKETS_DETAIL_W6_AXES(SEL) : PACKETS_DETAIL_W7_AXES(SEL))
// Whether slot axes `AXES` are packed rows with axis `SEL` equal to `V`, and
// whether a bound slot is: preprocessor conditions.
#define PACKETS_DETAIL_SLOT(AXES, SEL, V) (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS && AXES(SEL) == (V))
#define PACKETS_DETAIL_ANY(SEL, V) (PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W0_AXES, SEL, V) || PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W1_AXES, SEL, V) \
    || PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W2_AXES, SEL, V) || PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W3_AXES, SEL, V) \
    || PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W4_AXES, SEL, V) || PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W5_AXES, SEL, V) \
    || PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W6_AXES, SEL, V) || PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W7_AXES, SEL, V))
#define PACKETS_DETAIL_ANY_FORM(FORM) (PACKETS_DETAIL_W0_AXES(SEISMIC_AXIS_FORM) == (FORM) || PACKETS_DETAIL_W1_AXES(SEISMIC_AXIS_FORM) == (FORM) \
    || PACKETS_DETAIL_W2_AXES(SEISMIC_AXIS_FORM) == (FORM) || PACKETS_DETAIL_W3_AXES(SEISMIC_AXIS_FORM) == (FORM) \
    || PACKETS_DETAIL_W4_AXES(SEISMIC_AXIS_FORM) == (FORM) || PACKETS_DETAIL_W5_AXES(SEISMIC_AXIS_FORM) == (FORM) \
    || PACKETS_DETAIL_W6_AXES(SEISMIC_AXIS_FORM) == (FORM) || PACKETS_DETAIL_W7_AXES(SEISMIC_AXIS_FORM) == (FORM))
#define PACKETS_DETAIL_ANY_DENSE PACKETS_DETAIL_ANY_FORM(SEISMIC_FORM_DENSE)
#define PACKETS_DETAIL_ANY_PACKED PACKETS_DETAIL_ANY_FORM(SEISMIC_FORM_ROWS)
// Whether every bound slot's axes satisfy `PRED(AXES)`: a component's domain.
#define PACKETS_DETAIL_ALL(PRED) (PRED(PACKETS_DETAIL_W0_AXES) && PRED(PACKETS_DETAIL_W1_AXES) && PRED(PACKETS_DETAIL_W2_AXES) \
    && PRED(PACKETS_DETAIL_W3_AXES) && PRED(PACKETS_DETAIL_W4_AXES) && PRED(PACKETS_DETAIL_W5_AXES) \
    && PRED(PACKETS_DETAIL_W6_AXES) && PRED(PACKETS_DETAIL_W7_AXES))
// Whether some bound slot's axes satisfy `PRED(AXES)`, and whether a kind's
// do (a constant: `kind` is one of the slots').
#define PACKETS_DETAIL_SOME(PRED) (PRED(PACKETS_DETAIL_W0_AXES) || PRED(PACKETS_DETAIL_W1_AXES) || PRED(PACKETS_DETAIL_W2_AXES) \
    || PRED(PACKETS_DETAIL_W3_AXES) || PRED(PACKETS_DETAIL_W4_AXES) || PRED(PACKETS_DETAIL_W5_AXES) \
    || PRED(PACKETS_DETAIL_W6_AXES) || PRED(PACKETS_DETAIL_W7_AXES))
#define PACKETS_DETAIL_OF(kind, PRED) ((kind) == PACKETS_W0 ? PRED(PACKETS_DETAIL_W0_AXES) : (kind) == PACKETS_W1 \
    ? PRED(PACKETS_DETAIL_W1_AXES) : (kind) == PACKETS_W2 ? PRED(PACKETS_DETAIL_W2_AXES) : (kind) == PACKETS_W3 \
    ? PRED(PACKETS_DETAIL_W3_AXES) : (kind) == PACKETS_W4 ? PRED(PACKETS_DETAIL_W4_AXES) : (kind) == PACKETS_W5 \
    ? PRED(PACKETS_DETAIL_W5_AXES) : (kind) == PACKETS_W6 ? PRED(PACKETS_DETAIL_W6_AXES) : PRED(PACKETS_DETAIL_W7_AXES))
// Whether slot axes `AXES` have coefficient groups that carry a bias term: a
// minimum or stored bias (`COEFF_BIAS`) or the offset of offset codes
// (`packets_bias`).
#define PACKETS_DETAIL_BIASED(AXES) (AXES(SEISMIC_AXIS_COEFF_BIAS) != 0 || AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_OFFSET)
#define PACKETS_ANY_BIASED PACKETS_DETAIL_SOME(PACKETS_DETAIL_BIASED)
#define PACKETS_ANY_TRELLIS PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#define PACKETS_ANY_TRELLIS_LEGACY_RES (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 2) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 4))
#define PACKETS_ANY_TRELLIS_DUAL_BANK (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 5) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 6) \
    || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 7) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 8))
#define PACKETS_ANY_TRELLIS_RESIDUAL (PACKETS_ANY_TRELLIS_LEGACY_RES || PACKETS_ANY_TRELLIS_DUAL_BANK)
#define PACKETS_DETAIL_TRELLIS_OR_DENSE(AXES) (AXES(SEISMIC_AXIS_FORM) != SEISMIC_FORM_ROWS \
    || AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TRELLIS)
#define PACKETS_ALL_TRELLIS_OR_DENSE (PACKETS_ANY_TRELLIS && PACKETS_DETAIL_ALL(PACKETS_DETAIL_TRELLIS_OR_DENSE))
#define PACKETS_ALL_TRELLIS (PACKETS_ALL_TRELLIS_OR_DENSE && !PACKETS_DETAIL_ANY_DENSE)
#define PACKETS_MIXED_TRELLIS_DENSE (PACKETS_ALL_TRELLIS_OR_DENSE && PACKETS_DETAIL_ANY_DENSE)
#define PACKETS_IS_TRELLIS(kind) (PACKETS_DETAIL_AXIS((kind), SEISMIC_AXIS_CODES) == SEISMIC_CODES_TRELLIS)
#define PACKETS_TRELLIS_PLANES(kind) uint(PACKETS_DETAIL_AXIS((kind), SEISMIC_AXIS_CODE_LOW_BITS))
#define PACKETS_TRELLIS_BANK1_PLANES(kind) (uint(PACKETS_DETAIL_AXIS((kind), SEISMIC_AXIS_CODE_HIGH_BITS)) > 4u ? (uint(PACKETS_DETAIL_AXIS((kind), SEISMIC_AXIS_CODE_HIGH_BITS)) - 4u) : 0u)
// Whether any bound weight slot takes operand recipe `R` (1, 2 or 3). Unbound
// slots expand via `SEISMIC_AXES_NONE` to 0, so no `defined()` is needed inside
// `#if PACKETS_ANY_OPERAND_RECIPE(R)`.
#define PACKETS_ANY_OPERAND_RECIPE(R) (PACKETS_DETAIL_W0_AXES(SEISMIC_AXIS_OPERAND_RECIPE) == (R) \
    || PACKETS_DETAIL_W1_AXES(SEISMIC_AXIS_OPERAND_RECIPE) == (R) \
    || PACKETS_DETAIL_W2_AXES(SEISMIC_AXIS_OPERAND_RECIPE) == (R) \
    || PACKETS_DETAIL_W3_AXES(SEISMIC_AXIS_OPERAND_RECIPE) == (R) \
    || PACKETS_DETAIL_W4_AXES(SEISMIC_AXIS_OPERAND_RECIPE) == (R) \
    || PACKETS_DETAIL_W5_AXES(SEISMIC_AXIS_OPERAND_RECIPE) == (R) \
    || PACKETS_DETAIL_W6_AXES(SEISMIC_AXIS_OPERAND_RECIPE) == (R) \
    || PACKETS_DETAIL_W7_AXES(SEISMIC_AXIS_OPERAND_RECIPE) == (R))
#define PACKETS_ANY_OPERANDS (PACKETS_ANY_OPERAND_RECIPE(1) || PACKETS_ANY_OPERAND_RECIPE(2) \
    || PACKETS_ANY_OPERAND_RECIPE(3))

// Staged tables. A grid code's points and a codebook code's values are read
// at an index each lane forms from its own codes: from the device's tables
// buffer (`VULKAN_TABLES_LAYOUT`, in every program's prefix) a load from
// device memory, from shared memory in parallel, banks apart. An includer
// whose decoding launches' shared regions may end with the bound slots'
// tables (the declaration's `form(W, TABLE)` bytes, `dense.seismic`) defines
// PACKETS_CONFIG_STAGED_TABLES 1
// before including this file, and each such launch calls
// `packets_stage_tables()` (workgroup-collective) before it decodes. The
// declaration holds the tables where every device holds the region with them
// (the backend's floor), and then pads it to an odd u32 length, which it
// never has otherwise
// (`packets_detail_held`, a specialization constant). There the call copies every
// distinct table the slots read once to the region's end before the pad
// word, in slot order, a grid's points as `u32` words (an eight-lane point's
// low word first) and a codebook's values as `f32`s, and the readers of that
// launch read it there (`packets_detail_staged`). Every other read (a launch that
// stages nothing, a gathering kernel's few reads, a region the floor cannot
// hold with the tables) reads the tables buffer, as staging does.

// A slot's table, as a key equal for slots that read the same one (0: none),
// and its words (`GRIDS_WORDS_<ID>`, `CODEBOOKS_WORDS_<ID>`; the id of the
// table a slot does not read is 0, of no words).
#define PACKETS_DETAIL_TABLE_KEY(AXES) ((AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS \
    && (AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_GRID || AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TRELLIS)) \
    * AXES(SEISMIC_AXIS_CODES_GRID) \
    + (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS && AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE) \
    * (64 + AXES(SEISMIC_AXIS_CODES_TABLE)))
#define PACKETS_DETAIL_TABLE_WORDS_OF(AXES) (PACKETS_DETAIL_CAT(GRIDS_WORDS_, AXES(SEISMIC_AXIS_CODES_GRID)) \
    + PACKETS_DETAIL_CAT(CODEBOOKS_WORDS_, AXES(SEISMIC_AXIS_CODES_TABLE)))
#define PACKETS_DETAIL_KEY_0 PACKETS_DETAIL_TABLE_KEY(PACKETS_DETAIL_W0_AXES)
#define PACKETS_DETAIL_KEY_1 PACKETS_DETAIL_TABLE_KEY(PACKETS_DETAIL_W1_AXES)
#define PACKETS_DETAIL_KEY_2 PACKETS_DETAIL_TABLE_KEY(PACKETS_DETAIL_W2_AXES)
#define PACKETS_DETAIL_KEY_3 PACKETS_DETAIL_TABLE_KEY(PACKETS_DETAIL_W3_AXES)
#define PACKETS_DETAIL_KEY_4 PACKETS_DETAIL_TABLE_KEY(PACKETS_DETAIL_W4_AXES)
#define PACKETS_DETAIL_KEY_5 PACKETS_DETAIL_TABLE_KEY(PACKETS_DETAIL_W5_AXES)
#define PACKETS_DETAIL_KEY_6 PACKETS_DETAIL_TABLE_KEY(PACKETS_DETAIL_W6_AXES)
#define PACKETS_DETAIL_KEY_7 PACKETS_DETAIL_TABLE_KEY(PACKETS_DETAIL_W7_AXES)
// Whether slot n stages its table (the first slot that reads it), the words
// it stages, and the place of its table among the staged ones.
#define PACKETS_DETAIL_FIRST_0 (PACKETS_DETAIL_KEY_0 != 0)
#define PACKETS_DETAIL_FIRST_1 (PACKETS_DETAIL_KEY_1 != 0 && PACKETS_DETAIL_KEY_1 != PACKETS_DETAIL_KEY_0)
#define PACKETS_DETAIL_FIRST_2 (PACKETS_DETAIL_KEY_2 != 0 && PACKETS_DETAIL_KEY_2 != PACKETS_DETAIL_KEY_0 && PACKETS_DETAIL_KEY_2 != PACKETS_DETAIL_KEY_1)
#define PACKETS_DETAIL_FIRST_3 (PACKETS_DETAIL_KEY_3 != 0 && PACKETS_DETAIL_KEY_3 != PACKETS_DETAIL_KEY_0 && PACKETS_DETAIL_KEY_3 != PACKETS_DETAIL_KEY_1 \
    && PACKETS_DETAIL_KEY_3 != PACKETS_DETAIL_KEY_2)
#define PACKETS_DETAIL_FIRST_4 (PACKETS_DETAIL_KEY_4 != 0 && PACKETS_DETAIL_KEY_4 != PACKETS_DETAIL_KEY_0 && PACKETS_DETAIL_KEY_4 != PACKETS_DETAIL_KEY_1 \
    && PACKETS_DETAIL_KEY_4 != PACKETS_DETAIL_KEY_2 && PACKETS_DETAIL_KEY_4 != PACKETS_DETAIL_KEY_3)
#define PACKETS_DETAIL_FIRST_5 (PACKETS_DETAIL_KEY_5 != 0 && PACKETS_DETAIL_KEY_5 != PACKETS_DETAIL_KEY_0 && PACKETS_DETAIL_KEY_5 != PACKETS_DETAIL_KEY_1 \
    && PACKETS_DETAIL_KEY_5 != PACKETS_DETAIL_KEY_2 && PACKETS_DETAIL_KEY_5 != PACKETS_DETAIL_KEY_3 && PACKETS_DETAIL_KEY_5 != PACKETS_DETAIL_KEY_4)
#define PACKETS_DETAIL_FIRST_6 (PACKETS_DETAIL_KEY_6 != 0 && PACKETS_DETAIL_KEY_6 != PACKETS_DETAIL_KEY_0 && PACKETS_DETAIL_KEY_6 != PACKETS_DETAIL_KEY_1 \
    && PACKETS_DETAIL_KEY_6 != PACKETS_DETAIL_KEY_2 && PACKETS_DETAIL_KEY_6 != PACKETS_DETAIL_KEY_3 && PACKETS_DETAIL_KEY_6 != PACKETS_DETAIL_KEY_4 \
    && PACKETS_DETAIL_KEY_6 != PACKETS_DETAIL_KEY_5)
#define PACKETS_DETAIL_FIRST_7 (PACKETS_DETAIL_KEY_7 != 0 && PACKETS_DETAIL_KEY_7 != PACKETS_DETAIL_KEY_0 && PACKETS_DETAIL_KEY_7 != PACKETS_DETAIL_KEY_1 \
    && PACKETS_DETAIL_KEY_7 != PACKETS_DETAIL_KEY_2 && PACKETS_DETAIL_KEY_7 != PACKETS_DETAIL_KEY_3 && PACKETS_DETAIL_KEY_7 != PACKETS_DETAIL_KEY_4 \
    && PACKETS_DETAIL_KEY_7 != PACKETS_DETAIL_KEY_5 && PACKETS_DETAIL_KEY_7 != PACKETS_DETAIL_KEY_6)
#if PACKETS_DETAIL_FIRST_0
#define PACKETS_DETAIL_STAGED_0 PACKETS_DETAIL_TABLE_WORDS_OF(PACKETS_DETAIL_W0_AXES)
#else
#define PACKETS_DETAIL_STAGED_0 0u
#endif
#if PACKETS_DETAIL_FIRST_1
#define PACKETS_DETAIL_STAGED_1 PACKETS_DETAIL_TABLE_WORDS_OF(PACKETS_DETAIL_W1_AXES)
#else
#define PACKETS_DETAIL_STAGED_1 0u
#endif
#if PACKETS_DETAIL_FIRST_2
#define PACKETS_DETAIL_STAGED_2 PACKETS_DETAIL_TABLE_WORDS_OF(PACKETS_DETAIL_W2_AXES)
#else
#define PACKETS_DETAIL_STAGED_2 0u
#endif
#if PACKETS_DETAIL_FIRST_3
#define PACKETS_DETAIL_STAGED_3 PACKETS_DETAIL_TABLE_WORDS_OF(PACKETS_DETAIL_W3_AXES)
#else
#define PACKETS_DETAIL_STAGED_3 0u
#endif
#if PACKETS_DETAIL_FIRST_4
#define PACKETS_DETAIL_STAGED_4 PACKETS_DETAIL_TABLE_WORDS_OF(PACKETS_DETAIL_W4_AXES)
#else
#define PACKETS_DETAIL_STAGED_4 0u
#endif
#if PACKETS_DETAIL_FIRST_5
#define PACKETS_DETAIL_STAGED_5 PACKETS_DETAIL_TABLE_WORDS_OF(PACKETS_DETAIL_W5_AXES)
#else
#define PACKETS_DETAIL_STAGED_5 0u
#endif
#if PACKETS_DETAIL_FIRST_6
#define PACKETS_DETAIL_STAGED_6 PACKETS_DETAIL_TABLE_WORDS_OF(PACKETS_DETAIL_W6_AXES)
#else
#define PACKETS_DETAIL_STAGED_6 0u
#endif
#if PACKETS_DETAIL_FIRST_7
#define PACKETS_DETAIL_STAGED_7 PACKETS_DETAIL_TABLE_WORDS_OF(PACKETS_DETAIL_W7_AXES)
#else
#define PACKETS_DETAIL_STAGED_7 0u
#endif
#define PACKETS_DETAIL_PLACE_0 0u
#if PACKETS_DETAIL_KEY_1 == PACKETS_DETAIL_KEY_0
#define PACKETS_DETAIL_PLACE_1 PACKETS_DETAIL_PLACE_0
#else
#define PACKETS_DETAIL_PLACE_1 (PACKETS_DETAIL_STAGED_0)
#endif
#if PACKETS_DETAIL_KEY_2 == PACKETS_DETAIL_KEY_0
#define PACKETS_DETAIL_PLACE_2 PACKETS_DETAIL_PLACE_0
#elif PACKETS_DETAIL_KEY_2 == PACKETS_DETAIL_KEY_1
#define PACKETS_DETAIL_PLACE_2 PACKETS_DETAIL_PLACE_1
#else
#define PACKETS_DETAIL_PLACE_2 (PACKETS_DETAIL_STAGED_0 + PACKETS_DETAIL_STAGED_1)
#endif
#if PACKETS_DETAIL_KEY_3 == PACKETS_DETAIL_KEY_0
#define PACKETS_DETAIL_PLACE_3 PACKETS_DETAIL_PLACE_0
#elif PACKETS_DETAIL_KEY_3 == PACKETS_DETAIL_KEY_1
#define PACKETS_DETAIL_PLACE_3 PACKETS_DETAIL_PLACE_1
#elif PACKETS_DETAIL_KEY_3 == PACKETS_DETAIL_KEY_2
#define PACKETS_DETAIL_PLACE_3 PACKETS_DETAIL_PLACE_2
#else
#define PACKETS_DETAIL_PLACE_3 (PACKETS_DETAIL_STAGED_0 + PACKETS_DETAIL_STAGED_1 + PACKETS_DETAIL_STAGED_2)
#endif
#if PACKETS_DETAIL_KEY_4 == PACKETS_DETAIL_KEY_0
#define PACKETS_DETAIL_PLACE_4 PACKETS_DETAIL_PLACE_0
#elif PACKETS_DETAIL_KEY_4 == PACKETS_DETAIL_KEY_1
#define PACKETS_DETAIL_PLACE_4 PACKETS_DETAIL_PLACE_1
#elif PACKETS_DETAIL_KEY_4 == PACKETS_DETAIL_KEY_2
#define PACKETS_DETAIL_PLACE_4 PACKETS_DETAIL_PLACE_2
#elif PACKETS_DETAIL_KEY_4 == PACKETS_DETAIL_KEY_3
#define PACKETS_DETAIL_PLACE_4 PACKETS_DETAIL_PLACE_3
#else
#define PACKETS_DETAIL_PLACE_4 (PACKETS_DETAIL_STAGED_0 + PACKETS_DETAIL_STAGED_1 + PACKETS_DETAIL_STAGED_2 + PACKETS_DETAIL_STAGED_3)
#endif
#if PACKETS_DETAIL_KEY_5 == PACKETS_DETAIL_KEY_0
#define PACKETS_DETAIL_PLACE_5 PACKETS_DETAIL_PLACE_0
#elif PACKETS_DETAIL_KEY_5 == PACKETS_DETAIL_KEY_1
#define PACKETS_DETAIL_PLACE_5 PACKETS_DETAIL_PLACE_1
#elif PACKETS_DETAIL_KEY_5 == PACKETS_DETAIL_KEY_2
#define PACKETS_DETAIL_PLACE_5 PACKETS_DETAIL_PLACE_2
#elif PACKETS_DETAIL_KEY_5 == PACKETS_DETAIL_KEY_3
#define PACKETS_DETAIL_PLACE_5 PACKETS_DETAIL_PLACE_3
#elif PACKETS_DETAIL_KEY_5 == PACKETS_DETAIL_KEY_4
#define PACKETS_DETAIL_PLACE_5 PACKETS_DETAIL_PLACE_4
#else
#define PACKETS_DETAIL_PLACE_5 (PACKETS_DETAIL_STAGED_0 + PACKETS_DETAIL_STAGED_1 + PACKETS_DETAIL_STAGED_2 + PACKETS_DETAIL_STAGED_3 + PACKETS_DETAIL_STAGED_4)
#endif
#if PACKETS_DETAIL_KEY_6 == PACKETS_DETAIL_KEY_0
#define PACKETS_DETAIL_PLACE_6 PACKETS_DETAIL_PLACE_0
#elif PACKETS_DETAIL_KEY_6 == PACKETS_DETAIL_KEY_1
#define PACKETS_DETAIL_PLACE_6 PACKETS_DETAIL_PLACE_1
#elif PACKETS_DETAIL_KEY_6 == PACKETS_DETAIL_KEY_2
#define PACKETS_DETAIL_PLACE_6 PACKETS_DETAIL_PLACE_2
#elif PACKETS_DETAIL_KEY_6 == PACKETS_DETAIL_KEY_3
#define PACKETS_DETAIL_PLACE_6 PACKETS_DETAIL_PLACE_3
#elif PACKETS_DETAIL_KEY_6 == PACKETS_DETAIL_KEY_4
#define PACKETS_DETAIL_PLACE_6 PACKETS_DETAIL_PLACE_4
#elif PACKETS_DETAIL_KEY_6 == PACKETS_DETAIL_KEY_5
#define PACKETS_DETAIL_PLACE_6 PACKETS_DETAIL_PLACE_5
#else
#define PACKETS_DETAIL_PLACE_6 (PACKETS_DETAIL_STAGED_0 + PACKETS_DETAIL_STAGED_1 + PACKETS_DETAIL_STAGED_2 + PACKETS_DETAIL_STAGED_3 + PACKETS_DETAIL_STAGED_4 + PACKETS_DETAIL_STAGED_5)
#endif
#if PACKETS_DETAIL_KEY_7 == PACKETS_DETAIL_KEY_0
#define PACKETS_DETAIL_PLACE_7 PACKETS_DETAIL_PLACE_0
#elif PACKETS_DETAIL_KEY_7 == PACKETS_DETAIL_KEY_1
#define PACKETS_DETAIL_PLACE_7 PACKETS_DETAIL_PLACE_1
#elif PACKETS_DETAIL_KEY_7 == PACKETS_DETAIL_KEY_2
#define PACKETS_DETAIL_PLACE_7 PACKETS_DETAIL_PLACE_2
#elif PACKETS_DETAIL_KEY_7 == PACKETS_DETAIL_KEY_3
#define PACKETS_DETAIL_PLACE_7 PACKETS_DETAIL_PLACE_3
#elif PACKETS_DETAIL_KEY_7 == PACKETS_DETAIL_KEY_4
#define PACKETS_DETAIL_PLACE_7 PACKETS_DETAIL_PLACE_4
#elif PACKETS_DETAIL_KEY_7 == PACKETS_DETAIL_KEY_5
#define PACKETS_DETAIL_PLACE_7 PACKETS_DETAIL_PLACE_5
#elif PACKETS_DETAIL_KEY_7 == PACKETS_DETAIL_KEY_6
#define PACKETS_DETAIL_PLACE_7 PACKETS_DETAIL_PLACE_6
#else
#define PACKETS_DETAIL_PLACE_7 (PACKETS_DETAIL_STAGED_0 + PACKETS_DETAIL_STAGED_1 + PACKETS_DETAIL_STAGED_2 + PACKETS_DETAIL_STAGED_3 + PACKETS_DETAIL_STAGED_4 + PACKETS_DETAIL_STAGED_5 + PACKETS_DETAIL_STAGED_6)
#endif
#define PACKETS_DETAIL_TABLE_WORDS (PACKETS_DETAIL_STAGED_0 + PACKETS_DETAIL_STAGED_1 + PACKETS_DETAIL_STAGED_2 + PACKETS_DETAIL_STAGED_3 \
    + PACKETS_DETAIL_STAGED_4 + PACKETS_DETAIL_STAGED_5 + PACKETS_DETAIL_STAGED_6 + PACKETS_DETAIL_STAGED_7)
#if defined(PACKETS_CONFIG_STAGED_TABLES)
#if PACKETS_CONFIG_STAGED_TABLES && (PACKETS_DETAIL_KEY_0 != 0 || PACKETS_DETAIL_KEY_1 != 0 || PACKETS_DETAIL_KEY_2 != 0 || PACKETS_DETAIL_KEY_3 != 0 \
    || PACKETS_DETAIL_KEY_4 != 0 || PACKETS_DETAIL_KEY_5 != 0 || PACKETS_DETAIL_KEY_6 != 0 || PACKETS_DETAIL_KEY_7 != 0)
#define PACKETS_STAGING
#endif
#endif

// Word `i` of slot axes `AXES`' table (the place PLACE among the staged
// ones), an eight-lane grid's point `i` and a codebook's value `i`: staged
// where the launch staged the tables, in place otherwise.
#if defined(PACKETS_STAGING)
const bool packets_detail_held = ((SEISMIC_SHARED_U32 & 1u) == 1u) && (SEISMIC_SHARED_U32 > PACKETS_DETAIL_TABLE_WORDS);
bool packets_detail_staged = false;
#define PACKETS_DETAIL_TABLES_AT (SEISMIC_SHARED_U32 - 1u - PACKETS_DETAIL_TABLE_WORDS)
#define PACKETS_DETAIL_TABLE_WORD(AXES, PLACE, i) (packets_detail_staged ? seismic_shared_u32[PACKETS_DETAIL_TABLES_AT + (PLACE) + (i)] \
    : PACKETS_DETAIL_CAT(GRIDS_TABLE_, AXES(SEISMIC_AXIS_CODES_GRID))[i])
// Specialization-constant table lookup for Trellis (every Trellis launch with
// PACKETS_CONFIG_STAGED_TABLES calls packets_stage_tables() before decoding,
// so folding on packets_detail_held eliminates the per-lookup runtime branch).
#define PACKETS_DETAIL_TRELLIS_WORD(AXES, PLACE, i) (packets_detail_held ? seismic_shared_u32[PACKETS_DETAIL_TABLES_AT + (PLACE) + (i)] \
    : PACKETS_DETAIL_CAT(GRIDS_TABLE_, AXES(SEISMIC_AXIS_CODES_GRID))[i])
#define PACKETS_DETAIL_TABLE_POINT8(AXES, PLACE, i) (packets_detail_staged \
    ? uvec2(seismic_shared_u32[PACKETS_DETAIL_TABLES_AT + (PLACE) + 2u * (i)], \
        seismic_shared_u32[PACKETS_DETAIL_TABLES_AT + (PLACE) + 2u * (i) + 1u]) \
    : PACKETS_DETAIL_CAT(GRIDS_TABLE_, AXES(SEISMIC_AXIS_CODES_GRID))[i])
#define PACKETS_DETAIL_TABLE_VALUE(AXES, PLACE, i) (packets_detail_staged ? uintBitsToFloat(seismic_shared_u32[PACKETS_DETAIL_TABLES_AT + (PLACE) + (i)]) \
    : PACKETS_DETAIL_CAT(CODEBOOKS_TABLE_, AXES(SEISMIC_AXIS_CODES_TABLE))[i])
// The u32 words the staged tables reserve at the end of the launch's group
// memory: its tables and the pad word where its region holds them (a
// specialization constant), else none. A launch that sizes its own use of
// the region reads it where `PACKETS_STAGING` is defined.
#define packets_reserved_words() (packets_detail_held ? PACKETS_DETAIL_TABLE_WORDS + 1u : 0u)
#else
#define PACKETS_DETAIL_TABLE_WORD(AXES, PLACE, i) PACKETS_DETAIL_CAT(GRIDS_TABLE_, AXES(SEISMIC_AXIS_CODES_GRID))[i]
#define PACKETS_DETAIL_TRELLIS_WORD(AXES, PLACE, i) PACKETS_DETAIL_CAT(GRIDS_TABLE_, AXES(SEISMIC_AXIS_CODES_GRID))[i]
#define PACKETS_DETAIL_TABLE_POINT8(AXES, PLACE, i) PACKETS_DETAIL_CAT(GRIDS_TABLE_, AXES(SEISMIC_AXIS_CODES_GRID))[i]
#define PACKETS_DETAIL_TABLE_VALUE(AXES, PLACE, i) PACKETS_DETAIL_CAT(CODEBOOKS_TABLE_, AXES(SEISMIC_AXIS_CODES_TABLE))[i]
#endif

// Copies slot axes `AXES`' table to its place PLACE among the staged ones,
// the workgroup's invocations a word each in turn, numbered by
// `SEISMIC_THREAD`: the staged words feed subgroup operations, so no store
// of them may derive from the local invocation index (every includer reads
// its subgroups and declares X a multiple of 64). Codebook values are stored
// as `floatBitsToUint` inside the single `seismic_shared_u32` Workgroup block
// so codebook quants (`IQ4_XS`, `IQ4_NL`) never introduce a second aliasing
// `WorkgroupMemoryExplicitLayoutKHR` block on Windows `AMD_PROPRIETARY` LLPC
// (#500, #716).
#define PACKETS_DETAIL_STAGE_GRID8(AXES, PLACE) \
    for (uint _pst_i = SEISMIC_THREAD; _pst_i < PACKETS_DETAIL_TABLE_WORDS_OF(AXES); _pst_i += _pst_threads) { \
        const uvec2 _pst_pt = PACKETS_DETAIL_CAT(GRIDS_TABLE_, AXES(SEISMIC_AXIS_CODES_GRID))[_pst_i >> 1u]; \
        seismic_shared_u32[PACKETS_DETAIL_TABLES_AT + (PLACE) + _pst_i] = (_pst_i & 1u) == 0u ? _pst_pt.x : _pst_pt.y; \
    }
#define PACKETS_DETAIL_STAGE_GRID4(AXES, PLACE) \
    for (uint _pst_i = SEISMIC_THREAD; _pst_i < PACKETS_DETAIL_TABLE_WORDS_OF(AXES); _pst_i += _pst_threads) \
        seismic_shared_u32[PACKETS_DETAIL_TABLES_AT + (PLACE) + _pst_i] = PACKETS_DETAIL_CAT(GRIDS_TABLE_, AXES(SEISMIC_AXIS_CODES_GRID))[_pst_i];
#define PACKETS_DETAIL_STAGE_CODEBOOK(AXES, PLACE) \
    for (uint _pst_i = SEISMIC_THREAD; _pst_i < PACKETS_DETAIL_TABLE_WORDS_OF(AXES); _pst_i += _pst_threads) \
        seismic_shared_u32[PACKETS_DETAIL_TABLES_AT + (PLACE) + _pst_i] = \
            floatBitsToUint(PACKETS_DETAIL_CAT(CODEBOOKS_TABLE_, AXES(SEISMIC_AXIS_CODES_TABLE))[_pst_i]);

#if defined(PACKETS_STAGING)
#if PACKETS_DETAIL_FIRST_0 && PACKETS_DETAIL_W0_AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
#define PACKETS_DETAIL_STAGE_SLOT_0 PACKETS_DETAIL_STAGE_CODEBOOK(PACKETS_DETAIL_W0_AXES, PACKETS_DETAIL_PLACE_0)
#elif PACKETS_DETAIL_FIRST_0 && PACKETS_DETAIL_W0_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
#define PACKETS_DETAIL_STAGE_SLOT_0 PACKETS_DETAIL_STAGE_GRID8(PACKETS_DETAIL_W0_AXES, PACKETS_DETAIL_PLACE_0)
#elif PACKETS_DETAIL_FIRST_0
#define PACKETS_DETAIL_STAGE_SLOT_0 PACKETS_DETAIL_STAGE_GRID4(PACKETS_DETAIL_W0_AXES, PACKETS_DETAIL_PLACE_0)
#else
#define PACKETS_DETAIL_STAGE_SLOT_0
#endif
#if PACKETS_DETAIL_FIRST_1 && PACKETS_DETAIL_W1_AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
#define PACKETS_DETAIL_STAGE_SLOT_1 PACKETS_DETAIL_STAGE_CODEBOOK(PACKETS_DETAIL_W1_AXES, PACKETS_DETAIL_PLACE_1)
#elif PACKETS_DETAIL_FIRST_1 && PACKETS_DETAIL_W1_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
#define PACKETS_DETAIL_STAGE_SLOT_1 PACKETS_DETAIL_STAGE_GRID8(PACKETS_DETAIL_W1_AXES, PACKETS_DETAIL_PLACE_1)
#elif PACKETS_DETAIL_FIRST_1
#define PACKETS_DETAIL_STAGE_SLOT_1 PACKETS_DETAIL_STAGE_GRID4(PACKETS_DETAIL_W1_AXES, PACKETS_DETAIL_PLACE_1)
#else
#define PACKETS_DETAIL_STAGE_SLOT_1
#endif
#if PACKETS_DETAIL_FIRST_2 && PACKETS_DETAIL_W2_AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
#define PACKETS_DETAIL_STAGE_SLOT_2 PACKETS_DETAIL_STAGE_CODEBOOK(PACKETS_DETAIL_W2_AXES, PACKETS_DETAIL_PLACE_2)
#elif PACKETS_DETAIL_FIRST_2 && PACKETS_DETAIL_W2_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
#define PACKETS_DETAIL_STAGE_SLOT_2 PACKETS_DETAIL_STAGE_GRID8(PACKETS_DETAIL_W2_AXES, PACKETS_DETAIL_PLACE_2)
#elif PACKETS_DETAIL_FIRST_2
#define PACKETS_DETAIL_STAGE_SLOT_2 PACKETS_DETAIL_STAGE_GRID4(PACKETS_DETAIL_W2_AXES, PACKETS_DETAIL_PLACE_2)
#else
#define PACKETS_DETAIL_STAGE_SLOT_2
#endif
#if PACKETS_DETAIL_FIRST_3 && PACKETS_DETAIL_W3_AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
#define PACKETS_DETAIL_STAGE_SLOT_3 PACKETS_DETAIL_STAGE_CODEBOOK(PACKETS_DETAIL_W3_AXES, PACKETS_DETAIL_PLACE_3)
#elif PACKETS_DETAIL_FIRST_3 && PACKETS_DETAIL_W3_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
#define PACKETS_DETAIL_STAGE_SLOT_3 PACKETS_DETAIL_STAGE_GRID8(PACKETS_DETAIL_W3_AXES, PACKETS_DETAIL_PLACE_3)
#elif PACKETS_DETAIL_FIRST_3
#define PACKETS_DETAIL_STAGE_SLOT_3 PACKETS_DETAIL_STAGE_GRID4(PACKETS_DETAIL_W3_AXES, PACKETS_DETAIL_PLACE_3)
#else
#define PACKETS_DETAIL_STAGE_SLOT_3
#endif
#if PACKETS_DETAIL_FIRST_4 && PACKETS_DETAIL_W4_AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
#define PACKETS_DETAIL_STAGE_SLOT_4 PACKETS_DETAIL_STAGE_CODEBOOK(PACKETS_DETAIL_W4_AXES, PACKETS_DETAIL_PLACE_4)
#elif PACKETS_DETAIL_FIRST_4 && PACKETS_DETAIL_W4_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
#define PACKETS_DETAIL_STAGE_SLOT_4 PACKETS_DETAIL_STAGE_GRID8(PACKETS_DETAIL_W4_AXES, PACKETS_DETAIL_PLACE_4)
#elif PACKETS_DETAIL_FIRST_4
#define PACKETS_DETAIL_STAGE_SLOT_4 PACKETS_DETAIL_STAGE_GRID4(PACKETS_DETAIL_W4_AXES, PACKETS_DETAIL_PLACE_4)
#else
#define PACKETS_DETAIL_STAGE_SLOT_4
#endif
#if PACKETS_DETAIL_FIRST_5 && PACKETS_DETAIL_W5_AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
#define PACKETS_DETAIL_STAGE_SLOT_5 PACKETS_DETAIL_STAGE_CODEBOOK(PACKETS_DETAIL_W5_AXES, PACKETS_DETAIL_PLACE_5)
#elif PACKETS_DETAIL_FIRST_5 && PACKETS_DETAIL_W5_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
#define PACKETS_DETAIL_STAGE_SLOT_5 PACKETS_DETAIL_STAGE_GRID8(PACKETS_DETAIL_W5_AXES, PACKETS_DETAIL_PLACE_5)
#elif PACKETS_DETAIL_FIRST_5
#define PACKETS_DETAIL_STAGE_SLOT_5 PACKETS_DETAIL_STAGE_GRID4(PACKETS_DETAIL_W5_AXES, PACKETS_DETAIL_PLACE_5)
#else
#define PACKETS_DETAIL_STAGE_SLOT_5
#endif
#if PACKETS_DETAIL_FIRST_6 && PACKETS_DETAIL_W6_AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
#define PACKETS_DETAIL_STAGE_SLOT_6 PACKETS_DETAIL_STAGE_CODEBOOK(PACKETS_DETAIL_W6_AXES, PACKETS_DETAIL_PLACE_6)
#elif PACKETS_DETAIL_FIRST_6 && PACKETS_DETAIL_W6_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
#define PACKETS_DETAIL_STAGE_SLOT_6 PACKETS_DETAIL_STAGE_GRID8(PACKETS_DETAIL_W6_AXES, PACKETS_DETAIL_PLACE_6)
#elif PACKETS_DETAIL_FIRST_6
#define PACKETS_DETAIL_STAGE_SLOT_6 PACKETS_DETAIL_STAGE_GRID4(PACKETS_DETAIL_W6_AXES, PACKETS_DETAIL_PLACE_6)
#else
#define PACKETS_DETAIL_STAGE_SLOT_6
#endif
#if PACKETS_DETAIL_FIRST_7 && PACKETS_DETAIL_W7_AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
#define PACKETS_DETAIL_STAGE_SLOT_7 PACKETS_DETAIL_STAGE_CODEBOOK(PACKETS_DETAIL_W7_AXES, PACKETS_DETAIL_PLACE_7)
#elif PACKETS_DETAIL_FIRST_7 && PACKETS_DETAIL_W7_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
#define PACKETS_DETAIL_STAGE_SLOT_7 PACKETS_DETAIL_STAGE_GRID8(PACKETS_DETAIL_W7_AXES, PACKETS_DETAIL_PLACE_7)
#elif PACKETS_DETAIL_FIRST_7
#define PACKETS_DETAIL_STAGE_SLOT_7 PACKETS_DETAIL_STAGE_GRID4(PACKETS_DETAIL_W7_AXES, PACKETS_DETAIL_PLACE_7)
#else
#define PACKETS_DETAIL_STAGE_SLOT_7
#endif

// Stages the bound slots' tables (workgroup-collective: every invocation
// calls it, in uniform control flow), where the includer stages them; a
// launch calls it before it decodes. Expanded via macro so its `barrier()`
// stays in the entry function body on drivers with `inline_calls = false`
// (`AMD_PROPRIETARY` LLPC, Issue #716).
#define packets_stage_tables() \
    do { \
        if (packets_detail_held) { \
            const uint _pst_threads = gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z; \
            PACKETS_DETAIL_STAGE_SLOT_0 \
            PACKETS_DETAIL_STAGE_SLOT_1 \
            PACKETS_DETAIL_STAGE_SLOT_2 \
            PACKETS_DETAIL_STAGE_SLOT_3 \
            PACKETS_DETAIL_STAGE_SLOT_4 \
            PACKETS_DETAIL_STAGE_SLOT_5 \
            PACKETS_DETAIL_STAGE_SLOT_6 \
            PACKETS_DETAIL_STAGE_SLOT_7 \
            barrier(); \
            packets_detail_staged = true; \
        } \
    } while (false)
#else
#define packets_stage_tables() do {} while (false)
#endif

// A kind's form, and whether it is dense or has a bias term.
#define PACKETS_IS_DENSE(KIND) (PACKETS_DETAIL_AXIS((KIND), SEISMIC_AXIS_FORM) == SEISMIC_FORM_DENSE)
bool packets_detail_dense(const int kind) {
    return PACKETS_IS_DENSE(kind);
}

bool packets_biased(const int kind) { return PACKETS_DETAIL_OF(kind, PACKETS_DETAIL_BIASED); }

// Coefficient groups per packet (one per 32 or more elements, two per 16).
uint packets_groups(const int kind) {
    return packets_detail_dense(kind) ? 1u : 32u / min(32u, uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_GROUP)));
}

// ---------------------------------------------------------------------------
// Weight row geometry. `stride` is the byte distance between rows; plane
// offsets are within a row. Planes a representation lacks are unused.

struct packets_rows16 {
    uint64_t stride;
    uint64_t codes;   // the low code plane, the grid entries or the values (dense)
    uint64_t high;    // the high code plane
    uint64_t scales;  // the local coefficient codes
    uint64_t supers;  // the direct coefficients or the factors
};

// The first byte of row `r` (a uint64_t) of the weight rows at `base` of
// geometry `geometry`: the matrix's addressing, which `packets_load` reads a
// row's packets from. A macro, so a row's address is the multiply-add its
// readers had.
#define packets_row(base, geometry, r) ((base) + (r) * (geometry).stride)

// Whether slot axes `AXES` have a second low-code word (8-bit non-grid codes).
#define PACKETS_DETAIL_SECOND_WORD(AXES) (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS \
    && AXES(SEISMIC_AXIS_CODE_LOW_BITS) == 8 && AXES(SEISMIC_AXIS_CODES) != SEISMIC_CODES_GRID)
// Whether slot axes `AXES` carry a high code plane or grid-entry rest bits.
#define PACKETS_DETAIL_HIGH_PLANE(AXES) (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS \
    && AXES(SEISMIC_AXIS_CODE_HIGH_BITS) != 0)
// Whether slot axes `AXES` have two coefficient groups per packet.
#define PACKETS_DETAIL_TWO_SCALES(AXES) (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS \
    && AXES(SEISMIC_AXIS_COEFF_GROUP) < 32)
// Whether slot axes `AXES` store a bias (a minimum or stored/signed bias).
#define PACKETS_DETAIL_STORED_BIAS(AXES) (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS \
    && AXES(SEISMIC_AXIS_COEFF_BIAS) != 0)
// Whether slot axes `AXES` have two biased coefficient groups a packet. A
// packet holds each optional field only where a bound slot needs it: a launch
// whose slots bind several kinds holds one packet for all of them (a staged
// GEMM holds several), and an unused field would be a register each.
#define PACKETS_DETAIL_TWO_BIASES(AXES) (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS \
    && AXES(SEISMIC_AXIS_COEFF_BIAS) != 0 && AXES(SEISMIC_AXIS_COEFF_GROUP) < 32)

// One loaded packet. A group's coefficients are scalar fields, read and
// written through `packets_detail_group_scale`, `packets_detail_group_bias` and
// `packets_detail_set_group`: held as one vec2, the scales spilled the q4k/q6k
// staged GEMM to 32 bytes of local memory instead of 16 and slowed it 3%
// (NVIDIA GB10, driver 580.159.03).
struct packets_packet {
#if PACKETS_DETAIL_ANY_PACKED
    uvec4 low;       // the low plane's codes (8-bit: the first 16; 2-bit: .xy; 1-bit: .x), or the
                     // grid entries' whole bytes
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_SECOND_WORD)
    uvec4 second;    // 8-bit codes: the last 16
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_HIGH_PLANE)
    uvec2 high;      // the high plane's codes: one bit in .x, two in .xy; the grid entries' rest in .x
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
    uvec4 trellis_carry; // Elastic trellis 10-bit carry-in state per plane
#if PACKETS_ANY_TRELLIS_RESIDUAL
    uvec4 trellis_res;   // Bank-1 trellis words (`EQ5..EQ8`) or legacy residual codes (`el6_legacy`/`el8_legacy`)
#if PACKETS_ANY_TRELLIS_DUAL_BANK && !defined(PACKETS_CONFIG_TRELLIS_COARSE)
    uvec4 trellis_res_carry; // Bank-1 10-bit carry-in state per plane (`EQ5..EQ8`)
#endif
    float trellis_rel_scale; // Relative scale `UE4M3(s_lo_rel) * (1/(64<<q) or 1/16)`
#endif
#endif
    float scale0;    // the scales of the packet's (one or two) coefficient groups
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_SCALES)
    float scale1;
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_STORED_BIAS)
    float bias0;     // their biases (a minimum or stored bias)
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_BIASES)
    float bias1;
#endif
#endif
#if PACKETS_DETAIL_ANY_DENSE
    uint64_t values; // dense: the packet's first element
    uint valid;      // dense: elements of this packet inside the row
    uint aligned;    // dense: 1u if `values` is 16-byte aligned, so every whole
                     // 8-element step of it may load as one vec4 pair (uint avoids OpTypeBool in OpTypeStruct)
#endif
#if !PACKETS_DETAIL_ANY_PACKED && !PACKETS_DETAIL_ANY_DENSE
    uint unused;     // GLSL forbids empty structs when included without packet weight slots
#endif
};

// Coefficient group `g`'s scale and bias (a group's bias is the first's
// where no bound slot has a second).
float packets_detail_group_scale(packets_packet packet, uint g) {
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_SCALES)
    return g == 0u ? packet.scale0 : packet.scale1;
#elif PACKETS_DETAIL_ANY_PACKED
    return packet.scale0;
#else
    return 1.0;
#endif
}

float packets_detail_group_bias(packets_packet packet, uint g) {
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_BIASES)
    return g == 0u ? packet.bias0 : packet.bias1;
#elif PACKETS_DETAIL_SOME(PACKETS_DETAIL_STORED_BIAS)
    return packet.bias0;
#else
    return 0.0;
#endif
}

// Set coefficient group `g`'s scale, and its bias where `biased`.
void packets_detail_set_group(inout packets_packet packet, uint g, float scale, const bool biased, float bias) {
#if PACKETS_DETAIL_ANY_PACKED
    if (g == 0u) {
        packet.scale0 = scale;
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_STORED_BIAS)
        if (biased)
            packet.bias0 = bias;
#endif
    } else {
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_SCALES)
        packet.scale1 = scale;
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_BIASES)
        if (biased)
            packet.bias1 = bias;
#endif
    }
#endif
}

// ---------------------------------------------------------------------------
// Code planes (`registry::code_planes`): a low plane of LOW bits a code and a
// high plane of HIGH, a code's bits one byte of four (`packets_codes`); a
// grid code's entries: four a packet, their whole bytes (LOW bits) in the
// grids plane and the rest (HIGH bits) in the grid high plane.

// The weights the decoder reads are its producer's (`producers.decl`,
// `PRODUCERS_DECODE`): their code planes and interpretations, offset codes'
// exact bias (`packets_values`) and the coefficient structures
// `packets_detail_coefficients` reads. Admission takes a native only weights its
// `DECODED` form admits, the same declaration, so a bound slot outside it is
// an invariant violation.
#define PACKETS_DETAIL_DECODED(AXES) (AXES(SEISMIC_AXIS_FORM) != SEISMIC_FORM_ROWS || PRODUCERS_DECODE(AXES))
#if !PACKETS_DETAIL_ALL(PACKETS_DETAIL_DECODED)
#error "packets: a bound weight slot is one DECODED does not admit (producers.decl)"
#endif

// Bytes 0,2,4,6 / 1,3,5,7 of a 16-bit field of 2-bit high codes, moved to
// bits 4..5 of four bytes.
void packets_detail_split_high2(uint field, out uint even, out uint odd) {
    uint t = (field | (field << 8)) & 0x00ff00ffu;
    t = (t | (t << 4)) & 0x0f0f0f0fu;
    even = (t & 0x03030303u) << 4;
    odd = (t & 0x0c0c0c0cu) << 2;
}

// The same for an 8-bit field of 1-bit high codes, moved to bit 4.
void packets_detail_split_high1(uint field, out uint even, out uint odd) {
    uint t = (field | (field << 12)) & 0x000f000fu;
    t = (t | (t << 6)) & 0x03030303u;
    even = (t & 0x01010101u) << 4;
    odd = (t & 0x02020202u) << 3;
}

#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 2)
// The same for a 16-bit field of 2-bit low codes, in bits 0..1.
void packets_detail_split_low2(uint field, out uint even, out uint odd) {
    packets_detail_split_high2(field, even, odd);
    even >>= 4;
    odd >>= 4;
}
#endif

#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 1)
// The same for an 8-bit field of 1-bit low codes, in bit 0.
void packets_detail_split_low1(uint field, out uint even, out uint odd) {
    packets_detail_split_high1(field, even, odd);
    even >>= 4;
    odd >>= 4;
}
#endif

// Four bytes as exact values, unsigned or two's complement: through the
// conversion unit, or by `arithmetic` alone (the byte in the mantissa of
// 2^23, which 0x4b000000 | b is exactly 2^23 + b, less 2^23; a signed byte
// with its top bit flipped is it plus 128, less 2^23 + 128): the same
// values, the latter in logic and adds at their full rate where conversions
// take a quarter (NVIDIA).
vec4 packets_detail_unsigned_bytes(uint word, const bool arithmetic) {
    // Avoid `vec4(unpack8(word))` (`OpConvertUToF` on `u8vec4`): NVIDIA R570
    // miscompiles 8-bit unsigned-to-float conversion as signed when
    // `RoundingModeRTE 32` is declared.
    if (!arithmetic)
        return vec4((uvec4(word) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu);
    return uintBitsToFloat(((uvec4(word) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu) | 0x4b000000u) - 8388608.0;
}

vec4 packets_detail_signed_bytes(uint word, const bool arithmetic) {
    // Avoid `vec4(unpack8(int(word)))` (`OpConvertSToF` on `i8vec4`): Qualcomm
    // Adreno QGLC miscompiles 8-bit signed-to-float conversions (#688). Decode
    // unconditionally in pure 32-bit integer/fp32 arithmetic (sign-bit flip
    // maps [-128, 127] to [0, 255] in the mantissa of 2^23, less 2^23 + 128).
    return uintBitsToFloat(((uvec4(word ^ 0x80808080u) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu) | 0x4b000000u)
        - 8388736.0;
}

// ---------------------------------------------------------------------------
// Interpretations of codes (`registry::CodeInterpretation`): four codes, a
// byte each, as exact values. Unsigned and offset codes are the bytes (or
// an offset code less its offset, `centred`: codes of at most 7 bits and an
// offset of at most 128, so that the difference is a signed byte), two's
// complement codes (bytes) the signed bytes, odd codes `2 (c - k) + 1`
// (`CODES_OFFSET` k), and a codebook's codes (nibbles) the codebook's values
// (`packets_detail_codebook`), and E4M3 bytes
// (`registry::ValueCodes::E4m3`) their values. A product
// operand takes an offset off as the exact bias -(offset scale)
// (`packets_values`): the offset is a power of two, without a stored bias
// (`producers.decl`).

// The codebook value of `code` of a kind (its slot's staged table, or
// `CODEBOOKS_TABLE_<id>`).
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
float packets_detail_codebook(const int kind, uint code) {
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W0_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (kind == PACKETS_W0)
        return PACKETS_DETAIL_TABLE_VALUE(PACKETS_DETAIL_W0_AXES, PACKETS_DETAIL_PLACE_0, code);
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W1_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (kind == PACKETS_W1)
        return PACKETS_DETAIL_TABLE_VALUE(PACKETS_DETAIL_W1_AXES, PACKETS_DETAIL_PLACE_1, code);
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W2_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (kind == PACKETS_W2)
        return PACKETS_DETAIL_TABLE_VALUE(PACKETS_DETAIL_W2_AXES, PACKETS_DETAIL_PLACE_2, code);
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W3_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (kind == PACKETS_W3)
        return PACKETS_DETAIL_TABLE_VALUE(PACKETS_DETAIL_W3_AXES, PACKETS_DETAIL_PLACE_3, code);
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W4_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (kind == PACKETS_W4)
        return PACKETS_DETAIL_TABLE_VALUE(PACKETS_DETAIL_W4_AXES, PACKETS_DETAIL_PLACE_4, code);
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W5_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (kind == PACKETS_W5)
        return PACKETS_DETAIL_TABLE_VALUE(PACKETS_DETAIL_W5_AXES, PACKETS_DETAIL_PLACE_5, code);
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W6_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (kind == PACKETS_W6)
        return PACKETS_DETAIL_TABLE_VALUE(PACKETS_DETAIL_W6_AXES, PACKETS_DETAIL_PLACE_6, code);
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W7_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (kind == PACKETS_W7)
        return PACKETS_DETAIL_TABLE_VALUE(PACKETS_DETAIL_W7_AXES, PACKETS_DETAIL_PLACE_7, code);
#endif
    return 0.0;
}
#endif

#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_E4M3)
// Four E4M3 bytes as their exact values (`registry::ValueCodes::E4m3`): a
// normal code's (1 + m/8) 2^(e - 7) built from its bits, a subnormal one's
// m 2^-9 (an exact product, zero or normal), its sign kept on a zero, and
// both NaN codes (S.1111.111) the registry's one NaN, 0x7fc00000.
vec4 packets_detail_e4m3(uint bytes) {
    const uvec4 raw = uvec4(bytes, bytes >> 8, bytes >> 16, bytes >> 24) & 0xffu;
    const uvec4 e = (raw >> 3) & 15u, m = raw & 7u;
    const uvec4 magnitude =
        mix(((e + 120u) << 23) | (m << 20), floatBitsToUint(vec4(m) * 0.001953125), equal(e, uvec4(0u)));
    return uintBitsToFloat(
        mix(magnitude | ((raw & 0x80u) << 24), uvec4(0x7fc00000u), equal(raw & 0x7fu, uvec4(0x7fu))));
}
#endif

// Four codes, a byte each, as exact values, offset codes less their offset
// where `centred` (per byte: 128 + code - offset, without borrows, with its
// top bit flipped: code - offset as a signed byte); `arithmetic` as
// `packets_detail_unsigned_bytes`.
vec4 packets_detail_interpret(const int kind, uint bytes, const bool centred, const bool arithmetic) {
    const int interpretation = PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES);
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_OFFSET)
    if (centred && interpretation == SEISMIC_CODES_OFFSET)
        return packets_detail_signed_bytes(
            ((bytes | 0x80808080u) - uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_OFFSET)) * 0x01010101u) ^ 0x80808080u,
            arithmetic);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE)
    if (interpretation == SEISMIC_CODES_TABLE)
        return vec4(packets_detail_codebook(kind, bytes & 0xffu), packets_detail_codebook(kind, (bytes >> 8) & 0xffu),
            packets_detail_codebook(kind, (bytes >> 16) & 0xffu), packets_detail_codebook(kind, bytes >> 24));
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TWOS)
    if (interpretation == SEISMIC_CODES_TWOS)
        return packets_detail_signed_bytes(bytes, arithmetic);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_ODD)
    if (interpretation == SEISMIC_CODES_ODD)
        return 2.0 * packets_detail_unsigned_bytes(bytes, arithmetic)
            + float(1 - 2 * PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_OFFSET));
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_E4M3)
    if (interpretation == SEISMIC_CODES_E4M3)
        return packets_detail_e4m3(bytes);
#endif
    return packets_detail_unsigned_bytes(bytes, arithmetic);
}

// ---------------------------------------------------------------------------
// Grid codes (`registry::GridCodes`). An entry codes eight values: grid
// indices name their points (`VULKAN_TABLES_LAYOUT`), magnitudes signed by
// the entry's sign bits (seven completed by an eighth of even parity, or
// eight), or two's complement values where it has none; with a delta, a
// value v codes 2^DELTA_EXPONENT v + 1, or - 1 where the entry's delta bit
// (past its signs) is set. One reader reads every grid code; its code for a
// form (an entry's 8-bit whole bytes, its rest, explicit signs, signed
// points, the delta) exists where a bound slot has that form.
#define PACKETS_DETAIL_GRID_OF(AXES) (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS && AXES(SEISMIC_AXIS_CODES) == SEISMIC_CODES_GRID)
#define PACKETS_DETAIL_GRID_BYTE(AXES) (PACKETS_DETAIL_GRID_OF(AXES) && AXES(SEISMIC_AXIS_CODE_LOW_BITS) == 8)
#define PACKETS_DETAIL_GRID_REST(AXES) (PACKETS_DETAIL_GRID_OF(AXES) && AXES(SEISMIC_AXIS_CODE_HIGH_BITS) != 0)
#define PACKETS_DETAIL_GRID_UNPARITIED(AXES) (PACKETS_DETAIL_GRID_OF(AXES) \
    && AXES(SEISMIC_AXIS_CODES_GRID_SIGNS) != SEISMIC_GRID_SIGNS_PARITY_PLUS7)
#define PACKETS_DETAIL_GRID_SIGNED_POINTS(AXES) (PACKETS_DETAIL_GRID_OF(AXES) \
    && AXES(SEISMIC_AXIS_CODES_GRID_SIGNS) == SEISMIC_GRID_SIGNS_NONE)
#define PACKETS_DETAIL_GRID_DELTA(AXES) (PACKETS_DETAIL_GRID_OF(AXES) && AXES(SEISMIC_AXIS_CODES_GRID_DELTA) != 0)

// Component select on a Function-storage `uvec4` without dynamic `OpAccessChain`
// (Windows `AMD_PROPRIETARY` LLPC under `inline_calls = false`, Issue #716).
// Expanded as a macro so 4-bit (`Q4_0`/`Q4_K`) and 24-bit grid (`IQ3_XXS`)
// packet decoding pays zero extra call-depth overhead under `inline_calls = false`.
#define PACKETS_DETAIL_UVEC4_AT(V, I) ((I) == 0u ? (V).x : ((I) == 1u ? (V).y : ((I) == 2u ? (V).z : (V).w)))

#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
// The whole bytes (`LOW` bits) of entry `step` of a packet's four.
uint packets_detail_grid_entry(const int kind, uvec4 entries, uint step) {
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_BYTE)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS) == 8)
        return (entries.x >> (8u * step)) & 0xffu;
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 24)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS) == 24) {
        const uint word = (3u * step) >> 2, shift = (24u * step) & 31u;
        const uint next_word = word + 1u;
        const uint spill = shift > 8u ? PACKETS_DETAIL_UVEC4_AT(entries, next_word) << (32u - shift) : 0u;
        return ((PACKETS_DETAIL_UVEC4_AT(entries, word) >> shift) | spill) & 0xffffffu;
    }
#endif
    return ((step < 2u ? entries.x : entries.y) >> (16u * (step & 1u))) & 0xffffu;
}

// An entry's grid point (lanes 0..3 in x, 4..7 in y): one index of an
// eight-lane grid, or two of a four-lane grid, the first lowest, read from
// the slot's table (PLACE among the staged ones). A grid's points are
// `uvec2`s or `uint`s by its lanes, so a slot's lanes choose its code here,
// in the preprocessor.
#define PACKETS_DETAIL_GRID_MASK(AXES) ((1u << uint(AXES(SEISMIC_AXIS_CODES_GRID_INDEX_BITS))) - 1u)
#define PACKETS_DETAIL_GRID_POINT8(AXES, PLACE, entry) \
    return PACKETS_DETAIL_TABLE_POINT8(AXES, PLACE, (entry) & PACKETS_DETAIL_GRID_MASK(AXES));
#define PACKETS_DETAIL_GRID_POINT4(AXES, PLACE, entry) \
    return uvec2(PACKETS_DETAIL_TABLE_WORD(AXES, PLACE, (entry) & PACKETS_DETAIL_GRID_MASK(AXES)), \
        PACKETS_DETAIL_TABLE_WORD(AXES, PLACE, ((entry) >> AXES(SEISMIC_AXIS_CODES_GRID_INDEX_BITS)) & PACKETS_DETAIL_GRID_MASK(AXES)));
uvec2 packets_detail_grid_point(const int kind, uint entry) {
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W0_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (kind == PACKETS_W0) {
#if PACKETS_DETAIL_W0_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
        PACKETS_DETAIL_GRID_POINT8(PACKETS_DETAIL_W0_AXES, PACKETS_DETAIL_PLACE_0, entry)
#else
        PACKETS_DETAIL_GRID_POINT4(PACKETS_DETAIL_W0_AXES, PACKETS_DETAIL_PLACE_0, entry)
#endif
    }
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W1_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (kind == PACKETS_W1) {
#if PACKETS_DETAIL_W1_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
        PACKETS_DETAIL_GRID_POINT8(PACKETS_DETAIL_W1_AXES, PACKETS_DETAIL_PLACE_1, entry)
#else
        PACKETS_DETAIL_GRID_POINT4(PACKETS_DETAIL_W1_AXES, PACKETS_DETAIL_PLACE_1, entry)
#endif
    }
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W2_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (kind == PACKETS_W2) {
#if PACKETS_DETAIL_W2_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
        PACKETS_DETAIL_GRID_POINT8(PACKETS_DETAIL_W2_AXES, PACKETS_DETAIL_PLACE_2, entry)
#else
        PACKETS_DETAIL_GRID_POINT4(PACKETS_DETAIL_W2_AXES, PACKETS_DETAIL_PLACE_2, entry)
#endif
    }
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W3_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (kind == PACKETS_W3) {
#if PACKETS_DETAIL_W3_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
        PACKETS_DETAIL_GRID_POINT8(PACKETS_DETAIL_W3_AXES, PACKETS_DETAIL_PLACE_3, entry)
#else
        PACKETS_DETAIL_GRID_POINT4(PACKETS_DETAIL_W3_AXES, PACKETS_DETAIL_PLACE_3, entry)
#endif
    }
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W4_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (kind == PACKETS_W4) {
#if PACKETS_DETAIL_W4_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
        PACKETS_DETAIL_GRID_POINT8(PACKETS_DETAIL_W4_AXES, PACKETS_DETAIL_PLACE_4, entry)
#else
        PACKETS_DETAIL_GRID_POINT4(PACKETS_DETAIL_W4_AXES, PACKETS_DETAIL_PLACE_4, entry)
#endif
    }
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W5_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (kind == PACKETS_W5) {
#if PACKETS_DETAIL_W5_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
        PACKETS_DETAIL_GRID_POINT8(PACKETS_DETAIL_W5_AXES, PACKETS_DETAIL_PLACE_5, entry)
#else
        PACKETS_DETAIL_GRID_POINT4(PACKETS_DETAIL_W5_AXES, PACKETS_DETAIL_PLACE_5, entry)
#endif
    }
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W6_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (kind == PACKETS_W6) {
#if PACKETS_DETAIL_W6_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
        PACKETS_DETAIL_GRID_POINT8(PACKETS_DETAIL_W6_AXES, PACKETS_DETAIL_PLACE_6, entry)
#else
        PACKETS_DETAIL_GRID_POINT4(PACKETS_DETAIL_W6_AXES, PACKETS_DETAIL_PLACE_6, entry)
#endif
    }
#endif
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W7_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (kind == PACKETS_W7) {
#if PACKETS_DETAIL_W7_AXES(SEISMIC_AXIS_CODES_GRID_LANES) == 8
        PACKETS_DETAIL_GRID_POINT8(PACKETS_DETAIL_W7_AXES, PACKETS_DETAIL_PLACE_7, entry)
#else
        PACKETS_DETAIL_GRID_POINT4(PACKETS_DETAIL_W7_AXES, PACKETS_DETAIL_PLACE_7, entry)
#endif
    }
#endif
    return uvec2(0u);
}

// An entry's first sign bit, its sign bits (seven, eight, or none) and its
// delta bit (`registry::GridCodes`).
#define PACKETS_DETAIL_GRID_SIGN_BIT(kind) uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID_SIGN_BIT))
#define PACKETS_DETAIL_GRID_SIGN_BITS(kind) uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID_SIGN_BITS))
#define PACKETS_DETAIL_GRID_DELTA_BIT(kind) uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID_DELTA_BIT))

// Entry `step` of a packet's four, whole: its whole bytes (LOW bits) and,
// where a bound slot's entries have more, the rest of it (HIGH bits, a
// packet's in `high.x`).
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_REST)
uint packets_detail_grid_whole_entry(const int kind, packets_packet packet, uint step) {
    const uint low = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS));
    const uint high = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS));
    uint entry = packets_detail_grid_entry(kind, packet.low, step);
    if (high != 0u)
        entry |= ((packet.high.x >> (high * step)) & ((1u << high) - 1u)) << low;
    return entry;
}
#define PACKETS_DETAIL_GRID_WHOLE_ENTRY(kind, packet, step) packets_detail_grid_whole_entry(kind, packet, step)
#else
#define PACKETS_DETAIL_GRID_WHOLE_ENTRY(kind, packet, step) packets_detail_grid_entry(kind, packet.low, step)
#endif

// The mask of an entry's sign bits.
#define PACKETS_DETAIL_GRID_SIGN_MASK(kind) ((1u << PACKETS_DETAIL_GRID_SIGN_BITS(kind)) - 1u)

// The eight codes of `point` under sign bits `signs` (seven completed by an
// eighth of even parity unless the slot's `form` is another), as
// (0,2,4,6), (1,3,5,7); a slot of signed points has no signs; `arithmetic`
// as `packets_detail_unsigned_bytes`.
void packets_detail_grid_codes(uvec2 point, uint signs,
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_UNPARITIED)
    const int form,
#endif
    const bool arithmetic, out vec4 even, out vec4 odd) {
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_UNPARITIED)
    if (form == SEISMIC_GRID_SIGNS_PARITY_PLUS7)
#endif
    signs |= (uint(bitCount(signs)) & 1u) << 7;
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_SIGNED_POINTS)
    const bool magnitudes = form != SEISMIC_GRID_SIGNS_NONE;
    const vec4 low =
        magnitudes ? packets_detail_unsigned_bytes(point.x, arithmetic) : packets_detail_signed_bytes(point.x, arithmetic);
    const vec4 high =
        magnitudes ? packets_detail_unsigned_bytes(point.y, arithmetic) : packets_detail_signed_bytes(point.y, arithmetic);
#else
    const vec4 low = packets_detail_unsigned_bytes(point.x, arithmetic), high = packets_detail_unsigned_bytes(point.y, arithmetic);
#endif
    even = uintBitsToFloat(floatBitsToUint(vec4(low.x, low.z, high.x, high.z)) ^
                           (((uvec4(signs) >> uvec4(0u, 2u, 4u, 6u)) & 1u) << 31));
    odd = uintBitsToFloat(floatBitsToUint(vec4(low.y, low.w, high.y, high.w)) ^
                          (((uvec4(signs) >> uvec4(1u, 3u, 5u, 7u)) & 1u) << 31));
}
#endif

#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
// Every Trellis slot shares the single `ELASTIC_OFF8` table, so all Trellis
// slots share one compile-time staged offset and axes descriptor.
#if PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W0_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#define PACKETS_DETAIL_TRELLIS_PLACE PACKETS_DETAIL_PLACE_0
#define PACKETS_DETAIL_TRELLIS_AXES PACKETS_DETAIL_W0_AXES
#elif PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W1_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#define PACKETS_DETAIL_TRELLIS_PLACE PACKETS_DETAIL_PLACE_1
#define PACKETS_DETAIL_TRELLIS_AXES PACKETS_DETAIL_W1_AXES
#elif PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W2_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#define PACKETS_DETAIL_TRELLIS_PLACE PACKETS_DETAIL_PLACE_2
#define PACKETS_DETAIL_TRELLIS_AXES PACKETS_DETAIL_W2_AXES
#elif PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W3_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#define PACKETS_DETAIL_TRELLIS_PLACE PACKETS_DETAIL_PLACE_3
#define PACKETS_DETAIL_TRELLIS_AXES PACKETS_DETAIL_W3_AXES
#elif PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W4_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#define PACKETS_DETAIL_TRELLIS_PLACE PACKETS_DETAIL_PLACE_4
#define PACKETS_DETAIL_TRELLIS_AXES PACKETS_DETAIL_W4_AXES
#elif PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W5_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#define PACKETS_DETAIL_TRELLIS_PLACE PACKETS_DETAIL_PLACE_5
#define PACKETS_DETAIL_TRELLIS_AXES PACKETS_DETAIL_W5_AXES
#elif PACKETS_DETAIL_SLOT(PACKETS_DETAIL_W6_AXES, SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#define PACKETS_DETAIL_TRELLIS_PLACE PACKETS_DETAIL_PLACE_6
#define PACKETS_DETAIL_TRELLIS_AXES PACKETS_DETAIL_W6_AXES
#else
#define PACKETS_DETAIL_TRELLIS_PLACE PACKETS_DETAIL_PLACE_7
#define PACKETS_DETAIL_TRELLIS_AXES PACKETS_DETAIL_W7_AXES
#endif

#define PACKETS_DETAIL_TRELLIS_LUT_LDS(IDX) \
    PACKETS_DETAIL_TRELLIS_WORD(PACKETS_DETAIL_TRELLIS_AXES, PACKETS_DETAIL_TRELLIS_PLACE, (IDX))
#define PACKETS_DETAIL_TRELLIS_LUT_GLOBAL(IDX) \
    PACKETS_DETAIL_CAT(GRIDS_TABLE_, PACKETS_DETAIL_TRELLIS_AXES(SEISMIC_AXIS_CODES_GRID))[(IDX)]

// Plane-width-specialized Trellis guards: cover both Bank 0 (`CODE_LOW_BITS`)
// and Dual-Bank Bank 1 (`CODE_HIGH_BITS - 4`).
#define PACKETS_ANY_TRELLIS_PLANES_1 (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 1) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 5))
#define PACKETS_ANY_TRELLIS_PLANES_2 (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 2) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 6))
#define PACKETS_ANY_TRELLIS_PLANES_3 (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 3) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 7))
#define PACKETS_ANY_TRELLIS_PLANES_4 (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 4) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 8))

#define PACKETS_DETAIL_TRELLIS_PLANE(W_VAL, C_VAL, LUT_FN, ACC_VAR, IS_FIRST) \
    do { \
        const uint _ptp_raw = (((C_VAL) << _ptq_csh) | ((W_VAL) >> _ptq_sh)) & 0x3fffu; \
        const uint _ptp_b = LUT_FN(_ptp_raw & 0x3ffu); \
        const uint _ptp_s = ((_ptp_raw >> 10u) * 0x00204081u) & 0x01010101u; \
        const uint _ptp_m = (_ptp_s << 8u) - _ptp_s; \
        const uint _ptp_pk = (_ptp_b & ~_ptp_m) | ((0x10101010u - _ptp_b) & _ptp_m); \
        ACC_VAR = (IS_FIRST) ? _ptp_pk : (((ACC_VAR) << 1u) + _ptp_pk); \
    } while (false)

#if PACKETS_ANY_TRELLIS_PLANES_2 || PACKETS_ANY_TRELLIS_PLANES_3 || PACKETS_ANY_TRELLIS_PLANES_4
#define PACKETS_DETAIL_TRELLIS_PLANE_1(PL, LOW_V, CARRY_V, ACC_V) \
    if ((PL) >= 2u) { PACKETS_DETAIL_TRELLIS_PLANE((LOW_V).y, (CARRY_V).y, PACKETS_DETAIL_TRELLIS_LUT_LDS, ACC_V, false); }
#else
#define PACKETS_DETAIL_TRELLIS_PLANE_1(PL, LOW_V, CARRY_V, ACC_V)
#endif
#if PACKETS_ANY_TRELLIS_PLANES_3 || PACKETS_ANY_TRELLIS_PLANES_4
#define PACKETS_DETAIL_TRELLIS_PLANE_2(PL, LOW_V, CARRY_V, ACC_V) \
    if ((PL) >= 3u) { PACKETS_DETAIL_TRELLIS_PLANE((LOW_V).z, (CARRY_V).z, PACKETS_DETAIL_TRELLIS_LUT_LDS, ACC_V, false); }
#else
#define PACKETS_DETAIL_TRELLIS_PLANE_2(PL, LOW_V, CARRY_V, ACC_V)
#endif
#if PACKETS_ANY_TRELLIS_PLANES_4
#define PACKETS_DETAIL_TRELLIS_PLANE_3(PL, LOW_V, CARRY_V, ACC_V) \
    if ((PL) >= 4u) { PACKETS_DETAIL_TRELLIS_PLANE((LOW_V).w, (CARRY_V).w, PACKETS_DETAIL_TRELLIS_LUT_LDS, ACC_V, false); }
#else
#define PACKETS_DETAIL_TRELLIS_PLANE_3(PL, LOW_V, CARRY_V, ACC_V)
#endif

// Entry-inlined branchless dual-pipe Trellis quad decode: unrolls planes
// 0..PLANES-1 over direct `.x/.y/.z/.w` components (zero `UVEC4_AT` mux, zero
// loop CFG, branchless carry shift `min(14u, 4u + 4u * q)`) and splits LUT
// traffic across LDS (even planes 0, 2) and readonly L1/TEX SSBO (odd planes
// 1, 3) to halve SMEM bank-conflict latency.
#define PACKETS_DETAIL_TRELLIS_QUAD_INLINE(PLANES_VAR, LOW_VAR, CARRY_VAR, Q_EXPR, OUT_ACC) \
    do { \
        const uint _ptq_q = (Q_EXPR); \
        const uint _ptq_sh = 28u - 4u * _ptq_q; \
        const uint _ptq_csh = min(14u, 4u + 4u * _ptq_q); \
        uint _ptq_acc = 0u; \
        PACKETS_DETAIL_TRELLIS_PLANE((LOW_VAR).x, (CARRY_VAR).x, PACKETS_DETAIL_TRELLIS_LUT_LDS, _ptq_acc, true); \
        PACKETS_DETAIL_TRELLIS_PLANE_1((PLANES_VAR), (LOW_VAR), (CARRY_VAR), _ptq_acc) \
        PACKETS_DETAIL_TRELLIS_PLANE_2((PLANES_VAR), (LOW_VAR), (CARRY_VAR), _ptq_acc) \
        PACKETS_DETAIL_TRELLIS_PLANE_3((PLANES_VAR), (LOW_VAR), (CARRY_VAR), _ptq_acc) \
        (OUT_ACC) = _ptq_acc; \
    } while (false)

#if PACKETS_ANY_TRELLIS_RESIDUAL && !defined(PACKETS_CONFIG_TRELLIS_COARSE)
#define PACKETS_DETAIL_TRELLIS_RES_INLINE(KIND_VAR, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
    do { \
        const uint _ptr_rb = uint(PACKETS_DETAIL_AXIS((KIND_VAR), SEISMIC_AXIS_CODE_HIGH_BITS)); \
        if (false) {} \
        PACKETS_DETAIL_TRELLIS_RES_DUAL(_ptr_rb, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
        PACKETS_DETAIL_TRELLIS_RES_2B(_ptr_rb, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
        PACKETS_DETAIL_TRELLIS_RES_4B(_ptr_rb, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
    } while (false)
#if PACKETS_ANY_TRELLIS_DUAL_BANK
#define PACKETS_DETAIL_TRELLIS_RES_DUAL(RB_VAR, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
        else if ((RB_VAR) > 4u) { \
            const uint _ptr_q = (RB_VAR) - 4u; \
            const float _ptr_off = float(8388608u + 8u * ((1u << _ptr_q) - 1u)); \
            uint _ptr_q0 = 0u, _ptr_q1 = 0u; \
            for (uint _ptr_qi = 0u; _ptr_qi < 2u; ++_ptr_qi) { \
                uint _ptr_qv; \
                PACKETS_DETAIL_TRELLIS_QUAD_INLINE(_ptr_q, (PKT_VAR).trellis_res, (PKT_VAR).trellis_res_carry, 2u * (STEP_VAR) + _ptr_qi, _ptr_qv); \
                if (_ptr_qi == 0u) _ptr_q0 = _ptr_qv; else _ptr_q1 = _ptr_qv; \
            } \
            const vec4 _ptr_lo = uintBitsToFloat(((uvec4(_ptr_q0) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu) | 0x4b000000u) - _ptr_off; \
            const vec4 _ptr_hi = uintBitsToFloat(((uvec4(_ptr_q1) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu) | 0x4b000000u) - _ptr_off; \
            (EVEN_VAR) = fma(vec4(_ptr_lo.x, _ptr_lo.z, _ptr_hi.x, _ptr_hi.z), vec4((PKT_VAR).trellis_rel_scale), (EVEN_VAR)); \
            (ODD_VAR) = fma(vec4(_ptr_lo.y, _ptr_lo.w, _ptr_hi.y, _ptr_hi.w), vec4((PKT_VAR).trellis_rel_scale), (ODD_VAR)); \
        }
#else
#define PACKETS_DETAIL_TRELLIS_RES_DUAL(RB_VAR, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR)
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 2)
#define PACKETS_DETAIL_TRELLIS_RES_2B(RB_VAR, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
        else if ((RB_VAR) == 2u) { \
            const uint _ptr_r16 = (PACKETS_DETAIL_UVEC4_AT((PKT_VAR).trellis_res, (STEP_VAR) >> 1u) >> (16u * ((STEP_VAR) & 1u))) & 0xffffu; \
            const vec4 _ptr_eq = uintBitsToFloat((((uvec4(_ptr_r16 << 1u) >> uvec4(0u, 4u, 8u, 12u)) & 6u) | 0x4b000000u)) - 8388611.0; \
            const vec4 _ptr_oq = uintBitsToFloat((((uvec4(_ptr_r16) >> uvec4(1u, 5u, 9u, 13u)) & 6u) | 0x4b000000u)) - 8388611.0; \
            (EVEN_VAR) = fma(_ptr_eq, vec4((PKT_VAR).trellis_rel_scale), (EVEN_VAR)); \
            (ODD_VAR) = fma(_ptr_oq, vec4((PKT_VAR).trellis_rel_scale), (ODD_VAR)); \
        }
#else
#define PACKETS_DETAIL_TRELLIS_RES_2B(RB_VAR, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR)
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 4)
#define PACKETS_DETAIL_TRELLIS_RES_4B(RB_VAR, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) \
        else if ((RB_VAR) == 4u) { \
            const uint _ptr_r32 = PACKETS_DETAIL_UVEC4_AT((PKT_VAR).trellis_res, (STEP_VAR)); \
            const uint _ptr_eb = (_ptr_r32 & 0x0f0f0f0fu) << 1u; \
            const uint _ptr_ob = ((_ptr_r32 >> 4u) & 0x0f0f0f0fu) << 1u; \
            const vec4 _ptr_eq = uintBitsToFloat((((uvec4(_ptr_eb) >> uvec4(0u, 8u, 16u, 24u)) & 0x1eu) | 0x4b000000u)) - 8388623.0; \
            const vec4 _ptr_oq = uintBitsToFloat((((uvec4(_ptr_ob) >> uvec4(0u, 8u, 16u, 24u)) & 0x1eu) | 0x4b000000u)) - 8388623.0; \
            (EVEN_VAR) = fma(_ptr_eq, vec4((PKT_VAR).trellis_rel_scale), (EVEN_VAR)); \
            (ODD_VAR) = fma(_ptr_oq, vec4((PKT_VAR).trellis_rel_scale), (ODD_VAR)); \
        }
#else
#define PACKETS_DETAIL_TRELLIS_RES_4B(RB_VAR, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR)
#endif
#else
#define PACKETS_DETAIL_TRELLIS_RES_INLINE(KIND_VAR, PKT_VAR, STEP_VAR, EVEN_VAR, ODD_VAR) do {} while (false)
#endif

// Entry-inlined 8-element Trellis code decode for sub-step `STEP_VAR` (0..3).
#define PACKETS_TRELLIS_CODES_INLINE(KIND_VAR, PKT_VAR, STEP_VAR, EVEN_OUT, ODD_OUT) \
    do { \
        const uint _ptc_pl = PACKETS_TRELLIS_PLANES(KIND_VAR); \
        const float _ptc_off = float(8388608 + PACKETS_DETAIL_AXIS((KIND_VAR), SEISMIC_AXIS_CODES_OFFSET)); \
        uint _ptc_q0 = 0u, _ptc_q1 = 0u; \
        for (uint _ptc_qi = 0u; _ptc_qi < 2u; ++_ptc_qi) { \
            uint _ptc_q; \
            PACKETS_DETAIL_TRELLIS_QUAD_INLINE(_ptc_pl, (PKT_VAR).low, (PKT_VAR).trellis_carry, 2u * (STEP_VAR) + _ptc_qi, _ptc_q); \
            if (_ptc_qi == 0u) _ptc_q0 = _ptc_q; else _ptc_q1 = _ptc_q; \
        } \
        const vec4 _ptc_lo = uintBitsToFloat(((uvec4(_ptc_q0) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu) | 0x4b000000u) - _ptc_off; \
        const vec4 _ptc_hi = uintBitsToFloat(((uvec4(_ptc_q1) >> uvec4(0u, 8u, 16u, 24u)) & 0xffu) | 0x4b000000u) - _ptc_off; \
        (EVEN_OUT) = vec4(_ptc_lo.x, _ptc_lo.z, _ptc_hi.x, _ptc_hi.z); \
        (ODD_OUT) = vec4(_ptc_lo.y, _ptc_lo.w, _ptc_hi.y, _ptc_hi.w); \
        PACKETS_DETAIL_TRELLIS_RES_INLINE((KIND_VAR), (PKT_VAR), (STEP_VAR), (EVEN_OUT), (ODD_OUT)); \
    } while (false)
#endif

// ---------------------------------------------------------------------------
// Coefficients. Direct: a scale (and a bias) per GROUP values, stored per
// storage group as its scales, then its biases. Hierarchical: per GROUP
// values a LOCAL_BITS-bit scale code (and a minimum code after it),
// interpreted by LOCAL, under a factor (and a minimum factor) per
// FACTOR_GROUP values: scale = factor 2^EXPONENT L(scale code) and bias =
// BIAS_SIGN minimum factor 2^EXPONENT L(minimum code). Scales carry the
// codes' exponent (`CODES_EXPONENT`), an exact fold
// (`registry::ScaleEncoding::scales_exactly`).

// Bytes of one scale of encoding `scale` (`SEISMIC_SCALE_*`).
uint packets_detail_scale_bytes(const int scale) {
    return scale == SEISMIC_SCALE_F32 ? 4u : scale == SEISMIC_SCALE_F16 || scale == SEISMIC_SCALE_BF16 ? 2u : 1u;
}

// E8M0: 2^(e - 127) (e = 0 is the F32 subnormal 2^-127); 0xff is NaN.
float packets_detail_e8m0(uint e) {
    return uintBitsToFloat(e == 0u ? 0x00400000u : e == 255u ? 0x7fc00000u : e << 23);
}

// UE4M3 (sign bit ignored; 0x7f is NaN): (1 + m/8) 2^(e - 7), or m 2^-9 when
// e = 0.
float packets_detail_ue4m3(uint raw) {
    raw &= 0x7fu;
    const uint e = raw >> 3, m = raw & 7u;
    const float normal = uintBitsToFloat(((e + 120u) << 23) | (m << 20));
    return raw == 0x7fu ? uintBitsToFloat(0x7fc00000u) : e == 0u ? float(m) * 0.001953125 : normal;
}

// The value of a scale of encoding `scale` stored as the low bytes of `raw`.
float packets_detail_scale_value(const int scale, uint raw) {
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_COEFF_SCALE, SEISMIC_SCALE_F32)
    if (scale == SEISMIC_SCALE_F32)
        return uintBitsToFloat(raw);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_COEFF_SCALE, SEISMIC_SCALE_F16)
    if (scale == SEISMIC_SCALE_F16)
        return seismic_f16_to_f32(uint16_t(raw));
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_COEFF_SCALE, SEISMIC_SCALE_BF16)
    if (scale == SEISMIC_SCALE_BF16)
        return uintBitsToFloat(raw << 16);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_COEFF_SCALE, SEISMIC_SCALE_E8M0)
    if (scale == SEISMIC_SCALE_E8M0)
        return packets_detail_e8m0(raw & 0xffu);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_COEFF_SCALE, SEISMIC_SCALE_UE4M3)
    if (scale == SEISMIC_SCALE_UE4M3)
        return packets_detail_ue4m3(raw & 0xffu);
#endif
    return 0.0;
}

// The scale of encoding `scale` at `at`, and the two adjacent ones there,
// each read as one load.
float packets_detail_scale_at(const int scale, uint64_t at) {
    const uint bytes = packets_detail_scale_bytes(scale);
    return packets_detail_scale_value(scale,
        bytes == 4u ? element_u32_at(at) : bytes == 2u ? element_u16_at(at) : element_u8_at(at));
}

vec2 packets_detail_scale_pair_at(const int scale, uint64_t at) {
    const uint bytes = packets_detail_scale_bytes(scale);
    if (bytes == 4u) {
        const uvec2 two = element_uvec2_at(at);
        return vec2(packets_detail_scale_value(scale, two.x), packets_detail_scale_value(scale, two.y));
    }
    const uint two = bytes == 2u ? element_u32_at(at) : element_u16_at(at);
    return vec2(packets_detail_scale_value(scale, two), packets_detail_scale_value(scale, two >> (8u * bytes)));
}

// Whether slot axes `AXES` have a signed bias (`SEISMIC_BIAS_KIND_SIGNED`),
// ±2^(EXPONENT + SIGNED_BIAS_EXPONENT) times its group's factor and scale
// code, signed by the local code's top bit.
#define PACKETS_DETAIL_SIGNED_BIAS(AXES) (AXES(SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS \
    && AXES(SEISMIC_AXIS_COEFF_BIAS) == SEISMIC_BIAS_KIND_SIGNED)

// A `bits`-bit local coefficient code's value: unsigned, two's complement,
// offset, or odd (2 (c - K) + 1, K the offset). A scale code is
// LOCAL_SCALE_BITS bits (under a signed bias, the local code's low bits).
float packets_detail_local_value(const int kind, uint code, uint bits) {
    const int local = PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_LOCAL);
    if (local == SEISMIC_CODES_TWOS)
        return float(int(code << (32u - bits)) >> (32u - bits));
    if (local == SEISMIC_CODES_OFFSET)
        return float(int(code) - PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_LOCAL_OFFSET));
    if (local == SEISMIC_CODES_ODD)
        return float(2u * code + 1u) - float(2 * PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_LOCAL_OFFSET));
    return float(code);
}

// Packet `p`'s coefficients into `packet`. A local field is addressed by `p`
// itself, never as its group and offset added back together: NVIDIA's
// aarch64 compiler (GB10, driver 580) traps in pipeline creation folding such
// an add of a value's own split bit fields (`(p & ~7) + (p & 7)`, as an
// address or a value) in the GEMV, while `p` itself, or the fields joined
// with `|`, compile.
// Exact 2^e for a compile-time representation exponent e in [-126, 127]
// (avoids `OpExtInst Ldexp` across Vulkan drivers).
#define PACKETS_DETAIL_POW2(E) uintBitsToFloat(uint(127 + (E)) << 23u)

void packets_detail_coefficients(const int kind, uint64_t row, packets_rows16 geometry, uint p, inout packets_packet packet) {
    const int coeff = PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF), scale = PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_SCALE);
    // A minimum: a direct group's stored bias, or a hierarchical group's
    // second local code under a minimum factor.
    const bool minimum = PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_BIAS) == SEISMIC_BIAS_KIND_MINIMUM;
    const uint bytes = packets_detail_scale_bytes(scale), groups = packets_groups(kind);
    const int code_exponent = PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_EXPONENT);
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_COEFF, SEISMIC_COEFF_DIRECT)
    if (coeff == SEISMIC_COEFF_DIRECT) {
        // Packet p's first group, without a product that could wrap (which
        // keeps a compiler from folding it).
        const uint group = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_GROUP));
        const uint first = group < 32u ? p * (32u / group) : p / (group / 32u);
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_SCALES)
        if (groups == 2u && !minimum) {
            // The packet's two scales are adjacent: one load.
            const vec2 stored = packets_detail_scale_pair_at(scale, row + geometry.supers + uint64_t(first * bytes));
            const vec2 scales = code_exponent != 0 ? stored * PACKETS_DETAIL_POW2(code_exponent) : stored;
            packet.scale0 = scales.x;
            packet.scale1 = scales.y;
            return;
        }
#endif
        [[unroll]] for (uint g = 0u; g < 2u; ++g) {
            if (g < groups) {
                // A group's scale, then its bias (a storage group is one
                // coefficient group).
                const uint64_t at = row + geometry.supers + uint64_t(first + g) * (minimum ? 2u * bytes : bytes);
                const float stored = packets_detail_scale_at(scale, at);
                packets_detail_set_group(packet, g, code_exponent != 0 ? stored * PACKETS_DETAIL_POW2(code_exponent) : stored, minimum,
                    minimum ? packets_detail_scale_at(scale, at + uint64_t(bytes)) : 0.0);
            }
        }
        return;
    }
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_COEFF, SEISMIC_COEFF_HIER)
    if (coeff == SEISMIC_COEFF_HIER) {
        const uint per = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_FACTOR_GROUP)) / 32u; // packets a factor
        const uint64_t factors = row + geometry.supers
            + uint64_t(minimum ? 2u * bytes : bytes) * uint64_t(p / per);
        const int exponent = PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_EXPONENT);
        // The scale factor and the minimum factor after it, one load.
        const vec2 stored = minimum ? packets_detail_scale_pair_at(scale, factors) : vec2(packets_detail_scale_at(scale, factors), 0.0);
        const float factor = exponent + code_exponent != 0 ? stored.x * PACKETS_DETAIL_POW2(exponent + code_exponent) : stored.x;
        const float minimum_factor = minimum ? float(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_BIAS_SIGN))
            * (exponent != 0 ? stored.y * PACKETS_DETAIL_POW2(exponent) : stored.y) : 0.0;
        // The packet's local field: per group a local code, then its minimum
        // code, LOCAL_BITS each; a local code's low LOCAL_SCALE_BITS bits are
        // its scale code.
        const uint bits = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_LOCAL_BITS));
        const uint width = bits * (minimum ? 2u : 1u), mask = (1u << bits) - 1u;
        const uint scale_bits = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_LOCAL_SCALE_BITS));
        const uint scale_mask = (1u << scale_bits) - 1u;
        uint field = 0u;
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
        if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_CARRIED) != 0) {
            // Carried in the entries: bit j of a group's code is its entry j's
            // carried bit (a packet's four entries, 4 / groups a group).
            const uint carried = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_CARRIED));
            [[unroll]] for (uint g = 0u; g < 2u; ++g) {
                if (g < groups) {
                    [[unroll]] for (uint j = 0u; j < 4u; ++j) {
                        if (j < bits)
                            field |= ((PACKETS_DETAIL_GRID_WHOLE_ENTRY(kind, packet, g * (4u / groups) + j) >> carried) & 1u)
                                << (g * width + j);
                    }
                }
            }
        } else
#endif
        {
            // Each `rows16` plane starts on a 16-byte boundary and is padded
            // to a 16-byte multiple (`registry.rs`), so every field bit lies
            // inside 4-byte aligned words of the scales plane: one aligned
            // u32 load for power-of-two widths (4, 8, 16) and 75% of 12-bit
            // fields, two only when a non-power-of-two field crosses a 32-bit
            // word boundary.
            const uint field_bits = width * groups;
            const uint bit = p * field_bits;
            const uint word_shift = bit & 31u;
            const uint64_t word_at = row + geometry.scales + uint64_t((bit >> 5) * 4u);
            field = element_u32_at(word_at) >> word_shift;
            if ((field_bits & (field_bits - 1u)) != 0u && word_shift + field_bits > 32u)
                field |= element_u32_at(word_at + 4ul) << (32u - word_shift);
        }
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_SIGNED_BIAS)
        if (PACKETS_DETAIL_OF(kind, PACKETS_DETAIL_SIGNED_BIAS)) {
            // A signed bias: the code's bit past its scale code the sign of
            // the bias, the stored factor times
            // 2^(EXPONENT + SIGNED_BIAS_EXPONENT) times the scale's code.
            const int signed_exponent = exponent + PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_SIGNED_BIAS_EXPONENT);
            [[unroll]] for (uint g = 0u; g < 2u; ++g) {
                if (g < groups) {
                    const uint code = (field >> (g * width)) & mask;
                    const float local = packets_detail_local_value(kind, code & scale_mask, scale_bits);
                    const float group_scale = factor * local;
                    const float term = (stored.x * local) * PACKETS_DETAIL_POW2(signed_exponent);
                    packets_detail_set_group(packet, g, group_scale, true, (code >> scale_bits) != 0u ? -term : term);
                }
            }
            return;
        }
#endif
        [[unroll]] for (uint g = 0u; g < 2u; ++g) {
            if (g < groups) {
                packets_detail_set_group(packet, g, factor * packets_detail_local_value(kind, (field >> (g * width)) & scale_mask, scale_bits),
                    minimum, minimum ? minimum_factor * packets_detail_local_value(kind, (field >> (g * width + bits)) & mask, bits) : 0.0);
            }
        }
    }
#endif
}

#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
#if PACKETS_DETAIL_ANY_PACKED
// Plane-width-specialized Trellis loads (shared by Bank 0 and Bank 1).
#if PACKETS_ANY_TRELLIS_PLANES_1
#define PACKETS_DETAIL_TRELLIS_LD_1(PL, ADDR, DST, MASK) else if ((PL) == 1u) { (DST).x = element_u32_at(ADDR) & (MASK); }
#else
#define PACKETS_DETAIL_TRELLIS_LD_1(PL, ADDR, DST, MASK)
#endif
#if PACKETS_ANY_TRELLIS_PLANES_2
#define PACKETS_DETAIL_TRELLIS_LD_2(PL, ADDR, DST, MASK) else if ((PL) == 2u) { (DST).xy = element_uvec2_at(ADDR) & (MASK); }
#else
#define PACKETS_DETAIL_TRELLIS_LD_2(PL, ADDR, DST, MASK)
#endif
#if PACKETS_ANY_TRELLIS_PLANES_3
#define PACKETS_DETAIL_TRELLIS_LD_3(PL, ADDR, DST, MASK) else if ((PL) == 3u) { (DST).x = element_u32_at(ADDR) & (MASK); (DST).y = element_u32_at((ADDR) + 4ul) & (MASK); (DST).z = element_u32_at((ADDR) + 8ul) & (MASK); }
#else
#define PACKETS_DETAIL_TRELLIS_LD_3(PL, ADDR, DST, MASK)
#endif
#if PACKETS_ANY_TRELLIS_PLANES_4
#define PACKETS_DETAIL_TRELLIS_LD_4(PL, ADDR, DST, MASK) else if ((PL) == 4u) { (DST) = element_uvec4_at(ADDR) & (MASK); }
#else
#define PACKETS_DETAIL_TRELLIS_LD_4(PL, ADDR, DST, MASK)
#endif

#if PACKETS_ANY_TRELLIS_RESIDUAL
#if !defined(PACKETS_CONFIG_TRELLIS_COARSE) && PACKETS_ANY_TRELLIS_DUAL_BANK
#define PACKETS_DETAIL_TRELLIS_RES_LOAD_DUAL(RB_VAR, ROW_VAR, GEOM_VAR, P_VAR, IB0_VAR, IB_STRIDE_VAR, SKIP_C_VAR, PKT_OUT) \
        else if ((RB_VAR) > 4u) { \
            const uint _pltd_q = (RB_VAR) - 4u; \
            const uint64_t _pltd_hi = (ROW_VAR) + (GEOM_VAR).high + uint64_t(4u * _pltd_q) * (P_VAR); \
            if (false) {} \
            PACKETS_DETAIL_TRELLIS_LD_1(_pltd_q, _pltd_hi, (PKT_OUT).trellis_res, 0xffffffffu) \
            PACKETS_DETAIL_TRELLIS_LD_2(_pltd_q, _pltd_hi, (PKT_OUT).trellis_res, 0xffffffffu) \
            PACKETS_DETAIL_TRELLIS_LD_3(_pltd_q, _pltd_hi, (PKT_OUT).trellis_res, 0xffffffffu) \
            PACKETS_DETAIL_TRELLIS_LD_4(_pltd_q, _pltd_hi, (PKT_OUT).trellis_res, 0xffffffffu) \
            if (((P_VAR) & 7u) == 0u) { \
                const uint _pltd_ib1 = (10u * _pltd_q + 7u) / 8u; \
                const uint64_t _pltd_ia = (ROW_VAR) + (GEOM_VAR).scales + uint64_t(((P_VAR) >> 3u) * (IB_STRIDE_VAR) + (IB0_VAR)); \
                uint _pltd_lo32 = 0u, _pltd_hi32 = 0u; \
                for (uint _pltd_i = 0u; _pltd_i < _pltd_ib1; ++_pltd_i) { \
                    const uint _pltd_bv = element_u8_at(_pltd_ia + uint64_t(_pltd_i)); \
                    if (_pltd_i < 4u) _pltd_lo32 |= _pltd_bv << (8u * _pltd_i); \
                    else _pltd_hi32 = _pltd_bv; \
                } \
                (PKT_OUT).trellis_res_carry = uvec4( \
                    _pltd_lo32 & 0x3ffu, \
                    (_pltd_lo32 >> 10u) & 0x3ffu, \
                    (_pltd_lo32 >> 20u) & 0x3ffu, \
                    ((_pltd_lo32 >> 30u) | (_pltd_hi32 << 2u)) & 0x3ffu); \
            } else if (!(SKIP_C_VAR)) { \
                const uint64_t _pltd_prev = _pltd_hi - uint64_t(4u * _pltd_q); \
                if (false) {} \
                PACKETS_DETAIL_TRELLIS_LD_1(_pltd_q, _pltd_prev, (PKT_OUT).trellis_res_carry, 0x3ffu) \
                PACKETS_DETAIL_TRELLIS_LD_2(_pltd_q, _pltd_prev, (PKT_OUT).trellis_res_carry, 0x3ffu) \
                PACKETS_DETAIL_TRELLIS_LD_3(_pltd_q, _pltd_prev, (PKT_OUT).trellis_res_carry, 0x3ffu) \
                PACKETS_DETAIL_TRELLIS_LD_4(_pltd_q, _pltd_prev, (PKT_OUT).trellis_res_carry, 0x3ffu) \
            } \
        }
#define PACKETS_DETAIL_TRELLIS_ZERO_RES_CARRY(PKT_OUT) (PKT_OUT).trellis_res_carry = uvec4(0u);
#else
#define PACKETS_DETAIL_TRELLIS_RES_LOAD_DUAL(RB_VAR, ROW_VAR, GEOM_VAR, P_VAR, IB0_VAR, IB_STRIDE_VAR, SKIP_C_VAR, PKT_OUT)
#define PACKETS_DETAIL_TRELLIS_ZERO_RES_CARRY(PKT_OUT)
#endif
#if !defined(PACKETS_CONFIG_TRELLIS_COARSE) && PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 2)
#define PACKETS_DETAIL_TRELLIS_RES_LOAD_2B(RB_VAR, ROW_VAR, GEOM_VAR, P_VAR, PKT_OUT) \
        else if ((RB_VAR) == 2u) { (PKT_OUT).trellis_res.xy = element_uvec2_at((ROW_VAR) + (GEOM_VAR).high + 8ul * (P_VAR)); }
#else
#define PACKETS_DETAIL_TRELLIS_RES_LOAD_2B(RB_VAR, ROW_VAR, GEOM_VAR, P_VAR, PKT_OUT)
#endif
#if !defined(PACKETS_CONFIG_TRELLIS_COARSE) && PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 4)
#define PACKETS_DETAIL_TRELLIS_RES_LOAD_4B(RB_VAR, ROW_VAR, GEOM_VAR, P_VAR, PKT_OUT) \
        else if ((RB_VAR) == 4u) { (PKT_OUT).trellis_res = element_uvec4_at((ROW_VAR) + (GEOM_VAR).high + 16ul * (P_VAR)); }
#else
#define PACKETS_DETAIL_TRELLIS_RES_LOAD_4B(RB_VAR, ROW_VAR, GEOM_VAR, P_VAR, PKT_OUT)
#endif
#if defined(PACKETS_CONFIG_TRELLIS_COARSE)
#define PACKETS_DETAIL_TRELLIS_REL_SCALE(RB_VAR, TWO_VAR) 0.0
#else
#define PACKETS_DETAIL_TRELLIS_REL_SCALE(RB_VAR, TWO_VAR) \
    (packets_detail_ue4m3((TWO_VAR) >> 8u) * ((RB_VAR) > 4u ? (1.0 / float(64u << ((RB_VAR) - 4u))) : 0.0625))
#endif
#define PACKETS_DETAIL_TRELLIS_LOAD_TAIL(KIND_VAR, ROW_VAR, GEOM_VAR, P_VAR, IB0_VAR, IB_STRIDE_VAR, SKIP_C_VAR, SKIP_SCALE_VAR, PKT_OUT) \
    do { \
        const uint _pltt_rb = uint(PACKETS_DETAIL_AXIS((KIND_VAR), SEISMIC_AXIS_CODE_HIGH_BITS)); \
        (PKT_OUT).trellis_res = uvec4(0u); \
        PACKETS_DETAIL_TRELLIS_ZERO_RES_CARRY(PKT_OUT) \
        (PKT_OUT).trellis_rel_scale = 0.0; \
        if (false) {} \
        PACKETS_DETAIL_TRELLIS_RES_LOAD_DUAL(_pltt_rb, ROW_VAR, GEOM_VAR, P_VAR, IB0_VAR, IB_STRIDE_VAR, SKIP_C_VAR, PKT_OUT) \
        PACKETS_DETAIL_TRELLIS_RES_LOAD_2B(_pltt_rb, ROW_VAR, GEOM_VAR, P_VAR, PKT_OUT) \
        PACKETS_DETAIL_TRELLIS_RES_LOAD_4B(_pltt_rb, ROW_VAR, GEOM_VAR, P_VAR, PKT_OUT) \
        if (!(SKIP_SCALE_VAR)) { \
            if (_pltt_rb != 0u) { \
                const uint _pltt_two = element_u16_at((ROW_VAR) + (GEOM_VAR).supers + 2ul * ((P_VAR) >> 3u)); \
                (PKT_OUT).scale0 = packets_detail_ue4m3(_pltt_two & 0xffu); \
                (PKT_OUT).trellis_rel_scale = PACKETS_DETAIL_TRELLIS_REL_SCALE(_pltt_rb, _pltt_two); \
            } else { \
                packets_detail_coefficients((KIND_VAR), (ROW_VAR), (GEOM_VAR), (P_VAR), (PKT_OUT)); \
            } \
        } \
    } while (false)
#else
#define PACKETS_DETAIL_TRELLIS_LOAD_TAIL(KIND_VAR, ROW_VAR, GEOM_VAR, P_VAR, IB0_VAR, IB_STRIDE_VAR, SKIP_C_VAR, SKIP_SCALE_VAR, PKT_OUT) \
    do { \
        if (!(SKIP_SCALE_VAR)) { \
            packets_detail_coefficients((KIND_VAR), (ROW_VAR), (GEOM_VAR), (P_VAR), (PKT_OUT)); \
        } \
    } while (false)
#endif

// Entry-inlined Trellis packet load (zero `OpFunctionCall` and zero 100-byte
// by-value `packets_packet` return copy under `inline_calls = false`).
#define PACKETS_LOAD_TRELLIS_INLINE(KIND_VAR, ROW_EXPR, GEOM_EXPR, P_EXPR, SKIP_CARRY_EXPR, SKIP_SCALE_EXPR, PKT_OUT) \
    do { \
        const int _plt_kind = (KIND_VAR); \
        const uint64_t _plt_row = (ROW_EXPR); \
        const packets_rows16 _plt_geom = (GEOM_EXPR); \
        const uint _plt_p = (P_EXPR); \
        const bool _plt_skip_c = (SKIP_CARRY_EXPR), _plt_skip_s = (SKIP_SCALE_EXPR); \
        (PKT_OUT).low = uvec4(0u); \
        (PKT_OUT).trellis_carry = uvec4(0u); \
        (PKT_OUT).scale0 = 0.0; \
        const uint _plt_pl = uint(PACKETS_DETAIL_AXIS(_plt_kind, SEISMIC_AXIS_CODE_LOW_BITS)); \
        const uint _plt_rb = uint(PACKETS_DETAIL_AXIS(_plt_kind, SEISMIC_AXIS_CODE_HIGH_BITS)); \
        const uint _plt_ib0 = (10u * _plt_pl + 7u) / 8u; \
        const uint _plt_ib1 = _plt_rb > 4u ? ((10u * (_plt_rb - 4u) + 7u) / 8u) : 0u; \
        const uint _plt_ib_stride = _plt_ib0 + _plt_ib1; \
        const uint64_t _plt_codes = _plt_row + _plt_geom.codes + uint64_t(4u * _plt_pl) * _plt_p; \
        if (false) {} \
        PACKETS_DETAIL_TRELLIS_LD_1(_plt_pl, _plt_codes, (PKT_OUT).low, 0xffffffffu) \
        PACKETS_DETAIL_TRELLIS_LD_2(_plt_pl, _plt_codes, (PKT_OUT).low, 0xffffffffu) \
        PACKETS_DETAIL_TRELLIS_LD_3(_plt_pl, _plt_codes, (PKT_OUT).low, 0xffffffffu) \
        PACKETS_DETAIL_TRELLIS_LD_4(_plt_pl, _plt_codes, (PKT_OUT).low, 0xffffffffu) \
        if ((_plt_p & 7u) == 0u) { \
            const uint64_t _plt_ia = _plt_row + _plt_geom.scales + uint64_t((_plt_p >> 3u) * _plt_ib_stride); \
            uint _plt_lo32 = 0u, _plt_hi32 = 0u; \
            for (uint _plt_i = 0u; _plt_i < _plt_ib0; ++_plt_i) { \
                const uint _plt_bv = element_u8_at(_plt_ia + uint64_t(_plt_i)); \
                if (_plt_i < 4u) _plt_lo32 |= _plt_bv << (8u * _plt_i); \
                else _plt_hi32 = _plt_bv; \
            } \
            (PKT_OUT).trellis_carry = uvec4( \
                _plt_lo32 & 0x3ffu, \
                (_plt_lo32 >> 10u) & 0x3ffu, \
                (_plt_lo32 >> 20u) & 0x3ffu, \
                ((_plt_lo32 >> 30u) | (_plt_hi32 << 2u)) & 0x3ffu); \
        } else if (!_plt_skip_c) { \
            const uint64_t _plt_prev = _plt_codes - uint64_t(4u * _plt_pl); \
            if (false) {} \
            PACKETS_DETAIL_TRELLIS_LD_1(_plt_pl, _plt_prev, (PKT_OUT).trellis_carry, 0x3ffu) \
            PACKETS_DETAIL_TRELLIS_LD_2(_plt_pl, _plt_prev, (PKT_OUT).trellis_carry, 0x3ffu) \
            PACKETS_DETAIL_TRELLIS_LD_3(_plt_pl, _plt_prev, (PKT_OUT).trellis_carry, 0x3ffu) \
            PACKETS_DETAIL_TRELLIS_LD_4(_plt_pl, _plt_prev, (PKT_OUT).trellis_carry, 0x3ffu) \
        } \
        PACKETS_DETAIL_TRELLIS_LOAD_TAIL(_plt_kind, _plt_row, _plt_geom, _plt_p, _plt_ib0, _plt_ib_stride, _plt_skip_c, _plt_skip_s, PKT_OUT); \
    } while (false)
#endif

// Trellis packet load; GEMV lane groups pass `skip_prev_carry = true` when
// lane `sub - 1` supplies `trellis_carry` via `subgroupShuffleUp` and
// `skip_scale = true` when lane `sub & ~7u` broadcasts superblock scales via
// `seismic_shuffle` in the entry macro (eliminating redundant global `prev`
// packet and superblock scale loads for 7 of 8 packets).
packets_packet packets_load_trellis(const int kind, uint64_t row, packets_rows16 geometry, uint p,
    const bool skip_prev_carry, const bool skip_scale) {
    packets_packet packet;
#if PACKETS_DETAIL_ANY_PACKED
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_SECOND_WORD)
    packet.second = uvec4(0u);
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_HIGH_PLANE)
    packet.high = uvec2(0u);
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_SCALES)
    packet.scale1 = 0.0;
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_STORED_BIAS)
    packet.bias0 = 0.0;
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_BIASES)
    packet.bias1 = 0.0;
#endif
#endif
#if PACKETS_DETAIL_ANY_DENSE
    packet.values = 0ul;
    packet.valid = 0u;
    packet.aligned = 0u;
#endif
#if PACKETS_DETAIL_ANY_PACKED
    PACKETS_LOAD_TRELLIS_INLINE(kind, row, geometry, p, skip_prev_carry, skip_scale, packet);
#endif
    return packet;
}
#endif

// Packet `p` of the row at `row`; `k` is the row length (dense packets may be
// partial; packed kinds ignore it).
packets_packet packets_load(const int kind, uint64_t row, packets_rows16 geometry, uint p, uint k) {
#if PACKETS_DETAIL_ANY_PACKED && PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_TRELLIS)
        return packets_load_trellis(kind, row, geometry, p, false, false);
#endif
    packets_packet packet;
#if PACKETS_DETAIL_ANY_PACKED
    packet.low = uvec4(0u);
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_SECOND_WORD)
    packet.second = uvec4(0u);
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_HIGH_PLANE)
    packet.high = uvec2(0u);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
    packet.trellis_carry = uvec4(0u);
#if PACKETS_ANY_TRELLIS_RESIDUAL
    packet.trellis_res = uvec4(0u);
#if PACKETS_ANY_TRELLIS_DUAL_BANK && !defined(PACKETS_CONFIG_TRELLIS_COARSE)
    packet.trellis_res_carry = uvec4(0u);
#endif
    packet.trellis_rel_scale = 0.0;
#endif
#endif
    packet.scale0 = 0.0;
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_SCALES)
    packet.scale1 = 0.0;
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_STORED_BIAS)
    packet.bias0 = 0.0;
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_TWO_BIASES)
    packet.bias1 = 0.0;
#endif
#endif
#if PACKETS_DETAIL_ANY_DENSE
    packet.values = 0ul;
    packet.valid = 0u;
    packet.aligned = 0u;
#endif
#if !PACKETS_DETAIL_ANY_PACKED && !PACKETS_DETAIL_ANY_DENSE
    packet.unused = 0u;
#endif
#if PACKETS_DETAIL_ANY_DENSE
    if (packets_detail_dense(kind)) {
        packet.values = row + geometry.codes + uint64_t(p) * 32ul * ELEMENT_BYTES(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_DTYPE));
        packet.valid = min(32u, k - 32u * p);
        // A row past the first lands off 16-byte alignment whenever its
        // byte stride isn't itself a multiple of 16 (a dense row's stride
        // is only ever a multiple of its element size, K = 33 F32 gives a
        // 132-byte stride: row 0 at the tensor's aligned base, row 1 at
        // base + 132, 4-aligned, not 16). Computed once a packet, not per
        // decode step, and as a mask, never a 64-bit modulo.
        packet.aligned = (packet.values & 15ul) == 0ul ? 1u : 0u;
        return packet;
    }
#endif
#if PACKETS_DETAIL_ANY_PACKED
    const uint low = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS));
    const uint high = uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS));
    // The packet's codes: 32 codes or 4 grid entries of `low` bits.
    const bool grid = PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_GRID;
    const uint64_t codes = row + geometry.codes + uint64_t((grid ? 4u : 32u) * low / 8u) * p;
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 1)
    if (low == 1u)
        packet.low.x = element_u32_at(codes);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 2)
    if (low == 2u)
        packet.low.xy = element_uvec2_at(codes);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 16)
    if (low == 16u)
        packet.low = uvec4(element_uvec2_at(codes), 0u, 0u);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 24)
    if (low == 24u)
        packet.low = uvec4(element_u32_at(codes), element_u32_at(codes + 4ul), element_u32_at(codes + 8ul), 0u);
#endif
    // Grid entries of 8-bit whole bytes are one word a packet, never an
    // 8-bit plane's codes; the rest of grid entries is HIGH bits each, 4 HIGH
    // bits a packet, never a high plane's codes.
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_BYTE)
    if (grid && low == 8u)
        packet.low.x = element_u32_at(codes);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 4) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 8)
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_BYTE)
    if (low == 4u || (low == 8u && !grid))
#else
    if (low == 4u || low == 8u)
#endif
        packet.low = element_uvec4_at(codes);
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_SECOND_WORD)
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_BYTE)
    if (low == 8u && !grid)
#else
    if (low == 8u)
#endif
        packet.second = element_uvec4_at(codes + 16ul);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 1)
    if (high == 1u)
        packet.high.x = element_u32_at(row + geometry.high + 4ul * p);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 2)
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_REST)
    if (high == 2u && !grid)
#else
    if (high == 2u)
#endif
        packet.high = element_uvec2_at(row + geometry.high + 8ul * p);
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_REST)
    if (grid && high == 2u)
        packet.high.x = element_u8_at(row + geometry.high + uint64_t(p));
    if (grid && high == 4u)
        packet.high.x = element_u16_at(row + geometry.high + 2ul * p);
#endif
    packets_detail_coefficients(kind, row, geometry, p, packet);
#endif
    return packet;
}

// Fast entry-inlined 8-element load for 16-byte-aligned dense weight rows
// (e.g. `F32` router weights in `projection_ordered_gemv`), bypassing
// `packets_load` + `packets_exact_values` function calls under `inline_calls = false`.
#if PACKETS_DETAIL_ANY_DENSE
#define PACKETS_LOAD_DENSE_INLINE(KIND_VAR, ROW_BASE_EXPR, GEOM_EXPR, ABS_P_EXPR, K_EXPR, PKT_OUT) \
    do { \
        const int _pld_dt = PACKETS_DETAIL_AXIS((KIND_VAR), SEISMIC_AXIS_DTYPE); \
        const uint _pld_p = (ABS_P_EXPR); \
        (PKT_OUT).values = (ROW_BASE_EXPR) + (GEOM_EXPR).codes + uint64_t(_pld_p) * 32ul * ELEMENT_BYTES(_pld_dt); \
        (PKT_OUT).valid = min(32u, (K_EXPR) - 32u * _pld_p); \
        (PKT_OUT).aligned = ((PKT_OUT).values & 15ul) == 0ul ? 1u : 0u; \
    } while (false)

#define PACKETS_DENSE_CODES_INLINE(KIND_VAR, PKT_VAR, STEP_EXPR, EVEN_OUT, ODD_OUT) \
    do { \
        const int _pdc_dt = PACKETS_DETAIL_AXIS((KIND_VAR), SEISMIC_AXIS_DTYPE); \
        const uint _pdc_first = 8u * (STEP_EXPR); \
        if (_pdc_first + 8u <= (PKT_VAR).valid && (PKT_VAR).aligned != 0u) { \
            if (_pdc_dt == ELEMENT_F32) { \
                const vec4 _pdc_v0 = uintBitsToFloat(element_uvec4_at((PKT_VAR).values + uint64_t(_pdc_first) * 4ul)); \
                const vec4 _pdc_v1 = uintBitsToFloat(element_uvec4_at((PKT_VAR).values + uint64_t(_pdc_first + 4u) * 4ul)); \
                (EVEN_OUT) = vec4(_pdc_v0.x, _pdc_v0.z, _pdc_v1.x, _pdc_v1.z); \
                (ODD_OUT) = vec4(_pdc_v0.y, _pdc_v0.w, _pdc_v1.y, _pdc_v1.w); \
            } else { \
                const uvec4 _pdc_raw = element_uvec4_at((PKT_VAR).values + uint64_t(_pdc_first) * 2ul); \
                if (_pdc_dt == ELEMENT_BF16) { \
                    (EVEN_OUT) = uintBitsToFloat(_pdc_raw << 16u); \
                    (ODD_OUT) = uintBitsToFloat(_pdc_raw & 0xffff0000u); \
                } else { \
                    const vec2 _pdc_a = seismic_unpack_f16x2(_pdc_raw.x), _pdc_b = seismic_unpack_f16x2(_pdc_raw.y); \
                    const vec2 _pdc_c = seismic_unpack_f16x2(_pdc_raw.z), _pdc_d = seismic_unpack_f16x2(_pdc_raw.w); \
                    (EVEN_OUT) = vec4(_pdc_a.x, _pdc_b.x, _pdc_c.x, _pdc_d.x); \
                    (ODD_OUT) = vec4(_pdc_a.y, _pdc_b.y, _pdc_c.y, _pdc_d.y); \
                } \
            } \
        } else { \
            (EVEN_OUT) = vec4( \
                packets_detail_dense_element((KIND_VAR), (PKT_VAR), _pdc_first + 0u), \
                packets_detail_dense_element((KIND_VAR), (PKT_VAR), _pdc_first + 2u), \
                packets_detail_dense_element((KIND_VAR), (PKT_VAR), _pdc_first + 4u), \
                packets_detail_dense_element((KIND_VAR), (PKT_VAR), _pdc_first + 6u)); \
            (ODD_OUT) = vec4( \
                packets_detail_dense_element((KIND_VAR), (PKT_VAR), _pdc_first + 1u), \
                packets_detail_dense_element((KIND_VAR), (PKT_VAR), _pdc_first + 3u), \
                packets_detail_dense_element((KIND_VAR), (PKT_VAR), _pdc_first + 5u), \
                packets_detail_dense_element((KIND_VAR), (PKT_VAR), _pdc_first + 7u)); \
        } \
    } while (false)

// Zero-call contiguous 8-element dense load directly into `(W0..W7)` for
// `projection_ordered_gemv` (`f32`/`bf16`/`f16`, zero `OpFunctionCall`s and
// zero `packets_packet` struct overhead under `inline_calls = false`).
#define PACKETS_DENSE_LOAD8_CONTIGUOUS(KIND_VAR, ROW_EXPR, GEOM_EXPR, COL_EXPR, K_EXPR, \
    W0, W1, W2, W3, W4, W5, W6, W7) \
    do { \
        const uint _pdl_col = (COL_EXPR), _pdl_k = (K_EXPR); \
        const int _pdl_dt = PACKETS_DETAIL_AXIS((KIND_VAR), SEISMIC_AXIS_DTYPE); \
        const uint64_t _pdl_base = (ROW_EXPR) + (GEOM_EXPR).codes; \
        const uint64_t _pdl_addr = _pdl_base + uint64_t(_pdl_col) * uint64_t(ELEMENT_BYTES(_pdl_dt)); \
        if (_pdl_col + 8u <= _pdl_k && (_pdl_addr & 15ul) == 0ul) { \
            if (_pdl_dt == ELEMENT_F32) { \
                const vec4 _pdl_a = element_vec4_at(_pdl_addr); \
                const vec4 _pdl_b = element_vec4_at(_pdl_addr + 16ul); \
                (W0) = _pdl_a.x; (W1) = _pdl_a.y; (W2) = _pdl_a.z; (W3) = _pdl_a.w; \
                (W4) = _pdl_b.x; (W5) = _pdl_b.y; (W6) = _pdl_b.z; (W7) = _pdl_b.w; \
            } else if (_pdl_dt == ELEMENT_BF16) { \
                const uvec4 _pdl_u = element_uvec4_at(_pdl_addr); \
                const vec4 _pdl_e = uintBitsToFloat(_pdl_u << 16u); \
                const vec4 _pdl_o = uintBitsToFloat(_pdl_u & 0xffff0000u); \
                (W0) = _pdl_e.x; (W1) = _pdl_o.x; (W2) = _pdl_e.y; (W3) = _pdl_o.y; \
                (W4) = _pdl_e.z; (W5) = _pdl_o.z; (W6) = _pdl_e.w; (W7) = _pdl_o.w; \
            } else { \
                const uvec4 _pdl_u = element_uvec4_at(_pdl_addr); \
                const vec2 _pdl_p0 = seismic_unpack_f16x2(_pdl_u.x); \
                const vec2 _pdl_p1 = seismic_unpack_f16x2(_pdl_u.y); \
                const vec2 _pdl_p2 = seismic_unpack_f16x2(_pdl_u.z); \
                const vec2 _pdl_p3 = seismic_unpack_f16x2(_pdl_u.w); \
                (W0) = _pdl_p0.x; (W1) = _pdl_p0.y; (W2) = _pdl_p1.x; (W3) = _pdl_p1.y; \
                (W4) = _pdl_p2.x; (W5) = _pdl_p2.y; (W6) = _pdl_p3.x; (W7) = _pdl_p3.y; \
            } \
        } else { \
            (W0) = (_pdl_col + 0u < _pdl_k) ? element_at(_pdl_dt, _pdl_base, uint64_t(_pdl_col + 0u)) : 0.0; \
            (W1) = (_pdl_col + 1u < _pdl_k) ? element_at(_pdl_dt, _pdl_base, uint64_t(_pdl_col + 1u)) : 0.0; \
            (W2) = (_pdl_col + 2u < _pdl_k) ? element_at(_pdl_dt, _pdl_base, uint64_t(_pdl_col + 2u)) : 0.0; \
            (W3) = (_pdl_col + 3u < _pdl_k) ? element_at(_pdl_dt, _pdl_base, uint64_t(_pdl_col + 3u)) : 0.0; \
            (W4) = (_pdl_col + 4u < _pdl_k) ? element_at(_pdl_dt, _pdl_base, uint64_t(_pdl_col + 4u)) : 0.0; \
            (W5) = (_pdl_col + 5u < _pdl_k) ? element_at(_pdl_dt, _pdl_base, uint64_t(_pdl_col + 5u)) : 0.0; \
            (W6) = (_pdl_col + 6u < _pdl_k) ? element_at(_pdl_dt, _pdl_base, uint64_t(_pdl_col + 6u)) : 0.0; \
            (W7) = (_pdl_col + 7u < _pdl_k) ? element_at(_pdl_dt, _pdl_base, uint64_t(_pdl_col + 7u)) : 0.0; \
        } \
    } while (false)
#else
#define PACKETS_DENSE_LOAD8_CONTIGUOUS(KIND_VAR, ROW_EXPR, GEOM_EXPR, COL_EXPR, K_EXPR, \
    W0, W1, W2, W3, W4, W5, W6, W7) do {} while (false)
#endif

// Element `i` of a dense packet (zero past the row).
float packets_detail_dense_element(const int kind, packets_packet packet, uint i) {
#if PACKETS_DETAIL_ANY_DENSE
    return i < packet.valid ? element_at(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_DTYPE), packet.values, i) : 0.0;
#else
    return 0.0;
#endif
}

#if (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 1) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 2)) \
    && (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 1) || PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 2))
// Sub-step `step`'s high bits of codes below a nibble, of a `low`-bit low
// plane, added at bit `low` of its low codes `even` and `odd`.
void packets_detail_high_codes(const int kind, packets_packet packet, uint step, uint low, inout uint even, inout uint odd) {
    uint he = 0u, ho = 0u;
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 1)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS) == 1)
        packets_detail_split_high1((packet.high.x >> (8u * step)) & 0xffu, he, ho);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 2)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS) == 2)
        packets_detail_split_high2(((step < 2u ? packet.high.x : packet.high.y) >> (16u * (step & 1u))) & 0xffffu, he, ho);
#endif
    even |= he >> (4u - low);
    odd |= ho >> (4u - low);
}
#else
#define packets_detail_high_codes(kind, packet, step, low, even, odd)
#endif

// The codes of sub-step `step` (elements 8 step ..) as (0,2,4,6), (1,3,5,7),
// offset codes less their offset where `centred` (a dense packet's are its
// values); `arithmetic` as `packets_detail_unsigned_bytes`.
void packets_detail_decode(const int kind, packets_packet packet, uint step, const bool centred, const bool arithmetic,
    out vec4 even, out vec4 odd) {
#if PACKETS_DETAIL_ANY_DENSE
    if (packets_detail_dense(kind)) {
        const uint first = 8u * step;
        // `element_load8`'s vectorized path dereferences a 16-byte-aligned
        // buffer reference; `packet.aligned` (set once the packet forms,
        // `packets_load`) says whether this packet's address actually is
        // one. A step past the first stays 16-byte aligned too, since it
        // moves by 8 elements of the slot's dtype (its element kind: 2 or 4 bytes),
        // i.e. a multiple of 16 bytes, from an aligned packet.
        if (first + 8u <= packet.valid && packet.aligned != 0u) {
            element_load8(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_DTYPE), packet.values, first, even, odd);
        } else {
            even = vec4(packets_detail_dense_element(kind, packet, first), packets_detail_dense_element(kind, packet, first + 2u),
                packets_detail_dense_element(kind, packet, first + 4u), packets_detail_dense_element(kind, packet, first + 6u));
            odd = vec4(packets_detail_dense_element(kind, packet, first + 1u), packets_detail_dense_element(kind, packet, first + 3u),
                packets_detail_dense_element(kind, packet, first + 5u), packets_detail_dense_element(kind, packet, first + 7u));
        }
        return;
    }
#endif
#if PACKETS_DETAIL_ANY_PACKED
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TRELLIS)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_TRELLIS) {
        PACKETS_TRELLIS_CODES_INLINE(kind, packet, step, even, odd);
        return;
    }
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_GRID) {
        const uint entry = PACKETS_DETAIL_GRID_WHOLE_ENTRY(kind, packet, step);
        packets_detail_grid_codes(packets_detail_grid_point(kind, entry), (entry >> PACKETS_DETAIL_GRID_SIGN_BIT(kind)) & PACKETS_DETAIL_GRID_SIGN_MASK(kind),
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_UNPARITIED)
            PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID_SIGNS),
#endif
            arithmetic, even, odd);
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_GRID_DELTA)
        if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID_DELTA) != 0) {
            // The delta bit, past the signs: 2^DELTA_EXPONENT v + 1, or - 1.
            const float power = float(1u << uint(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID_DELTA_EXPONENT)));
            const float delta = ((entry >> PACKETS_DETAIL_GRID_DELTA_BIT(kind)) & 1u) != 0u ? -1.0 : 1.0;
            even = even * power + delta;
            odd = odd * power + delta;
        }
#endif
        return;
    }
#endif
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_SECOND_WORD)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS) == 8) {
        const uvec4 words = step < 2u ? packet.low : packet.second;
        const bool hi = (step & 1u) != 0u;
        const vec4 a = packets_detail_interpret(kind, hi ? words.z : words.x, centred, arithmetic);
        const vec4 b = packets_detail_interpret(kind, hi ? words.w : words.y, centred, arithmetic);
        even = vec4(a.x, a.z, b.x, b.z);
        odd = vec4(a.y, a.w, b.y, b.w);
        return;
    }
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 2)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS) == 2) {
        // A sub-step's codes are the 16 bits at bit 16 step of the packet's.
        uint e, o;
        packets_detail_split_low2(((step < 2u ? packet.low.x : packet.low.y) >> (16u * (step & 1u))) & 0xffffu, e, o);
        packets_detail_high_codes(kind, packet, step, 2u, e, o);
        even = packets_detail_interpret(kind, e, centred, arithmetic);
        odd = packets_detail_interpret(kind, o, centred, arithmetic);
        return;
    }
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 1)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS) == 1) {
        // A sub-step's codes are the 8 bits at bit 8 step of the packet's.
        uint e, o;
        packets_detail_split_low1((packet.low.x >> (8u * step)) & 0xffu, e, o);
        packets_detail_high_codes(kind, packet, step, 1u, e, o);
        even = packets_detail_interpret(kind, e, centred, arithmetic);
        odd = packets_detail_interpret(kind, o, centred, arithmetic);
        return;
    }
#endif
    // 4-bit codes and their high bits.
    const uint word = PACKETS_DETAIL_UVEC4_AT(packet.low, step);
    uint he = 0u, ho = 0u;
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 1)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS) == 1)
        packets_detail_split_high1((packet.high.x >> (8u * step)) & 0xffu, he, ho);
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_HIGH_BITS, 2)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS) == 2)
        packets_detail_split_high2(((step < 2u ? packet.high.x : packet.high.y) >> (16u * (step & 1u))) & 0xffffu, he, ho);
#endif
    even = packets_detail_interpret(kind, (word & 0x0f0f0f0fu) | he, centred, arithmetic);
    odd = packets_detail_interpret(kind, ((word >> 4) & 0x0f0f0f0fu) | ho, centred, arithmetic);
#endif
}

// The codes of sub-step `step`, for factored dot products (`packets_bias`);
// `arithmetic` as `packets_detail_unsigned_bytes`.
void packets_codes(const int kind, packets_packet packet, uint step, const bool arithmetic, out vec4 even,
    out vec4 odd) {
    packets_detail_decode(kind, packet, step, false, arithmetic, even, odd);
}

// Whether any bound weight slot uses 1-bit sign codes (`packets_signs`).
#define PACKETS_ANY_SIGNS (PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODE_LOW_BITS, 1) && PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_ODD))

// Whether `kind`'s codes are signs: one bit each, odd codes 2 (c - 1) + 1,
// -1 or +1.
bool packets_signs(const int kind) {
#if PACKETS_ANY_SIGNS
    return PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS) == 1 && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS) == 0
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_ODD
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_OFFSET) == 1;
#else
    return false;
#endif
}

// A signs kind's codes of sub-step `step` as float sign bits, (0,2,4,6),
// (1,3,5,7): bit 31 where the code is -1, so that a value XORed with it is
// the value times the code, exactly (element i is the sub-step's bit i).
void packets_sign_masks(packets_packet packet, uint step, out uvec4 even, out uvec4 odd) {
#if PACKETS_DETAIL_ANY_PACKED
    const uint negative = ~(packet.low.x >> (8u * step));
    even = (uvec4(negative) << uvec4(31u, 29u, 27u, 25u)) & 0x80000000u;
    odd = (uvec4(negative) << uvec4(30u, 28u, 26u, 24u)) & 0x80000000u;
#else
    even = uvec4(0u);
    odd = uvec4(0u);
#endif
}

float packets_scale(const int kind, packets_packet packet, uint step) {
#if PACKETS_DETAIL_ANY_PACKED
    if (packets_groups(kind) == 2u)
        return packets_detail_group_scale(packet, step >> 1);
    return packets_detail_dense(kind) ? 1.0 : packet.scale0;
#else
    return 1.0;
#endif
}

// The bias of coefficient group `group` in factored dot products,
// scale * dot(code, x) + bias * sum(x): its minimum or stored bias, or an
// offset code's exact bias -(offset * scale).
float packets_bias(const int kind, packets_packet packet, uint group) {
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_OFFSET)
        return -(float(PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_OFFSET)) * packets_detail_group_scale(packet, group));
    return PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_BIAS) != 0 ? packets_detail_group_bias(packet, group) : 0.0;
}

// The logical value of centred code `code` of sub-step `step`: scale *
// (code - offset), the exact integer difference (decoded so) under one
// multiply, with a stored bias by one fma (a dense packet's code is its
// value).
float packets_detail_value(const int kind, packets_packet packet, uint step, float code) {
    if (packets_detail_dense(kind))
        return code;
    const float scale = packets_scale(kind, packet, step);
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_BIAS) != 0)
        return seismic_fma_rn(scale, code, packets_detail_group_bias(packet, packets_groups(kind) == 2u ? step >> 1 : 0u));
    return scale * code;
}

// The values of sub-step `step` as (0,2,4,6), (1,3,5,7), as product
// operands: scale * code with one rounding, plus by the same fma a stored
// bias or an offset code's exact bias (`packets_bias`), so a value of zero
// is +0. Codes are not centred: the offset costs nothing past the fma.
void packets_values(const int kind, packets_packet packet, uint step, out vec4 even, out vec4 odd) {
    packets_detail_decode(kind, packet, step, false, false, even, odd);
    if (packets_detail_dense(kind))
        return;
    const float scale = packets_scale(kind, packet, step);
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_BIAS) != 0
        || PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_OFFSET) {
        const float bias = packets_bias(kind, packet, packets_groups(kind) == 2u ? step >> 1 : 0u);
        even = vec4(
            seismic_fma_rn(scale, even.x, bias),
            seismic_fma_rn(scale, even.y, bias),
            seismic_fma_rn(scale, even.z, bias),
            seismic_fma_rn(scale, even.w, bias));
        odd = vec4(
            seismic_fma_rn(scale, odd.x, bias),
            seismic_fma_rn(scale, odd.y, bias),
            seismic_fma_rn(scale, odd.z, bias),
            seismic_fma_rn(scale, odd.w, bias));
    } else {
        even *= scale;
        odd *= scale;
    }
}

// The logical values of sub-step `step` exactly, as a gather publishes
// them (`packets_detail_value`): a zero keeps the sign of scale * 0.
void packets_exact_values(const int kind, packets_packet packet, uint step, out vec4 even, out vec4 odd) {
    packets_detail_decode(kind, packet, step, true, false, even, odd);
    even = vec4(
        packets_detail_value(kind, packet, step, even.x),
        packets_detail_value(kind, packet, step, even.y),
        packets_detail_value(kind, packet, step, even.z),
        packets_detail_value(kind, packet, step, even.w));
    odd = vec4(
        packets_detail_value(kind, packet, step, odd.x),
        packets_detail_value(kind, packet, step, odd.y),
        packets_detail_value(kind, packet, step, odd.z),
        packets_detail_value(kind, packet, step, odd.w));
}

// One decoded logical weight value (used by gathers such as the embedding):
// its centred code, then its value.
float packets_value_at(const int kind, packets_packet packet, uint i) {
    vec4 even, odd;
    packets_detail_decode(kind, packet, i >> 3, true, false, even, odd);
    const uint lane = (i & 7u) >> 1;
    const vec4 src = (i & 1u) != 0u ? odd : even;
    const float code = lane == 0u ? src.x : (lane == 1u ? src.y : (lane == 2u ? src.z : src.w));
    return packets_detail_value(kind, packet, i >> 3, code);
}

// Direct signed 8-bit 32-element packet view for dp4a GEMM:
// handles q8g32s (zero-copy), iq3s (3-cycle integer two's-complement sign flip
// over odd grid bytes 1..15, no 0x00 bytes so carry-free), and iq4xs
// (reading CODEBOOKS_TABLE_* / staged LDS via packets_detail_codebook).

bool packets_raw_s8(const int kind, packets_packet packet, out uvec4 lo, out uvec4 hi, out float scale) {
#if PACKETS_DETAIL_SOME(PACKETS_DETAIL_SECOND_WORD) && PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TWOS)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS) == 8
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS) == 0
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_TWOS
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_GROUP) >= 32
        && !packets_biased(kind)) {
        lo = packet.low;
        hi = packet.second;
        scale = packet.scale0;
        return true;
    }
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_GRID) && PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES_GRID, SEISMIC_GRID_IQ3S) && PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES_GRID_SIGNS, SEISMIC_GRID_SIGNS_EXPLICIT8)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_GRID
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID) == SEISMIC_GRID_IQ3S
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID_SIGNS) == SEISMIC_GRID_SIGNS_EXPLICIT8
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_GRID_DELTA) == 0
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_GROUP) >= 32
        && !packets_biased(kind)) {
        [[unroll]] for (uint step = 0u; step < 4u; ++step) {
            const uint entry = PACKETS_DETAIL_GRID_WHOLE_ENTRY(kind, packet, step);
            const uvec2 pt = packets_detail_grid_point(kind, entry);
            const uint signs = (entry >> PACKETS_DETAIL_GRID_SIGN_BIT(kind)) & PACKETS_DETAIL_GRID_SIGN_MASK(kind);
            const uint s0 = signs & 0xfu;
            const uint sm0 = ((s0 & 1u) | ((s0 & 2u) << 7u) | ((s0 & 4u) << 14u) | ((s0 & 8u) << 21u)) * 0xffu;
            const uint w0 = (pt.x ^ sm0) + (sm0 & 0x01010101u);
            const uint s1 = (signs >> 4u) & 0xfu;
            const uint sm1 = ((s1 & 1u) | ((s1 & 2u) << 7u) | ((s1 & 4u) << 14u) | ((s1 & 8u) << 21u)) * 0xffu;
            const uint w1 = (pt.y ^ sm1) + (sm1 & 0x01010101u);
            if (step == 0u) { lo.x = w0; lo.y = w1; }
            else if (step == 1u) { lo.z = w0; lo.w = w1; }
            else if (step == 2u) { hi.x = w0; hi.y = w1; }
            else { hi.z = w0; hi.w = w1; }
        }
        scale = packet.scale0;
        return true;
    }
#endif
#if PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES, SEISMIC_CODES_TABLE) && PACKETS_DETAIL_ANY(SEISMIC_AXIS_CODES_TABLE, SEISMIC_CODEBOOK_IQ4NL)
    if (PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_FORM) == SEISMIC_FORM_ROWS
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES) == SEISMIC_CODES_TABLE
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODES_TABLE) == SEISMIC_CODEBOOK_IQ4NL
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_LOW_BITS) == 4
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_CODE_HIGH_BITS) == 0
        && PACKETS_DETAIL_AXIS(kind, SEISMIC_AXIS_COEFF_GROUP) >= 32
        && !packets_biased(kind)) {
        [[unroll]] for (uint step = 0u; step < 4u; ++step) {
            const uint wd = packet.low[step];
            const uint w0 = (uint(int(packets_detail_codebook(kind, wd & 0xfu))) & 0xffu)
                | ((uint(int(packets_detail_codebook(kind, (wd >> 4u) & 0xfu))) & 0xffu) << 8u)
                | ((uint(int(packets_detail_codebook(kind, (wd >> 8u) & 0xfu))) & 0xffu) << 16u)
                | ((uint(int(packets_detail_codebook(kind, (wd >> 12u) & 0xfu))) & 0xffu) << 24u);
            const uint w1 = (uint(int(packets_detail_codebook(kind, (wd >> 16u) & 0xfu))) & 0xffu)
                | ((uint(int(packets_detail_codebook(kind, (wd >> 20u) & 0xfu))) & 0xffu) << 8u)
                | ((uint(int(packets_detail_codebook(kind, (wd >> 24u) & 0xfu))) & 0xffu) << 16u)
                | ((uint(int(packets_detail_codebook(kind, (wd >> 28u) & 0xfu))) & 0xffu) << 24u);
            if (step == 0u) { lo.x = w0; lo.y = w1; }
            else if (step == 1u) { lo.z = w0; lo.w = w1; }
            else if (step == 2u) { hi.x = w0; hi.y = w1; }
            else { hi.z = w0; hi.w = w1; }
        }
        scale = packet.scale0;
        return true;
    }
#endif
    lo = uvec4(0u);
    hi = uvec4(0u);
    scale = 0.0;
    return false;
}
