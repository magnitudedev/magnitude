//! The Seismic CPU library, `seismic::cpu`: what every CPU native kernel
//! author builds on. It is the CPU counterpart of the GPU native libraries
//! (`<seismic/element.h>`, `<seismic/packets.h>`): universal, with no model
//! knowledge.
//!
//! - [`isa`]: instruction-set tiers, their token types and detection;
//! - [`element`]: the dense element types and their conversions;
//! - [`tensor`]: typed views of the tensors a kernel receives;
//! - [`reduce`], [`math`]: defined-order reductions and scalar functions;
//! - [`Weights`]: a bound weight operand and its products, the readers a
//!   kernel calls;
//! - [`quant`]: the per-group activation rules (Q8 blocks, NVFP4 rows);
//! - [`repack`]: exact conversions of external weights into resident rows.
//!
//! How a weight element is laid out and decoded is the library's own: the
//! bodies of its components (`weights`) and their compiled instances
//! (`components`) are crate-private, reached only through [`Weights`].
//!
//! Everything a kernel calls is `#[inline(always)]` and compiles with the
//! features of the generated tier boundary it inlines into; only component
//! calls cross a function boundary.

#![cfg_attr(
    test,
    allow(
        clippy::disallowed_methods,
        reason = "tests start threads of their own; the code they test starts its threads through seismic-threads"
    )
)]

pub mod abi;
pub mod amx;
pub(crate) mod components;
pub mod decode;
pub mod element;
pub mod gemm;
pub mod isa;
pub mod math;
pub mod quant;
pub mod reduce;
pub mod repack;
pub mod slab;
pub mod tensor;
pub(crate) mod weights;

pub use element::{Bf16, Dense, Element, F16, F32, I32, Slot, Store, Stored, U32, U64};
pub use isa::{Isa, Tier};
pub use repack::{External, Packed};
pub use seismic_lang::registry::OperandRecipe;
pub use tensor::{Scalars, Scratch, Tensor};
#[cfg(target_arch = "x86_64")]
pub use weights::{quantized_dot, quantized_dot_wide};
#[cfg(target_arch = "aarch64")]
pub use weights::quantized_dot_neon;

use components::WeightKernels;
use weights::RowGeometry;

use seismic_lang::ids::RepresentationId;
use seismic_lang::registry;

/// Re-exports the tier tokens of this architecture, one per tier of
/// `seismic_cpu_tiers::tiers!`.
macro_rules! token_exports {
    ($($token:ident $name:ident $arch:tt [$($feature:tt),*];)*) => {
        $(
            #[cfg(target_arch = $arch)]
            pub use isa::$token;
        )*
    };
}

seismic_cpu_tiers::tiers!(token_exports);

/// The version of this library's kernel code, part of every CPU
/// implementation digest; bumped in `seismic-cpu-tiers`.
pub use seismic_cpu_tiers::VERSION;

/// Measured per-element CPU dot time of `target` relative to `reference` on
/// the host's detected ISA tier (`>= 0.25`, `1.0` when identical or
/// unavailable).
///
/// Runs a small L2-resident interleaved micro-probe (`256 × 2048`) through the
/// exact [`Weights::dot_q8_tiles`] / [`Weights::dot`] path once per unique
/// `(target, reference)` pair and caches the median ratio in memory, so
/// streaming cost estimators never blindly extrapolate one format's CPU speed
/// onto a slower or unaccelerated quantization.
pub fn relative_element_time(target: RepresentationId, reference: RepresentationId) -> f64 {
    use std::collections::HashMap;
    use std::sync::{Mutex, OnceLock};

    if target == reference {
        return 1.0;
    }
    static CACHE: OnceLock<Mutex<HashMap<(RepresentationId, RepresentationId), f64>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(&cached) = guard.get(&(target, reference)) {
            return cached;
        }
    }

    let ratio = measure_relative_element_time(target, reference).unwrap_or(1.0);
    if let Ok(mut guard) = cache.lock() {
        guard.insert((target, reference), ratio);
    }
    ratio
}

#[repr(align(64))]
#[derive(Clone, Copy)]
struct Aligned64([u8; 64]);

impl Aligned64 {
    fn as_byte_ptr(buf: &[Self]) -> *const u8 {
        buf.first().map_or(std::ptr::null(), |block| block.0.as_ptr())
    }
}

fn measure_relative_element_time(target: RepresentationId, reference: RepresentationId) -> Option<f64> {
    const ROWS: usize = 256;
    const K: usize = 2048;
    const ITERS: usize = 4;
    const SAMPLES: usize = 7;

    let tier = Tier::detected()?;
    let target_op = WeightOperand::of(tier, target)?;
    let ref_op = WeightOperand::of(tier, reference)?;

    let alloc = |id: RepresentationId, op: WeightOperand| -> Option<(Vec<Aligned64>, usize)> {
        let info = registry::representation_info(id);
        match &info.kind {
            registry::RepresentationKind::Dense(dtype) => {
                let stride = K.checked_mul(dtype.bytes() as usize)?;
                let bytes = ROWS.checked_mul(stride)?;
                Some((vec![Aligned64([0x3c; 64]); bytes.div_ceil(64)], stride))
            }
            registry::RepresentationKind::PackedRows(layout) => {
                if op.dense_bytes().is_some() {
                    return None;
                }
                let bytes = usize::try_from(layout.bytes(&[ROWS as u64, K as u64])?).ok()?;
                Some((vec![Aligned64([0x3c; 64]); bytes.div_ceil(64)], 0))
            }
            _ => None,
        }
    };

    let (target_buf, target_stride) = alloc(target, target_op)?;
    let (ref_buf, ref_stride) = alloc(reference, ref_op)?;

    // SAFETY: both buffers are allocated for `ROWS × K` of their representations
    // and live for the duration of this probe.
    let target_w = unsafe {
        Weights::from_raw(Aligned64::as_byte_ptr(&target_buf), ROWS, K, target_stride, target_op)
    };
    let ref_w = unsafe {
        Weights::from_raw(Aligned64::as_byte_ptr(&ref_buf), ROWS, K, ref_stride, ref_op)
    };

    let x: Vec<f32> = (0..K).map(|i| ((i % 31) as f32 - 15.0) / 16.0).collect();
    let mut xq = vec![quant::Q8Block::ZERO; quant::blocks(K)];
    quant::quantize(&x, &mut xq);
    let mut out = vec![0.0f32; ROWS];

    let run = |w: &Weights<'_>, out: &mut [f32]| {
        if w.quantized() {
            w.dot_q8_tiles(0, &xq, out);
        } else {
            let block = w.dot_block(ROWS);
            for first in (0..ROWS).step_by(block) {
                w.dot(first, &x, &mut out[first..first + block]);
            }
        }
        std::hint::black_box(out);
    };

    // Warm up caches and branch predictors.
    for _ in 0..2 {
        run(&target_w, &mut out);
        run(&ref_w, &mut out);
    }

    let mut ratios = [1.0f64; SAMPLES];
    for slot in &mut ratios {
        let t0 = std::time::Instant::now();
        for _ in 0..ITERS {
            run(&target_w, &mut out);
        }
        let target_s = t0.elapsed().as_secs_f64();

        let t1 = std::time::Instant::now();
        for _ in 0..ITERS {
            run(&ref_w, &mut out);
        }
        let ref_s = t1.elapsed().as_secs_f64();

        *slot = if ref_s > 0.0 && target_s.is_finite() {
            (target_s / ref_s).clamp(0.25, 32.0)
        } else {
            1.0
        };
    }
    ratios.sort_by(f64::total_cmp);
    Some(ratios[SAMPLES / 2])
}

/// A weight buffer's element as a call reads it: its storage element, that
/// element's resolved components (which read it in its own layout, a
/// device's too: `weights::Placement`), whether products over it take their
/// activation rows as NVFP4 operands (the registry's operand recipe,
/// `operands(W)`), and whether they take quantized activation rows under a
/// declaration's `INT8 = 1` (the quantized dot's admission,
/// `form(W, INT8)`).
#[derive(Clone, Copy, Debug)]
pub struct WeightOperand {
    kernels: &'static WeightKernels,
    /// Pre-resolved residual-free Chunk-0 kernels (`el6` -> `el4p2`, `el8` ->
    /// `el4p4`), populated once when constructing the operand.
    coarse_kernels: Option<&'static WeightKernels>,
    storage: &'static registry::RepresentationInfo,
    operand_recipe: registry::OperandRecipe,
    quantized: bool,
}

impl WeightOperand {
    /// The weight operand of element `element` on `tier`, or `None` when
    /// `element` is no weight element the components read.
    pub fn of(tier: Tier, element: RepresentationId) -> Option<Self> {
        let info = registry::representation_info(element);
        let storage = registry::representation_info(registry::storage_of(element));
        let kernels = components::resolve(tier, storage.id)?;
        let coarse_kernels = match info.representation {
            "el5" | "el6" | "el7" | "el8" | "el8_legacy" => Some("el4p4"),
            "el6_legacy" => Some("el4p2"),
            _ => None,
        }
        .map(|base_repr| {
            let base = registry::representations()
                .iter()
                .find(|cand| {
                    cand.representation == base_repr
                        && cand.layout == info.layout
                        && cand.operands == info.operands
                })
                .expect("base trellis representation for coarse view");
            components::resolve(tier, registry::storage_of(base.id))
                .expect("base trellis component on active CPU tier")
        });
        Some(Self {
            kernels,
            coarse_kernels,
            storage: info,
            operand_recipe: info.operands,
            quantized: seismic_lang::forms::cpu_int8_of(element),
        })
    }

    /// Bytes of one value of dense rows; `None` for packed rows.
    pub fn dense_bytes(&self) -> Option<usize> {
        match self.storage.kind {
            registry::RepresentationKind::Dense(dtype) => Some(dtype.bytes() as usize),
            _ => None,
        }
    }

    /// The activation operand recipe products over this weight take.
    pub fn operand_recipe(&self) -> registry::OperandRecipe {
        self.operand_recipe
    }
}

/// A bound weight operand: a tensor of a weight representation whose rows
/// are read through its resolved components.
#[derive(Clone, Copy, Debug)]
pub struct Weights<'a> {
    base: *const u8,
    rows: usize,
    k: usize,
    geometry: RowGeometry,
    kernels: &'static WeightKernels,
    coarse_kernels: Option<&'static WeightKernels>,
    operand_recipe: registry::OperandRecipe,
    quantized: bool,
    /// The storage the components read.
    storage: &'static registry::RepresentationInfo,
    life: std::marker::PhantomData<&'a u8>,
}

unsafe impl Send for Weights<'_> {}
unsafe impl Sync for Weights<'_> {}

impl slab::RecordView for Weights<'_> {
    #[inline(always)]
    unsafe fn at(self, base: *const u8) -> Self {
        Self { base, geometry: self.geometry.with_base(base, self.geometry.matrix_rows), ..self }
    }
}

impl<'a> Weights<'a> {
    /// A weight operand of `rows` rows of `k` values at `base`;
    /// `dense_stride` is the tensor's row stride in bytes (dense rows only).
    ///
    /// # Safety
    /// `base` addresses `rows` rows of the resolved representation (in a
    /// tiled layout, its matrices whole tiles), valid for `'a`.
    pub unsafe fn from_raw(
        base: *const u8,
        rows: usize,
        k: usize,
        dense_stride: usize,
        operand: WeightOperand,
    ) -> Self {
        Self {
            base,
            rows,
            k,
            geometry: RowGeometry::of(operand.storage, k, dense_stride)
                .with_base(base, rows.max(1)),
            kernels: operand.kernels,
            coarse_kernels: operand.coarse_kernels,
            operand_recipe: operand.operand_recipe,
            quantized: operand.quantized,
            storage: operand.storage,
            life: std::marker::PhantomData,
        }
    }

    /// Zero-VRAM coarse Chunk-0 view of a residual Trellis weight (`el6` -> `el4p2`,
    /// `el8` -> `el4p4`): keeps the exact stored `RowGeometry` (including 2-byte
    /// `Supers` stride and `TileFactors` `scales_bytes`) while swapping the
    /// pre-resolved component kernels to the residual-free base planes
    /// (`RES_BITS = 0`), reading zero bytes of `RowPlaneRole::High`.
    #[inline(always)]
    pub fn trellis_coarse(&self) -> Self {
        let kernels = self.coarse_kernels.unwrap_or_else(|| {
            panic!(
                "trellis_coarse requires a residual Trellis representation (`el6`/`el8`), got `{}`",
                self.storage.representation
            )
        });
        Self { kernels, ..*self }
    }

    /// The operand's columns `columns` widened to whole storage groups (a
    /// dense operand's exactly), and the first of them: their own operand of
    /// the same rows, read where they lie, whose reads touch no byte of any
    /// other column's storage group.
    pub fn columns(&self, columns: std::ops::Range<usize>) -> (usize, Weights<'a>) {
        assert!(
            columns.start < columns.end && columns.end <= self.k,
            "columns {columns:?} of {}",
            self.k
        );
        match &self.storage.kind {
            registry::RepresentationKind::PackedRows(layout) => {
                let group = layout.group() as usize;
                let first = columns.start / group * group;
                let end = columns.end.next_multiple_of(group).min(self.k);
                let mut geometry = self.geometry;
                geometry.first_group += first / group;
                (first, Weights { k: end - first, geometry, ..*self })
            }
            registry::RepresentationKind::Dense(dtype) => {
                // SAFETY: the columns lie in every row (`from_raw`).
                let base = unsafe { self.base.add(columns.start * dtype.bytes() as usize) };
                let view = Weights {
                    base,
                    k: columns.len(),
                    geometry: self.geometry.with_base(base, self.geometry.matrix_rows),
                    ..*self
                };
                (columns.start, view)
            }
            _ => panic!("`{}` is no weight operand", self.storage.name),
        }
    }

    /// The weight operand of a bound tensor: its rows are the positions of
    /// every axis before the last, its values the last axis.
    ///
    /// # Safety
    /// `base`, `extents` and `strides` (in elements) describe a tensor of the
    /// resolved representation valid for `'a`.
    pub unsafe fn from_tensor(
        base: *const u8,
        extents: &[u64],
        strides: &[u64],
        operand: WeightOperand,
    ) -> Self {
        let rank = extents.len();
        assert!(rank >= 1, "a weight operand has a value axis");
        let k = extents[rank - 1] as usize;
        let rows = extents[..rank - 1].iter().product::<u64>() as usize;
        let dense_stride = if let Some(dense_bytes) = operand.dense_bytes() {
            assert_eq!(
                strides[rank - 1],
                1,
                "a dense weight operand has contiguous rows"
            );
            for axis in 0..rank.saturating_sub(2) {
                assert_eq!(
                    strides[axis],
                    strides[axis + 1] * extents[axis + 1],
                    "a dense weight operand's rows are evenly spaced"
                );
            }
            if rank >= 2 {
                strides[rank - 2] as usize * dense_bytes
            } else {
                k * dense_bytes
            }
        } else {
            0
        };
        let mut view = unsafe { Self::from_raw(base, rows, k, dense_stride, operand) };
        view.geometry.matrix_rows = if rank >= 2 {
            (extents[rank - 2] as usize).max(1)
        } else {
            1
        };
        view
    }

    /// Every `count` adjacent rows as one row of `count` times the values:
    /// a tensor's trailing axes taken as one (a convolution kernel's `[H,
    /// C, P, P]` as `[H, C * P * P]`).
    ///
    /// # Panics
    /// Unless the rows are dense and contiguous and `count` divides them: a
    /// packed row's storage groups end with it, so packed rows join only
    /// where no other group would, and none is joined.
    pub fn joined(&self, count: usize) -> Weights<'a> {
        let registry::RepresentationKind::Dense(dtype) = &self.storage.kind else {
            panic!("`{}` rows are joined only dense", self.storage.name);
        };
        assert!(
            count > 0 && self.rows % count == 0 && self.geometry.stride == self.k * dtype.bytes() as usize,
            "{count} contiguous rows of {} rows of {} values",
            self.rows,
            self.k
        );
        let operand = WeightOperand {
            kernels: self.kernels,
            coarse_kernels: self.coarse_kernels,
            storage: self.storage,
            operand_recipe: self.operand_recipe,
            quantized: self.quantized,
        };
        // SAFETY: the joined rows are the same bytes (`from_raw`).
        unsafe { Self::from_raw(self.base, self.rows / count, self.k * count, self.geometry.stride * count, operand) }
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Values per row.
    pub fn k(&self) -> usize {
        self.k
    }

    /// The activation operand recipe products over this weight take.
    pub fn operand_recipe(&self) -> registry::OperandRecipe {
        self.operand_recipe
    }

    /// Whether a product over these weights takes quantized activation rows
    /// under `INT8 = 1` (`WeightOperand`).
    pub fn quantized(&self) -> bool {
        self.quantized
    }

    /// Rows of the dot block a projection takes at a time
    /// (`weights::Placement::row_block`): an `mma16` tile, whose row pairs
    /// share their code bytes; eight rows of every other layout.
    pub fn row_block(&self) -> usize {
        self.geometry.placement.row_block()
    }

    /// The most rows of any block [`Weights::dot`] and [`Weights::dot_q8`]
    /// take (`components::ROW_BLOCKS`): an `mma16` tile's.
    pub const MAX_ROW_BLOCK: usize = components::ROW_BLOCKS[components::ROW_BLOCKS.len() - 1];

    /// Rows of the largest block [`Weights::dot`] and [`Weights::dot_q8`]
    /// take (`components::ROW_BLOCKS`) within `rows` rows and the
    /// operand's [`Weights::row_block`].
    ///
    /// # Panics
    /// Where `rows` is zero.
    #[inline(always)]
    pub fn dot_block(&self, rows: usize) -> usize {
        let most = rows.min(self.row_block());
        components::ROW_BLOCKS
            .iter()
            .rev()
            .copied()
            .find(|block| *block <= most)
            .expect("a dot block of at least one row")
    }

    /// The `k` values of row `row`.
    #[inline(always)]
    pub fn decode_row(&self, row: usize, out: &mut [f32]) {
        assert!(row < self.rows, "row {row} of {}", self.rows);
        // SAFETY: the row lies inside the operand (`from_raw`).
        unsafe {
            self.kernels.decode(
                self.base.add(row * self.geometry.stride),
                &self.geometry,
                self.k,
                out,
            )
        }
    }

    /// Decodes `cols` (`<= 16`) rows from `first` directly into an AMX-INT8 B-panel
    /// (`b_panel`: `[k.div_ceil(64) * 16][16]` dwords = `[step][col 0..16][4 i8 codes]`)
    /// and per-256-value-group `f32` scales (`b_scales`: `[k.div_ceil(256)][16]`).
    #[inline(always)]
    pub fn decode_b_panel_i8_256(
        &self,
        first: usize,
        cols: usize,
        b_panel: &mut [[u32; 16]],
        b_scales: &mut [[f32; 16]],
    ) {
        assert!(cols <= 16 && first + cols <= self.rows, "rows {first}..{} of {}", first + cols, self.rows);
        // SAFETY: the rows lie inside the operand (`from_raw`).
        unsafe {
            self.kernels.decode_b_panel_i8_256(
                self.base.add(first * self.geometry.stride),
                &self.geometry,
                cols,
                self.k,
                b_panel,
                b_scales,
            )
        }
    }

    /// `out[r] = (row first + r) · x` for a block of `out.len()` rows (an
    /// entry of `components::ROW_BLOCKS`): one component call across the
    /// whole row.
    #[inline(always)]
    pub fn dot(&self, first: usize, x: &[f32], out: &mut [f32]) {
        assert!(
            first + out.len() <= self.rows,
            "rows {first}..{} of {}",
            first + out.len(),
            self.rows
        );
        assert_eq!(x.len(), self.k, "activation length");
        // SAFETY: the block lies inside the operand (`from_raw`).
        unsafe {
            self.kernels.dot(
                self.base.add(first * self.geometry.stride),
                &self.geometry,
                x,
                out,
            )
        }
    }

    /// `out[r] = (row first + r) · x` for `out.len()` rows, every 16 a tile,
    /// against an activation row quantized into `x`: the sums
    /// [`Weights::dot_q8`] gives a row block (`Weights::row_block`) at a
    /// time, in one component call where the element has a whole-tile form
    /// (`mma16` tiles, `rows16` rows). `x` is one activation row.
    #[inline(always)]
    pub fn dot_q8_tiles(&self, first: usize, x: &[quant::Q8Block], out: &mut [f32]) {
        assert!(
            first + out.len() <= self.rows && out.len() % 16 == 0,
            "tiles of rows {first}..{} of {}",
            first + out.len(),
            self.rows
        );
        // SAFETY: the rows lie inside the operand (`from_raw`).
        let whole = unsafe { self.kernels.dot_q8_tiles(self.base.add(first * self.geometry.stride), &self.geometry, x, self.k, out) };
        if !whole {
            if self.spans() {
                self.dot_q8(first, x, out);
            } else {
                let block = self.row_block();
                for (index, out) in out.chunks_exact_mut(block).enumerate() {
                    self.dot_q8(first + block * index, x, out);
                }
            }
        }
    }

    /// As [`Weights::dot`] of a block of `R` rows from `first`, against each
    /// of the `m` activation rows quantized into `x` (`quant::blocks(k)`
    /// blocks each, row after row, see [`quant`]), activation-major:
    /// `out[a R + r] = (row first + r) · activation a` (`out.len() = m R`).
    /// Each weight block is decoded once for every group of up to four
    /// activation rows, and every activation row's sums are the ones it has
    /// alone.
    #[inline(always)]
    pub fn dot_q8(&self, first: usize, x: &[quant::Q8Block], out: &mut [f32]) {
        let blocks = quant::blocks(self.k);
        assert!(blocks > 0, "dot_q8 requires non-empty rows (k > 0)");
        let activations = x.len() / blocks;
        assert!(
            activations > 0 && first + out.len() / activations <= self.rows,
            "rows from {first} of {} against {activations} activation rows",
            self.rows
        );
        // SAFETY: the block lies inside the operand (`from_raw`).
        unsafe {
            self.kernels.dot_q8(
                self.base.add(first * self.geometry.stride),
                &self.geometry,
                x,
                self.k,
                out,
            )
        }
    }

    /// Whether [`Weights::dot_q8`] takes any row count in one call, not
    /// blocks of [`Weights::row_block`] rows a call.
    pub fn spans(&self) -> bool {
        self.kernels.spans(&self.geometry)
    }

    /// Whether products over these weights take the tile form
    /// ([`Weights::tile_q8`]): packed integer codes.
    pub fn tiled(&self) -> bool {
        self.quantized && self.kernels.tiled()
    }

    /// Whether these weights use an Elastic Trellis representation
    /// (`el4p1..4`, `el6`, `el8`).
    #[inline(always)]
    pub fn is_trellis(&self) -> bool {
        self.kernels.is_trellis()
    }

    /// `out[a n + r] = (row first + r) · activation a` for `n = out.len() /
    /// m` rows from `first` and the `m` activation rows quantized into the
    /// tiles `x` ([`quant::interleave`]): each weight block decoded once for
    /// every activation row, each output the sums [`Weights::dot_q8`] gives
    /// its row alone, bit for bit.
    #[inline(always)]
    pub fn tile_q8(&self, first: usize, x: &[quant::Q8Tile], m: usize, out: &mut [f32]) {
        assert!(m > 0, "tile_q8 requires at least one activation row");
        let n = out.len() / m;
        assert!(n * m == out.len() && first + n <= self.rows, "rows {first}..{} of {} against {m} activation rows", first + n, self.rows);
        // SAFETY: the rows lie inside the operand (`from_raw`).
        unsafe {
            self.kernels.tile_q8(self.base.add(first * self.geometry.stride), &self.geometry, n, x, m, self.k, out)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_tensor_preserves_zero_rows() {
        let operand = WeightOperand::of(
            Tier::detected().expect("host tier"),
            registry::dense(seismic_lang::types::DType::F32),
        )
        .expect("dense f32 weight operand");
        let sentinel = [0.0f32; 4];
        let weights = unsafe {
            Weights::from_tensor(sentinel.as_ptr().cast::<u8>(), &[0, 4], &[4, 1], operand)
        };
        assert_eq!(weights.rows(), 0);
        assert_eq!(weights.k(), 4);
    }

    #[test]
    fn operand_recipe_weights_are_never_q8_tiled() {
        let tier = Tier::detected().expect("host tier");
        let sentinel = [0u8; 256];
        let mut checked = 0usize;
        for layout in [registry::Layout::Rows8, registry::Layout::Rows16] {
            for name in ["nvfp4g16a4", "nvfp4g16a4f", "mxfp8g32a8"] {
                let Some(element) = registry::storage(name, layout) else {
                    continue;
                };
                let Some(operand) = WeightOperand::of(tier, element) else {
                    continue;
                };
                let weights = unsafe {
                    Weights::from_tensor(sentinel.as_ptr(), &[16, 64], &[64, 1], operand)
                };
                assert!(!weights.quantized(), "{name}@{layout:?} must not report Q8 quantized");
                assert!(!weights.tiled(), "{name}@{layout:?} must not report Q8 tiled");
                checked += 1;
            }
        }
        assert!(checked > 0, "expected at least one operand-recipe weight on host tier");
    }

    #[test]
    fn relative_element_time_is_unity_for_same_and_positive_for_iq() {
        let q4k = registry::storage("q4k", registry::Layout::Mma16).expect("q4k@mma16");
        assert_eq!(relative_element_time(q4k, q4k), 1.0);
        for name in ["iq4xs", "iq2s", "iq3xxs", "iq3s"] {
            let repr = registry::storage(name, registry::Layout::Mma16).expect(name);
            let ratio = relative_element_time(repr, q4k);
            assert!(
                ratio.is_finite() && (0.25..=32.0).contains(&ratio),
                "{name}@mma16 relative_element_time={ratio}"
            );
        }
    }
}
