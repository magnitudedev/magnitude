//! Single-owner, checked 64-bit symbolic physical address algebra (`AddrExpr64`,
//! `SymbolicPackedGeometry`, `PhysicalAddressPlan`).
//!
//! Derived strictly from `seismic_lang::registry::{PackedRowLayout, PackedPacketLayout,
//! RepresentationKind, ROW_ALIGNMENT}` with zero format-name hardcoding, so host
//! verification, repacking, identity copies, and quantized contraction lowering all
//! share one authoritative 64-bit address calculation (never narrowing strides to `u32`).

use crate::format::{dense_dtype_bytes, OperandFormat};
use seismic_lang::registry::{
    Layout, PackedRowLayout, RepresentationKind, RowPlaneContent, GRID_VALUES, MMA_KBLOCK,
    MMA_LANES, MMA_STEP, MMA_TILE_ROWS, ROWS32_CHUNK, ROWS32_TILE_ROWS, ROW_ALIGNMENT,
};

/// Named runtime parameter in a symbolic 64-bit address expression ([`AddrExpr64`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum AddrParam {
    /// Reduction / column extent `K` (logical elements per row).
    K,
    /// Matrix row extent `N` (logical rows per matrix).
    N,
    /// Batch / expert matrix index (`0..batch_count`).
    Batch,
    /// Logical row index within a matrix (`0..N`).
    Row,
    /// Storage group / packet index along `K` (`0..row_groups(K)`).
    KGroup,
    /// Logical column index along `K` (`0..K`).
    ColK,
    /// Warp lane index (`0..32`) for `mma16` fragment addressing.
    Lane,
}

/// Runtime parameter bindings for evaluating an [`AddrExpr64`] via [`AddrExpr64::eval_u64`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AddrEnv {
    pub k: Option<u64>,
    pub n: Option<u64>,
    pub batch: Option<u64>,
    pub row: Option<u64>,
    pub k_group: Option<u64>,
    pub col_k: Option<u64>,
    pub lane: Option<u64>,
}

impl AddrEnv {
    pub const fn new() -> Self {
        Self {
            k: None,
            n: None,
            batch: None,
            row: None,
            k_group: None,
            col_k: None,
            lane: None,
        }
    }

    pub const fn with_k(mut self, k: u64) -> Self {
        self.k = Some(k);
        self
    }

    pub const fn with_n(mut self, n: u64) -> Self {
        self.n = Some(n);
        self
    }

    pub const fn with_batch(mut self, batch: u64) -> Self {
        self.batch = Some(batch);
        self
    }

    pub const fn with_row(mut self, row: u64) -> Self {
        self.row = Some(row);
        self
    }

    pub const fn with_k_group(mut self, k_group: u64) -> Self {
        self.k_group = Some(k_group);
        self
    }

    pub const fn with_col_k(mut self, col_k: u64) -> Self {
        self.col_k = Some(col_k);
        self
    }

    pub const fn with_lane(mut self, lane: u64) -> Self {
        self.lane = Some(lane);
        self
    }

    pub const fn get(&self, param: AddrParam) -> Option<u64> {
        match param {
            AddrParam::K => self.k,
            AddrParam::N => self.n,
            AddrParam::Batch => self.batch,
            AddrParam::Row => self.row,
            AddrParam::KGroup => self.k_group,
            AddrParam::ColK => self.col_k,
            AddrParam::Lane => self.lane,
        }
    }
}

/// Strictly 64-bit (`u64`) symbolic address expression.
///
/// Every operator evaluates with checked 64-bit unsigned arithmetic — never
/// narrowing intermediate products or strides to `u32` — and supports exact
/// constant folding via [`Self::simplify`] and [`Self::simplify_for_const_k`].
#[derive(Clone, Debug, PartialEq, Eq, Hash, serde::Serialize)]
pub enum AddrExpr64 {
    Const(u64),
    Param(AddrParam),
    Add(Box<AddrExpr64>, Box<AddrExpr64>),
    Sub(Box<AddrExpr64>, Box<AddrExpr64>),
    Mul(Box<AddrExpr64>, Box<AddrExpr64>),
    Div(Box<AddrExpr64>, Box<AddrExpr64>),
    Rem(Box<AddrExpr64>, Box<AddrExpr64>),
    Min(Box<AddrExpr64>, Box<AddrExpr64>),
    AlignUp {
        value: Box<AddrExpr64>,
        align: u64,
    },
    Shl(Box<AddrExpr64>, u32),
    Shr(Box<AddrExpr64>, u32),
}

impl AddrExpr64 {
    pub const fn const_u64(v: u64) -> Self {
        Self::Const(v)
    }

    pub const fn param(p: AddrParam) -> Self {
        Self::Param(p)
    }

    pub fn add(self, rhs: Self) -> Self {
        Self::Add(Box::new(self), Box::new(rhs))
    }

    pub fn sub(self, rhs: Self) -> Self {
        Self::Sub(Box::new(self), Box::new(rhs))
    }

    pub fn mul(self, rhs: Self) -> Self {
        Self::Mul(Box::new(self), Box::new(rhs))
    }

    pub fn div(self, rhs: Self) -> Self {
        Self::Div(Box::new(self), Box::new(rhs))
    }

    pub fn rem(self, rhs: Self) -> Self {
        Self::Rem(Box::new(self), Box::new(rhs))
    }

    /// True iff `self` references `param` anywhere in its expression tree.
    pub fn uses_param(&self, param: AddrParam) -> bool {
        match self {
            Self::Const(_) => false,
            Self::Param(p) => *p == param,
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::Mul(a, b)
            | Self::Div(a, b)
            | Self::Rem(a, b)
            | Self::Min(a, b) => a.uses_param(param) || b.uses_param(param),
            Self::AlignUp { value, .. } | Self::Shl(value, _) | Self::Shr(value, _) => {
                value.uses_param(param)
            }
        }
    }

    pub fn min(self, rhs: Self) -> Self {
        Self::Min(Box::new(self), Box::new(rhs))
    }

    pub fn align_up(self, align: u64) -> Self {
        if align == 1 {
            self
        } else {
            Self::AlignUp {
                value: Box::new(self),
                align,
            }
        }
    }

    pub fn shl(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else {
            Self::Shl(Box::new(self), shift)
        }
    }

    pub fn shr(self, shift: u32) -> Self {
        if shift == 0 {
            self
        } else {
            Self::Shr(Box::new(self), shift)
        }
    }

    /// Returns `true` iff evaluating this expression can never fail with arithmetic
    /// overflow, underflow, division by zero, or out-of-range shift (a leaf `Const`
    /// or `Param`). Used by [`Self::simplify`] so absorbing identities (`0 * x`, `x % 1`)
    /// never erase a potential `u64` overflow in a compound subexpression.
    pub const fn is_overflow_free_leaf(&self) -> bool {
        matches!(self, Self::Const(_) | Self::Param(_))
    }

    /// Fallible `ceil_div(self, divisor)` for a constant `divisor`, failing closed
    /// with `Err` when `divisor == 0`.
    pub fn try_ceil_div_const(self, divisor: u64) -> Result<Self, String> {
        if divisor == 0 {
            return Err("AddrExpr64::ceil_div_const: division by zero".to_string());
        }
        if divisor == 1 {
            return Ok(self);
        }
        let num = self.add(Self::Const(divisor - 1));
        if divisor.is_power_of_two() {
            Ok(num.shr(divisor.trailing_zeros()))
        } else {
            Ok(num.div(Self::Const(divisor)))
        }
    }

    /// `ceil_div(self, divisor)` for a non-zero constant `divisor`, lowering
    /// power-of-two divisors to `Shr(Add(self, divisor - 1), log2(divisor))`.
    ///
    /// Panics (fails closed) if `divisor == 0`.
    pub fn ceil_div_const(self, divisor: u64) -> Self {
        self.try_ceil_div_const(divisor)
            .expect("AddrExpr64::ceil_div_const: divisor must be non-zero")
    }

    /// Multiply by a constant `factor`, lowering power-of-two factors to `Shl`.
    /// Preserves compound expressions when `factor == 0` so potential overflows
    /// inside `self` are never erased.
    pub fn mul_const(self, factor: u64) -> Self {
        match factor {
            0 if self.is_overflow_free_leaf() => Self::Const(0),
            0 => self.mul(Self::Const(0)),
            1 => self,
            f if f.is_power_of_two() => self.shl(f.trailing_zeros()),
            f => self.mul(Self::Const(f)),
        }
    }

    /// Divide by a non-zero constant `divisor`, lowering power-of-two divisors to `Shr`.
    pub fn div_const(self, divisor: u64) -> Self {
        match divisor {
            1 => self,
            d if d.is_power_of_two() => self.shr(d.trailing_zeros()),
            d => self.div(Self::Const(d)),
        }
    }

    /// Remainder by a non-zero constant `divisor`.
    /// Preserves compound expressions when `divisor == 1` so potential overflows
    /// inside `self` are never erased.
    pub fn rem_const(self, divisor: u64) -> Self {
        match divisor {
            1 if self.is_overflow_free_leaf() => Self::Const(0),
            d => self.rem(Self::Const(d)),
        }
    }

    pub const fn as_const(&self) -> Option<u64> {
        match self {
            Self::Const(v) => Some(*v),
            _ => None,
        }
    }

    /// Substitute every occurrence of `target` with `replacement` throughout the expression tree.
    pub fn substitute_expr(&self, target: AddrParam, replacement: &Self) -> Self {
        match self {
            Self::Const(v) => Self::Const(*v),
            Self::Param(p) if *p == target => replacement.clone(),
            Self::Param(p) => Self::Param(*p),
            Self::Add(a, b) => Self::Add(
                Box::new(a.substitute_expr(target, replacement)),
                Box::new(b.substitute_expr(target, replacement)),
            ),
            Self::Sub(a, b) => Self::Sub(
                Box::new(a.substitute_expr(target, replacement)),
                Box::new(b.substitute_expr(target, replacement)),
            ),
            Self::Mul(a, b) => Self::Mul(
                Box::new(a.substitute_expr(target, replacement)),
                Box::new(b.substitute_expr(target, replacement)),
            ),
            Self::Div(a, b) => Self::Div(
                Box::new(a.substitute_expr(target, replacement)),
                Box::new(b.substitute_expr(target, replacement)),
            ),
            Self::Rem(a, b) => Self::Rem(
                Box::new(a.substitute_expr(target, replacement)),
                Box::new(b.substitute_expr(target, replacement)),
            ),
            Self::Min(a, b) => Self::Min(
                Box::new(a.substitute_expr(target, replacement)),
                Box::new(b.substitute_expr(target, replacement)),
            ),
            Self::AlignUp { value: inner, align } => Self::AlignUp {
                value: Box::new(inner.substitute_expr(target, replacement)),
                align: *align,
            },
            Self::Shl(inner, shift) => {
                Self::Shl(Box::new(inner.substitute_expr(target, replacement)), *shift)
            }
            Self::Shr(inner, shift) => {
                Self::Shr(Box::new(inner.substitute_expr(target, replacement)), *shift)
            }
        }
    }

    /// Substitute `target` with constant `value` throughout the expression tree.
    pub fn substitute_param(&self, target: AddrParam, value: u64) -> Self {
        self.substitute_expr(target, &Self::Const(value))
    }

    /// Bottom-up exact constant-folding and identity simplification.
    ///
    /// Only folds when checked `u64` arithmetic succeeds, so any expression that
    /// would overflow or divide by zero remains intact for [`Self::eval_u64`] to
    /// report cleanly.
    pub fn simplify(&self) -> Self {
        match self {
            Self::Const(v) => Self::Const(*v),
            Self::Param(p) => Self::Param(*p),
            Self::Add(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (Self::Const(x), Self::Const(y)) => {
                        if let Some(sum) = x.checked_add(*y) {
                            Self::Const(sum)
                        } else {
                            Self::Add(Box::new(a), Box::new(b))
                        }
                    }
                    (Self::Const(0), _) => b,
                    (_, Self::Const(0)) => a,
                    _ => Self::Add(Box::new(a), Box::new(b)),
                }
            }
            Self::Sub(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (Self::Const(x), Self::Const(y)) => {
                        if let Some(diff) = x.checked_sub(*y) {
                            Self::Const(diff)
                        } else {
                            Self::Sub(Box::new(a), Box::new(b))
                        }
                    }
                    (_, Self::Const(0)) => a,
                    _ => Self::Sub(Box::new(a), Box::new(b)),
                }
            }
            Self::Mul(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (Self::Const(x), Self::Const(y)) => {
                        if let Some(prod) = x.checked_mul(*y) {
                            Self::Const(prod)
                        } else {
                            Self::Mul(Box::new(a), Box::new(b))
                        }
                    }
                    (Self::Const(0), rhs) if rhs.is_overflow_free_leaf() => Self::Const(0),
                    (lhs, Self::Const(0)) if lhs.is_overflow_free_leaf() => Self::Const(0),
                    (Self::Const(1), _) => b,
                    (_, Self::Const(1)) => a,
                    _ => Self::Mul(Box::new(a), Box::new(b)),
                }
            }
            Self::Div(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (Self::Const(x), Self::Const(y)) if *y != 0 => Self::Const(x / y),
                    (_, Self::Const(1)) => a,
                    _ => Self::Div(Box::new(a), Box::new(b)),
                }
            }
            Self::Rem(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (Self::Const(x), Self::Const(y)) if *y != 0 => Self::Const(x % y),
                    (lhs, Self::Const(1)) if lhs.is_overflow_free_leaf() => Self::Const(0),
                    _ => Self::Rem(Box::new(a), Box::new(b)),
                }
            }
            Self::Min(a, b) => {
                let a = a.simplify();
                let b = b.simplify();
                match (&a, &b) {
                    (Self::Const(x), Self::Const(y)) => Self::Const((*x).min(*y)),
                    _ => Self::Min(Box::new(a), Box::new(b)),
                }
            }
            Self::AlignUp { value, align } => {
                let value = value.simplify();
                if *align == 1 {
                    return value;
                }
                if let Self::Const(v) = value {
                    if *align > 0 {
                        if let Some(aligned) = v.checked_next_multiple_of(*align) {
                            return Self::Const(aligned);
                        }
                    }
                }
                Self::AlignUp {
                    value: Box::new(value),
                    align: *align,
                }
            }
            Self::Shl(inner, shift) => {
                let inner = inner.simplify();
                if *shift == 0 {
                    return inner;
                }
                if let Self::Const(v) = inner {
                    if *shift < 64 && (v >> (64 - *shift)) == 0 {
                        return Self::Const(v << *shift);
                    }
                }
                Self::Shl(Box::new(inner), *shift)
            }
            Self::Shr(inner, shift) => {
                let inner = inner.simplify();
                if *shift == 0 {
                    return inner;
                }
                if let Self::Const(v) = inner {
                    if *shift < 64 {
                        return Self::Const(v >> *shift);
                    }
                }
                Self::Shr(Box::new(inner), *shift)
            }
        }
    }

    /// Constant-fold this expression for a statically known `K = k`, guaranteeing
    /// exact `u64` equivalence with evaluating the symbolic expression at `K = k`.
    pub fn simplify_for_const_k(&self, k: u64) -> Self {
        self.substitute_param(AddrParam::K, k).simplify()
    }

    /// Strictly checked 64-bit evaluation for host verification and tests.
    pub fn eval_u64(&self, env: &AddrEnv) -> Result<u64, String> {
        match self {
            Self::Const(v) => Ok(*v),
            Self::Param(p) => env
                .get(*p)
                .ok_or_else(|| format!("unbound address parameter {p:?}")),
            Self::Add(a, b) => {
                let lhs = a.eval_u64(env)?;
                let rhs = b.eval_u64(env)?;
                lhs.checked_add(rhs)
                    .ok_or_else(|| format!("u64 add overflow: {lhs} + {rhs}"))
            }
            Self::Sub(a, b) => {
                let lhs = a.eval_u64(env)?;
                let rhs = b.eval_u64(env)?;
                lhs.checked_sub(rhs)
                    .ok_or_else(|| format!("u64 sub underflow: {lhs} - {rhs}"))
            }
            Self::Mul(a, b) => {
                let lhs = a.eval_u64(env)?;
                let rhs = b.eval_u64(env)?;
                lhs.checked_mul(rhs)
                    .ok_or_else(|| format!("u64 mul overflow: {lhs} * {rhs}"))
            }
            Self::Div(a, b) => {
                let lhs = a.eval_u64(env)?;
                let rhs = b.eval_u64(env)?;
                if rhs == 0 {
                    return Err(format!("u64 division by zero: {lhs} / 0"));
                }
                Ok(lhs / rhs)
            }
            Self::Rem(a, b) => {
                let lhs = a.eval_u64(env)?;
                let rhs = b.eval_u64(env)?;
                if rhs == 0 {
                    return Err(format!("u64 remainder by zero: {lhs} % 0"));
                }
                Ok(lhs % rhs)
            }
            Self::Min(a, b) => {
                let lhs = a.eval_u64(env)?;
                let rhs = b.eval_u64(env)?;
                Ok(lhs.min(rhs))
            }
            Self::AlignUp { value, align } => {
                let v = value.eval_u64(env)?;
                if *align == 0 {
                    return Err(format!("u64 align_up by zero for value {v}"));
                }
                v.checked_next_multiple_of(*align)
                    .ok_or_else(|| format!("u64 align_up overflow: align_up({v}, {align})"))
            }
            Self::Shl(inner, shift) => {
                let v = inner.eval_u64(env)?;
                if *shift >= 64 {
                    return Err(format!("u64 shl shift out of range: {v} << {shift}"));
                }
                if *shift > 0 && (v >> (64 - *shift)) != 0 {
                    return Err(format!("u64 shl overflow: {v} << {shift}"));
                }
                Ok(v << *shift)
            }
            Self::Shr(inner, shift) => {
                let v = inner.eval_u64(env)?;
                if *shift >= 64 {
                    return Err(format!("u64 shr shift out of range: {v} >> {shift}"));
                }
                Ok(v >> *shift)
            }
        }
    }
}

/// Symbolic 64-bit row/plane/tile/matrix geometry for a stored representation.
///
/// All expressions are parameterized by [`AddrParam::K`] (and [`AddrParam::N`] for
/// `stored_rows` / `matrix_stride_bytes`) and can be folded to constants when `K` is
/// statically known via [`Self::simplify_for_const_k`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct SymbolicPackedGeometry {
    pub tile_rows: u64,
    pub group_elems: u64,
    pub group_multiple: u64,
    pub row_alignment: u64,
    pub row_groups: AddrExpr64,
    pub plane_byte_offsets: Vec<AddrExpr64>,
    pub plane_byte_lens: Vec<AddrExpr64>,
    pub row_stride_bytes: AddrExpr64,
    pub tile_stride_bytes: AddrExpr64,
    pub stored_rows: AddrExpr64,
    pub matrix_stride_bytes: AddrExpr64,
}

impl SymbolicPackedGeometry {
    /// Constant-fold all geometry expressions for a statically known `K = k`.
    pub fn simplify_for_const_k(&self, k: u64) -> Self {
        Self {
            tile_rows: self.tile_rows,
            group_elems: self.group_elems,
            group_multiple: self.group_multiple,
            row_alignment: self.row_alignment,
            row_groups: self.row_groups.simplify_for_const_k(k),
            plane_byte_offsets: self
                .plane_byte_offsets
                .iter()
                .map(|e| e.simplify_for_const_k(k))
                .collect(),
            plane_byte_lens: self
                .plane_byte_lens
                .iter()
                .map(|e| e.simplify_for_const_k(k))
                .collect(),
            row_stride_bytes: self.row_stride_bytes.simplify_for_const_k(k),
            tile_stride_bytes: self.tile_stride_bytes.simplify_for_const_k(k),
            stored_rows: self.stored_rows.clone(),
            matrix_stride_bytes: self.matrix_stride_bytes.simplify_for_const_k(k),
        }
    }

    pub fn eval_row_groups(&self, k: u64) -> Result<u64, String> {
        self.row_groups.eval_u64(&AddrEnv::new().with_k(k))
    }

    pub fn eval_plane_byte_offset(&self, k: u64, plane_idx: usize) -> Result<u64, String> {
        let expr = self
            .plane_byte_offsets
            .get(plane_idx)
            .ok_or_else(|| format!("plane index {plane_idx} out of bounds"))?;
        expr.eval_u64(&AddrEnv::new().with_k(k))
    }

    pub fn eval_plane_byte_len(&self, k: u64, plane_idx: usize) -> Result<u64, String> {
        let expr = self
            .plane_byte_lens
            .get(plane_idx)
            .ok_or_else(|| format!("plane index {plane_idx} out of bounds"))?;
        expr.eval_u64(&AddrEnv::new().with_k(k))
    }

    /// Evaluate the byte offset of `plane_idx` within a `[n, k]` matrix
    /// (supports both row-interleaved `PackedRows` planes and matrix-planar
    /// 2D `ExternalGrid` planes whose scale plane offset depends on `N`).
    pub fn eval_matrix_plane_byte_offset(
        &self,
        n: u64,
        k: u64,
        plane_idx: usize,
    ) -> Result<u64, String> {
        let expr = self
            .plane_byte_offsets
            .get(plane_idx)
            .ok_or_else(|| format!("plane index {plane_idx} out of bounds"))?;
        expr.eval_u64(&AddrEnv::new().with_n(n).with_k(k))
    }

    /// Evaluate the byte length of `plane_idx` for a `[n, k]` matrix.
    pub fn eval_matrix_plane_byte_len(
        &self,
        n: u64,
        k: u64,
        plane_idx: usize,
    ) -> Result<u64, String> {
        let expr = self
            .plane_byte_lens
            .get(plane_idx)
            .ok_or_else(|| format!("plane index {plane_idx} out of bounds"))?;
        expr.eval_u64(&AddrEnv::new().with_n(n).with_k(k))
    }

    pub fn eval_row_stride_bytes(&self, k: u64) -> Result<u64, String> {
        self.row_stride_bytes.eval_u64(&AddrEnv::new().with_k(k))
    }

    pub fn eval_tile_stride_bytes(&self, k: u64) -> Result<u64, String> {
        self.tile_stride_bytes.eval_u64(&AddrEnv::new().with_k(k))
    }

    pub fn eval_matrix_stride_bytes(&self, n: u64, k: u64) -> Result<u64, String> {
        self.matrix_stride_bytes
            .eval_u64(&AddrEnv::new().with_n(n).with_k(k))
    }
}

/// Internal storage-layout classification derived solely from [`RepresentationKind`].
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
enum AddressStorageKind {
    /// Contiguous row-major dense, single-plane external, or packet stream (`tile_rows == 1`, single plane).
    Contiguous {
        group_elems: u64,
        bytes_per_group: u64,
    },
    /// Two-plane external companion-grid layout (`ExternalPacketLayout { planes: Some(GridPlanes) }`):
    /// - Plane 0 (codes): `N * ceil_div(K, group_elems) * code_bytes` contiguous row-major code bytes.
    /// - Plane 1 (scales): immediately following plane 0 at offset `N * row_stride_bytes`,
    ///   `ceil_div(N, tile_rows) * ceil_div(K, tile_cols) * scale_bytes` scale bytes.
    ExternalGrid {
        group_elems: u64,
        code_bytes: u64,
        scale_bytes: u64,
        tile_rows: u64,
        tile_cols: u64,
    },
    /// Split-plane resident row layout (`@mma16`, `@rows16`, `@rows32`, `@rows8`).
    PackedRows(PackedRowLayout),
}

/// Single-owner symbolic mapping from an `@mma16` intra-tile row (`0..16`) to its
/// physical `TileFactors` record slot (`0..16`): `(row % 8) * 2 + (row / 8)`.
///
/// Pairing `r` (`0..8`) with `r + 8` places both rows at adjacent record slots
/// `(2 * r, 2 * r + 1)` inside the same 16-row `@mma16` tile.
#[inline]
fn mma16_tile_factor_record_slot_expr(r: AddrExpr64) -> AddrExpr64 {
    r.clone().rem_const(8).mul_const(2).add(r.div_const(8))
}

/// Evaluate the single-owner [`mma16_tile_factor_record_slot_expr`] mapping at a
/// concrete intra-tile row (`0..16`).
#[inline]
pub fn mma16_tile_factor_record_slot(row_in_tile: u64) -> u64 {
    mma16_tile_factor_record_slot_expr(AddrExpr64::Const(row_in_tile))
        .eval_u64(&AddrEnv::default())
        .expect("constant mma16 tile factor record slot is always defined")
}

/// Single-owner physical layout descriptor for a paired half-tile segment of an
/// `@mma16` `TileFactors` plane (`packets_per_sb == 1`).
///
/// Guarantees by construction that for any base row `pair_base` aligned to `pairs`
/// inside the lower half of a 16-row `@mma16` tile (`half_tile == 8`,
/// `half_tile % pairs == 0`), all `2 * pairs` logical rows
/// `[pair_base + 0..pairs, pair_base + half_tile..half_tile + pairs]` reside in
/// the same 16-row physical `@mma16` tile (which is always padded to all 16
/// physical rows). One hoisted base address at `pair_base` therefore serves every
/// logical slot `r in 0..(2 * pairs)` at exact byte delta `row_byte_deltas[r]`
/// within `0..readable_span_bytes`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PairedTileFactorSpan {
    /// Exact byte offset from the `pair_base` record for each logical row slot
    /// `r in 0..(2 * pairs)` (first half `0..pairs`, second half `pairs..2*pairs`).
    pub row_byte_deltas: Vec<u32>,
    /// Contiguous readable physical byte span starting at `pair_base` within the
    /// 16-row `@mma16` tile (`2 * pairs * bytes_per_group`).
    pub readable_span_bytes: u32,
    /// Physical byte stride between consecutive K-groups (`16 * bytes_per_group`).
    pub k_group_stride_bytes: u32,
    /// Single-record byte width (`bytes_per_group`).
    pub bytes_per_group: u32,
}

/// Single-owner, checked 64-bit symbolic physical address plan for an [`OperandFormat`].
///
/// Unifies row/plane/tile/matrix stride geometry and per-lane / per-element byte & bit
/// addressing across `PackedRows` (`@mma16` both `fp4_mma` and standard `m16n8k16`,
/// `@rows16`, `@rows32`, `@rows8`), `Packed`, `External`, and `Dense` representations
/// with zero format-name hardcoding.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct PhysicalAddressPlan {
    storage: AddressStorageKind,
    geometry: SymbolicPackedGeometry,
    const_k: Option<u64>,
}

impl PhysicalAddressPlan {
    /// Derive a [`PhysicalAddressPlan`] directly from an [`OperandFormat`].
    pub fn from_format(format: &OperandFormat) -> Result<Self, String> {
        Self::from_representation_kind(format.kind())
    }

    /// True iff within-matrix plane/row/tile addressing depends on the matrix's
    /// physical row count (`AddrParam::N`), as in matrix-planar layouts where
    /// secondary planes follow all `N` rows of primary planes.
    pub fn plane_offsets_depend_on_n(&self) -> bool {
        self.geometry
            .plane_byte_offsets
            .iter()
            .any(|e| e.uses_param(AddrParam::N))
            || self.geometry.row_stride_bytes.uses_param(AddrParam::N)
            || self.geometry.tile_stride_bytes.uses_param(AddrParam::N)
    }

    /// Derive a [`PhysicalAddressPlan`] directly from a registry [`RepresentationKind`].
    pub fn from_representation_kind(kind: &RepresentationKind) -> Result<Self, String> {
        let k_sym = AddrExpr64::param(AddrParam::K);
        let n_sym = AddrExpr64::param(AddrParam::N);

        match kind {
            RepresentationKind::Dense(dtype) => {
                let elem_bytes = u64::from(dense_dtype_bytes(*dtype));
                let geometry = build_contiguous_geometry(1, elem_bytes, k_sym, n_sym);
                Ok(Self {
                    storage: AddressStorageKind::Contiguous {
                        group_elems: 1,
                        bytes_per_group: elem_bytes,
                    },
                    geometry,
                    const_k: None,
                })
            }
            RepresentationKind::External(ext) => {
                let group_elems = u64::from(ext.logical_group);
                let packet_size = u64::from(ext.packet_size);
                if group_elems == 0 || packet_size == 0 {
                    return Err(format!(
                        "invalid External geometry: group={group_elems}, packet_size={packet_size}"
                    ));
                }
                match ext.planes {
                    None => {
                        let geometry =
                            build_contiguous_geometry(group_elems, packet_size, k_sym, n_sym);
                        Ok(Self {
                            storage: AddressStorageKind::Contiguous {
                                group_elems,
                                bytes_per_group: packet_size,
                            },
                            geometry,
                            const_k: None,
                        })
                    }
                    Some(planes) => {
                        let scale_bytes = u64::from(planes.scale_bytes);
                        let tile_rows = u64::from(planes.tile[0]);
                        let tile_cols = u64::from(planes.tile[1]);
                        if scale_bytes == 0
                            || packet_size <= scale_bytes
                            || tile_rows == 0
                            || tile_cols == 0
                        {
                            return Err(format!(
                                "invalid External GridPlanes geometry: packet_size={packet_size}, \
                                 scale_bytes={scale_bytes}, tile=[{tile_rows}, {tile_cols}]"
                            ));
                        }
                        let code_bytes = packet_size - scale_bytes;
                        let geometry = build_external_grid_geometry(
                            group_elems,
                            code_bytes,
                            scale_bytes,
                            tile_rows,
                            tile_cols,
                            k_sym,
                            n_sym,
                        );
                        Ok(Self {
                            storage: AddressStorageKind::ExternalGrid {
                                group_elems,
                                code_bytes,
                                scale_bytes,
                                tile_rows,
                                tile_cols,
                            },
                            geometry,
                            const_k: None,
                        })
                    }
                }
            }
            RepresentationKind::Packed(packet) => {
                let group_elems = u64::from(packet.group);
                let bytes_per_group = u64::from(packet.packet_size);
                if group_elems == 0 || bytes_per_group == 0 {
                    return Err(format!(
                        "invalid PackedPacketLayout geometry: group={group_elems}, packet_size={bytes_per_group}"
                    ));
                }
                let geometry =
                    build_contiguous_geometry(group_elems, bytes_per_group, k_sym, n_sym);
                Ok(Self {
                    storage: AddressStorageKind::Contiguous {
                        group_elems,
                        bytes_per_group,
                    },
                    geometry,
                    const_k: None,
                })
            }
            RepresentationKind::PackedRows(row_layout) => {
                let geometry = build_packed_rows_geometry(row_layout, k_sym, n_sym)?;
                Ok(Self {
                    storage: AddressStorageKind::PackedRows(row_layout.clone()),
                    geometry,
                    const_k: None,
                })
            }
        }
    }

    pub fn geometry(&self) -> &SymbolicPackedGeometry {
        &self.geometry
    }

    pub fn plane_count(&self) -> usize {
        self.geometry.plane_byte_offsets.len()
    }

    pub const fn tile_rows(&self) -> u64 {
        self.geometry.tile_rows
    }

    pub const fn group_elems(&self) -> u64 {
        self.geometry.group_elems
    }

    pub const fn const_k(&self) -> Option<u64> {
        self.const_k
    }

    /// Return a constant-folded plan specialized for statically known `K = k`,
    /// guaranteeing exact `u64` equivalence with the symbolic-`K` plan.
    pub fn simplify_for_const_k(&self, k: u64) -> Self {
        Self {
            storage: self.storage.clone(),
            geometry: self.geometry.simplify_for_const_k(k),
            const_k: Some(k),
        }
    }

    /// Symbolic `row_groups(k)`: `ceil_div(k, group_elems)` rounded up to `group_multiple`.
    pub fn row_groups(&self, k: AddrExpr64) -> AddrExpr64 {
        self.geometry
            .row_groups
            .substitute_expr(AddrParam::K, &k)
            .simplify()
    }

    /// Symbolic payload byte length of `plane_idx` in one row for extent `k`.
    pub fn plane_byte_len(&self, k: AddrExpr64, plane_idx: usize) -> Result<AddrExpr64, String> {
        let expr = self
            .geometry
            .plane_byte_lens
            .get(plane_idx)
            .ok_or_else(|| {
                format!(
                    "plane index {plane_idx} out of bounds (planes = {})",
                    self.plane_count()
                )
            })?;
        Ok(expr.substitute_expr(AddrParam::K, &k).simplify())
    }

    /// Symbolic byte offset of `plane_idx` within one row for extent `k`
    /// (aligned to `ROW_ALIGNMENT` for `PackedRows`).
    pub fn plane_byte_offset(&self, k: AddrExpr64, plane_idx: usize) -> Result<AddrExpr64, String> {
        let expr = self
            .geometry
            .plane_byte_offsets
            .get(plane_idx)
            .ok_or_else(|| {
                format!(
                    "plane index {plane_idx} out of bounds (planes = {})",
                    self.plane_count()
                )
            })?;
        Ok(expr.substitute_expr(AddrParam::K, &k).simplify())
    }

    /// Symbolic 64-bit row stride in bytes for extent `k` (aligned to `ROW_ALIGNMENT`
    /// for `PackedRows`; unpadded contiguous bytes for `Dense`/`Packed`/`External`).
    pub fn row_stride_bytes(&self, k: AddrExpr64) -> AddrExpr64 {
        self.geometry
            .row_stride_bytes
            .substitute_expr(AddrParam::K, &k)
            .simplify()
    }

    /// Symbolic 64-bit tile stride in bytes (`row_stride_bytes(k) * tile_rows`).
    pub fn tile_stride_bytes(&self, k: AddrExpr64) -> AddrExpr64 {
        self.geometry
            .tile_stride_bytes
            .substitute_expr(AddrParam::K, &k)
            .simplify()
    }

    /// Symbolic 64-bit matrix stride in bytes (`stored_rows(n) * row_stride_bytes(k)`),
    /// strictly 64-bit — never narrowing to `u32`.
    pub fn matrix_stride_bytes(&self, n: AddrExpr64, k: AddrExpr64) -> AddrExpr64 {
        self.geometry
            .matrix_stride_bytes
            .substitute_expr(AddrParam::N, &n)
            .substitute_expr(AddrParam::K, &k)
            .simplify()
    }

    /// Bind this canonical format address plan to a [`BoundViewOrigin`]
    /// (contiguous offset, pitched/broadcast strides, indirect expert record table,
    /// or slab table) so all view kinds share one 64-bit address plan.
    pub fn bind(self, origin: BoundViewOrigin) -> Result<BoundPhysicalView, String> {
        BoundPhysicalView::new(self, origin)
    }

    /// Symbolic byte offset of `plane_idx` within a `[n, k]` matrix.
    pub fn matrix_plane_byte_offset(
        &self,
        n: AddrExpr64,
        k: AddrExpr64,
        plane_idx: usize,
    ) -> Result<AddrExpr64, String> {
        let expr = self
            .geometry
            .plane_byte_offsets
            .get(plane_idx)
            .ok_or_else(|| {
                format!(
                    "plane index {plane_idx} out of bounds (planes = {})",
                    self.plane_count()
                )
            })?;
        Ok(expr
            .substitute_expr(AddrParam::N, &n)
            .substitute_expr(AddrParam::K, &k)
            .simplify())
    }

    /// Symbolic byte length of `plane_idx` for a `[n, k]` matrix.
    pub fn matrix_plane_byte_len(
        &self,
        n: AddrExpr64,
        k: AddrExpr64,
        plane_idx: usize,
    ) -> Result<AddrExpr64, String> {
        let expr = self
            .geometry
            .plane_byte_lens
            .get(plane_idx)
            .ok_or_else(|| {
                format!(
                    "plane index {plane_idx} out of bounds (planes = {})",
                    self.plane_count()
                )
            })?;
        Ok(expr
            .substitute_expr(AddrParam::N, &n)
            .substitute_expr(AddrParam::K, &k)
            .simplify())
    }

    /// Symbolic 64-bit byte offset for `(batch, row, k_group, plane_idx)`.
    ///
    /// Handles `@mma16` (both `fp4_mma` SM120 B-fragment and standard `m16n8k16`
    /// A-fragment, plus `TileFactors` and `Groups`), `@rows16`, `@rows32`, `@rows8`,
    /// 2D companion-grid `External` (`plane_idx == 0` codes, `plane_idx == 1` scale grid),
    /// and contiguous `Packet`/`External`/`Dense` layouts.
    ///
    /// For code planes, returns the exact byte offset of the first column of `k_group`
    /// (`col_k = k_group * group_elems`) for `(batch, row)` — delegating directly to
    /// [`Self::code_element_byte_and_bit_shift`] as single owner.
    pub fn tile_and_lane_byte_offset(
        &self,
        batch: AddrExpr64,
        row: AddrExpr64,
        k_group: AddrExpr64,
        plane_idx: usize,
    ) -> Result<AddrExpr64, String> {
        if plane_idx >= self.plane_count() {
            return Err(format!(
                "plane index {plane_idx} out of bounds (planes = {})",
                self.plane_count()
            ));
        }

        match &self.storage {
            AddressStorageKind::Contiguous {
                bytes_per_group, ..
            } => {
                let intra = row
                    .mul(self.geometry.row_stride_bytes.clone())
                    .add(k_group.mul_const(*bytes_per_group));
                Ok(add_matrix_base(batch, &self.geometry.matrix_stride_bytes, intra).simplify())
            }
            AddressStorageKind::ExternalGrid {
                group_elems,
                code_bytes,
                scale_bytes,
                tile_rows,
                tile_cols,
            } => {
                let intra = match plane_idx {
                    0 => row
                        .mul(self.geometry.row_stride_bytes.clone())
                        .add(k_group.mul_const(*code_bytes)),
                    1 => {
                        let scale_plane_base = self.geometry.plane_byte_offsets[1].clone();
                        let k_expr = self
                            .const_k
                            .map(AddrExpr64::Const)
                            .unwrap_or_else(|| AddrExpr64::param(AddrParam::K));
                        let scale_tiles_k = k_expr.ceil_div_const(*tile_cols);
                        let tile_r = row.div_const(*tile_rows);
                        let tile_c = if *tile_cols % *group_elems == 0 {
                            k_group.div_const(*tile_cols / *group_elems)
                        } else {
                            k_group.mul_const(*group_elems).div_const(*tile_cols)
                        };
                        let tile_idx = tile_r.mul(scale_tiles_k).add(tile_c);
                        scale_plane_base.add(tile_idx.mul_const(*scale_bytes))
                    }
                    _ => unreachable!("plane_idx checked against plane_count() == 2"),
                };
                Ok(add_matrix_base(batch, &self.geometry.matrix_stride_bytes, intra).simplify())
            }
            AddressStorageKind::PackedRows(row_layout) => {
                let plane = &row_layout.planes[plane_idx];
                match &plane.content {
                    RowPlaneContent::Codes { .. }
                    | RowPlaneContent::Grids { .. }
                    | RowPlaneContent::GridHigh { .. } => {
                        let col_k = k_group.mul_const(self.geometry.group_elems);
                        let (byte_off, _bit_shift) = self.code_element_byte_and_bit_shift(
                            batch,
                            row,
                            col_k,
                            plane_idx,
                        )?;
                        Ok(byte_off)
                    }
                    RowPlaneContent::Records { .. } => {
                        let tile_idx = row.div_const(MMA_TILE_ROWS);
                        let entries = row_layout.record_entry_bytes();
                        let intra = tile_idx
                            .mul(self.geometry.tile_stride_bytes.clone())
                            .add(k_group.mul_const(entries));
                        Ok(add_matrix_base(batch, &self.geometry.matrix_stride_bytes, intra)
                            .simplify())
                    }
                    RowPlaneContent::Groups { .. } | RowPlaneContent::TileFactors { .. } => {
                        let group_bytes = u64::from(plane.bytes_per_group);
                        let plane_off = self.geometry.plane_byte_offsets[plane_idx].clone();
                        let tile_rows = self.geometry.tile_rows;
                        let tile_idx = row.clone().div_const(tile_rows);
                        let r = row.clone().rem_const(tile_rows);
                        let tile_off = tile_idx.mul(self.geometry.tile_stride_bytes.clone());

                        let intra = match (&row_layout.layout, &plane.content) {
                            (Layout::Rows16, _) => tile_off
                                .add(plane_off)
                                .add(k_group.mul_const(group_bytes)),
                            (Layout::Rows8, RowPlaneContent::Groups { .. }) => {
                                // `span_byte`: start of the 8-row group span.
                                tile_off
                                    .add(plane_off.mul_const(tile_rows))
                                    .add(k_group.mul_const(group_bytes * tile_rows))
                            }
                            (Layout::Rows32, RowPlaneContent::Groups { .. }) => {
                                let plane_bpr = self.geometry.plane_byte_lens[plane_idx].clone();
                                tile_off
                                    .add(plane_off.mul_const(ROWS32_TILE_ROWS))
                                    .add(r.mul(plane_bpr))
                                    .add(k_group.mul_const(group_bytes))
                            }
                            (Layout::Mma16, RowPlaneContent::TileFactors { .. }) => {
                                let packets_per_sb =
                                    (256u64 / u64::from(row_layout.packet.group)).max(1);
                                let rec_factor = mma16_tile_factor_record_slot_expr(r);
                                let plane_off_tile = plane_off.mul_const(MMA_TILE_ROWS);
                                if packets_per_sb == 1 {
                                    tile_off
                                        .add(plane_off_tile)
                                        .add(k_group.mul_const(group_bytes * MMA_TILE_ROWS))
                                        .add(rec_factor.mul_const(group_bytes))
                                } else {
                                    let sb = k_group.clone().div_const(packets_per_sb);
                                    let within_sb = k_group.rem_const(packets_per_sb);
                                    let rem_groups = self
                                        .geometry
                                        .row_groups
                                        .clone()
                                        .sub(sb.clone().mul_const(packets_per_sb));
                                    let sb_packets =
                                        AddrExpr64::Const(packets_per_sb).min(rem_groups);
                                    let sb_row_bytes = sb_packets.mul_const(group_bytes);
                                    tile_off
                                        .add(plane_off_tile)
                                        .add(
                                            sb.mul_const(
                                                packets_per_sb * group_bytes * MMA_TILE_ROWS,
                                            ),
                                        )
                                        .add(rec_factor.mul(sb_row_bytes))
                                        .add(within_sb.mul_const(group_bytes))
                                }
                            }
                            (Layout::Mma16, RowPlaneContent::Groups { .. }) => row
                                .mul(self.geometry.row_stride_bytes.clone())
                                .add(plane_off)
                                .add(k_group.mul_const(group_bytes)),
                            (layout, content) => {
                                return Err(format!(
                                    "unsupported PackedRowLayout plane ({layout:?}, {content:?})"
                                ));
                            }
                        };
                        Ok(add_matrix_base(batch, &self.geometry.matrix_stride_bytes, intra)
                            .simplify())
                    }
                }
            }
        }
    }

    /// Resolve the single-owner [`PairedTileFactorSpan`] for a `Layout::Mma16`
    /// `TileFactors` plane (`packets_per_sb == 1`) under a paired half-tile warp
    /// layout `(half_tile, pairs)`.
    ///
    /// Validates structurally that:
    /// - storage is `PackedRows(Layout::Mma16)` with `packets_per_sb == 1`,
    /// - `plane_idx` is a `RowPlaneContent::TileFactors` plane,
    /// - `half_tile == MMA_TILE_ROWS / 2` (`8`),
    /// - `pairs >= 1` and `half_tile % pairs == 0` so every aligned warp's
    ///   first-half and second-half rows stay strictly inside one 16-row tile.
    ///
    /// Returns `Ok(None)` if the plane/layout/warp pairing is not eligible, or
    /// `Err` if `plane_idx` is out of bounds.
    pub fn mma16_paired_tile_factor_span(
        &self,
        plane_idx: usize,
        half_tile: u32,
        pairs: usize,
    ) -> Result<Option<PairedTileFactorSpan>, String> {
        let AddressStorageKind::PackedRows(row_layout) = &self.storage else {
            return Ok(None);
        };
        let plane = row_layout.planes.get(plane_idx).ok_or_else(|| {
            format!(
                "plane index {plane_idx} out of bounds (planes = {})",
                row_layout.planes.len()
            )
        })?;
        if row_layout.layout != Layout::Mma16
            || !matches!(plane.content, RowPlaneContent::TileFactors { .. })
        {
            return Ok(None);
        }
        let packets_per_sb = (256u64 / u64::from(row_layout.packet.group)).max(1);
        if packets_per_sb != 1 {
            return Ok(None);
        }
        let expected_half = (MMA_TILE_ROWS / 2) as u32;
        if half_tile != expected_half || pairs == 0 || !(expected_half as usize).is_multiple_of(pairs)
        {
            return Ok(None);
        }
        let bpg = plane.bytes_per_group;
        let mut row_byte_deltas = Vec::with_capacity(2 * pairs);
        for p in 0..pairs {
            let slot = mma16_tile_factor_record_slot(p as u64) as u32;
            row_byte_deltas.push(slot.saturating_mul(bpg));
        }
        for p in 0..pairs {
            let slot = mma16_tile_factor_record_slot(u64::from(half_tile) + p as u64) as u32;
            row_byte_deltas.push(slot.saturating_mul(bpg));
        }
        let readable_span_bytes = ((2 * pairs) as u32).saturating_mul(bpg);
        let k_group_stride_bytes = (MMA_TILE_ROWS as u32).saturating_mul(bpg);
        Ok(Some(PairedTileFactorSpan {
            row_byte_deltas,
            readable_span_bytes,
            k_group_stride_bytes,
            bytes_per_group: bpg,
        }))
    }

    /// Exact 64-bit `(byte_offset, bit_shift)` for element `(batch, row, col_k)` in a
    /// `PackedRows` code / grid plane, matching `PackedRowLayout::code_bit` bit-for-bit
    /// across `@mma16` (both `fp4_mma` and standard `m16n8k16`), `@rows16`, `@rows32`,
    /// and `@rows8`.
    pub fn code_element_byte_and_bit_shift(
        &self,
        batch: AddrExpr64,
        row: AddrExpr64,
        col_k: AddrExpr64,
        plane_idx: usize,
    ) -> Result<(AddrExpr64, AddrExpr64), String> {
        let AddressStorageKind::PackedRows(row_layout) = &self.storage else {
            return Err("code_element_byte_and_bit_shift requires a PackedRows layout".to_string());
        };
        let plane = row_layout.planes.get(plane_idx).ok_or_else(|| {
            format!(
                "plane index {plane_idx} out of bounds (planes = {})",
                row_layout.planes.len()
            )
        })?;
        let (bits, is_grid, unit) = match plane.content {
            RowPlaneContent::Codes { bits, .. } => (u64::from(bits), false, 1u64),
            RowPlaneContent::Grids { bits, .. } => (u64::from(bits), true, 1u64),
            RowPlaneContent::GridHigh { bits, .. } => {
                (u64::from(bits), true, u64::from(GRID_VALUES))
            }
            _ => {
                return Err(format!(
                    "plane {plane_idx} ('{}') is not a code/grid plane",
                    plane.name
                ))
            }
        };

        let tile_rows = self.geometry.tile_rows;
        let tile_idx = row.clone().div_const(tile_rows);
        let r = row.rem_const(tile_rows);
        let tile_base = add_matrix_base(
            batch,
            &self.geometry.matrix_stride_bytes,
            tile_idx.mul(self.geometry.tile_stride_bytes.clone()),
        );
        let plane_off = self.geometry.plane_byte_offsets[plane_idx].clone();

        match row_layout.layout {
            Layout::Mma16 => {
                let plane_off_tile = plane_off.mul_const(MMA_TILE_ROWS);
                let block = col_k.clone().div_const(MMA_KBLOCK);
                let c = col_k.rem_const(MMA_KBLOCK);
                if is_grid {
                    let units_per_kblock = MMA_KBLOCK / unit;
                    let total_bits = block
                        .mul_const(MMA_TILE_ROWS)
                        .add(r)
                        .mul_const(units_per_kblock)
                        .add(c.div_const(unit))
                        .mul_const(bits);
                    let byte_off = tile_base
                        .add(plane_off_tile)
                        .add(total_bits.clone().div_const(8))
                        .simplify();
                    let bit_shift = total_bits.rem_const(8).simplify();
                    return Ok((byte_off, bit_shift));
                }
                let r_lo = r.clone().rem_const(8);
                let r_hi = r.div_const(8);
                if row_layout.fp4_mma {
                    let lane = r_lo
                        .mul_const(4)
                        .add(c.clone().rem_const(32).div_const(8));
                    let word = c.clone().div_const(32).mul_const(2).add(r_hi);
                    let nib = c.rem_const(8);
                    let frag_byte = block
                        .mul_const(MMA_LANES)
                        .add(lane)
                        .mul_const(4 * bits)
                        .add(word.mul_const(bits));
                    let nib_bits = nib.mul_const(bits);
                    let byte_off = tile_base
                        .add(plane_off_tile)
                        .add(frag_byte)
                        .add(nib_bits.clone().div_const(8))
                        .simplify();
                    let bit_shift = nib_bits.rem_const(8).simplify();
                    Ok((byte_off, bit_shift))
                } else {
                    let step = c.clone().div_const(MMA_STEP);
                    let k = c.rem_const(MMA_STEP);
                    let lane = r_lo
                        .mul_const(4)
                        .add(k.clone().rem_const(8).div_const(2));
                    let slot = k
                        .clone()
                        .div_const(8)
                        .mul_const(2)
                        .add(r_hi)
                        .add(k.rem_const(2).mul_const(4));
                    let frag_byte = block
                        .mul_const(MMA_LANES)
                        .add(lane)
                        .mul_const(4 * bits)
                        .add(step.mul_const(bits));
                    let slot_bits = slot.mul_const(bits);
                    let byte_off = tile_base
                        .add(plane_off_tile)
                        .add(frag_byte)
                        .add(slot_bits.clone().div_const(8))
                        .simplify();
                    let bit_shift = slot_bits.rem_const(8).simplify();
                    Ok((byte_off, bit_shift))
                }
            }
            Layout::Rows16 => {
                let col_bits = col_k.div_const(unit).mul_const(bits);
                let byte_off = tile_base
                    .add(plane_off)
                    .add(col_bits.clone().div_const(8))
                    .simplify();
                let bit_shift = col_bits.rem_const(8).simplify();
                Ok((byte_off, bit_shift))
            }
            Layout::Rows32 => {
                let chunk = ROWS32_CHUNK / unit;
                let chunk_bytes = chunk * bits / 8;
                let plane_off_tile = plane_off.mul_const(ROWS32_TILE_ROWS);
                let col_units = col_k.div_const(unit);
                let chunk_idx = col_units.clone().div_const(chunk);
                let in_chunk = col_units.rem_const(chunk);
                let in_chunk_bits = in_chunk.mul_const(bits);
                let byte_off = tile_base
                    .add(plane_off_tile)
                    .add(chunk_idx.mul_const(chunk_bytes * ROWS32_TILE_ROWS))
                    .add(r.mul_const(chunk_bytes))
                    .add(in_chunk_bits.clone().div_const(8))
                    .simplify();
                let bit_shift = in_chunk_bits.rem_const(8).simplify();
                Ok((byte_off, bit_shift))
            }
            Layout::Rows8 if !is_grid => {
                let group = u64::from(row_layout.packet.group);
                let group_bytes = u64::from(plane.bytes_per_group);
                let chunk = 32 / bits;
                let pkt = col_k.clone().div_const(group);
                let within = col_k.rem_const(group);
                let span_byte = tile_base
                    .add(plane_off.mul_const(8))
                    .add(pkt.mul_const(group_bytes * 8));
                let byte_off = span_byte
                    .add(within.clone().div_const(chunk).mul_const(32))
                    .add(r.mul_const(4))
                    .add(within.clone().rem_const(4))
                    .simplify();
                let bit_shift = within
                    .rem_const(chunk)
                    .div_const(4)
                    .mul_const(bits)
                    .simplify();
                Ok((byte_off, bit_shift))
            }
            Layout::Rows8 => {
                // Grid / GridHigh plane in `rows8`.
                let group = u64::from(row_layout.packet.group);
                let group_bytes = u64::from(plane.bytes_per_group);
                let pkt = col_k.clone().div_const(group);
                let within = col_k.rem_const(group);
                let share_byte = tile_base
                    .add(plane_off.mul_const(8))
                    .add(pkt.mul_const(group_bytes * 8))
                    .add(r.mul_const(group_bytes));
                let within_bits = within.div_const(unit).mul_const(bits);
                let byte_off = share_byte
                    .add(within_bits.clone().div_const(8))
                    .simplify();
                let bit_shift = within_bits.rem_const(8).simplify();
                Ok((byte_off, bit_shift))
            }
            Layout::Packet => Err("PackedRowLayout cannot have Layout::Packet".to_string()),
        }
    }

    /// Exact 64-bit byte offset of lane `lane`'s `(4 * bits)`-byte fragment packet
    /// for `(batch, tile_idx, k_block)` in an `@mma16` code plane (matching
    /// `ResidentRowGeometry::code_lane_byte_offset` for 4-bit `v4.u32` loads).
    pub fn mma16_code_lane_byte_offset(
        &self,
        batch: AddrExpr64,
        tile_idx: AddrExpr64,
        k_block: AddrExpr64,
        lane: AddrExpr64,
        plane_idx: usize,
    ) -> Result<AddrExpr64, String> {
        let AddressStorageKind::PackedRows(row_layout) = &self.storage else {
            return Err("mma16_code_lane_byte_offset requires a PackedRows layout".to_string());
        };
        if row_layout.layout != Layout::Mma16 {
            return Err(format!(
                "mma16_code_lane_byte_offset requires Layout::Mma16 (got {:?})",
                row_layout.layout
            ));
        }
        let plane = row_layout.planes.get(plane_idx).ok_or_else(|| {
            format!(
                "plane index {plane_idx} out of bounds (planes = {})",
                row_layout.planes.len()
            )
        })?;
        let RowPlaneContent::Codes { bits, .. } = plane.content else {
            return Err(format!(
                "plane {plane_idx} ('{}') is not a Codes plane",
                plane.name
            ));
        };
        let tile_base = add_matrix_base(
            batch,
            &self.geometry.matrix_stride_bytes,
            tile_idx.mul(self.geometry.tile_stride_bytes.clone()),
        );
        let plane_off_tile = self.geometry.plane_byte_offsets[plane_idx]
            .clone()
            .mul_const(MMA_TILE_ROWS);
        let lane_bytes = 4 * u64::from(bits);
        let rel = k_block
            .mul_const(MMA_LANES)
            .add(lane)
            .mul_const(lane_bytes);
        Ok(tile_base.add(plane_off_tile).add(rel).simplify())
    }

    /// Prove that a 16-byte vector load (`v4.u32` / `uint4` / `uvec4` / `cp.async.16b`)
    /// from `plane_idx` at `K = k` is both 16-byte aligned and has at least 16 live bytes.
    pub fn prove_window_16b(
        &self,
        k: u64,
        plane_idx: usize,
        base_aligned_16b: bool,
        live_bytes: u64,
    ) -> Result<Window16BProof, String> {
        if !base_aligned_16b {
            return Err(
                "Window16BProof rejected: base allocation is not 16-byte aligned".to_string(),
            );
        }
        if live_bytes < 16 {
            return Err(format!(
                "Window16BProof rejected: live_bytes ({live_bytes}) < 16"
            ));
        }
        let plane_off = self.geometry.eval_plane_byte_offset(k, plane_idx)?;
        if plane_off % 16 != 0 {
            return Err(format!(
                "Window16BProof rejected: plane {plane_idx} byte offset ({plane_off}) is not 16-byte aligned"
            ));
        }
        let plane_len = self.geometry.eval_plane_byte_len(k, plane_idx)?;
        if plane_len < 16 {
            return Err(format!(
                "Window16BProof rejected: plane {plane_idx} byte length ({plane_len}) < 16"
            ));
        }
        let row_stride = self
            .geometry
            .row_stride_bytes
            .eval_u64(&AddrEnv::new().with_k(k))?;
        if row_stride % 16 != 0 {
            return Err(format!(
                "Window16BProof rejected: row_stride_bytes ({row_stride}) is not 16-byte aligned"
            ));
        }
        Ok(Window16BProof {
            proven_align: 16,
            min_live_bytes: live_bytes.min(plane_len),
            _sealed: (),
        })
    }

    /// Prove per-plane alignment ([`crate::recipe::PlaneAlignProof`]), checked
    /// 64-bit total `live_byte_window` `(start_byte, end_byte_exclusive)`, and
    /// checked per-access contiguous [`LiveByteBound`] for `plane_idx` under
    /// optional static `(n, k)` and origin/pitch/slab constraints.
    ///
    /// Single-owner alignment and bounds derivation shared across contraction weights,
    /// KV-cache planes (dense & `AffineK8`/`AffineV4`), and progressive readout planes.
    ///
    /// Invariants:
    /// - Strictly checked `u64` arithmetic everywhere (never `saturating_*`).
    /// - Never conflates a known zero-byte span (`LiveByteBound::Known(0)`) with
    ///   an unknown/dynamic extent (`LiveByteBound::Dynamic`).
    /// - Never sums `stored_rows * plane_len` into a single contiguous per-access
    ///   window across padded or separate rows (e.g. two 8B rows separated by padding
    ///   yield `LiveByteBound::Known(8)`, NEVER `Known(16)`).
    #[allow(clippy::too_many_arguments)]
    pub fn prove_plane_access(
        &self,
        plane_idx: usize,
        static_n: Option<u64>,
        static_k: Option<u64>,
        origin_align_bytes: u32,
        origin_byte_offset: u64,
        pitch_bytes_override: Option<u64>,
        slab_align_bytes: u32,
        lane_contiguous: bool,
        live_bytes_override: Option<u64>,
    ) -> Result<(crate::recipe::PlaneAlignProof, (u64, u64), LiveByteBound), String> {
        if plane_idx >= self.plane_count() {
            return Err(format!(
                "plane index {plane_idx} out of bounds (planes = {})",
                self.plane_count()
            ));
        }

        let base_origin = pow2_alignment_u32(u64::from(origin_align_bytes), 1);
        let mut eff_origin_align =
            base_origin.min(pow2_alignment_u32(origin_byte_offset, base_origin));

        let group_align_bytes = match &self.storage {
            AddressStorageKind::Contiguous {
                bytes_per_group, ..
            } => pow2_alignment_u32(*bytes_per_group, 1),
            AddressStorageKind::ExternalGrid {
                code_bytes,
                scale_bytes,
                ..
            } => pow2_alignment_u32(if plane_idx == 0 { *code_bytes } else { *scale_bytes }, 1),
            AddressStorageKind::PackedRows(rl) => {
                pow2_alignment_u32(u64::from(rl.planes[plane_idx].bytes_per_group), 1)
            }
        };

        // Evaluate plane offset within a row/matrix when statically known.
        let plane_start_rel: u64 = match (static_n, static_k) {
            (Some(n), Some(k)) => {
                let off = self.geometry.eval_matrix_plane_byte_offset(n, k, plane_idx)?;
                eff_origin_align =
                    eff_origin_align.min(pow2_alignment_u32(off, eff_origin_align));
                off
            }
            (None, Some(k)) if !self.plane_offsets_depend_on_n() => {
                let off = self.geometry.eval_plane_byte_offset(k, plane_idx)?;
                eff_origin_align =
                    eff_origin_align.min(pow2_alignment_u32(off, eff_origin_align));
                off
            }
            _ => {
                let dynamic_plane_align = match &self.storage {
                    AddressStorageKind::PackedRows(_) => ROW_ALIGNMENT as u32,
                    AddressStorageKind::Contiguous { .. } => eff_origin_align,
                    AddressStorageKind::ExternalGrid { .. } => {
                        if plane_idx == 0 {
                            eff_origin_align
                        } else {
                            group_align_bytes
                        }
                    }
                };
                eff_origin_align = eff_origin_align.min(dynamic_plane_align);
                0
            }
        };

        let row_stride_align_bytes = match static_k {
            Some(k) => {
                let stride = self.geometry.eval_row_stride_bytes(k)?;
                pow2_alignment_u32(stride, eff_origin_align)
            }
            None => match &self.storage {
                AddressStorageKind::PackedRows(_) => ROW_ALIGNMENT as u32,
                AddressStorageKind::Contiguous { .. } | AddressStorageKind::ExternalGrid { .. } => {
                    group_align_bytes
                }
            },
        };

        let pitch_align_bytes = if let Some(pitch) = pitch_bytes_override {
            pow2_alignment_u32(pitch, eff_origin_align)
        } else if let (Some(n), Some(k)) = (static_n, static_k) {
            let mat_stride = self.geometry.eval_matrix_stride_bytes(n, k)?;
            pow2_alignment_u32(mat_stride, row_stride_align_bytes)
        } else {
            row_stride_align_bytes
        };

        let start_byte = origin_byte_offset
            .checked_add(plane_start_rel)
            .ok_or_else(|| {
                format!(
                    "u64 overflow computing plane start byte: {origin_byte_offset} + {plane_start_rel}"
                )
            })?;

        // Checked total span (for alias/range window) AND checked single-row/per-access
        // contiguous live byte bound (NEVER merging across padded or distinct rows!).
        let (total_span, per_access_bound): (u64, LiveByteBound) = if let Some(override_len) =
            live_bytes_override
        {
            // Explicit per-access/allocation bound: `Some(0)` is `Known(0)` (zero loads).
            let per_row_cap = match static_k {
                Some(k) if !self.plane_offsets_depend_on_n() => {
                    let row_payload = self.geometry.eval_plane_byte_len(k, plane_idx)?;
                    override_len.min(row_payload)
                }
                _ => override_len,
            };
            (override_len, LiveByteBound::Known(per_row_cap))
        } else if static_n == Some(0) || static_k == Some(0) {
            (0, LiveByteBound::Known(0))
        } else {
            match (static_n, static_k) {
                (Some(n), Some(k)) => match &self.storage {
                    AddressStorageKind::ExternalGrid {
                        scale_bytes,
                        tile_cols,
                        ..
                    } => {
                        let total = self.geometry.eval_matrix_plane_byte_len(n, k, plane_idx)?;
                        let per_row = if plane_idx == 0 {
                            self.geometry.eval_row_stride_bytes(k)?
                        } else {
                            let tiles_k = k.div_ceil(*tile_cols);
                            tiles_k.checked_mul(*scale_bytes).ok_or_else(|| {
                                format!(
                                    "u64 overflow computing ExternalGrid scale row span: {tiles_k} * {scale_bytes}"
                                )
                            })?
                        };
                        (total, LiveByteBound::Known(per_row))
                    }
                    AddressStorageKind::Contiguous { .. }
                    | AddressStorageKind::PackedRows(_) => {
                        let stored_rows = self
                            .geometry
                            .stored_rows
                            .eval_u64(&AddrEnv::new().with_n(n))?;
                        let plane_row_len = self.geometry.eval_plane_byte_len(k, plane_idx)?;
                        let total = stored_rows.checked_mul(plane_row_len).ok_or_else(|| {
                            format!(
                                "u64 overflow computing plane total span: {stored_rows} * {plane_row_len}"
                            )
                        })?;
                        // Per-access contiguous bound is strictly ONE row's live payload,
                        // never summing across padded or separate rows.
                        (total, LiveByteBound::Known(plane_row_len))
                    }
                },
                (None, Some(k)) if !self.plane_offsets_depend_on_n() => {
                    let plane_row_len = self.geometry.eval_plane_byte_len(k, plane_idx)?;
                    (plane_row_len, LiveByteBound::Known(plane_row_len))
                }
                _ => (0, LiveByteBound::Dynamic),
            }
        };

        let end_byte = start_byte.checked_add(total_span).ok_or_else(|| {
            format!("u64 overflow computing plane live_byte_window end: {start_byte} + {total_span}")
        })?;

        let proof = crate::recipe::PlaneAlignProof {
            origin_align_bytes: eff_origin_align,
            row_stride_align_bytes,
            pitch_align_bytes,
            group_align_bytes,
            slab_align_bytes: pow2_alignment_u32(u64::from(slab_align_bytes), 1),
            lane_contiguous,
        };
        Ok((proof, (start_byte, end_byte), per_access_bound))
    }
}

/// Checked per-access contiguous live byte bound for one plane access.
///
/// Explicitly separates a known zero-byte span (`Known(0)`, admitting NO loads)
/// from a statically unknown / dynamic extent (`Dynamic`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub enum LiveByteBound {
    /// Exact statically proven contiguous live bytes within a single access window
    /// (e.g. one row or one contiguous group, never summed across padded rows).
    Known(u64),
    /// Dynamic extent whose bounds must be discharged at bind time.
    Dynamic,
}

/// Largest power-of-two byte alignment dividing `bytes` (capped at `u32::MAX`).
///
/// Returns `fallback` when `bytes == 0` (zero offset or broadcast stride preserves
/// caller alignment).
#[inline]
pub const fn pow2_alignment_u32(bytes: u64, fallback: u32) -> u32 {
    if bytes == 0 {
        return fallback;
    }
    let pow2 = 1u64 << bytes.trailing_zeros();
    if pow2 > u32::MAX as u64 {
        u32::MAX
    } else {
        pow2 as u32
    }
}

/// Single-owner vector load width legality enumerator.
///
/// Given a proven [`crate::recipe::PlaneAlignProof`], atomic element width `atom_bytes`,
/// maximum natural vector width `max_width_bytes`, whether accesses step by multi-element
/// blocked strides (`is_blocked_stride`), and a checked per-access [`LiveByteBound`],
/// returns all legal `(width_bytes, legal_tail)` pairs in descending width order
/// (`16, 8, 4, 2, 1`).
///
/// Fail-closed invariants:
/// - Includes `origin_align_bytes`, `row_stride_align_bytes`, `pitch_align_bytes`,
///   `slab_align_bytes`, and (when `is_blocked_stride`) `group_align_bytes`.
/// - `LiveByteBound::Known(0)` emits ZERO loads.
/// - Never emits any width `w > live` when `live_bound == LiveByteBound::Known(live)`
///   (e.g. `atom=4, align=4, live=1` returns empty `Vec::new()`, requiring an explicit
///   masked/scalar tail rather than issuing an out-of-bounds 4B or 2B load).
pub fn legal_vector_widths_bytes(
    proof: &crate::recipe::PlaneAlignProof,
    atom_bytes: u8,
    max_width_bytes: u8,
    is_blocked_stride: bool,
    live_bound: LiveByteBound,
) -> Vec<(u8, bool)> {
    if matches!(live_bound, LiveByteBound::Known(0)) {
        return Vec::new();
    }

    let min_width = atom_bytes.max(1);
    let cap_width = if proof.lane_contiguous {
        max_width_bytes.min(16).max(min_width)
    } else {
        min_width
    };

    let mut eff_align = proof.origin_align_bytes.max(1);
    if proof.row_stride_align_bytes > 0 {
        eff_align = eff_align.min(proof.row_stride_align_bytes);
    }
    if proof.pitch_align_bytes > 0 {
        eff_align = eff_align.min(proof.pitch_align_bytes);
    }
    if proof.slab_align_bytes > 0 {
        eff_align = eff_align.min(proof.slab_align_bytes);
    }
    if is_blocked_stride && proof.group_align_bytes > 0 {
        eff_align = eff_align.min(proof.group_align_bytes);
    }

    // If the known live window is strictly smaller than one full atom (e.g. atom=4, live=1),
    // no unmasked atom load is legal — caller must reject or emit an explicit masked tail.
    if let LiveByteBound::Known(live) = live_bound {
        if live < u64::from(min_width) {
            return Vec::new();
        }
    }

    let mut out = Vec::new();
    for width in [16u8, 8, 4, 2, 1] {
        if width > cap_width || width < min_width {
            continue;
        }
        if eff_align % u32::from(width) != 0 {
            continue;
        }
        if let LiveByteBound::Known(live) = live_bound {
            if live < u64::from(width) {
                continue;
            }
        }
        let legal_tail = match live_bound {
            LiveByteBound::Known(live) => live % u64::from(width) == 0,
            LiveByteBound::Dynamic => width == min_width,
        };
        out.push((width, legal_tail));
    }

    // Alignment fallback ONLY when alignment is narrower than `min_width` (e.g. unaligned
    // offset on a 4B atom with >= 4 live bytes) AND strictly respecting `width <= live`.
    if out.is_empty() && eff_align < u32::from(min_width) {
        for width in [4u8, 2, 1] {
            if width > cap_width || eff_align % u32::from(width) != 0 {
                continue;
            }
            if let LiveByteBound::Known(live) = live_bound {
                if live < u64::from(width) {
                    continue;
                }
            }
            let legal_tail = match live_bound {
                LiveByteBound::Known(live) => live % u64::from(width) == 0,
                LiveByteBound::Dynamic => width == 1,
            };
            out.push((width, legal_tail));
        }
    }
    out
}

/// Proof witness that a 16-byte global memory access is both 16-byte aligned
/// and covers at least 16 live readable bytes within tensor bounds.
///
/// Sealed so callers can only mint it through [`PhysicalAddressPlan::prove_window_16b`]
/// or explicit checked/verified constructors.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Window16BProof {
    proven_align: u32,
    min_live_bytes: u64,
    _sealed: (),
}

impl Window16BProof {
    /// Mint a [`Window16BProof`] from static alignment, stride, offset, and live byte bounds.
    pub fn from_alignment_and_live_bytes(
        base_align: u64,
        stride_bytes: u64,
        offset_bytes: u64,
        live_bytes: u64,
    ) -> Result<Self, String> {
        if base_align < 16 || base_align % 16 != 0 {
            return Err(format!(
                "Window16BProof rejected: base_align ({base_align}) is not a multiple of 16"
            ));
        }
        if stride_bytes % 16 != 0 {
            return Err(format!(
                "Window16BProof rejected: stride_bytes ({stride_bytes}) is not a multiple of 16"
            ));
        }
        if offset_bytes % 16 != 0 {
            return Err(format!(
                "Window16BProof rejected: offset_bytes ({offset_bytes}) is not a multiple of 16"
            ));
        }
        if live_bytes < 16 {
            return Err(format!(
                "Window16BProof rejected: live_bytes ({live_bytes}) < 16"
            ));
        }
        Ok(Self {
            proven_align: base_align.min(u32::MAX as u64) as u32,
            min_live_bytes: live_bytes,
            _sealed: (),
        })
    }

    /// Mint a [`Window16BProof`] from a statically proven alignment and live byte count.
    pub fn from_proven_alignment(proven_align: u32, live_bytes: u32) -> Result<Self, String> {
        if proven_align < 16 || proven_align % 16 != 0 {
            return Err(format!(
                "Window16BProof rejected: proven_align ({proven_align}) < 16 or not 16-byte aligned"
            ));
        }
        if live_bytes < 16 {
            return Err(format!(
                "Window16BProof rejected: live_bytes ({live_bytes}) < 16"
            ));
        }
        Ok(Self {
            proven_align,
            min_live_bytes: u64::from(live_bytes),
            _sealed: (),
        })
    }

    /// Mint a [`Window16BProof`] at a verified runtime-guarded lowering site where
    /// alignment and 16-byte tail bounds are already enforced by control-flow predicates.
    pub const fn verified_runtime_guard(_reason: &'static str) -> Self {
        Self {
            proven_align: 16,
            min_live_bytes: 16,
            _sealed: (),
        }
    }

    pub const fn proven_align(self) -> u32 {
        self.proven_align
    }

    pub const fn min_live_bytes(self) -> u64 {
        self.min_live_bytes
    }
}

/// Typed 16-byte global memory access window pairing a hoisted 64-bit base pointer
/// (`Base`) and a 32-bit byte offset (`Off`) with a sealed [`Window16BProof`].
///
/// Required by `SimtBuilder::ld_global_v4_u32` and `SimtBuilder::cp_async_g2s_16b`
/// so unaligned or unproven raw `(U64, U32)` 128-bit vector loads are unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Window16B<Base, Off = u32> {
    base: Base,
    byte_offset: Off,
    proof: Window16BProof,
}

impl<Base: Copy, Off: Copy> Window16B<Base, Off> {
    /// Construct a [`Window16B`] from a verified [`Window16BProof`].
    pub const fn new(base: Base, byte_offset: Off, proof: Window16BProof) -> Self {
        Self {
            base,
            byte_offset,
            proof,
        }
    }

    /// Construct a [`Window16B`] directly from a [`PhysicalAddressPlan`] proof.
    pub fn from_plan(
        plan: &PhysicalAddressPlan,
        k: u64,
        plane_idx: usize,
        base_aligned_16b: bool,
        live_bytes: u64,
        base: Base,
        byte_offset: Off,
    ) -> Result<Self, String> {
        let proof = plan.prove_window_16b(k, plane_idx, base_aligned_16b, live_bytes)?;
        Ok(Self::new(base, byte_offset, proof))
    }

    /// Construct a [`Window16B`] from a proven static alignment and live byte count.
    pub fn from_proven_alignment(
        base: Base,
        byte_offset: Off,
        proven_align: u32,
        live_bytes: u32,
    ) -> Result<Self, String> {
        let proof = Window16BProof::from_proven_alignment(proven_align, live_bytes)?;
        Ok(Self::new(base, byte_offset, proof))
    }

    /// Construct a [`Window16B`] at an explicitly verified lowering site where
    /// 16-byte alignment and live-byte bounds are enforced by surrounding invariants.
    pub const fn verified(base: Base, byte_offset: Off, reason: &'static str) -> Self {
        Self::new(
            base,
            byte_offset,
            Window16BProof::verified_runtime_guard(reason),
        )
    }

    pub const fn base(self) -> Base {
        self.base
    }

    pub const fn byte_offset(self) -> Off {
        self.byte_offset
    }

    pub const fn proof(self) -> Window16BProof {
        self.proof
    }
}

/// Origin / memory-view binding composable onto a [`PhysicalAddressPlan`].
///
/// Separates the format's canonical intra-matrix layout ([`PhysicalAddressPlan`])
/// from how a bound tensor view locates batches, rows, or indirect expert/slab
/// records in 64-bit address space — so dense pitched/broadcast views, contiguous
/// slices, and indirect expert/slab tables all share one 64-bit address algebra.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BoundViewOrigin {
    /// Contiguous view starting at `byte_offset` bytes from the base allocation,
    /// using the plan's canonical `row_stride_bytes` and `matrix_stride_bytes`.
    Contiguous { byte_offset: u64 },
    /// Pitched / strided / broadcast view starting at `byte_offset` bytes from
    /// the base allocation, overriding outer row and batch strides (`0` stride
    /// broadcasts along that axis). Only valid for single-plane contiguous
    /// layouts (`Dense`, single-plane `External`, `Packed`).
    Pitched {
        byte_offset: u64,
        row_stride_bytes: u64,
        batch_stride_bytes: u64,
    },
    /// Indirect record-table view (e.g., streamed MoE expert table) where each
    /// logical batch/expert resolves to a table entry indexed by `table_index_expr`,
    /// with per-entry intra-matrix offsets computed by the canonical plan.
    IndirectRecordTable { table_index_expr: AddrExpr64 },
    /// Slab-table view where rows are partitioned into fixed-size slabs of
    /// `slab_rows` rows (`slab_idx = batch * ceil_div(stored_rows, slab_rows) + row / slab_rows`,
    /// `row_in_slab = row % slab_rows`), each slab addressed independently and
    /// intra-slab offsets computed by the canonical plan. `slab_rows` must be a
    /// non-zero multiple of `plan.tile_rows()`.
    SlabTable { slab_rows: u64 },
}

/// Resolved 64-bit physical address from a [`BoundPhysicalView`]:
/// an optional indirect table / slab index selector plus the checked 64-bit
/// byte offset within the selected base pointer, record, or slab.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundAddress {
    /// Indirect table or slab index selector (`None` for direct base-pointer views:
    /// `Contiguous` and `Pitched`; `Some(idx)` for `IndirectRecordTable` and `SlabTable`).
    pub table_index: Option<AddrExpr64>,
    /// Checked 64-bit byte offset from the selected base pointer, record, or slab.
    pub byte_offset: AddrExpr64,
}

/// Composed 64-bit physical address view pairing a canonical [`PhysicalAddressPlan`]
/// with a [`BoundViewOrigin`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BoundPhysicalView {
    plan: PhysicalAddressPlan,
    origin: BoundViewOrigin,
}

impl BoundPhysicalView {
    /// Construct a validated [`BoundPhysicalView`], failing closed on incompatible
    /// `(plan, origin)` combinations.
    pub fn new(plan: PhysicalAddressPlan, origin: BoundViewOrigin) -> Result<Self, String> {
        match &origin {
            BoundViewOrigin::Contiguous { .. } | BoundViewOrigin::IndirectRecordTable { .. } => {}
            BoundViewOrigin::Pitched { .. } => {
                if !matches!(plan.storage, AddressStorageKind::Contiguous { .. }) {
                    return Err(
                        "BoundViewOrigin::Pitched requires a single-plane contiguous layout \
                         (Dense, single-plane External, or Packed); tiled PackedRows and 2D \
                         ExternalGrid layouts cannot be pitched by a scalar row stride"
                            .to_string(),
                    );
                }
            }
            BoundViewOrigin::SlabTable { slab_rows } => {
                let tile_rows = plan.tile_rows();
                if *slab_rows == 0 || *slab_rows % tile_rows != 0 {
                    return Err(format!(
                        "BoundViewOrigin::SlabTable requires slab_rows > 0 and divisible by \
                         tile_rows ({tile_rows}), got slab_rows={slab_rows}"
                    ));
                }
            }
        }
        Ok(Self { plan, origin })
    }

    pub fn plan(&self) -> &PhysicalAddressPlan {
        &self.plan
    }

    pub fn origin(&self) -> &BoundViewOrigin {
        &self.origin
    }

    /// Return a constant-folded bound view specialized for statically known `K = k`.
    pub fn simplify_for_const_k(&self, k: u64) -> Self {
        let origin = match &self.origin {
            BoundViewOrigin::IndirectRecordTable { table_index_expr } => {
                BoundViewOrigin::IndirectRecordTable {
                    table_index_expr: table_index_expr.simplify_for_const_k(k),
                }
            }
            other => other.clone(),
        };
        Self {
            plan: self.plan.simplify_for_const_k(k),
            origin,
        }
    }

    /// Effective 64-bit row stride in bytes for this bound view.
    pub fn row_stride_bytes(&self, k: AddrExpr64) -> AddrExpr64 {
        match &self.origin {
            BoundViewOrigin::Pitched {
                row_stride_bytes, ..
            } => AddrExpr64::Const(*row_stride_bytes),
            _ => self.plan.row_stride_bytes(k),
        }
    }

    /// Effective 64-bit batch/matrix stride in bytes for this bound view.
    pub fn batch_stride_bytes(&self, n: AddrExpr64, k: AddrExpr64) -> AddrExpr64 {
        match &self.origin {
            BoundViewOrigin::Pitched {
                batch_stride_bytes, ..
            } => AddrExpr64::Const(*batch_stride_bytes),
            _ => self.plan.matrix_stride_bytes(n, k),
        }
    }

    /// Resolve `(batch, row, k_group, plane_idx)` into a [`BoundAddress`] combining
    /// the view origin and the canonical [`PhysicalAddressPlan`].
    pub fn resolve_tile_and_lane(
        &self,
        batch: AddrExpr64,
        row: AddrExpr64,
        k_group: AddrExpr64,
        plane_idx: usize,
    ) -> Result<BoundAddress, String> {
        match &self.origin {
            BoundViewOrigin::Contiguous { byte_offset } => {
                let inner = self
                    .plan
                    .tile_and_lane_byte_offset(batch, row, k_group, plane_idx)?;
                Ok(BoundAddress {
                    table_index: None,
                    byte_offset: AddrExpr64::Const(*byte_offset).add(inner).simplify(),
                })
            }
            BoundViewOrigin::Pitched {
                byte_offset,
                row_stride_bytes,
                batch_stride_bytes,
            } => {
                if plane_idx >= self.plan.plane_count() {
                    return Err(format!(
                        "plane index {plane_idx} out of bounds (planes = {})",
                        self.plan.plane_count()
                    ));
                }
                let AddressStorageKind::Contiguous {
                    bytes_per_group, ..
                } = &self.plan.storage
                else {
                    unreachable!("Pitched validated to be Contiguous in BoundPhysicalView::new");
                };
                let offset = AddrExpr64::Const(*byte_offset)
                    .add(batch.mul_const(*batch_stride_bytes))
                    .add(row.mul_const(*row_stride_bytes))
                    .add(k_group.mul_const(*bytes_per_group))
                    .simplify();
                Ok(BoundAddress {
                    table_index: None,
                    byte_offset: offset,
                })
            }
            BoundViewOrigin::IndirectRecordTable { table_index_expr } => {
                let table_index = table_index_expr
                    .substitute_expr(AddrParam::Batch, &batch)
                    .simplify();
                let byte_offset = self.plan.tile_and_lane_byte_offset(
                    AddrExpr64::Const(0),
                    row,
                    k_group,
                    plane_idx,
                )?;
                Ok(BoundAddress {
                    table_index: Some(table_index),
                    byte_offset,
                })
            }
            BoundViewOrigin::SlabTable { slab_rows } => {
                let slab_idx = add_slab_batch_base(
                    batch,
                    &self.plan.geometry.stored_rows,
                    *slab_rows,
                    row.clone().div_const(*slab_rows),
                );
                let row_in_slab = row.rem_const(*slab_rows).simplify();
                let raw_offset = self.plan.tile_and_lane_byte_offset(
                    AddrExpr64::Const(0),
                    row_in_slab,
                    k_group,
                    plane_idx,
                )?;
                // For 2D ExternalGrid slabs, each slab holds `slab_rows` rows,
                // so the scale plane within a slab starts after `slab_rows` code rows.
                let byte_offset = if matches!(
                    self.plan.storage,
                    AddressStorageKind::ExternalGrid { .. }
                ) {
                    raw_offset.substitute_param(AddrParam::N, *slab_rows).simplify()
                } else {
                    raw_offset
                };
                Ok(BoundAddress {
                    table_index: Some(slab_idx),
                    byte_offset,
                })
            }
        }
    }

    /// Resolve a `PackedRows` code element `(batch, row, col_k, plane_idx)` into
    /// `(BoundAddress, bit_shift)`.
    pub fn resolve_code_element(
        &self,
        batch: AddrExpr64,
        row: AddrExpr64,
        col_k: AddrExpr64,
        plane_idx: usize,
    ) -> Result<(BoundAddress, AddrExpr64), String> {
        match &self.origin {
            BoundViewOrigin::Contiguous { byte_offset } => {
                let (byte_off, bit_shift) = self
                    .plan
                    .code_element_byte_and_bit_shift(batch, row, col_k, plane_idx)?;
                Ok((
                    BoundAddress {
                        table_index: None,
                        byte_offset: AddrExpr64::Const(*byte_offset).add(byte_off).simplify(),
                    },
                    bit_shift,
                ))
            }
            BoundViewOrigin::Pitched { .. } => {
                Err("resolve_code_element requires a PackedRows layout (incompatible with Pitched)"
                    .to_string())
            }
            BoundViewOrigin::IndirectRecordTable { table_index_expr } => {
                let table_index = table_index_expr
                    .substitute_expr(AddrParam::Batch, &batch)
                    .simplify();
                let (byte_offset, bit_shift) = self.plan.code_element_byte_and_bit_shift(
                    AddrExpr64::Const(0),
                    row,
                    col_k,
                    plane_idx,
                )?;
                Ok((
                    BoundAddress {
                        table_index: Some(table_index),
                        byte_offset,
                    },
                    bit_shift,
                ))
            }
            BoundViewOrigin::SlabTable { slab_rows } => {
                let slab_idx = add_slab_batch_base(
                    batch,
                    &self.plan.geometry.stored_rows,
                    *slab_rows,
                    row.clone().div_const(*slab_rows),
                );
                let row_in_slab = row.rem_const(*slab_rows).simplify();
                let (byte_offset, bit_shift) = self.plan.code_element_byte_and_bit_shift(
                    AddrExpr64::Const(0),
                    row_in_slab,
                    col_k,
                    plane_idx,
                )?;
                Ok((
                    BoundAddress {
                        table_index: Some(slab_idx),
                        byte_offset,
                    },
                    bit_shift,
                ))
            }
        }
    }

    /// Resolve the single-owner [`PairedTileFactorSpan`] for an `@mma16`
    /// `TileFactors` plane under a paired half-tile warp layout `(half_tile, pairs)`.
    ///
    /// Rejects `Pitched` origins (incompatible with tiled `@mma16`). For
    /// `SlabTable`, `BoundPhysicalView::new` already guarantees `slab_rows % 16 == 0`,
    /// so every 16-row `@mma16` tile lies wholly inside one slab.
    pub fn mma16_paired_tile_factor_span(
        &self,
        plane_idx: usize,
        half_tile: u32,
        pairs: usize,
    ) -> Result<Option<PairedTileFactorSpan>, String> {
        if matches!(self.origin, BoundViewOrigin::Pitched { .. }) {
            return Ok(None);
        }
        self.plan
            .mma16_paired_tile_factor_span(plane_idx, half_tile, pairs)
    }

    /// Resolve an `@mma16` code-plane lane fragment address `(batch, tile_idx, k_block, lane, plane_idx)`.
    pub fn resolve_mma16_code_lane(
        &self,
        batch: AddrExpr64,
        tile_idx: AddrExpr64,
        k_block: AddrExpr64,
        lane: AddrExpr64,
        plane_idx: usize,
    ) -> Result<BoundAddress, String> {
        match &self.origin {
            BoundViewOrigin::Contiguous { byte_offset } => {
                let inner = self
                    .plan
                    .mma16_code_lane_byte_offset(batch, tile_idx, k_block, lane, plane_idx)?;
                Ok(BoundAddress {
                    table_index: None,
                    byte_offset: AddrExpr64::Const(*byte_offset).add(inner).simplify(),
                })
            }
            BoundViewOrigin::Pitched { .. } => Err(
                "resolve_mma16_code_lane requires a PackedRows @mma16 layout (incompatible with Pitched)"
                    .to_string(),
            ),
            BoundViewOrigin::IndirectRecordTable { table_index_expr } => {
                let table_index = table_index_expr
                    .substitute_expr(AddrParam::Batch, &batch)
                    .simplify();
                let byte_offset = self.plan.mma16_code_lane_byte_offset(
                    AddrExpr64::Const(0),
                    tile_idx,
                    k_block,
                    lane,
                    plane_idx,
                )?;
                Ok(BoundAddress {
                    table_index: Some(table_index),
                    byte_offset,
                })
            }
            BoundViewOrigin::SlabTable { slab_rows } => {
                let tiles_per_slab = *slab_rows / self.plan.tile_rows();
                let slab_idx = add_slab_batch_base(
                    batch,
                    &self.plan.geometry.stored_rows,
                    *slab_rows,
                    tile_idx.clone().div_const(tiles_per_slab),
                );
                let tile_in_slab = tile_idx.rem_const(tiles_per_slab).simplify();
                let byte_offset = self.plan.mma16_code_lane_byte_offset(
                    AddrExpr64::Const(0),
                    tile_in_slab,
                    k_block,
                    lane,
                    plane_idx,
                )?;
                Ok(BoundAddress {
                    table_index: Some(slab_idx),
                    byte_offset,
                })
            }
        }
    }
}

fn add_matrix_base(
    batch: AddrExpr64,
    matrix_stride_bytes: &AddrExpr64,
    offset: AddrExpr64,
) -> AddrExpr64 {
    if matches!(batch, AddrExpr64::Const(0)) {
        offset
    } else {
        batch.mul(matrix_stride_bytes.clone()).add(offset)
    }
}

fn add_slab_batch_base(
    batch: AddrExpr64,
    stored_rows: &AddrExpr64,
    slab_rows: u64,
    slab_in_matrix: AddrExpr64,
) -> AddrExpr64 {
    if matches!(batch, AddrExpr64::Const(0)) {
        slab_in_matrix.simplify()
    } else {
        let slabs_per_matrix = stored_rows.clone().ceil_div_const(slab_rows);
        batch.mul(slabs_per_matrix).add(slab_in_matrix).simplify()
    }
}

fn build_external_grid_geometry(
    group_elems: u64,
    code_bytes: u64,
    scale_bytes: u64,
    tile_rows: u64,
    tile_cols: u64,
    k_sym: AddrExpr64,
    n_sym: AddrExpr64,
) -> SymbolicPackedGeometry {
    let row_groups = k_sym.clone().ceil_div_const(group_elems).simplify();
    let row_stride_bytes = row_groups.clone().mul_const(code_bytes).simplify();
    let tile_stride_bytes = row_stride_bytes.clone().mul_const(tile_rows).simplify();
    let stored_rows = n_sym.clone();
    let codes_plane_bytes = stored_rows
        .clone()
        .mul(row_stride_bytes.clone())
        .simplify();
    let scale_tiles_n = n_sym.ceil_div_const(tile_rows).simplify();
    let scale_tiles_k = k_sym.ceil_div_const(tile_cols).simplify();
    let scale_plane_bytes = scale_tiles_n
        .mul(scale_tiles_k)
        .mul_const(scale_bytes)
        .simplify();
    let matrix_stride_bytes = codes_plane_bytes
        .clone()
        .add(scale_plane_bytes.clone())
        .simplify();
    SymbolicPackedGeometry {
        tile_rows,
        group_elems,
        group_multiple: 1,
        row_alignment: 1,
        row_groups,
        plane_byte_offsets: vec![AddrExpr64::Const(0), codes_plane_bytes.clone()],
        plane_byte_lens: vec![codes_plane_bytes, scale_plane_bytes],
        row_stride_bytes,
        tile_stride_bytes,
        stored_rows,
        matrix_stride_bytes,
    }
}

fn build_contiguous_geometry(
    group_elems: u64,
    bytes_per_group: u64,
    k_sym: AddrExpr64,
    n_sym: AddrExpr64,
) -> SymbolicPackedGeometry {
    let row_groups = k_sym.ceil_div_const(group_elems).simplify();
    let row_stride_bytes = row_groups.clone().mul_const(bytes_per_group).simplify();
    let tile_stride_bytes = row_stride_bytes.clone();
    let stored_rows = n_sym.clone();
    let matrix_stride_bytes = stored_rows
        .clone()
        .mul(row_stride_bytes.clone())
        .simplify();
    SymbolicPackedGeometry {
        tile_rows: 1,
        group_elems,
        group_multiple: 1,
        row_alignment: 1,
        row_groups,
        plane_byte_offsets: vec![AddrExpr64::Const(0)],
        plane_byte_lens: vec![row_stride_bytes.clone()],
        row_stride_bytes,
        tile_stride_bytes,
        stored_rows,
        matrix_stride_bytes,
    }
}

fn build_packed_rows_geometry(
    row_layout: &PackedRowLayout,
    k_sym: AddrExpr64,
    n_sym: AddrExpr64,
) -> Result<SymbolicPackedGeometry, String> {
    let group_elems = u64::from(row_layout.packet.group);
    let group_multiple = u64::from(row_layout.group_multiple);
    if group_elems == 0 || group_multiple == 0 || row_layout.planes.is_empty() {
        return Err(format!(
            "invalid PackedRowLayout: group={group_elems}, group_multiple={group_multiple}, planes={}",
            row_layout.planes.len()
        ));
    }
    let tile_rows = row_layout.tile_rows();
    let row_groups = k_sym
        .ceil_div_const(group_elems)
        .align_up(group_multiple)
        .simplify();

    let mut plane_byte_offsets = Vec::with_capacity(row_layout.planes.len());
    let mut plane_byte_lens = Vec::with_capacity(row_layout.planes.len());
    let mut offset = AddrExpr64::Const(0);
    for p in &row_layout.planes {
        plane_byte_offsets.push(offset.simplify());
        let bpr = row_groups
            .clone()
            .mul_const(u64::from(p.bytes_per_group))
            .simplify();
        plane_byte_lens.push(bpr.clone());
        offset = offset.add(bpr).align_up(ROW_ALIGNMENT).simplify();
    }
    let row_stride_bytes = offset;
    let tile_stride_bytes = row_stride_bytes.clone().mul_const(tile_rows).simplify();
    let stored_rows = n_sym.align_up(tile_rows).simplify();
    let matrix_stride_bytes = stored_rows
        .clone()
        .mul(row_stride_bytes.clone())
        .simplify();

    Ok(SymbolicPackedGeometry {
        tile_rows,
        group_elems,
        group_multiple,
        row_alignment: ROW_ALIGNMENT,
        row_groups,
        plane_byte_offsets,
        plane_byte_lens,
        row_stride_bytes,
        tile_stride_bytes,
        stored_rows,
        matrix_stride_bytes,
    })
}

#[cfg(test)]
mod window16b_tests {
    use super::*;
    use seismic_lang::types::DType;

    #[test]
    fn physical_address_plan_proves_valid_window_16b_and_rejects_unaligned_or_short() {
        // Dense F16 with K=16 -> 32 bytes/row (16B aligned).
        let plan = PhysicalAddressPlan::from_representation_kind(&RepresentationKind::Dense(
            DType::F16,
        ))
        .expect("dense F16 plan");

        let w = Window16B::from_plan(&plan, 16, 0, true, 32, 0x1000u64, 0u32)
            .expect("16B-aligned base and 32B row must mint Window16B");
        assert_eq!(w.base(), 0x1000u64);
        assert_eq!(w.byte_offset(), 0u32);
        assert_eq!(w.proof().proven_align(), 16);
        assert_eq!(w.proof().min_live_bytes(), 32);

        // Unaligned base fails closed.
        assert!(plan.prove_window_16b(16, 0, false, 32).is_err());
        // Too few live bytes (< 16) fails closed.
        assert!(plan.prove_window_16b(16, 0, true, 12).is_err());
        // Non-16B-aligned row stride (K=4 -> 8B/row) fails closed.
        assert!(plan.prove_window_16b(4, 0, true, 32).is_err());

        // Static alignment/stride/offset/live_bytes constructor checks all 4 invariants.
        assert!(Window16BProof::from_alignment_and_live_bytes(16, 32, 16, 16).is_ok());
        assert!(Window16BProof::from_alignment_and_live_bytes(8, 32, 0, 16).is_err());
        assert!(Window16BProof::from_alignment_and_live_bytes(16, 12, 0, 16).is_err());
        assert!(Window16BProof::from_alignment_and_live_bytes(16, 32, 4, 16).is_err());
        assert!(Window16BProof::from_alignment_and_live_bytes(16, 32, 0, 8).is_err());
    }
}
