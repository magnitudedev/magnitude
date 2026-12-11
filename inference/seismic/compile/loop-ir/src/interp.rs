//! Direct reference interpreter for [`LoopProgram`].
//!
//! Executes structured `LoopIR` directly — honoring `Stmt::If` short-circuiting,
//! `Stmt::While`, `Stmt::For`, `Stmt::Atomic`, `PureExpr::Fma` vs separate
//! `Mul`+`Add`, `PureExpr::RoundTo`, and `RegionValue` returns.
//!
//! Uses `seismic_lang::reference_math` as the single scalar arithmetic
//! authority. Panics immediately on any out-of-bounds access, division by zero,
//! unaligned atomic, or failed `Stmt::Check` (zero `Err` catch-and-fallback).

use std::collections::HashMap;

use seismic_lang::ids::RepresentationId;
use seismic_lang::intrinsics::{AtomicOp, MathOp};
use seismic_lang::reference_math::{self, ReferenceScalar, ScalarOp};
use seismic_lang::registry::{self, DecodeComponent, QuantizedComponent};
use seismic_lang::syntax::ast::{BinaryOp, UnaryOp};
use seismic_lang::types::DType;

use crate::{
    AxisId, Block, LoopProgram, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue,
    Stmt, StorageId, SymExpr, TensorDecl, TensorId, ValId,
};

/// Concrete tensor buffer held by the [`LoopProgram`] interpreter.
#[derive(Clone, Debug, PartialEq)]
pub struct InterpTensor {
    pub repr: RepresentationId,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<ReferenceScalar>,
    /// Raw encoded storage bytes when constructed via [`Self::from_encoded`],
    /// enabling exact [`QuantizedComponent`] reads through `seismic_lang`'s
    /// reference decoder.
    pub encoded_bytes: Option<Vec<u8>>,
}

impl InterpTensor {
    pub fn from_scalars(repr: RepresentationId, shape: Vec<usize>, data: Vec<ReferenceScalar>) -> Self {
        let count: usize = shape.iter().product();
        assert_eq!(
            data.len(),
            count,
            "InterpTensor element count {} does not match shape {shape:?} ({count})",
            data.len()
        );
        let dtype = registry::representation_info(repr).decoded;
        Self {
            repr,
            dtype,
            shape,
            data,
            encoded_bytes: None,
        }
    }

    pub fn from_encoded(
        repr: RepresentationId,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        let td = seismic_lang::interp::TensorData::encoded(repr, shape.clone(), bytes.clone())?;
        let dtype = registry::representation_info(repr).decoded;
        let vals = td.values()?;
        let data = vals
            .into_iter()
            .map(|v| match dtype {
                DType::F32 => ReferenceScalar::F32((v as f32).to_bits()),
                DType::F16 | DType::BF16 => eval_cast(dtype, ReferenceScalar::F32((v as f32).to_bits())),
                DType::I32 => ReferenceScalar::I32(v as i32),
                DType::U32 => ReferenceScalar::U32(v as u32),
                DType::U64 => ReferenceScalar::U64(v as u64),
                DType::Bool => ReferenceScalar::Bool(v != 0.0),
            })
            .collect();
        Ok(Self {
            repr,
            dtype,
            shape,
            data,
            encoded_bytes: Some(bytes),
        })
    }

    /// Construct an encoded [`InterpTensor`] whose raw byte buffer begins with
    /// `lead_bytes` leading padding bytes before the encoded payload (used by
    /// `Stmt::Repack` with `src_byte_offset = Some(lead)`).
    pub fn from_encoded_with_lead(
        repr: RepresentationId,
        shape: Vec<usize>,
        lead_bytes: usize,
        bytes: Vec<u8>,
    ) -> Result<Self, String> {
        let expected = seismic_lang::interp::TensorData::encoded_byte_len(repr, &shape)?;
        let required = lead_bytes
            .checked_add(expected)
            .ok_or_else(|| "from_encoded_with_lead byte length overflow".to_string())?;
        if bytes.len() < required {
            return Err(format!(
                "encoded tensor with lead={lead_bytes} has {} bytes; requires at least {required}",
                bytes.len()
            ));
        }
        let dtype = registry::representation_info(repr).decoded;
        let count: usize = shape.iter().product();
        let zero = reference_math::integer_literal(dtype, 0);
        Ok(Self {
            repr,
            dtype,
            shape,
            data: vec![zero; count],
            encoded_bytes: Some(bytes),
        })
    }

    pub fn from_f32(shape: Vec<usize>, values: &[f32]) -> Self {
        let data = values.iter().map(|&v| ReferenceScalar::F32(v.to_bits())).collect();
        Self::from_scalars(registry::dense(DType::F32), shape, data)
    }

    pub fn from_i32(shape: Vec<usize>, values: &[i32]) -> Self {
        let data = values.iter().map(|&v| ReferenceScalar::I32(v)).collect();
        Self::from_scalars(registry::dense(DType::I32), shape, data)
    }

    pub fn from_u32(shape: Vec<usize>, values: &[u32]) -> Self {
        let data = values.iter().map(|&v| ReferenceScalar::U32(v)).collect();
        Self::from_scalars(registry::dense(DType::U32), shape, data)
    }

    pub fn zeros(repr: RepresentationId, shape: Vec<usize>) -> Self {
        let dtype = registry::representation_info(repr).decoded;
        let count: usize = shape.iter().product();
        let zero = reference_math::integer_literal(dtype, 0);
        Self {
            repr,
            dtype,
            shape,
            data: vec![zero; count],
            encoded_bytes: None,
        }
    }

    pub fn flat_index(&self, indices: &[i64]) -> usize {
        assert_eq!(
            indices.len(),
            self.shape.len(),
            "tensor index rank mismatch: got {}, expected {} (shape {:?})",
            indices.len(),
            self.shape.len(),
            self.shape
        );
        let mut flat = 0usize;
        for (&idx, &dim) in indices.iter().zip(&self.shape) {
            assert!(
                idx >= 0 && (idx as usize) < dim,
                "out-of-bounds tensor access: index {idx} for extent {dim} (indices={indices:?}, shape={:?})",
                self.shape
            );
            flat = flat * dim + (idx as usize);
        }
        flat
    }

    pub fn read(&self, indices: &[i64]) -> ReferenceScalar {
        let idx = self.flat_index(indices);
        self.data[idx]
    }

    pub fn read_component(
        &self,
        indices: &[i64],
        component: QuantizedComponent,
    ) -> ReferenceScalar {
        let idx = self.flat_index(indices);
        let recipe = registry::decode_recipe(self.repr, self.dtype)
            .unwrap_or_else(|| panic!("representation {:?} has no decode recipe", self.repr));
        let target = recipe.component(component).unwrap_or_else(|| {
            panic!(
                "representation {:?} has no {:?} component",
                self.repr, component
            )
        });
        if let DecodeComponent::Constant(val) = target {
            return val;
        }
        let bytes = self.encoded_bytes.as_ref().unwrap_or_else(|| {
            panic!(
                "dynamic QuantizedComponent::{component:?} read requires InterpTensor::from_encoded"
            )
        });
        let td = seismic_lang::interp::TensorData::encoded(
            self.repr,
            self.shape.clone(),
            bytes.clone(),
        )
        .unwrap_or_else(|e| panic!("invalid encoded tensor for {component:?}: {e}"));
        let vals = td
            .components(component)
            .unwrap_or_else(|e| panic!("failed decoding {component:?}: {e}"));
        let raw = vals[idx];
        match component.dtype() {
            DType::I32 => ReferenceScalar::I32(raw as i32),
            DType::F32 => ReferenceScalar::F32((raw as f32).to_bits()),
            other => panic!("unexpected QuantizedComponent dtype {other:?}"),
        }
    }

    pub fn write(&mut self, indices: &[i64], value: ReferenceScalar) {
        let idx = self.flat_index(indices);
        self.data[idx] = eval_cast(self.dtype, value);
    }
}

/// Argument passed to [`eval_program`], matching `LoopProgram::params` 1-to-1.
#[derive(Clone, Debug)]
pub enum InterpArg {
    Scalar(ReferenceScalar),
    Tensor(InterpTensor),
}

/// Typed value returned by [`eval_program`], matching `LoopProgram::result`.
#[derive(Clone, Debug, PartialEq)]
pub enum InterpValue {
    Scalar(ReferenceScalar),
    Tensor(InterpTensor),
    Tuple(Vec<InterpValue>),
}

/// Full execution result of [`eval_program`], including both the returned
/// [`InterpValue`] and the final state of all tensors (for inspecting in-place
/// mutations on `InOut` parameters).
#[derive(Clone, Debug)]
pub struct InterpOutcome {
    pub result: InterpValue,
    pub tensors: Vec<InterpTensor>,
}

/// Execute `program` directly with `args` (1-to-1 with `program.params`).
/// Panics on any out-of-bounds access, division by zero, or failed check.
pub fn eval_program(program: &LoopProgram, args: &[InterpArg]) -> InterpOutcome {
    eval_program_with_hook(program, args, None)
}

/// Optional callback invoked before each `AtomicOp::LoadAcquireU64` — allows
/// deterministic testing of multi-iteration host-device `Stmt::While` loops.
pub type AtomicAcquireHook<'a> = &'a mut dyn FnMut(TensorId, &[i64], &mut [InterpTensor]);

/// Execute `program` with an optional pre-acquire hook for awaited wait loops.
pub fn eval_program_with_hook(
    program: &LoopProgram,
    args: &[InterpArg],
    hook: Option<AtomicAcquireHook<'_>>,
) -> InterpOutcome {
    assert_eq!(
        args.len(),
        program.params.len(),
        "LoopProgram expects {} args, got {}",
        program.params.len(),
        args.len()
    );

    let mut state = InterpState {
        decls: &program.tensors,
        vals: HashMap::new(),
        axes: HashMap::new(),
        storages: HashMap::new(),
        tensor_shapes: vec![None; program.tensors.len()],
        hook,
        while_limit: 100_000,
    };

    // 1. Bind parameter scalars and tensors (backed by StorageId).
    for (param, arg) in program.params.iter().zip(args) {
        match (param, arg) {
            (RegionParam::Scalar(vid, dtype), InterpArg::Scalar(s)) => {
                assert_eq!(
                    s.dtype(),
                    *dtype,
                    "scalar arg dtype mismatch for {vid:?}: got {:?}, expected {dtype:?}",
                    s.dtype()
                );
                state.vals.insert(*vid, *s);
            }
            (RegionParam::Tensor(tid), InterpArg::Tensor(t)) => {
                state.tensor_shapes[tid.0 as usize] = Some(t.shape.clone());
                let sid = program.tensors[tid.0 as usize].view.storage;
                state.storages.entry(sid).or_insert_with(|| StorageBuffer {
                    repr: t.repr,
                    dtype: t.dtype,
                    base_shape: t.shape.clone(),
                    data: t.data.clone(),
                    encoded_bytes: t.encoded_bytes.clone(),
                });
            }
            _ => panic!("argument kind mismatch for param {param:?}"),
        }
    }

    // 2. Resolve shapes for all non-parameter tensors and allocate backing
    //    StorageBuffers only for StorageIds not already bound (so aliased views
    //    share backing storage truthfully).
    for decl in &program.tensors {
        let shape = if let Some(existing) = state.tensor_shapes[decl.id.0 as usize].clone() {
            existing
        } else {
            let computed: Vec<usize> = decl
                .view
                .extents
                .iter()
                .map(|e| {
                    let v = state.eval_sym(e);
                    assert!(v >= 0, "negative tensor extent {v} for {:?}", decl.id);
                    v as usize
                })
                .collect();
            state.tensor_shapes[decl.id.0 as usize] = Some(computed.clone());
            computed
        };
        if !state.storages.contains_key(&decl.view.storage) {
            let dtype = registry::representation_info(decl.view.repr).decoded;
            let dense_count: usize = shape.iter().product();
            let elem_bytes = decl.view.decoded_dtype.bytes() as i64;
            let byte_offset = state.eval_sym(&decl.view.byte_offset);
            assert!(
                byte_offset >= 0 && elem_bytes > 0 && byte_offset % elem_bytes == 0,
                "unaligned or negative PhysicalView byte_offset {byte_offset} for {:?}",
                decl.id
            );
            let elem_offset = (byte_offset / elem_bytes) as usize;
            let backing_len = if dense_count == 0 {
                elem_offset
            } else if decl.view.strides.is_empty() {
                elem_offset + dense_count
            } else {
                assert_eq!(
                    decl.view.strides.len(),
                    shape.len(),
                    "PhysicalView stride rank mismatch for {:?}",
                    decl.id
                );
                let mut max_flat = elem_offset;
                for (&dim, s_expr) in shape.iter().zip(&decl.view.strides) {
                    let stride = state.eval_sym(s_expr);
                    assert!(stride >= 0, "negative view stride {stride} for {:?}", decl.id);
                    max_flat += (dim - 1) * (stride as usize);
                }
                dense_count.max(max_flat + 1)
            };
            let zero = reference_math::integer_literal(dtype, 0);
            state.storages.insert(
                decl.view.storage,
                StorageBuffer {
                    repr: decl.view.repr,
                    dtype,
                    base_shape: shape,
                    data: vec![zero; backing_len],
                    encoded_bytes: None,
                },
            );
        }
    }

    // 3. Execute root body.
    let early_ret = state.exec_block(&program.body);
    let result = early_ret.unwrap_or_else(|| state.eval_region_value(&program.result));
    let tensors = (0..program.tensors.len())
        .map(|i| state.materialize_tensor_view(TensorId(i as u32)))
        .collect();

    InterpOutcome { result, tensors }
}

#[derive(Clone, Debug)]
struct StorageBuffer {
    repr: RepresentationId,
    dtype: DType,
    base_shape: Vec<usize>,
    data: Vec<ReferenceScalar>,
    encoded_bytes: Option<Vec<u8>>,
}

struct InterpState<'p, 'h> {
    decls: &'p [TensorDecl],
    vals: HashMap<ValId, ReferenceScalar>,
    axes: HashMap<AxisId, i64>,
    storages: HashMap<StorageId, StorageBuffer>,
    tensor_shapes: Vec<Option<Vec<usize>>>,
    hook: Option<AtomicAcquireHook<'h>>,
    while_limit: usize,
}

impl InterpState<'_, '_> {
    fn tensor_shape(&self, id: TensorId) -> &[usize] {
        self.tensor_shapes[id.0 as usize]
            .as_deref()
            .unwrap_or_else(|| panic!("tensor {id:?} shape not initialized"))
    }

    fn storage(&self, sid: StorageId) -> &StorageBuffer {
        self.storages
            .get(&sid)
            .unwrap_or_else(|| panic!("storage {sid:?} not initialized"))
    }

    fn storage_mut(&mut self, sid: StorageId) -> &mut StorageBuffer {
        self.storages
            .get_mut(&sid)
            .unwrap_or_else(|| panic!("storage {sid:?} not initialized"))
    }

    /// Resolve a logical index tuple on `tid` through its `PhysicalView`
    /// (`storage`, `byte_offset`, `strides`) into `(StorageId, flat_elem_index)`.
    fn resolve_view_flat(&self, tid: TensorId, indices: &[i64]) -> (StorageId, usize) {
        let decl = &self.decls[tid.0 as usize];
        let shape = self.tensor_shape(tid);
        assert_eq!(
            indices.len(),
            shape.len(),
            "tensor index rank mismatch for {tid:?}: got {}, expected {} (shape {shape:?})",
            indices.len(),
            shape.len(),
        );
        for (&idx, &dim) in indices.iter().zip(shape) {
            assert!(
                idx >= 0 && (idx as usize) < dim,
                "out-of-bounds tensor access for {tid:?}: index {idx} for extent {dim} (indices={indices:?}, shape={shape:?})"
            );
        }
        let elem_bytes = decl.view.decoded_dtype.bytes() as i64;
        let byte_offset = self.eval_sym(&decl.view.byte_offset);
        assert!(
            byte_offset >= 0 && elem_bytes > 0 && byte_offset % elem_bytes == 0,
            "unaligned or negative PhysicalView byte_offset {byte_offset} for {tid:?}"
        );
        let mut flat = (byte_offset / elem_bytes) as usize;
        if decl.view.strides.is_empty() {
            let mut dense_flat = 0usize;
            for (&idx, &dim) in indices.iter().zip(shape) {
                dense_flat = dense_flat * dim + (idx as usize);
            }
            flat += dense_flat;
        } else {
            assert_eq!(
                decl.view.strides.len(),
                shape.len(),
                "PhysicalView stride rank mismatch for {tid:?}"
            );
            for (&idx, s_expr) in indices.iter().zip(&decl.view.strides) {
                let stride = self.eval_sym(s_expr);
                assert!(stride >= 0, "negative view stride {stride} for {tid:?}");
                flat += (idx as usize) * (stride as usize);
            }
        }
        let sid = decl.view.storage;
        let len = self.storage(sid).data.len();
        assert!(
            flat < len,
            "out-of-bounds PhysicalView access on {tid:?} ({sid:?}): flat {flat} >= {len}"
        );
        (sid, flat)
    }

    fn read_tensor(&self, tid: TensorId, indices: &[i64]) -> ReferenceScalar {
        let (sid, flat) = self.resolve_view_flat(tid, indices);
        self.storage(sid).data[flat]
    }

    fn write_tensor(&mut self, tid: TensorId, indices: &[i64], value: ReferenceScalar) {
        let (sid, flat) = self.resolve_view_flat(tid, indices);
        let dtype = self.storage(sid).dtype;
        self.storage_mut(sid).data[flat] = eval_cast(dtype, value);
    }

    fn read_tensor_component(
        &self,
        tid: TensorId,
        indices: &[i64],
        component: QuantizedComponent,
    ) -> ReferenceScalar {
        let (sid, flat) = self.resolve_view_flat(tid, indices);
        let storage = self.storage(sid);
        let recipe = registry::decode_recipe(storage.repr, storage.dtype)
            .unwrap_or_else(|| panic!("representation {:?} has no decode recipe", storage.repr));
        let target = recipe.component(component).unwrap_or_else(|| {
            panic!(
                "representation {:?} has no {:?} component",
                storage.repr, component
            )
        });
        if let DecodeComponent::Constant(val) = target {
            return val;
        }
        let bytes = storage.encoded_bytes.as_ref().unwrap_or_else(|| {
            panic!(
                "dynamic QuantizedComponent::{component:?} read requires InterpTensor::from_encoded"
            )
        });
        let td = seismic_lang::interp::TensorData::encoded(
            storage.repr,
            storage.base_shape.clone(),
            bytes.clone(),
        )
        .unwrap_or_else(|e| panic!("invalid encoded tensor for {component:?}: {e}"));
        let vals = td
            .components(component)
            .unwrap_or_else(|e| panic!("failed decoding {component:?}: {e}"));
        let raw = vals[flat];
        match component.dtype() {
            DType::I32 => ReferenceScalar::I32(raw as i32),
            DType::F32 => ReferenceScalar::F32((raw as f32).to_bits()),
            other => panic!("unexpected QuantizedComponent dtype {other:?}"),
        }
    }

    fn write_back_tensor_view(&mut self, tid: TensorId, updated: &InterpTensor) {
        let shape = updated.shape.clone();
        let total: usize = shape.iter().product();
        let mut coords = vec![0i64; shape.len()];
        for flat in 0..total {
            let mut rem = flat;
            for dim in (0..shape.len()).rev() {
                let ext = shape[dim];
                coords[dim] = (rem % ext) as i64;
                rem /= ext;
            }
            self.write_tensor(tid, &coords, updated.data[flat]);
        }
        if updated.encoded_bytes.is_some() {
            let sid = self.decls[tid.0 as usize].view.storage;
            self.storage_mut(sid).encoded_bytes = updated.encoded_bytes.clone();
        }
    }

    fn invoke_acquire_hook(&mut self, tensor: TensorId, idxs: &[i64]) {
        if let Some(hook) = self.hook.take() {
            let before: Vec<InterpTensor> = (0..self.decls.len())
                .map(|i| self.materialize_tensor_view(TensorId(i as u32)))
                .collect();
            let mut live = before.clone();
            hook(tensor, idxs, &mut live);
            self.hook = Some(hook);
            for (i, (prev, updated)) in before.into_iter().zip(live).enumerate() {
                if prev != updated {
                    self.write_back_tensor_view(TensorId(i as u32), &updated);
                }
            }
        }
    }

    fn exec_block(&mut self, block: &Block) -> Option<InterpValue> {
        for (_, stmt) in &block.stmts {
            if let Some(ret) = self.exec_stmt(stmt) {
                return Some(ret);
            }
        }
        None
    }

    fn exec_stmt(&mut self, stmt: &Stmt) -> Option<InterpValue> {
        match stmt {
            Stmt::Let { dst, dtype, expr } => {
                let v = self.eval_pure(expr);
                let v = if v.dtype() != *dtype {
                    eval_cast(*dtype, v)
                } else {
                    v
                };
                self.vals.insert(*dst, v);
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                dtype,
            } => {
                let l = self.eval_pure(lhs);
                let r = self.eval_pure(rhs);
                let op = if *is_rem { BinaryOp::Rem } else { BinaryOp::Div };
                let res = eval_binary(op, l, r, *dtype);
                self.vals.insert(*dst, res);
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                let idxs: Vec<i64> = indices.iter().map(|e| self.eval_index(e)).collect();
                let v = match component {
                    Some(role) => self.read_tensor_component(*tensor, &idxs, *role),
                    None => self.read_tensor(*tensor, &idxs),
                };
                let v = if v.dtype() != *dtype {
                    eval_cast(*dtype, v)
                } else {
                    v
                };
                self.vals.insert(*dst, v);
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                let idxs: Vec<i64> = indices.iter().map(|e| self.eval_index(e)).collect();
                let v = self.eval_pure(value);
                self.write_tensor(*tensor, &idxs, v);
            }
            Stmt::Repack {
                op,
                src,
                dst,
                src_batch_indices,
                src_byte_offset,
                dst_batch_indices,
                row_unit,
                k_unit,
                ..
            } => {
                let src_batch: Vec<i64> =
                    src_batch_indices.iter().map(|e| self.eval_index(e)).collect();
                let dst_batch: Vec<i64> =
                    dst_batch_indices.iter().map(|e| self.eval_index(e)).collect();
                let src_byte_off: usize = match src_byte_offset {
                    Some(off_expr) => {
                        let v = self.eval_index(off_expr);
                        assert!(v >= 0, "negative Stmt::Repack src_byte_offset: {v}");
                        v as usize
                    }
                    None => 0,
                };
                let ku = self.eval_index(k_unit) as u64;
                let dst_sid = self.decls[dst.0 as usize].view.storage;
                let src_sid = self.decls[src.0 as usize].view.storage;
                let dst_extents = self.tensor_shape(*dst).to_vec();
                let dst_dtype = self.storage(dst_sid).dtype;
                let dst_repr = self.storage(dst_sid).repr;
                let dst_rank = dst_extents.len();
                let src_extents = self.tensor_shape(*src).to_vec();
                let src_rank = src_extents.len();
                let src_repr = self.storage(src_sid).repr;
                let k_len = dst_extents[dst_rank - 1] as u64;
                let (rows_per_unit, k_start, k_end) = match *op {
                    crate::RepackOp::Convert(conversion) => {
                        let geom = crate::repack_unit_geometry(conversion);
                        let ks = ku * geom.k_unit_packets * geom.group;
                        let ke = ((ku + 1) * geom.k_unit_packets * geom.group).min(k_len);
                        (geom.rows_per_unit, ks, ke)
                    }
                    crate::RepackOp::Identity(_) => {
                        if ku == 0 {
                            (1, 0, k_len)
                        } else {
                            (1, 0, 0)
                        }
                    }
                };
                let decode_f64 = |v: f64, dtype: DType| -> ReferenceScalar {
                    match dtype {
                        DType::F32 => ReferenceScalar::F32((v as f32).to_bits()),
                        DType::F16 | DType::BF16 => {
                            eval_cast(dtype, ReferenceScalar::F32((v as f32).to_bits()))
                        }
                        DType::I32 => ReferenceScalar::I32(v as i32),
                        DType::U32 => ReferenceScalar::U32(v as u32),
                        DType::U64 => ReferenceScalar::U64(v as u64),
                        DType::Bool => ReferenceScalar::Bool(v != 0.0),
                    }
                };
                let use_encoded_lead =
                    src_byte_offset.is_some() && self.storage(src_sid).encoded_bytes.is_some();
                let decoded_row_offset: i64 = if src_byte_off > 0 && !use_encoded_lead {
                    assert!(
                        row_unit.is_some() && matches!(*op, crate::RepackOp::Identity(_)),
                        "Stmt::Repack with non-zero src_byte_offset={src_byte_off} requires encoded_bytes on source tensor {src:?}"
                    );
                    let row_bytes = seismic_lang::interp::TensorData::encoded_byte_len(
                        src_repr,
                        &[1, src_extents[src_rank - 1]],
                    )
                    .expect("valid packed row byte length");
                    assert!(
                        row_bytes > 0 && src_byte_off % row_bytes == 0,
                        "Stmt::Repack decoded row offset requires src_byte_offset={src_byte_off} to be a multiple of row_bytes={row_bytes}"
                    );
                    (src_byte_off / row_bytes) as i64
                } else {
                    0
                };
                let decoded_matrix: Option<Vec<f64>> = if use_encoded_lead {
                    let raw = self.storage(src_sid).encoded_bytes.as_ref().unwrap();
                    let src_mat_shape: Vec<usize> = if row_unit.is_some() {
                        vec![src_extents[src_rank - 2], src_extents[src_rank - 1]]
                    } else {
                        vec![src_extents[src_rank - 1]]
                    };
                    let slice_shape: Vec<usize> = if row_unit.is_some() {
                        vec![dst_extents[dst_rank - 2], dst_extents[dst_rank - 1]]
                    } else {
                        vec![dst_extents[dst_rank - 1]]
                    };
                    let src_mat_bytes = seismic_lang::interp::TensorData::encoded_byte_len(
                        src_repr,
                        &src_mat_shape,
                    )
                    .expect("valid repack source representation byte length");
                    let slice_bytes = seismic_lang::interp::TensorData::encoded_byte_len(
                        src_repr,
                        &slice_shape,
                    )
                    .expect("valid repack slice representation byte length");
                    let mut batch_linear = 0usize;
                    for (bi, &idx) in src_batch.iter().enumerate() {
                        assert!(idx >= 0 && (idx as usize) < src_extents[bi]);
                        batch_linear = batch_linear * src_extents[bi] + (idx as usize);
                    }
                    let start = batch_linear * src_mat_bytes + src_byte_off;
                    let end = start + slice_bytes;
                    assert!(
                        end <= raw.len(),
                        "Stmt::Repack src_byte_offset out of bounds: start={start}, end={end}, len={}",
                        raw.len()
                    );
                    let td = match *op {
                        crate::RepackOp::Convert(conversion) => {
                            let dst_bytes = seismic_lang::interp::repack(
                                conversion,
                                &slice_shape,
                                &raw[start..end],
                            )
                            .expect("valid repack conversion over source matrix slice");
                            seismic_lang::interp::TensorData::encoded(
                                dst_repr,
                                slice_shape,
                                dst_bytes,
                            )
                            .expect("valid repacked destination matrix")
                        }
                        crate::RepackOp::Identity(_) => seismic_lang::interp::TensorData::encoded(
                            src_repr,
                            slice_shape,
                            raw[start..end].to_vec(),
                        )
                        .expect("valid encoded matrix slice"),
                    };
                    Some(td.values().expect("decode repack matrix"))
                } else {
                    None
                };
                if let Some(ru_expr) = row_unit {
                    let ru = self.eval_index(ru_expr) as u64;
                    let n_len = dst_extents[dst_rank - 2] as u64;
                    let r_start = ru * rows_per_unit;
                    let r_end = (r_start + rows_per_unit).min(n_len);
                    let mut src_idxs = src_batch;
                    src_idxs.push(0);
                    src_idxs.push(0);
                    let mut dst_idxs = dst_batch;
                    dst_idxs.push(0);
                    dst_idxs.push(0);
                    for r in r_start..r_end {
                        src_idxs[src_rank - 2] = (r as i64) + decoded_row_offset;
                        dst_idxs[dst_rank - 2] = r as i64;
                        for k in k_start..k_end {
                            src_idxs[src_rank - 1] = k as i64;
                            dst_idxs[dst_rank - 1] = k as i64;
                            let v = if let Some(ref vals) = decoded_matrix {
                                let flat = (r as usize) * (k_len as usize) + (k as usize);
                                decode_f64(vals[flat], dst_dtype)
                            } else {
                                self.read_tensor(*src, &src_idxs)
                            };
                            self.write_tensor(*dst, &dst_idxs, v);
                        }
                    }
                } else {
                    for k in k_start..k_end {
                        let idxs = [k as i64];
                        let v = if let Some(ref vals) = decoded_matrix {
                            decode_f64(vals[k as usize], dst_dtype)
                        } else {
                            self.read_tensor(*src, &idxs)
                        };
                        self.write_tensor(*dst, &idxs, v);
                    }
                }
            }
            Stmt::Atomic {
                dst_val,
                op,
                tensor,
                indices,
                args,
                ..
            } => {
                let idxs: Vec<i64> = indices.iter().map(|e| self.eval_index(e)).collect();
                match op {
                    AtomicOp::LoadAcquireU64 => {
                        self.invoke_acquire_hook(*tensor, &idxs);
                        let (lo_idxs, hi_idxs) = word_pair_indices(&idxs);
                        let lo = self.read_tensor(*tensor, &lo_idxs).bits() & 0xffff_ffff;
                        let hi = self.read_tensor(*tensor, &hi_idxs).bits() & 0xffff_ffff;
                        let combined = (hi << 32) | lo;
                        self.vals.insert(*dst_val, ReferenceScalar::U64(combined));
                    }
                    AtomicOp::AwaitSlot => {
                        self.invoke_acquire_hook(*tensor, &idxs);
                        let q = self.eval_pure(&args[0]).bits();
                        let (req_lo_idxs, req_hi_idxs) = word_pair_indices(&idxs);
                        let mut ans_base = idxs.clone();
                        if let Some(last) = ans_base.last_mut() {
                            *last += 2;
                        }
                        let (ans_lo_idxs, ans_hi_idxs) = word_pair_indices(&ans_base);
                        let req_lo = self.read_tensor(*tensor, &req_lo_idxs).bits() & 0xffff_ffff;
                        let req_hi = self.read_tensor(*tensor, &req_hi_idxs).bits() & 0xffff_ffff;
                        let req = (req_hi << 32) | req_lo;
                        let ans_lo = self.read_tensor(*tensor, &ans_lo_idxs).bits() & 0xffff_ffff;
                        let ans_hi = self.read_tensor(*tensor, &ans_hi_idxs).bits() & 0xffff_ffff;
                        let ans = (ans_hi << 32) | ans_lo;
                        self.vals
                            .insert(*dst_val, ReferenceScalar::Bool(req == q && ans == q));
                    }
                    AtomicOp::StoreReleaseU64 => {
                        let word = self.eval_pure(&args[0]).bits();
                        let lo = ReferenceScalar::I32((word & 0xffff_ffff) as u32 as i32);
                        let hi = ReferenceScalar::I32((word >> 32) as u32 as i32);
                        let (lo_idxs, hi_idxs) = word_pair_indices(&idxs);
                        self.write_tensor(*tensor, &lo_idxs, lo);
                        self.write_tensor(*tensor, &hi_idxs, hi);
                        self.vals.insert(*dst_val, ReferenceScalar::U64(word));
                    }
                    AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                        let arg = self.eval_pure(&args[0]);
                        let cur = self.read_tensor(*tensor, &idxs);
                        let sid = self.decls[tensor.0 as usize].view.storage;
                        let dtype = self.storage(sid).dtype;
                        let next = match op {
                            AtomicOp::Add => eval_binary(BinaryOp::Add, cur, arg, dtype),
                            AtomicOp::Max => eval_math(PureMathOp::Max, &[cur, arg], dtype),
                            AtomicOp::Min => eval_math(PureMathOp::Min, &[cur, arg], dtype),
                            _ => unreachable!(),
                        };
                        self.write_tensor(*tensor, &idxs, next);
                        self.vals.insert(*dst_val, cur);
                    }
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let take_then = self.eval_pure(cond).bits() != 0;
                if take_then {
                    if let Some(ret) = self.exec_block(then_block) {
                        return Some(ret);
                    }
                    for (param, then_yield, _) in joins {
                        self.bind_join(param, then_yield);
                    }
                } else {
                    if let Some(ret) = self.exec_block(else_block) {
                        return Some(ret);
                    }
                    for (param, _, else_yield) in joins {
                        self.bind_join(param, else_yield);
                    }
                }
            }
            Stmt::For {
                axis,
                start,
                end,
                step,
                carries,
                body,
                ..
            } => {
                let s = self.eval_sym(start);
                let e = self.eval_sym(end);
                let st = self.eval_sym(step);
                assert!(st > 0, "Stmt::For step must be positive, got {st}");

                for (cid, dtype, init, _) in carries {
                    let v = eval_cast(*dtype, self.eval_pure(init));
                    self.vals.insert(*cid, v);
                }

                let prev_axis = self.axes.get(axis).copied();
                let mut i = s;
                while i < e {
                    self.axes.insert(*axis, i);
                    if let Some(ret) = self.exec_block(body) {
                        return Some(ret);
                    }
                    let next_vals: Vec<(ValId, ReferenceScalar)> = carries
                        .iter()
                        .map(|(cid, dtype, _, next)| (*cid, eval_cast(*dtype, self.eval_pure(next))))
                        .collect();
                    for (cid, v) in next_vals {
                        self.vals.insert(cid, v);
                    }
                    i += st;
                }
                match prev_axis {
                    Some(old) => {
                        self.axes.insert(*axis, old);
                    }
                    None => {
                        self.axes.remove(axis);
                    }
                }
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                for (cid, dtype, init, _) in carries {
                    let v = eval_cast(*dtype, self.eval_pure(init));
                    self.vals.insert(*cid, v);
                }
                let mut iters = 0usize;
                loop {
                    iters += 1;
                    assert!(
                        iters <= self.while_limit,
                        "Stmt::While exceeded {} iterations",
                        self.while_limit
                    );
                    if let Some(ret) = self.exec_block(cond_block) {
                        return Some(ret);
                    }
                    if self.eval_pure(cond).bits() == 0 {
                        break;
                    }
                    if let Some(ret) = self.exec_block(body) {
                        return Some(ret);
                    }
                    let next_vals: Vec<(ValId, ReferenceScalar)> = carries
                        .iter()
                        .map(|(cid, dtype, _, next)| (*cid, eval_cast(*dtype, self.eval_pure(next))))
                        .collect();
                    for (cid, v) in next_vals {
                        self.vals.insert(cid, v);
                    }
                }
            }
            Stmt::Check { cond, code } => {
                let ok = self.eval_pure(cond).bits() != 0;
                assert!(ok, "runtime Stmt::Check failed (code={code}, cond={cond:?})");
            }
            Stmt::Return { value } => {
                return Some(self.eval_region_value(value));
            }
        }
        None
    }

    fn bind_join(&mut self, param: &RegionParam, yield_val: &RegionValue) {
        match (param, yield_val) {
            (RegionParam::Scalar(vid, dtype), RegionValue::Scalar(expr, _)) => {
                let v = eval_cast(*dtype, self.eval_pure(expr));
                self.vals.insert(*vid, v);
            }
            (RegionParam::Tensor(dst_tid), RegionValue::Tensor(src_tid)) => {
                if dst_tid != src_tid {
                    let dst_sid = self.decls[dst_tid.0 as usize].view.storage;
                    let src_sid = self.decls[src_tid.0 as usize].view.storage;
                    if dst_sid != src_sid {
                        let t = self.materialize_tensor_view(*src_tid);
                        self.tensor_shapes[dst_tid.0 as usize] = Some(t.shape.clone());
                        self.storages.insert(
                            dst_sid,
                            StorageBuffer {
                                repr: t.repr,
                                dtype: t.dtype,
                                base_shape: t.shape,
                                data: t.data,
                                encoded_bytes: t.encoded_bytes,
                            },
                        );
                    }
                }
            }
            _ => panic!("mismatched If join: param={param:?}, yield={yield_val:?}"),
        }
    }

    fn eval_region_value(&self, rv: &RegionValue) -> InterpValue {
        match rv {
            RegionValue::Scalar(expr, dtype) => {
                InterpValue::Scalar(eval_cast(*dtype, self.eval_pure(expr)))
            }
            RegionValue::Tensor(tid) => InterpValue::Tensor(self.materialize_tensor_view(*tid)),
            RegionValue::Tuple(items) => {
                InterpValue::Tuple(items.iter().map(|i| self.eval_region_value(i)).collect())
            }
        }
    }

    /// Materialize the logical tensor view `tid` from its backing `StorageId`,
    /// honoring `PhysicalView` (`storage`, `byte_offset`, `extents`, `strides`).
    fn materialize_tensor_view(&self, tid: TensorId) -> InterpTensor {
        let decl = &self.decls[tid.0 as usize];
        let shape = self.tensor_shape(tid).to_vec();
        let total: usize = shape.iter().product();
        let mut data = Vec::with_capacity(total);
        let mut coords = vec![0i64; shape.len()];
        for flat in 0..total {
            let mut rem = flat;
            for dim in (0..shape.len()).rev() {
                let ext = shape[dim];
                coords[dim] = (rem % ext) as i64;
                rem /= ext;
            }
            data.push(self.read_tensor(tid, &coords));
        }
        let storage = self.storage(decl.view.storage);
        let is_identity_view = self.eval_sym(&decl.view.byte_offset) == 0
            && storage.base_shape == shape
            && storage.data.len() == total;
        InterpTensor {
            repr: decl.view.repr,
            dtype: registry::representation_info(decl.view.repr).decoded,
            shape,
            data,
            encoded_bytes: if is_identity_view {
                storage.encoded_bytes.clone()
            } else {
                None
            },
        }
    }

    fn eval_index(&self, expr: &PureExpr) -> i64 {
        scalar_to_i64(self.eval_pure(expr))
    }

    fn eval_sym(&self, sym: &SymExpr) -> i64 {
        match sym {
            SymExpr::Const(c) => *c,
            SymExpr::Param(v) => {
                let s = self
                    .vals
                    .get(v)
                    .unwrap_or_else(|| panic!("unbound SymExpr::Param({v:?})"));
                scalar_to_i64(*s)
            }
            SymExpr::Axis(a) => *self
                .axes
                .get(a)
                .unwrap_or_else(|| panic!("unbound SymExpr::Axis({a:?})")),
            SymExpr::Extent { tensor, axis } => self.tensor_shape(*tensor)[*axis] as i64,
            SymExpr::Add(a, b) => self.eval_sym(a) + self.eval_sym(b),
            SymExpr::Sub(a, b) => self.eval_sym(a) - self.eval_sym(b),
            SymExpr::Mul(a, b) => self.eval_sym(a) * self.eval_sym(b),
            SymExpr::FloorDiv(a, b) => {
                let denom = self.eval_sym(b);
                assert!(denom != 0, "SymExpr::FloorDiv division by zero");
                self.eval_sym(a).div_euclid(denom)
            }
            SymExpr::CeilDiv(a, b) => {
                let denom = self.eval_sym(b);
                assert!(denom != 0, "SymExpr::CeilDiv division by zero");
                (self.eval_sym(a) + denom - 1).div_euclid(denom)
            }
            SymExpr::Max(a, b) => self.eval_sym(a).max(self.eval_sym(b)),
            SymExpr::Min(a, b) => self.eval_sym(a).min(self.eval_sym(b)),
        }
    }

    fn eval_pure(&self, expr: &PureExpr) -> ReferenceScalar {
        match expr {
            PureExpr::Const(c) => *c,
            PureExpr::Val(v) => *self
                .vals
                .get(v)
                .unwrap_or_else(|| panic!("unbound PureExpr::Val({v:?})")),
            PureExpr::Axis(a) => {
                let v = *self
                    .axes
                    .get(a)
                    .unwrap_or_else(|| panic!("unbound PureExpr::Axis({a:?})"));
                ReferenceScalar::I32(v as i32)
            }
            PureExpr::Extent { tensor, axis } => {
                ReferenceScalar::I32(self.tensor_shape(*tensor)[*axis] as i32)
            }
            PureExpr::Unary { op, arg, .. } => {
                let a = self.eval_pure(arg);
                eval_unary(*op, a)
            }
            PureExpr::Math { op, args, dtype } => {
                let vals: Vec<ReferenceScalar> = args.iter().map(|a| self.eval_pure(a)).collect();
                eval_math(*op, &vals, *dtype)
            }
            PureExpr::Binary { op, lhs, rhs, dtype } => {
                let l = self.eval_pure(lhs);
                let r = self.eval_pure(rhs);
                eval_pure_binary(*op, l, r, *dtype)
            }
            PureExpr::Fma { a, b, c, dtype } => {
                let va = eval_cast(*dtype, self.eval_pure(a));
                let vb = eval_cast(*dtype, self.eval_pure(b));
                let vc = eval_cast(*dtype, self.eval_pure(c));
                let recipe = reference_math::scalar_recipe(
                    ScalarOp::Math(MathOp::Fma),
                    &[*dtype, *dtype, *dtype],
                );
                reference_math::evaluate(&recipe, &[va, vb, vc])
                    .expect("FMA reference_math evaluation failed")
            }
            PureExpr::RoundTo { arg, repr, dtype } => {
                let v = self.eval_pure(arg);
                let target_dtype = registry::representation_info(*repr).decoded;
                let rounded = eval_cast(target_dtype, v);
                if target_dtype != *dtype {
                    eval_cast(*dtype, rounded)
                } else {
                    rounded
                }
            }
            PureExpr::Cast { arg, to, .. } => {
                let v = self.eval_pure(arg);
                eval_cast(*to, v)
            }
            PureExpr::Bitcast { arg, to } => {
                let v = self.eval_pure(arg);
                ReferenceScalar::from_bits(*to, v.bits())
            }
            PureExpr::Select {
                cond,
                then_val,
                else_val,
                dtype,
            } => {
                let c = self.eval_pure(cond).bits() != 0;
                let picked = if c {
                    self.eval_pure(then_val)
                } else {
                    self.eval_pure(else_val)
                };
                eval_cast(*dtype, picked)
            }
        }
    }
}

fn word_pair_indices(idxs: &[i64]) -> (Vec<i64>, Vec<i64>) {
    assert!(!idxs.is_empty(), "u64 atomic requires at least one index");
    let last = *idxs.last().unwrap();
    assert!(
        last >= 0 && last % 2 == 0,
        "u64 atomic requires even-aligned word index, got {last}"
    );
    let lo = idxs.to_vec();
    let mut hi = idxs.to_vec();
    *hi.last_mut().unwrap() = last + 1;
    (lo, hi)
}

fn scalar_to_i64(s: ReferenceScalar) -> i64 {
    match s {
        ReferenceScalar::I32(v) => v as i64,
        ReferenceScalar::U32(v) => v as i64,
        ReferenceScalar::U64(v) => v as i64,
        ReferenceScalar::Bool(b) => i64::from(b),
        other => panic!("expected integer scalar for index/sym, got {other:?}"),
    }
}

fn eval_cast(to: DType, val: ReferenceScalar) -> ReferenceScalar {
    if val.dtype() == to {
        return val;
    }
    let recipe = reference_math::scalar_recipe(ScalarOp::Cast(to), &[val.dtype()]);
    reference_math::evaluate(&recipe, &[val]).expect("cast failed")
}

fn eval_unary(op: UnaryOp, val: ReferenceScalar) -> ReferenceScalar {
    let recipe = reference_math::scalar_recipe(ScalarOp::Unary(op), &[val.dtype()]);
    reference_math::evaluate(&recipe, &[val]).expect("unary op failed")
}

fn eval_binary(op: BinaryOp, a: ReferenceScalar, b: ReferenceScalar, _hint: DType) -> ReferenceScalar {
    let (a, b) = if matches!(op, BinaryOp::Shl | BinaryOp::Shr) {
        (a, b)
    } else {
        let dtype = DType::promote(a.dtype(), b.dtype()).unwrap_or_else(|| {
            panic!(
                "impossible DType::promote mismatch in binary op {op:?}: {:?} vs {:?}",
                a.dtype(),
                b.dtype()
            )
        });
        (eval_cast(dtype, a), eval_cast(dtype, b))
    };
    let recipe = reference_math::scalar_recipe(ScalarOp::Binary(op), &[a.dtype(), b.dtype()]);
    reference_math::evaluate(&recipe, &[a, b])
        .unwrap_or_else(|e| panic!("binary op {op:?} failed: {e:?}"))
}

fn eval_pure_binary(
    op: PureBinaryOp,
    a: ReferenceScalar,
    b: ReferenceScalar,
    dtype: DType,
) -> ReferenceScalar {
    match op {
        PureBinaryOp::Min => eval_math(PureMathOp::Min, &[a, b], dtype),
        PureBinaryOp::Max => eval_math(PureMathOp::Max, &[a, b], dtype),
        _ => {
            let lang_op = match op {
                PureBinaryOp::Add => BinaryOp::Add,
                PureBinaryOp::Sub => BinaryOp::Sub,
                PureBinaryOp::Mul => BinaryOp::Mul,
                PureBinaryOp::BitAnd => BinaryOp::BitAnd,
                PureBinaryOp::BitOr => BinaryOp::BitOr,
                PureBinaryOp::BitXor => BinaryOp::BitXor,
                PureBinaryOp::Shl => BinaryOp::Shl,
                PureBinaryOp::Shr => BinaryOp::Shr,
                PureBinaryOp::Eq => BinaryOp::Eq,
                PureBinaryOp::Ne => BinaryOp::Ne,
                PureBinaryOp::Lt => BinaryOp::Lt,
                PureBinaryOp::Le => BinaryOp::Le,
                PureBinaryOp::Gt => BinaryOp::Gt,
                PureBinaryOp::Ge => BinaryOp::Ge,
                PureBinaryOp::LogicalAnd => BinaryOp::And,
                PureBinaryOp::LogicalOr => BinaryOp::Or,
                PureBinaryOp::Min | PureBinaryOp::Max => unreachable!(),
            };
            eval_binary(lang_op, a, b, dtype)
        }
    }
}

fn eval_math(op: PureMathOp, args: &[ReferenceScalar], dtype: DType) -> ReferenceScalar {
    if op == PureMathOp::Tanh {
        // Route Tanh strictly through `seismic_lang::reference_math` (zero host libm):
        // overflow-safe `copysign((1 - exp(-2|x|)) / (1 + exp(-2|x|)), x)`.
        let x = eval_cast(DType::F32, args[0]);
        let sign_bit = (x.bits() as u32) & 0x8000_0000;
        let abs_x = eval_math(PureMathOp::Abs, &[x], DType::F32);
        let neg2 = ReferenceScalar::F32((-2.0f32).to_bits());
        let neg2_abs = eval_binary(BinaryOp::Mul, abs_x, neg2, DType::F32);
        let e = eval_math(PureMathOp::Exp, &[neg2_abs], DType::F32);
        let one = ReferenceScalar::F32(1.0f32.to_bits());
        let num = eval_binary(BinaryOp::Sub, one, e, DType::F32);
        let den = eval_binary(BinaryOp::Add, one, e, DType::F32);
        let mag = eval_binary(BinaryOp::Div, num, den, DType::F32);
        let res = if ((mag.bits() as u32) & 0x7FFF_FFFF) > 0x7F80_0000 {
            mag
        } else {
            ReferenceScalar::F32((mag.bits() as u32) | sign_bit)
        };
        return eval_cast(dtype, res);
    }
    let lang_op = match op {
        PureMathOp::Abs => MathOp::Abs,
        PureMathOp::Min => MathOp::Min,
        PureMathOp::Max => MathOp::Max,
        PureMathOp::Sqrt => MathOp::Sqrt,
        PureMathOp::Rsqrt => MathOp::Rsqrt,
        PureMathOp::Exp => MathOp::Exp,
        PureMathOp::Exp2 => MathOp::Exp2,
        PureMathOp::Log => MathOp::Log,
        PureMathOp::Sin => MathOp::Sin,
        PureMathOp::Cos => MathOp::Cos,
        PureMathOp::Rint => MathOp::Rint,
        PureMathOp::Tanh => unreachable!(),
    };
    let promoted = args
        .iter()
        .skip(1)
        .fold(args[0].dtype(), |acc, a| {
            DType::promote(acc, a.dtype()).unwrap_or_else(|| {
                panic!(
                    "impossible DType::promote mismatch in math op {op:?}: {acc:?} vs {:?}",
                    a.dtype()
                )
            })
        });
    let cast_args: Vec<ReferenceScalar> = args.iter().map(|&a| eval_cast(promoted, a)).collect();
    let types: Vec<DType> = cast_args.iter().map(|a| a.dtype()).collect();
    let recipe = reference_math::scalar_recipe(ScalarOp::Math(lang_op), &types);
    reference_math::evaluate(&recipe, &cast_args)
        .unwrap_or_else(|e| panic!("math op {op:?} failed: {e:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eval_sym_min_zero_one_returns_zero_on_host() {
        let state = InterpState {
            decls: &[],
            vals: HashMap::from([
                (ValId(0), ReferenceScalar::I32(0)),
                (ValId(1), ReferenceScalar::I32(1)),
            ]),
            axes: HashMap::new(),
            storages: HashMap::new(),
            tensor_shapes: Vec::new(),
            hook: None,
            while_limit: 16,
        };
        let const_min = SymExpr::Min(Box::new(SymExpr::Const(0)), Box::new(SymExpr::Const(1)));
        let param_min = SymExpr::Min(
            Box::new(SymExpr::Param(ValId(0))),
            Box::new(SymExpr::Param(ValId(1))),
        );
        assert_eq!(state.eval_sym(&const_min), 0);
        assert_eq!(state.eval_sym(&param_min), 0);
    }

    #[test]
    fn as60_repack_interp_honors_src_byte_offset_lead_1_and_16() {
        use crate::{
            AdmitContract, ControlScopeId, PhysicalView, StmtId, StorageAccess, StorageId,
            TensorRole, WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let src_repr = registry::representation("gguf_q8_0").expect("gguf_q8_0");
        let dst_repr = registry::representation("q8g32s@rows16").expect("q8g32s@rows16");
        let conv = registry::representation_conversion(src_repr, dst_repr)
            .expect("gguf_q8_0 -> q8g32s@rows16 conversion");

        // Build 1 row x 32 cols of Q8_0: f16 scale = 1.0 (0x3c00) + 32 signed i8 codes [1..=32].
        let mut q8_bytes = Vec::with_capacity(34);
        q8_bytes.extend_from_slice(&0x3c00u16.to_le_bytes());
        for i in 1i8..=32 {
            q8_bytes.push(i as u8);
        }

        let run_repack = |lead: usize| -> Vec<ReferenceScalar> {
            let mut padded = vec![0xA5u8; lead];
            padded.extend_from_slice(&q8_bytes);

            let src_tid = TensorId(0);
            let dst_tid = TensorId(1);
            let prog = LoopProgram {
                source_hash: 0,
                params: vec![RegionParam::Tensor(src_tid), RegionParam::Tensor(dst_tid)],
                tensors: vec![
                    TensorDecl {
                        id: src_tid,
                        role: TensorRole::Input,
                        view: PhysicalView {
                            storage: StorageId(0),
                            repr: src_repr,
                            decoded_dtype: DType::F32,
                            extents: vec![SymExpr::Const(1), SymExpr::Const(32)],
                            strides: vec![SymExpr::Const(32), SymExpr::Const(1)],
                            byte_offset: SymExpr::Const(0),
                            generation: 0,
                            access: StorageAccess::DeviceRead,
                            slab: None,
                        },
                    },
                    TensorDecl {
                        id: dst_tid,
                        role: TensorRole::Output,
                        view: PhysicalView {
                            storage: StorageId(1),
                            repr: dst_repr,
                            decoded_dtype: DType::F32,
                            extents: vec![SymExpr::Const(1), SymExpr::Const(32)],
                            strides: vec![SymExpr::Const(32), SymExpr::Const(1)],
                            byte_offset: SymExpr::Const(0),
                            generation: 0,
                            access: StorageAccess::DeviceReadWrite,
                            slab: None,
                        },
                    },
                ],
                work_domains: vec![WorkDomainRecord {
                    id: WorkDomainId(0),
                    kind: WorkDomainKind::Parallel,
                    has_observable_side_effect: false,
                    status: WorkDomainStatus::Unassigned,
                }],
                body: Block {
                    scope: ControlScopeId(0),
                    domain: WorkDomainId(0),
                    params: Vec::new(),
                    stmts: vec![(
                        StmtId(0),
                        Stmt::Repack {
                            scope: ControlScopeId(0),
                            op: crate::RepackOp::Convert(conv.id),
                            src: src_tid,
                            dst: dst_tid,
                            src_batch_indices: Vec::new(),
                            src_byte_offset: Some(PureExpr::Const(ReferenceScalar::U64(lead as u64))),
                            dst_batch_indices: Vec::new(),
                            row_unit: Some(PureExpr::Const(ReferenceScalar::I32(0))),
                            k_unit: PureExpr::Const(ReferenceScalar::I32(0)),
                        },
                    )],
                    yields: Vec::new(),
                    local_scratches: Vec::new(),
                },
                result: RegionValue::Tensor(dst_tid),
                use_edges: Vec::new(),
                admit: AdmitContract::Exact,
            };
            let src_tensor =
                InterpTensor::from_encoded_with_lead(src_repr, vec![1, 32], lead, padded)
                    .expect("from_encoded_with_lead");
            let dst_tensor = InterpTensor::zeros(dst_repr, vec![1, 32]);
            let outcome = eval_program(
                &prog,
                &[InterpArg::Tensor(src_tensor), InterpArg::Tensor(dst_tensor)],
            );
            outcome.tensors[dst_tid.0 as usize].data.clone()
        };

        let ref_lead0 = run_repack(0);
        let got_lead1 = run_repack(1);
        let got_lead16 = run_repack(16);
        assert_eq!(got_lead1, ref_lead0, "AS-60: interp repack lead=1 must match lead=0");
        assert_eq!(got_lead16, ref_lead0, "AS-60: interp repack lead=16 must match lead=0");
        // Spot check first element is 1.0f32 (not 0.0 from uninitialized data!).
        assert_eq!(got_lead1[0], ReferenceScalar::F32(1.0f32.to_bits()));
        assert_eq!(got_lead1[31], ReferenceScalar::F32(32.0f32.to_bits()));
    }

    #[test]
    fn aliased_strided_offset_view_shares_backing_storage_on_load_and_store() {
        use crate::{
            AdmitContract, ControlScopeId, PhysicalView, StmtId, StorageAccess, TensorRole,
            WorkDomainId, WorkDomainKind, WorkDomainRecord, WorkDomainStatus,
        };

        let f32_repr = registry::dense(DType::F32);
        let base_tid = TensorId(0);
        let view_tid = TensorId(1);
        let out_tid = TensorId(2);
        // Base is [6] f32 backed by StorageId(0).
        // View is [2] f32 aliasing StorageId(0) at byte_offset=4 (elem 1) with stride=2 -> elems [1, 3].
        // Program:
        //   v0 = Load(view[0])  (reads base[1] == 10.0)
        //   Store(view[1], v0 + 5.0)  (writes base[3] = 15.0)
        //   v1 = Load(base[3])  (reads back 15.0 from shared StorageId(0))
        //   Store(out[0], v1)
        let prog = LoopProgram {
            source_hash: 0,
            params: vec![RegionParam::Tensor(base_tid)],
            tensors: vec![
                TensorDecl {
                    id: base_tid,
                    role: TensorRole::InOut,
                    view: PhysicalView {
                        storage: StorageId(0),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(6)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: view_tid,
                    role: TensorRole::Scratch,
                    view: PhysicalView {
                        storage: StorageId(0),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(2)],
                        strides: vec![SymExpr::Const(2)],
                        byte_offset: SymExpr::Const(4),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                },
                TensorDecl {
                    id: out_tid,
                    role: TensorRole::Output,
                    view: PhysicalView {
                        storage: StorageId(1),
                        repr: f32_repr,
                        decoded_dtype: DType::F32,
                        extents: vec![SymExpr::Const(1)],
                        strides: vec![SymExpr::Const(1)],
                        byte_offset: SymExpr::Const(0),
                        generation: 0,
                        access: StorageAccess::DeviceReadWrite,
                        slab: None,
                    },
                },
            ],
            work_domains: vec![WorkDomainRecord {
                id: WorkDomainId(0),
                kind: WorkDomainKind::Parallel,
                has_observable_side_effect: false,
                status: WorkDomainStatus::Unassigned,
            }],
            body: Block {
                scope: ControlScopeId(0),
                domain: WorkDomainId(0),
                params: Vec::new(),
                stmts: vec![
                    (
                        StmtId(0),
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: ValId(0),
                            tensor: view_tid,
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(1),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: view_tid,
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(1))],
                            value: PureExpr::Binary {
                                op: PureBinaryOp::Add,
                                lhs: Box::new(PureExpr::Val(ValId(0))),
                                rhs: Box::new(PureExpr::Const(ReferenceScalar::F32(
                                    5.0f32.to_bits(),
                                ))),
                                dtype: DType::F32,
                            },
                        },
                    ),
                    (
                        StmtId(2),
                        Stmt::Load {
                            scope: ControlScopeId(0),
                            dst: ValId(1),
                            tensor: base_tid,
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(3))],
                            dtype: DType::F32,
                            component: None,
                        },
                    ),
                    (
                        StmtId(3),
                        Stmt::Store {
                            scope: ControlScopeId(0),
                            tensor: out_tid,
                            indices: vec![PureExpr::Const(ReferenceScalar::I32(0))],
                            value: PureExpr::Val(ValId(1)),
                        },
                    ),
                ],
                yields: Vec::new(),
                local_scratches: Vec::new(),
            },
            result: RegionValue::Tensor(out_tid),
            use_edges: Vec::new(),
            admit: AdmitContract::Exact,
        };

        let base = InterpTensor::from_f32(vec![6], &[0.0, 10.0, 20.0, 30.0, 40.0, 50.0]);
        let outcome = eval_program(&prog, &[InterpArg::Tensor(base)]);
        assert_eq!(
            outcome.tensors[out_tid.0 as usize].data[0],
            ReferenceScalar::F32(15.0f32.to_bits()),
            "Load(base[3]) must observe Store(view[1]) through shared StorageId"
        );
        assert_eq!(
            outcome.tensors[base_tid.0 as usize].data[3],
            ReferenceScalar::F32(15.0f32.to_bits()),
            "base tensor must reflect strided view mutation at elem 3"
        );
        assert_eq!(
            outcome.tensors[view_tid.0 as usize].data,
            vec![
                ReferenceScalar::F32(10.0f32.to_bits()),
                ReferenceScalar::F32(15.0f32.to_bits()),
            ]
        );
    }

    #[test]
    fn tanh_routes_through_reference_math_for_special_and_normal_values() {
        let eval = |x: f32| -> f32 {
            let r = eval_math(
                PureMathOp::Tanh,
                &[ReferenceScalar::F32(x.to_bits())],
                DType::F32,
            );
            f32::from_bits(r.bits() as u32)
        };
        assert_eq!(eval(0.0).to_bits(), 0.0f32.to_bits());
        assert_eq!(eval(-0.0).to_bits(), (-0.0f32).to_bits());
        assert_eq!(eval(f32::INFINITY), 1.0);
        assert_eq!(eval(f32::NEG_INFINITY), -1.0);
        assert!(eval(f32::NAN).is_nan());
        assert!((eval(1.0) - 1.0f32.tanh()).abs() < 1e-6);
        assert!((eval(-1.0) - (-1.0f32).tanh()).abs() < 1e-6);
    }

    #[test]
    #[should_panic(expected = "impossible DType::promote mismatch")]
    fn eval_binary_panics_on_impossible_dtype_promote_mismatch() {
        let _ = eval_binary(
            BinaryOp::Add,
            ReferenceScalar::I32(1),
            ReferenceScalar::U32(2),
            DType::I32,
        );
    }

    #[test]
    #[should_panic(expected = "impossible DType::promote mismatch")]
    fn eval_math_panics_on_impossible_dtype_promote_mismatch() {
        let _ = eval_math(
            PureMathOp::Max,
            &[ReferenceScalar::I32(1), ReferenceScalar::U32(2)],
            DType::I32,
        );
    }
}
