//! Executable `ScheduledGraph` & `StepGraph` simulator.
//!
//! Directly interprets `PureExpr`, `Block`, `PartialMergeSpec` (evaluating both
//! `empty_identity` and `combine_block`), and whole-step `StepGraph` execution
//! including `HostPublish` / `HostWait` / `Kernel` ordering, success, failure,
//! cancellation, and in-flight slot reuse.

use std::collections::{HashMap, HashSet};

use seismic_lang::intrinsics::AtomicOp;
use seismic_lang::reference_math::ReferenceScalar;
use seismic_lang::syntax::ast::UnaryOp;
use seismic_lang::types::DType;
use seismic_loop_ir::{
    AxisId, Block, ControlScopeId, PureBinaryOp, PureExpr, PureMathOp, RegionParam, RegionValue,
    Stmt, StmtId, SymExpr, TensorId, ValId, WorkDomainId,
};
use seismic_operand::ExecutableOperandRecipe;

use crate::factorize::{eval_wy_chunk, WyStep};
use crate::planner::tensor_physical_bytes;
use crate::{
    BoundVariant, LinearRecurrenceFactorization, PartialMergeSpec, ProtocolNode, RetirementReceipt,
    ScheduledNode, ScheduledNodeKind, StepNode, StepNodeId, TensorTraffic, ValueResidency,
};

/// Runtime scalar value used by the plan simulator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SimValue {
    F32(f32),
    I32(i32),
    U32(u32),
    U64(u64),
    Bool(bool),
}

impl SimValue {
    pub fn from_reference(s: ReferenceScalar) -> Self {
        match s {
            ReferenceScalar::F32(bits) => Self::F32(f32::from_bits(bits)),
            ReferenceScalar::F16(_) | ReferenceScalar::BF16(_) => Self::F32(s.to_f64() as f32),
            ReferenceScalar::I32(v) => Self::I32(v),
            ReferenceScalar::U32(v) => Self::U32(v),
            ReferenceScalar::U64(v) => Self::U64(v),
            ReferenceScalar::Bool(b) => Self::Bool(b),
        }
    }

    pub fn as_f32(self) -> Result<f32, String> {
        match self {
            Self::F32(v) => Ok(v),
            Self::I32(v) => Ok(v as f32),
            Self::U32(v) => Ok(v as f32),
            Self::U64(v) => Ok(v as f32),
            Self::Bool(_) => Err("cannot convert Bool to f32".to_string()),
        }
    }

    pub fn as_u64(self) -> Result<u64, String> {
        match self {
            Self::U64(v) => Ok(v),
            Self::U32(v) => Ok(u64::from(v)),
            Self::I32(v) if v >= 0 => Ok(v as u64),
            other => Err(format!("expected non-negative integer, got {other:?}")),
        }
    }

    pub fn as_usize(self) -> Result<usize, String> {
        self.as_u64().map(|v| v as usize)
    }

    pub fn as_bool(self) -> Result<bool, String> {
        match self {
            Self::Bool(b) => Ok(b),
            other => Err(format!("expected Bool, got {other:?}")),
        }
    }
}

/// Concrete numerical inputs bound to a non-scalar `ScheduledNode` for
/// executable simulation (never silently skipped as a no-op).
#[derive(Clone, Debug, PartialEq)]
pub enum NodeSimBinding {
    /// Partition partial states (nonempty and/or empty) folded through `PartialMergeSpec`.
    PartitionedReduce {
        partitions: Vec<Vec<f32>>,
        output_tensor: Option<TensorId>,
    },
    /// Chunked WY block-transfer recurrence inputs evaluated through the scheduled
    /// [`LinearRecurrenceFactorization`] (`Diagonal` or `DiagonalPlusRank1`).
    ChunkedWy {
        initial_state: Vec<Vec<f64>>,
        steps: Vec<WyStep>,
        /// Optional symbolic `ValId` bindings used when evaluating `PureExpr`s
        /// inside the scheduled factorization (`alpha`, `u`, `w`, `v`/`b`).
        alpha_val: Option<ValId>,
        u_val: Option<ValId>,
        w_val: Option<ValId>,
        v_val: Option<ValId>,
        output_tensor: Option<TensorId>,
    },
}

/// Concrete tensor memory backing the simulator.
#[derive(Clone, Debug, Default)]
pub struct SimMemory {
    pub f32_tensors: HashMap<TensorId, Vec<f32>>,
    pub u64_tensors: HashMap<TensorId, Vec<u64>>,
    pub byte_tensors: HashMap<TensorId, Vec<u8>>,
    pub extents: HashMap<TensorId, Vec<u64>>,
    pub node_bindings: HashMap<WorkDomainId, NodeSimBinding>,
    pub scalar_bindings: HashMap<ValId, SimValue>,
}

impl SimMemory {
    pub fn bind_scalar(&mut self, val: ValId, value: SimValue) {
        self.scalar_bindings.insert(val, value);
    }
    pub fn insert_f32(&mut self, id: TensorId, extents: Vec<u64>, data: Vec<f32>) {
        self.extents.insert(id, extents);
        self.f32_tensors.insert(id, data);
    }

    pub fn insert_u64(&mut self, id: TensorId, extents: Vec<u64>, data: Vec<u64>) {
        self.extents.insert(id, extents);
        self.u64_tensors.insert(id, data);
    }

    pub fn insert_bytes(&mut self, id: TensorId, extents: Vec<u64>, data: Vec<u8>) {
        self.extents.insert(id, extents);
        self.byte_tensors.insert(id, data);
    }

    pub fn bind_node(&mut self, domain: WorkDomainId, binding: NodeSimBinding) {
        self.node_bindings.insert(domain, binding);
    }

    fn flat_index(&self, tensor: TensorId, indices: &[usize]) -> Result<usize, String> {
        if indices.is_empty() {
            return Ok(0);
        }
        if indices.len() == 1 {
            return Ok(indices[0]);
        }
        let exts = self
            .extents
            .get(&tensor)
            .ok_or_else(|| format!("missing extents for {tensor:?}"))?;
        if exts.len() != indices.len() {
            return Err(format!(
                "rank mismatch for {tensor:?}: {} indices vs {} extents",
                indices.len(),
                exts.len()
            ));
        }
        let mut flat = 0usize;
        for (&idx, &ext) in indices.iter().zip(exts.iter()) {
            let e = ext as usize;
            if idx >= e {
                return Err(format!("index {idx} out of bounds for extent {e} on {tensor:?}"));
            }
            flat = flat * e + idx;
        }
        Ok(flat)
    }
}

/// Evaluation environment for `PureExpr` and `Block`.
#[derive(Clone, Debug, Default)]
pub struct EvalEnv {
    pub vals: HashMap<ValId, SimValue>,
    pub axes: HashMap<AxisId, i64>,
}

/// Evaluate a [`PureExpr`] in `env` and `mem`.
pub fn eval_pure_expr(expr: &PureExpr, env: &EvalEnv, mem: &SimMemory) -> Result<SimValue, String> {
    match expr {
        PureExpr::Const(c) => Ok(SimValue::from_reference(*c)),
        PureExpr::Val(v) => env
            .vals
            .get(v)
            .copied()
            .ok_or_else(|| format!("unbound ValId {v:?}")),
        PureExpr::Axis(ax) => env
            .axes
            .get(ax)
            .map(|&v| SimValue::I32(v as i32))
            .ok_or_else(|| format!("unbound AxisId {ax:?}")),
        PureExpr::Extent { tensor, axis } => {
            let exts = mem
                .extents
                .get(tensor)
                .ok_or_else(|| format!("missing extents for {tensor:?}"))?;
            let v = *exts
                .get(*axis)
                .ok_or_else(|| format!("axis {axis} out of range for {tensor:?}"))?;
            Ok(SimValue::U64(v))
        }
        PureExpr::Unary { op, arg, .. } => {
            let v = eval_pure_expr(arg, env, mem)?;
            match (op, v) {
                (UnaryOp::Neg, SimValue::F32(x)) => Ok(SimValue::F32(-x)),
                (UnaryOp::Neg, SimValue::I32(x)) => Ok(SimValue::I32(x.wrapping_neg())),
                (UnaryOp::Not, SimValue::Bool(b)) => Ok(SimValue::Bool(!b)),
                (UnaryOp::BitNot, SimValue::U32(x)) => Ok(SimValue::U32(!x)),
                (UnaryOp::BitNot, SimValue::U64(x)) => Ok(SimValue::U64(!x)),
                (UnaryOp::BitNot, SimValue::I32(x)) => Ok(SimValue::I32(!x)),
                _ => Err(format!("unsupported unary op {op:?} on {v:?}")),
            }
        }
        PureExpr::Math { op, args, .. } => {
            let mut fargs = Vec::with_capacity(args.len());
            for a in args {
                fargs.push(eval_pure_expr(a, env, mem)?.as_f32()?);
            }
            let res = match op {
                PureMathOp::Abs => fargs[0].abs(),
                PureMathOp::Min => fargs[0].min(fargs[1]),
                PureMathOp::Max => fargs[0].max(fargs[1]),
                PureMathOp::Sqrt => fargs[0].sqrt(),
                PureMathOp::Rsqrt => 1.0 / fargs[0].sqrt(),
                PureMathOp::Exp => fargs[0].exp(),
                PureMathOp::Exp2 => fargs[0].exp2(),
                PureMathOp::Log => fargs[0].ln(),
                PureMathOp::Sin => fargs[0].sin(),
                PureMathOp::Cos => fargs[0].cos(),
                PureMathOp::Tanh => fargs[0].tanh(),
                PureMathOp::Rint => fargs[0].round_ties_even(),
            };
            Ok(SimValue::F32(res))
        }
        PureExpr::Binary {
            op,
            lhs,
            rhs,
            dtype,
        } => {
            let l = eval_pure_expr(lhs, env, mem)?;
            let r = eval_pure_expr(rhs, env, mem)?;
            eval_binary(*op, l, r, *dtype)
        }
        PureExpr::Fma { a, b, c, .. } => {
            let fa = eval_pure_expr(a, env, mem)?.as_f32()?;
            let fb = eval_pure_expr(b, env, mem)?.as_f32()?;
            let fc = eval_pure_expr(c, env, mem)?.as_f32()?;
            Ok(SimValue::F32(fa.mul_add(fb, fc)))
        }
        PureExpr::RoundTo { arg, .. } => eval_pure_expr(arg, env, mem),
        PureExpr::Cast { arg, to, .. } => {
            let v = eval_pure_expr(arg, env, mem)?;
            match to {
                DType::F32 | DType::F16 | DType::BF16 => Ok(SimValue::F32(v.as_f32()?)),
                DType::I32 => Ok(SimValue::I32(v.as_f32()? as i32)),
                DType::U32 => Ok(SimValue::U32(v.as_u64()? as u32)),
                DType::U64 => Ok(SimValue::U64(v.as_u64()?)),
                DType::Bool => Ok(SimValue::Bool(v.as_u64()? != 0)),
            }
        }
        PureExpr::Bitcast { arg, to } => {
            let v = eval_pure_expr(arg, env, mem)?;
            let bits = match v {
                SimValue::F32(x) => u64::from(x.to_bits()),
                SimValue::I32(x) => u64::from(x as u32),
                SimValue::U32(x) => u64::from(x),
                SimValue::U64(x) => x,
                SimValue::Bool(b) => u64::from(b),
            };
            Ok(match to {
                DType::F32 | DType::F16 | DType::BF16 => SimValue::F32(f32::from_bits(bits as u32)),
                DType::I32 => SimValue::I32(bits as i32),
                DType::U32 => SimValue::U32(bits as u32),
                DType::U64 => SimValue::U64(bits),
                DType::Bool => SimValue::Bool(bits != 0),
            })
        }
        PureExpr::Select {
            cond,
            then_val,
            else_val,
            ..
        } => {
            let c = eval_pure_expr(cond, env, mem)?.as_bool()?;
            if c {
                eval_pure_expr(then_val, env, mem)
            } else {
                eval_pure_expr(else_val, env, mem)
            }
        }
    }
}

fn eval_binary(op: PureBinaryOp, l: SimValue, r: SimValue, dtype: DType) -> Result<SimValue, String> {
    match (l, r) {
        (SimValue::F32(a), SimValue::F32(b)) => Ok(match op {
            PureBinaryOp::Add => SimValue::F32(a + b),
            PureBinaryOp::Sub => SimValue::F32(a - b),
            PureBinaryOp::Mul => SimValue::F32(a * b),
            PureBinaryOp::Min => SimValue::F32(a.min(b)),
            PureBinaryOp::Max => SimValue::F32(a.max(b)),
            PureBinaryOp::Eq => SimValue::Bool(a == b),
            PureBinaryOp::Ne => SimValue::Bool(a != b),
            PureBinaryOp::Lt => SimValue::Bool(a < b),
            PureBinaryOp::Le => SimValue::Bool(a <= b),
            PureBinaryOp::Gt => SimValue::Bool(a > b),
            PureBinaryOp::Ge => SimValue::Bool(a >= b),
            _ => return Err(format!("unsupported f32 binary op {op:?}")),
        }),
        (SimValue::U64(a), SimValue::U64(b)) => Ok(match op {
            PureBinaryOp::Add => SimValue::U64(a.wrapping_add(b)),
            PureBinaryOp::Sub => SimValue::U64(a.wrapping_sub(b)),
            PureBinaryOp::Mul => SimValue::U64(a.wrapping_mul(b)),
            PureBinaryOp::Min => SimValue::U64(a.min(b)),
            PureBinaryOp::Max => SimValue::U64(a.max(b)),
            PureBinaryOp::BitAnd => SimValue::U64(a & b),
            PureBinaryOp::BitOr => SimValue::U64(a | b),
            PureBinaryOp::BitXor => SimValue::U64(a ^ b),
            PureBinaryOp::Shl => SimValue::U64(a.wrapping_shl(b as u32)),
            PureBinaryOp::Shr => SimValue::U64(a.wrapping_shr(b as u32)),
            PureBinaryOp::Eq => SimValue::Bool(a == b),
            PureBinaryOp::Ne => SimValue::Bool(a != b),
            PureBinaryOp::Lt => SimValue::Bool(a < b),
            PureBinaryOp::Le => SimValue::Bool(a <= b),
            PureBinaryOp::Gt => SimValue::Bool(a > b),
            PureBinaryOp::Ge => SimValue::Bool(a >= b),
            _ => return Err(format!("unsupported u64 binary op {op:?}")),
        }),
        (SimValue::U32(a), SimValue::U32(b)) => Ok(match op {
            PureBinaryOp::Add => SimValue::U32(a.wrapping_add(b)),
            PureBinaryOp::Sub => SimValue::U32(a.wrapping_sub(b)),
            PureBinaryOp::Mul => SimValue::U32(a.wrapping_mul(b)),
            PureBinaryOp::Min => SimValue::U32(a.min(b)),
            PureBinaryOp::Max => SimValue::U32(a.max(b)),
            PureBinaryOp::Eq => SimValue::Bool(a == b),
            PureBinaryOp::Ne => SimValue::Bool(a != b),
            PureBinaryOp::Lt => SimValue::Bool(a < b),
            PureBinaryOp::Le => SimValue::Bool(a <= b),
            PureBinaryOp::Gt => SimValue::Bool(a > b),
            PureBinaryOp::Ge => SimValue::Bool(a >= b),
            _ => return Err(format!("unsupported u32 binary op {op:?}")),
        }),
        (SimValue::I32(a), SimValue::I32(b)) => Ok(match op {
            PureBinaryOp::Add => SimValue::I32(a.wrapping_add(b)),
            PureBinaryOp::Sub => SimValue::I32(a.wrapping_sub(b)),
            PureBinaryOp::Mul => SimValue::I32(a.wrapping_mul(b)),
            PureBinaryOp::Min => SimValue::I32(a.min(b)),
            PureBinaryOp::Max => SimValue::I32(a.max(b)),
            PureBinaryOp::Eq => SimValue::Bool(a == b),
            PureBinaryOp::Ne => SimValue::Bool(a != b),
            PureBinaryOp::Lt => SimValue::Bool(a < b),
            PureBinaryOp::Le => SimValue::Bool(a <= b),
            PureBinaryOp::Gt => SimValue::Bool(a > b),
            PureBinaryOp::Ge => SimValue::Bool(a >= b),
            _ => return Err(format!("unsupported i32 binary op {op:?}")),
        }),
        (SimValue::Bool(a), SimValue::Bool(b)) => Ok(match op {
            PureBinaryOp::LogicalAnd => SimValue::Bool(a && b),
            PureBinaryOp::LogicalOr => SimValue::Bool(a || b),
            PureBinaryOp::Eq => SimValue::Bool(a == b),
            PureBinaryOp::Ne => SimValue::Bool(a != b),
            _ => return Err(format!("unsupported bool binary op {op:?}")),
        }),
        _ => Err(format!(
            "type mismatch in binary op {op:?} (dtype {dtype:?}): {l:?} vs {r:?}"
        )),
    }
}

fn eval_sym_expr(sym: &SymExpr, env: &EvalEnv, mem: &SimMemory) -> Result<i64, String> {
    match sym {
        SymExpr::Const(c) => Ok(*c),
        SymExpr::Param(v) => Ok(env
            .vals
            .get(v)
            .ok_or_else(|| format!("unbound SymExpr param {v:?}"))?
            .as_u64()? as i64),
        SymExpr::Axis(ax) => env
            .axes
            .get(ax)
            .copied()
            .ok_or_else(|| format!("unbound SymExpr axis {ax:?}")),
        SymExpr::Extent { tensor, axis } => {
            let exts = mem
                .extents
                .get(tensor)
                .ok_or_else(|| format!("missing extents for {tensor:?}"))?;
            Ok(*exts
                .get(*axis)
                .ok_or_else(|| format!("axis {axis} out of range for {tensor:?}"))?
                as i64)
        }
        SymExpr::Add(a, b) => Ok(eval_sym_expr(a, env, mem)? + eval_sym_expr(b, env, mem)?),
        SymExpr::Sub(a, b) => Ok(eval_sym_expr(a, env, mem)? - eval_sym_expr(b, env, mem)?),
        SymExpr::Mul(a, b) => Ok(eval_sym_expr(a, env, mem)? * eval_sym_expr(b, env, mem)?),
        SymExpr::FloorDiv(a, b) => {
            let denom = eval_sym_expr(b, env, mem)?;
            if denom == 0 {
                return Err("SymExpr FloorDiv by zero".to_string());
            }
            Ok(eval_sym_expr(a, env, mem)?.div_euclid(denom))
        }
        SymExpr::CeilDiv(a, b) => {
            let num = eval_sym_expr(a, env, mem)?;
            let denom = eval_sym_expr(b, env, mem)?;
            if denom <= 0 {
                return Err("SymExpr CeilDiv non-positive divisor".to_string());
            }
            Ok((num + denom - 1).div_euclid(denom))
        }
        SymExpr::Max(a, b) => Ok(eval_sym_expr(a, env, mem)?.max(eval_sym_expr(b, env, mem)?)),
        SymExpr::Min(a, b) => Ok(eval_sym_expr(a, env, mem)?.min(eval_sym_expr(b, env, mem)?)),
    }
}

/// Execute a structured [`Block`], returning its yielded scalar values.
pub fn eval_block(
    block: &Block,
    env: &mut EvalEnv,
    mem: &mut SimMemory,
) -> Result<Vec<SimValue>, String> {
    for (_sid, stmt) in &block.stmts {
        match stmt {
            Stmt::Let { dst, expr, .. } => {
                let v = eval_pure_expr(expr, env, mem)?;
                env.vals.insert(*dst, v);
            }
            Stmt::DivRem {
                dst,
                is_rem,
                lhs,
                rhs,
                ..
            } => {
                let l = eval_pure_expr(lhs, env, mem)?;
                let r = eval_pure_expr(rhs, env, mem)?;
                let out = match (l, r) {
                    (SimValue::F32(a), SimValue::F32(b)) => {
                        if *is_rem {
                            SimValue::F32(a % b)
                        } else {
                            SimValue::F32(a / b)
                        }
                    }
                    (SimValue::U32(a), SimValue::U32(b)) => {
                        if b == 0 {
                            return Err("u32 division by zero".to_string());
                        }
                        SimValue::U32(if *is_rem { a % b } else { a / b })
                    }
                    (SimValue::I32(a), SimValue::I32(b)) => {
                        if b == 0 {
                            return Err("i32 division by zero".to_string());
                        }
                        SimValue::I32(if *is_rem { a % b } else { a / b })
                    }
                    _ => return Err(format!("unsupported DivRem operands {l:?}, {r:?}")),
                };
                env.vals.insert(*dst, out);
            }
            Stmt::Load {
                dst,
                tensor,
                indices,
                dtype,
                component,
                ..
            } => {
                if let Some(role) = component {
                    return Err(format!(
                        "Stmt::Load with QuantizedComponent::{role:?} is not supported by the scalar schedule simulator"
                    ));
                }
                let mut idxs = Vec::with_capacity(indices.len());
                for ix in indices {
                    idxs.push(eval_pure_expr(ix, env, mem)?.as_usize()?);
                }
                let flat = mem.flat_index(*tensor, &idxs)?;
                let val = if *dtype == DType::U64 {
                    let buf = mem
                        .u64_tensors
                        .get(tensor)
                        .ok_or_else(|| format!("missing u64 tensor {tensor:?}"))?;
                    SimValue::U64(*buf.get(flat).ok_or_else(|| format!("OOB load {flat}"))?)
                } else {
                    let buf = mem
                        .f32_tensors
                        .get(tensor)
                        .ok_or_else(|| format!("missing f32 tensor {tensor:?}"))?;
                    SimValue::F32(*buf.get(flat).ok_or_else(|| format!("OOB load {flat}"))?)
                };
                env.vals.insert(*dst, val);
            }
            Stmt::Store {
                tensor,
                indices,
                value,
                ..
            } => {
                let mut idxs = Vec::with_capacity(indices.len());
                for ix in indices {
                    idxs.push(eval_pure_expr(ix, env, mem)?.as_usize()?);
                }
                let flat = mem.flat_index(*tensor, &idxs)?;
                let val = eval_pure_expr(value, env, mem)?;
                match val {
                    SimValue::U64(v) => {
                        let buf = mem
                            .u64_tensors
                            .get_mut(tensor)
                            .ok_or_else(|| format!("missing u64 tensor {tensor:?}"))?;
                        *buf.get_mut(flat).ok_or_else(|| format!("OOB store {flat}"))? = v;
                    }
                    other => {
                        let fv = other.as_f32()?;
                        let buf = mem
                            .f32_tensors
                            .get_mut(tensor)
                            .ok_or_else(|| format!("missing f32 tensor {tensor:?}"))?;
                        *buf.get_mut(flat).ok_or_else(|| format!("OOB store {flat}"))? = fv;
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
                let mut idxs = Vec::with_capacity(indices.len());
                for ix in indices {
                    idxs.push(eval_pure_expr(ix, env, mem)?.as_usize()?);
                }
                let flat = mem.flat_index(*tensor, &idxs)?;
                match op {
                    AtomicOp::LoadAcquireU64 => {
                        let buf = mem
                            .u64_tensors
                            .get(tensor)
                            .ok_or_else(|| format!("missing u64 tensor {tensor:?}"))?;
                        let v = *buf.get(flat).ok_or_else(|| format!("OOB atomic load {flat}"))?;
                        env.vals.insert(*dst_val, SimValue::U64(v));
                    }
                    AtomicOp::StoreReleaseU64 => {
                        let v = eval_pure_expr(&args[0], env, mem)?.as_u64()?;
                        let buf = mem
                            .u64_tensors
                            .get_mut(tensor)
                            .ok_or_else(|| format!("missing u64 tensor {tensor:?}"))?;
                        *buf.get_mut(flat)
                            .ok_or_else(|| format!("OOB atomic store {flat}"))? = v;
                        env.vals.insert(*dst_val, SimValue::U64(v));
                    }
                    AtomicOp::AwaitSlot => {
                        let q = eval_pure_expr(&args[0], env, mem)?.as_u64()?;
                        let buf = mem
                            .u64_tensors
                            .get(tensor)
                            .ok_or_else(|| format!("missing u64 tensor {tensor:?}"))?;
                        let req = *buf
                            .get(flat)
                            .ok_or_else(|| format!("OOB await_slot req {flat}"))?;
                        let ans = *buf
                            .get(flat + 1)
                            .ok_or_else(|| format!("OOB await_slot ans {}", flat + 1))?;
                        env.vals
                            .insert(*dst_val, SimValue::Bool(req == q && ans == q));
                    }
                    AtomicOp::Add | AtomicOp::Max | AtomicOp::Min => {
                        let arg = eval_pure_expr(&args[0], env, mem)?.as_f32()?;
                        let buf = mem
                            .f32_tensors
                            .get_mut(tensor)
                            .ok_or_else(|| format!("missing f32 tensor {tensor:?}"))?;
                        let slot = buf
                            .get_mut(flat)
                            .ok_or_else(|| format!("OOB atomic RMW {flat}"))?;
                        let old = *slot;
                        *slot = match op {
                            AtomicOp::Add => old + arg,
                            AtomicOp::Max => old.max(arg),
                            AtomicOp::Min => old.min(arg),
                            _ => unreachable!(),
                        };
                        env.vals.insert(*dst_val, SimValue::F32(old));
                    }
                }
            }
            Stmt::If {
                cond,
                then_block,
                else_block,
                joins,
            } => {
                let c = eval_pure_expr(cond, env, mem)?.as_bool()?;
                let _ = if c {
                    eval_block(then_block, env, mem)?
                } else {
                    eval_block(else_block, env, mem)?
                };
                for (param, then_y, else_y) in joins {
                    if let RegionParam::Scalar(dst, _) = param {
                        let chosen = if c { then_y } else { else_y };
                        if let RegionValue::Scalar(e, _) = chosen {
                            let v = eval_pure_expr(e, env, mem)?;
                            env.vals.insert(*dst, v);
                        }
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
                let s = eval_sym_expr(start, env, mem)?;
                let e = eval_sym_expr(end, env, mem)?;
                let st = eval_sym_expr(step, env, mem)?;
                if st <= 0 {
                    return Err(format!("For step must be > 0, got {st}"));
                }
                for (cval, _dt, init, _next) in carries {
                    let v = eval_pure_expr(init, env, mem)?;
                    env.vals.insert(*cval, v);
                }
                let mut i = s;
                while i < e {
                    env.axes.insert(*axis, i);
                    let _ = eval_block(body, env, mem)?;
                    let mut next_vals = Vec::with_capacity(carries.len());
                    for (cval, _dt, _init, next) in carries {
                        next_vals.push((*cval, eval_pure_expr(next, env, mem)?));
                    }
                    for (cval, nv) in next_vals {
                        env.vals.insert(cval, nv);
                    }
                    i += st;
                }
            }
            Stmt::While {
                cond_block,
                cond,
                carries,
                body,
                ..
            } => {
                for (cval, _dt, init, _next) in carries {
                    let v = eval_pure_expr(init, env, mem)?;
                    env.vals.insert(*cval, v);
                }
                let mut guard = 0usize;
                loop {
                    guard += 1;
                    if guard > 10_000 {
                        return Err("While loop exceeded simulator iteration cap".to_string());
                    }
                    let _ = eval_block(cond_block, env, mem)?;
                    if !eval_pure_expr(cond, env, mem)?.as_bool()? {
                        break;
                    }
                    let _ = eval_block(body, env, mem)?;
                    let mut next_vals = Vec::with_capacity(carries.len());
                    for (cval, _dt, _init, next) in carries {
                        next_vals.push((*cval, eval_pure_expr(next, env, mem)?));
                    }
                    for (cval, nv) in next_vals {
                        env.vals.insert(cval, nv);
                    }
                }
            }
            Stmt::Check { cond, code } => {
                if !eval_pure_expr(cond, env, mem)?.as_bool()? {
                    return Err(format!("runtime Check failed with code {code}"));
                }
            }
            Stmt::Return { value } => {
                if let RegionValue::Scalar(e, _) = value {
                    return Ok(vec![eval_pure_expr(e, env, mem)?]);
                }
                return Ok(Vec::new());
            }
            Stmt::Repack { .. } => {
                return Err("Stmt::Repack is not supported by the scalar schedule simulator".into());
            }
        }
    }

    let mut out = Vec::with_capacity(block.yields.len());
    for y in &block.yields {
        if let RegionValue::Scalar(e, _) = y {
            out.push(eval_pure_expr(e, env, mem)?);
        }
    }
    Ok(out)
}

/// Execute a [`PartialMergeSpec`] across a slice of partition partial states
/// by evaluating `spec.empty_identity` and interpreting `spec.combine_block`.
pub fn eval_partial_merge(
    spec: &PartialMergeSpec,
    partitions: &[Vec<f32>],
) -> Result<Vec<f32>, String> {
    let mem = SimMemory::default();
    let empty_env = EvalEnv::default();

    // 1. Evaluate empty-partition identity directly from `spec.empty_identity`.
    let mut acc = Vec::with_capacity(spec.empty_identity.len());
    for id_expr in &spec.empty_identity {
        acc.push(eval_pure_expr(id_expr, &empty_env, &mem)?.as_f32()?);
    }

    // 2. Fold each partition into `acc` using `spec.combine_block`.
    let state_len = acc.len();
    for part in partitions {
        if part.len() != state_len {
            return Err(format!(
                "partition state length {} != expected {}",
                part.len(),
                state_len
            ));
        }
        let mut env = EvalEnv::default();
        let mut scratch_mem = SimMemory::default();
        if spec.combine_block.params.len() != 2 * state_len {
            return Err(format!(
                "combine_block expects {} params, got {}",
                2 * state_len,
                spec.combine_block.params.len()
            ));
        }
        for (i, param) in spec.combine_block.params.iter().enumerate() {
            let RegionParam::Scalar(vid, _) = param else {
                return Err("expected scalar RegionParam in combine_block".to_string());
            };
            let val = if i < state_len {
                acc[i]
            } else {
                part[i - state_len]
            };
            env.vals.insert(*vid, SimValue::F32(val));
        }
        let merged = eval_block(&spec.combine_block, &mut env, &mut scratch_mem)?;
        if merged.len() != state_len {
            return Err(format!(
                "combine_block yielded {} values, expected {}",
                merged.len(),
                state_len
            ));
        }
        acc.clear();
        for v in merged {
            acc.push(v.as_f32()?);
        }
    }

    Ok(acc)
}

// ---- Whole-Step StepGraph Simulator ----

/// Simulated host-side completion event for a [`StepNode::HostWait`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProtocolEvent {
    Success { generation: u64 },
    Failure { code: u64 },
    Cancelled,
}

/// Execution trace produced by [`simulate_step_graph`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StepSimTrace {
    pub executed_nodes: Vec<StepNodeId>,
    pub protocol_succeeded: usize,
    pub protocol_failed: usize,
    pub protocol_cancelled: usize,
    pub slot_reuses_while_issued: usize,
}

/// Execute a [`BoundVariant`]'s whole-step `StepGraph` in topological order,
/// verifying protocol publication, host-wait success / failure / cancellation,
/// and in-flight slot reuse, and retiring the bound variant into a
/// [`RetirementReceipt`].
#[allow(clippy::too_many_arguments)]
pub fn simulate_step_graph(
    bound: &BoundVariant<'_>,
    mem: &mut SimMemory,
    wait_events: &HashMap<StepNodeId, ProtocolEvent>,
    traffic: Vec<TensorTraffic>,
    observed_wall_ns: Option<f64>,
    unpadded_max_ns: f64,
    strengthened_lower_bound_ns: f64,
) -> Result<(StepSimTrace, RetirementReceipt), String> {
    let graph = bound.artifact().step_graph();
    graph.verify_acyclic()?;

    let n = graph.nodes().len();
    let mut indeg = vec![0usize; n];
    let mut adj = vec![Vec::new(); n];
    let mut preds = vec![Vec::new(); n];
    for e in graph.edges() {
        adj[e.from.0].push(e.to.0);
        preds[e.to.0].push(e.from.0);
        indeg[e.to.0] += 1;
    }

    // Deterministic Kahn topological order (lowest StepNodeId first).
    let mut ready: Vec<usize> = (0..n).filter(|&i| indeg[i] == 0).collect();
    ready.sort_unstable();
    let mut topo = Vec::with_capacity(n);
    while !ready.is_empty() {
        let u = ready.remove(0);
        topo.push(u);
        for &v in &adj[u] {
            indeg[v] -= 1;
            if indeg[v] == 0 {
                ready.push(v);
                ready.sort_unstable();
            }
        }
    }

    // Track in-flight generations per physical `(slot_tensor, slot_index)` to
    // enforce `slot_reusable_while_issued` per physical slot without aliasing
    // distinct slots of a `FLIGHT > 1` ring.
    let mut in_flight_slots: HashMap<(TensorId, u32), HashSet<u64>> = HashMap::new();
    let mut trace = StepSimTrace {
        executed_nodes: Vec::with_capacity(n),
        protocol_succeeded: 0,
        protocol_failed: 0,
        protocol_cancelled: 0,
        slot_reuses_while_issued: 0,
    };
    let mut cancelled_waits: u32 = 0;
    let mut released_leases: u32 = 0;

    // Track per-node protocol outcomes so a failed/cancelled `HostWait` or
    // `AwaitPages` (e.g. `SplitAtPublication`) gates downstream consumer
    // kernels, matching `InDispatch` cancellation semantics.
    let mut wait_succeeded: HashMap<usize, bool> = HashMap::new();
    let source_body = bound.artifact().source_body();
    for node_idx in topo {
        let sid = StepNodeId(node_idx);
        match &graph.nodes()[node_idx] {
            StepNode::HostPublish(proto) => {
                let q = resolve_protocol_stamp(proto, mem)?;
                publish_slot(proto, q, &mut in_flight_slots, &mut trace)?;
                // Record published runtime stamp in slot tensor if present in SimMemory.
                if let Some(buf) = mem.u64_tensors.get_mut(&proto.slot_tensor) {
                    let req_idx = (proto.slot_layout.req_byte_offset(q) / 8) as usize;
                    if let Some(word) = buf.get_mut(req_idx) {
                        *word = q;
                    }
                }
            }
            StepNode::RequestPages(page) => {
                let q = resolve_protocol_stamp(&page.protocol, mem)?;
                publish_slot(&page.protocol, q, &mut in_flight_slots, &mut trace)?;
                if let Some(buf) = mem.u64_tensors.get_mut(&page.protocol.slot_tensor) {
                    let req_idx = (page.protocol.slot_layout.req_byte_offset(q) / 8) as usize;
                    if let Some(word) = buf.get_mut(req_idx) {
                        *word = q;
                    }
                }
            }
            StepNode::HostWait(proto) => {
                let ok = exec_wait_protocol(
                    sid,
                    proto,
                    wait_events,
                    mem,
                    &mut in_flight_slots,
                    &mut trace,
                    &mut cancelled_waits,
                    &mut released_leases,
                )?;
                wait_succeeded.insert(node_idx, ok);
            }
            StepNode::AwaitPages(page) => {
                let ok = exec_wait_protocol(
                    sid,
                    &page.protocol,
                    wait_events,
                    mem,
                    &mut in_flight_slots,
                    &mut trace,
                    &mut cancelled_waits,
                    &mut released_leases,
                )?;
                wait_succeeded.insert(node_idx, ok);
            }
            StepNode::Kernel(kernel) => {
                let pred_failed = preds[node_idx]
                    .iter()
                    .any(|p| wait_succeeded.get(p) == Some(&false));
                let mut run_body = !pred_failed;
                if run_body {
                    if let Some(proto) = kernel.in_dispatch_wait() {
                        run_body = exec_wait_protocol(
                            sid,
                            proto,
                            wait_events,
                            mem,
                            &mut in_flight_slots,
                            &mut trace,
                            &mut cancelled_waits,
                            &mut released_leases,
                        )?;
                    }
                }
                if !run_body {
                    wait_succeeded.insert(node_idx, false);
                }
                if run_body {
                    for snode in &kernel.graph().nodes {
                        match &snode.kind {
                            ScheduledNodeKind::ControlOrScalar { block } => {
                                let mut env = EvalEnv {
                                    vals: mem.scalar_bindings.clone(),
                                    axes: HashMap::new(),
                                };
                                let _ = eval_block(block, &mut env, mem)?;
                            }
                            ScheduledNodeKind::Contract { stmts, recipes, .. } => {
                                exec_contract_node(snode, stmts, recipes, source_body, mem)?;
                            }
                            ScheduledNodeKind::ExactOrderedParallelOut {
                                stmts,
                                parallel_output_axes,
                            } => {
                                exec_exact_ordered_node(
                                    snode,
                                    stmts,
                                    parallel_output_axes,
                                    source_body,
                                    mem,
                                )?;
                            }
                            ScheduledNodeKind::PartitionedReduce { stmts, merge } => {
                                exec_partitioned_reduce_node(
                                    snode,
                                    stmts,
                                    merge,
                                    source_body,
                                    mem,
                                )?;
                            }
                            ScheduledNodeKind::ChunkedWy {
                                stmts,
                                chunk_size,
                                factorization,
                            } => {
                                exec_chunked_wy_node(
                                    snode,
                                    stmts,
                                    *chunk_size,
                                    factorization,
                                    source_body,
                                    mem,
                                )?;
                            }
                            ScheduledNodeKind::PreQuantizeActI8 { .. } => {
                                // Compiler-synthesized scratch staging kernel; no-op in symbolic simulator.
                            }
                        }
                    }
                }
            }
        }
        trace.executed_nodes.push(sid);
    }

    let receipt = bound.retire(
        observed_wall_ns,
        unpadded_max_ns,
        strengthened_lower_bound_ns,
        traffic,
        cancelled_waits,
        released_leases,
    );
    Ok((trace, receipt))
}

const SLOT_FAILED_BIT: u64 = 1u64 << 63;

/// Single-owner executable stamp resolution for protocol publish/wait nodes.
///
/// Evaluates `proto.stamp_expr` against runtime scalar bindings in `mem`
/// (matching device `lower_in_dispatch_wait`), falling back to
/// `proto.generation` only when `proto.stamp_expr` is `PureExpr::Const`.
fn resolve_protocol_stamp(proto: &ProtocolNode, mem: &SimMemory) -> Result<u64, String> {
    let env = EvalEnv {
        vals: mem.scalar_bindings.clone(),
        axes: HashMap::new(),
    };
    match &proto.stamp_expr {
        PureExpr::Const(_) => eval_pure_expr(&proto.stamp_expr, &env, mem)
            .and_then(SimValue::as_u64)
            .or(Ok(proto.generation)),
        _ => eval_pure_expr(&proto.stamp_expr, &env, mem)?.as_u64(),
    }
}

fn resolve_slot_ring_event(
    proto: &ProtocolNode,
    q: u64,
    mem: &SimMemory,
) -> Option<ProtocolEvent> {
    let buf = mem.u64_tensors.get(&proto.slot_tensor)?;
    let layout = proto.slot_layout;
    let req_idx = (layout.req_byte_offset(q) / 8) as usize;
    let ans_idx = (layout.ans_byte_offset(q) / 8) as usize;
    let &req = buf.get(req_idx)?;
    let &ans = buf.get(ans_idx)?;
    if req != q {
        Some(ProtocolEvent::Cancelled)
    } else if ans == q {
        Some(ProtocolEvent::Success { generation: q })
    } else if ans == (q | SLOT_FAILED_BIT) {
        Some(ProtocolEvent::Failure { code: ans })
    } else {
        None
    }
}

/// Execute a wait protocol node, returning `Ok(true)` if the wait succeeded
/// (consumer body should execute) or `Ok(false)` if it failed/cancelled
/// (consumer body MUST be skipped, matching device `lower_in_dispatch_wait`).
#[allow(clippy::too_many_arguments)]
fn exec_wait_protocol(
    sid: StepNodeId,
    proto: &ProtocolNode,
    wait_events: &HashMap<StepNodeId, ProtocolEvent>,
    mem: &mut SimMemory,
    in_flight_slots: &mut HashMap<(TensorId, u32), HashSet<u64>>,
    trace: &mut StepSimTrace,
    cancelled_waits: &mut u32,
    released_leases: &mut u32,
) -> Result<bool, String> {
    let q = resolve_protocol_stamp(proto, mem)?;
    let event = wait_events
        .get(&sid)
        .copied()
        .or_else(|| resolve_slot_ring_event(proto, q, mem))
        .ok_or_else(|| {
            format!(
                "protocol wait timed out / no event for wait {sid:?} (slot {:?}, stamp {q})",
                proto.slot_tensor
            )
        })?;
    let mut env = EvalEnv {
        vals: mem.scalar_bindings.clone(),
        axes: HashMap::new(),
    };
    let succeeded = match event {
        ProtocolEvent::Success { generation } => {
            if generation != q {
                return Err(format!(
                    "wait {sid:?} stamp mismatch: expected {q}, got {generation}"
                ));
            }
            let _ = eval_block(&proto.on_success, &mut env, mem)?;
            trace.protocol_succeeded += 1;
            true
        }
        ProtocolEvent::Failure { code } => {
            if let Some(ft) = proto.failure_tensor {
                if let Some(buf) = mem.u64_tensors.get_mut(&ft) {
                    if !buf.is_empty() {
                        buf[0] = code;
                    }
                }
            }
            let _ = eval_block(&proto.on_failure, &mut env, mem)?;
            trace.protocol_failed += 1;
            false
        }
        ProtocolEvent::Cancelled => {
            if !proto.cancel_supported {
                return Err(format!(
                    "wait {sid:?} received Cancelled but cancel_supported == false"
                ));
            }
            let _ = eval_block(&proto.on_failure, &mut env, mem)?;
            trace.protocol_cancelled += 1;
            *cancelled_waits += 1;
            false
        }
    };
    let slot_idx = proto.slot_layout.slot_index(q) as u32;
    if let Some(gens) = in_flight_slots.get_mut(&(proto.slot_tensor, slot_idx)) {
        gens.remove(&q);
    }
    *released_leases += 1;
    Ok(succeeded)
}

fn find_stmt_in_block(block: &Block, target: StmtId) -> Option<Stmt> {
    for (sid, stmt) in &block.stmts {
        if *sid == target {
            return Some(stmt.clone());
        }
        match stmt {
            Stmt::If {
                then_block,
                else_block,
                ..
            } => {
                if let Some(found) = find_stmt_in_block(then_block, target) {
                    return Some(found);
                }
                if let Some(found) = find_stmt_in_block(else_block, target) {
                    return Some(found);
                }
            }
            Stmt::For { body, .. } => {
                if let Some(found) = find_stmt_in_block(body, target) {
                    return Some(found);
                }
            }
            Stmt::While {
                cond_block, body, ..
            } => {
                if let Some(found) = find_stmt_in_block(cond_block, target) {
                    return Some(found);
                }
                if let Some(found) = find_stmt_in_block(body, target) {
                    return Some(found);
                }
            }
            _ => {}
        }
    }
    None
}

fn verify_stmts_resolved(
    node_label: &str,
    stmts: &[StmtId],
    source_body: &Block,
    require_source_match: bool,
) -> Result<Vec<(StmtId, Stmt)>, String> {
    if stmts.is_empty() {
        return Err(format!("{node_label} node requires non-empty stmts"));
    }
    let mut resolved = Vec::with_capacity(stmts.len());
    let must_resolve = require_source_match || !source_body.stmts.is_empty();
    if must_resolve {
        for &sid in stmts {
            let stmt = find_stmt_in_block(source_body, sid).ok_or_else(|| {
                format!(
                    "{node_label} references unresolved StmtId {sid:?} not present in source LoopProgram"
                )
            })?;
            resolved.push((sid, stmt));
        }
    }
    Ok(resolved)
}

fn publish_slot(
    proto: &ProtocolNode,
    stamp: u64,
    in_flight_slots: &mut HashMap<(TensorId, u32), HashSet<u64>>,
    trace: &mut StepSimTrace,
) -> Result<(), String> {
    let slot_idx = proto.slot_layout.slot_index(stamp) as u32;
    let gens = in_flight_slots
        .entry((proto.slot_tensor, slot_idx))
        .or_default();
    if !gens.is_empty() {
        if !proto.slot_reusable_while_issued {
            return Err(format!(
                "slot ({:?}, physical_slot={slot_idx}) already occupied by {:?} and slot_reusable_while_issued == false",
                proto.slot_tensor, gens
            ));
        }
        trace.slot_reuses_while_issued += 1;
    }
    gens.insert(stamp);
    Ok(())
}

fn global_output_tensor(snode: &ScheduledNode) -> Option<TensorId> {
    snode.outputs.iter().find_map(|edge| match edge.residency {
        ValueResidency::Global(tid) => Some(tid),
        _ => None,
    })
}

fn find_node_binding<'a>(
    snode: &ScheduledNode,
    mem: &'a SimMemory,
) -> Option<&'a NodeSimBinding> {
    snode
        .work_domains
        .iter()
        .find_map(|wd| mem.node_bindings.get(wd))
}

fn load_matrix_2d(
    mem: &SimMemory,
    tensor: TensorId,
    recipe: Option<&ExecutableOperandRecipe>,
) -> Result<(usize, usize, Vec<f32>), String> {
    let exts = mem
        .extents
        .get(&tensor)
        .ok_or_else(|| format!("unbound tensor {tensor:?}: missing extents in SimMemory"))?;
    if exts.len() != 2 {
        return Err(format!(
            "expected 2D matrix for {tensor:?}, got extents {exts:?}"
        ));
    }
    let rows = usize::try_from(exts[0])
        .map_err(|_| format!("row extent overflow for {tensor:?}"))?;
    let cols = usize::try_from(exts[1])
        .map_err(|_| format!("col extent overflow for {tensor:?}"))?;
    let total = rows
        .checked_mul(cols)
        .ok_or_else(|| format!("matrix size overflow for {tensor:?}"))?;
    if total == 0 {
        return Err(format!("zero-sized matrix for {tensor:?}: {exts:?}"));
    }

    if let Some(raw_bytes) = mem.byte_tensors.get(&tensor) {
        let rec = recipe.ok_or_else(|| {
            format!("byte-backed tensor {tensor:?} requires an ExecutableOperandRecipe to decode")
        })?;
        let epb = rec.format().elems_per_block().max(1) as u64;
        let bpb = rec.format().bytes_per_block() as u64;
        let required_bytes = tensor_physical_bytes(exts, epb, bpb) as usize;
        if raw_bytes.len() < required_bytes {
            return Err(format!(
                "short physical/scale-plane buffer for {tensor:?}: need {required_bytes} B, got {} B",
                raw_bytes.len()
            ));
        }
        let mut decoded = vec![0.0f32; total];
        rec.format()
            .decode_stored_from_planes(exts, raw_bytes, &mut decoded)?;
        return Ok((rows, cols, decoded));
    }

    let vals = mem.f32_tensors.get(&tensor).ok_or_else(|| {
        format!("unbound tensor {tensor:?}: missing f32 or byte buffer in SimMemory")
    })?;
    if vals.len() < total {
        return Err(format!(
            "short f32 buffer for {tensor:?}: need {total}, got {}",
            vals.len()
        ));
    }
    Ok((rows, cols, vals[..total].to_vec()))
}

fn exec_contract_node(
    snode: &ScheduledNode,
    stmts: &[StmtId],
    recipes: &[(TensorId, ExecutableOperandRecipe)],
    source_body: &Block,
    mem: &mut SimMemory,
) -> Result<(), String> {
    let _ = verify_stmts_resolved("Contract", stmts, source_body, false)?;
    if recipes.len() < 2 {
        return Err(format!(
            "Contract node requires at least 2 operand recipes, got {}",
            recipes.len()
        ));
    }
    let (a_id, a_recipe) = &recipes[0];
    let (b_id, b_recipe) = &recipes[1];
    let (m, k_a, a) = load_matrix_2d(mem, *a_id, Some(a_recipe))?;
    let (n, k_b, b) = load_matrix_2d(mem, *b_id, Some(b_recipe))?;
    if k_a != k_b {
        return Err(format!(
            "Contract K mismatch: {a_id:?} has K={k_a}, {b_id:?} has K={k_b}"
        ));
    }
    let out_id = global_output_tensor(snode)
        .ok_or_else(|| "Contract node has no Global output tensor in outputs".to_string())?;
    let out_len = m
        .checked_mul(n)
        .ok_or_else(|| "Contract output size overflow".to_string())?;
    let out_buf = mem
        .f32_tensors
        .get_mut(&out_id)
        .ok_or_else(|| format!("Contract output tensor {out_id:?} not bound in SimMemory"))?;
    if out_buf.len() < out_len {
        return Err(format!(
            "Contract output tensor {out_id:?} too small: need {out_len}, got {}",
            out_buf.len()
        ));
    }

    for row in 0..m {
        for col in 0..n {
            let mut acc = 0.0f32;
            for k in 0..k_a {
                acc += a[row * k_a + k] * b[col * k_a + k];
            }
            out_buf[row * n + col] = acc;
        }
    }
    Ok(())
}

fn exec_exact_ordered_node(
    snode: &ScheduledNode,
    stmts: &[StmtId],
    parallel_output_axes: &[u32],
    source_body: &Block,
    mem: &mut SimMemory,
) -> Result<(), String> {
    if parallel_output_axes.is_empty() {
        return Err(
            "ExactOrderedParallelOut node requires non-empty parallel_output_axes".to_string(),
        );
    }
    // Strictly resolve and execute the source LoopProgram statements so
    // `PureExpr::Fma` (`a.mul_add(b, c)`) vs separate `Mul` + `Add` (`a * b + c`)
    // and exact reduction ordering are preserved bit-for-bit, failing closed on
    // any unresolved program reference.
    let resolved = verify_stmts_resolved("ExactOrderedParallelOut", stmts, source_body, true)?;
    let exec_block = Block {
        scope: ControlScopeId(0),
        domain: snode.work_domains.first().copied().unwrap_or(WorkDomainId(0)),
        params: Vec::new(),
        stmts: resolved,
        yields: Vec::new(),
        local_scratches: Vec::new(),
    };
    let mut env = EvalEnv::default();
    let _ = eval_block(&exec_block, &mut env, mem)?;
    Ok(())
}

fn exec_partitioned_reduce_node(
    snode: &ScheduledNode,
    stmts: &[StmtId],
    merge: &PartialMergeSpec,
    source_body: &Block,
    mem: &mut SimMemory,
) -> Result<(), String> {
    let _ = verify_stmts_resolved("PartitionedReduce", stmts, source_body, false)?;
    let (partitions, binding_out) = match find_node_binding(snode, mem) {
        Some(NodeSimBinding::PartitionedReduce {
            partitions,
            output_tensor,
        }) => (partitions.clone(), *output_tensor),
        Some(other) => {
            return Err(format!(
                "PartitionedReduce node bound to mismatched binding {other:?}"
            ))
        }
        None => {
            return Err(format!(
                "PartitionedReduce node (domains {:?}) has no bound partitions in SimMemory",
                snode.work_domains
            ))
        }
    };

    let expected_parts = eval_sym_expr(&merge.partitions, &EvalEnv::default(), mem)?;
    if expected_parts <= 0 || partitions.len() != expected_parts as usize {
        return Err(format!(
            "PartitionedReduce partition count mismatch: spec requires {expected_parts}, got {}",
            partitions.len()
        ));
    }

    // Always verify empty-partition identity law as well as folding all bound partitions.
    let _ = eval_partial_merge(merge, &[])?;
    let merged = eval_partial_merge(merge, &partitions)?;

    let out_id = binding_out
        .or_else(|| global_output_tensor(snode))
        .ok_or_else(|| "PartitionedReduce node has no output tensor".to_string())?;
    let out_buf = mem.f32_tensors.get_mut(&out_id).ok_or_else(|| {
        format!("PartitionedReduce output tensor {out_id:?} not bound in SimMemory")
    })?;
    if out_buf.len() < merged.len() {
        return Err(format!(
            "PartitionedReduce output tensor {out_id:?} too small: need {}, got {}",
            merged.len(),
            out_buf.len()
        ));
    }
    out_buf[..merged.len()].copy_from_slice(&merged);
    Ok(())
}

/// Exact zero-decay-safe chunked diagonal transfer (`S_{t+1} = alpha_t * S_t + B_t`)
/// using pairwise decay products `gamma` with zero divisions by `alpha`.
fn eval_diagonal_chunk(
    s0: &[Vec<f64>],
    alphas: &[f64],
    biases: &[Vec<Vec<f64>>],
) -> Vec<Vec<f64>> {
    let d = s0.len();
    let dv = s0[0].len();
    let c = alphas.len();
    if c == 0 {
        return s0.to_vec();
    }
    let mut gamma = vec![vec![0.0f64; c + 1]; c + 1];
    for i in 0..=c {
        gamma[i][i] = 1.0;
    }
    for i in 0..c {
        let a = alphas[i];
        for j in 0..=i {
            gamma[i + 1][j] = a * gamma[i][j];
        }
    }
    let mut out = vec![vec![0.0f64; dv]; d];
    for i in 0..d {
        for j in 0..dv {
            let mut acc = gamma[c][0] * s0[i][j];
            for t in 0..c {
                acc += gamma[c][t + 1] * biases[t][i][j];
            }
            out[i][j] = acc;
        }
    }
    out
}

fn exec_chunked_wy_node(
    snode: &ScheduledNode,
    stmts: &[StmtId],
    chunk_size: u32,
    factorization: &LinearRecurrenceFactorization,
    source_body: &Block,
    mem: &mut SimMemory,
) -> Result<(), String> {
    let _ = verify_stmts_resolved("ChunkedWy", stmts, source_body, false)?;
    if chunk_size == 0 {
        return Err("ChunkedWy node requires chunk_size > 0".to_string());
    }
    let (initial_state, steps, alpha_val, u_val, w_val, v_val, binding_out) =
        match find_node_binding(snode, mem) {
            Some(NodeSimBinding::ChunkedWy {
                initial_state,
                steps,
                alpha_val,
                u_val,
                w_val,
                v_val,
                output_tensor,
            }) => (
                initial_state.clone(),
                steps.clone(),
                *alpha_val,
                *u_val,
                *w_val,
                *v_val,
                *output_tensor,
            ),
            Some(other) => {
                return Err(format!(
                    "ChunkedWy node bound to mismatched binding {other:?}"
                ))
            }
            None => {
                return Err(format!(
                    "ChunkedWy node (domains {:?}) has no bound recurrence inputs in SimMemory",
                    snode.work_domains
                ))
            }
        };
    if initial_state.is_empty() || steps.is_empty() {
        return Err("ChunkedWy requires non-empty initial_state and steps".to_string());
    }
    let d = initial_state.len();
    let dv = initial_state[0].len();

    let mut state = initial_state;
    match factorization {
        LinearRecurrenceFactorization::Diagonal { alpha, b } => {
            // Execute the scheduled Diagonal factorization directly (S_{t+1} = alpha_t * S_t + b_t),
            // evaluating `alpha` and `b` PureExprs at every step and chunk.
            let mut eval_alphas = Vec::with_capacity(steps.len());
            let mut eval_biases = Vec::with_capacity(steps.len());
            for (t, step) in steps.iter().enumerate() {
                let mut env = EvalEnv::default();
                env.axes.insert(AxisId(0), t as i64);
                if let Some(av) = alpha_val {
                    env.vals.insert(av, SimValue::F32(step.alpha as f32));
                }
                let a_val = eval_pure_expr(alpha, &env, mem)?.as_f32()? as f64;
                eval_alphas.push(a_val);

                let mut b_mat = vec![vec![0.0f64; dv]; d];
                for i in 0..d {
                    if let Some(uv) = u_val {
                        if let Some(&ui) = step.u.get(i) {
                            env.vals.insert(uv, SimValue::F32(ui as f32));
                        }
                    }
                    if let Some(wv) = w_val {
                        if let Some(&wi) = step.w.get(i) {
                            env.vals.insert(wv, SimValue::F32(wi as f32));
                        }
                    }
                    for j in 0..dv {
                        if let Some(vv) = v_val {
                            if let Some(&vj) = step.v.get(j) {
                                env.vals.insert(vv, SimValue::F32(vj as f32));
                            }
                        }
                        b_mat[i][j] = eval_pure_expr(b, &env, mem)?.as_f32()? as f64;
                    }
                }
                eval_biases.push(b_mat);
            }
            for start in (0..steps.len()).step_by(chunk_size as usize) {
                let end = (start + chunk_size as usize).min(steps.len());
                state = eval_diagonal_chunk(&state, &eval_alphas[start..end], &eval_biases[start..end]);
            }
        }
        LinearRecurrenceFactorization::DiagonalPlusRank1 { alpha, u, w, v } => {
            // Execute the scheduled DiagonalPlusRank1 factorization directly, evaluating
            // `alpha`, `u`, `w`, `v` PureExprs before running chunked WY block transfer.
            let mut eval_steps = Vec::with_capacity(steps.len());
            for (t, step) in steps.iter().enumerate() {
                let mut env = EvalEnv::default();
                env.axes.insert(AxisId(0), t as i64);
                if let Some(av) = alpha_val {
                    env.vals.insert(av, SimValue::F32(step.alpha as f32));
                }
                let a_val = eval_pure_expr(alpha, &env, mem)?.as_f32()? as f64;

                let mut u_vec = Vec::with_capacity(d);
                let mut w_vec = Vec::with_capacity(d);
                for i in 0..d {
                    let mut elem_env = env.clone();
                    if let Some(uv) = u_val {
                        if let Some(&ui) = step.u.get(i) {
                            elem_env.vals.insert(uv, SimValue::F32(ui as f32));
                        }
                    }
                    if let Some(wv) = w_val {
                        if let Some(&wi) = step.w.get(i) {
                            elem_env.vals.insert(wv, SimValue::F32(wi as f32));
                        }
                    }
                    u_vec.push(eval_pure_expr(u, &elem_env, mem)?.as_f32()? as f64);
                    w_vec.push(eval_pure_expr(w, &elem_env, mem)?.as_f32()? as f64);
                }

                let mut v_vec = Vec::with_capacity(dv);
                for j in 0..dv {
                    let mut elem_env = env.clone();
                    if let Some(vv) = v_val {
                        if let Some(&vj) = step.v.get(j) {
                            elem_env.vals.insert(vv, SimValue::F32(vj as f32));
                        }
                    }
                    v_vec.push(eval_pure_expr(v, &elem_env, mem)?.as_f32()? as f64);
                }

                eval_steps.push(WyStep {
                    alpha: a_val,
                    u: u_vec,
                    w: w_vec,
                    v: v_vec,
                });
            }
            for chunk in eval_steps.chunks(chunk_size as usize) {
                state = eval_wy_chunk(&state, chunk)?;
            }
        }
    }

    let out_id = binding_out
        .or_else(|| global_output_tensor(snode))
        .ok_or_else(|| "ChunkedWy node has no output tensor".to_string())?;
    let flat: Vec<f32> = state
        .iter()
        .flat_map(|row| row.iter().map(|&v| v as f32))
        .collect();
    let out_buf = mem
        .f32_tensors
        .get_mut(&out_id)
        .ok_or_else(|| format!("ChunkedWy output tensor {out_id:?} not bound in SimMemory"))?;
    if out_buf.len() < flat.len() {
        return Err(format!(
            "ChunkedWy output tensor {out_id:?} too small: need {}, got {}",
            flat.len(),
            out_buf.len()
        ));
    }
    out_buf[..flat.len()].copy_from_slice(&flat);
    Ok(())
}
