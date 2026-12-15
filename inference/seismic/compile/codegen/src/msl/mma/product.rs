//! Matrix accumulator creation, fragment loads and multiply-accumulate emission.

use super::*;

impl<'d> MslEmitter<'d> {
    /// Allocate and zero-initialize a Metal MMA accumulator for a [`MatrixAtomSpec`].
    pub fn mma_zero_atom(&self, spec: &MatrixAtomSpec) -> Result<MslMmaAcc, String> {
        let mut s = self.state.borrow_mut();
        let inst = self.resolve_matrix_atom(s.version, spec)?;
        let acc_ty = msl_elem_type(spec.acc)?;
        let acc_zero = match spec.acc {
            MatrixElem::F32 => "0.0f",
            MatrixElem::S32 => "0",
            MatrixElem::F16 => "half(0.0h)",
            MatrixElem::BF16 => "bfloat(0.0f)",
            MatrixElem::TF32
            | MatrixElem::S8
            | MatrixElem::U8
            | MatrixElem::U32
            | MatrixElem::F8E4M3
            | MatrixElem::F8E5M2
            | MatrixElem::NvFp4
            | MatrixElem::MxFp4
            | MatrixElem::MxFp8 => {
                return Err(format!(
                    "Metal mma_zero does not support accumulator element {:?}",
                    spec.acc
                ));
            }
        };
        if spec.acc == MatrixElem::BF16 {
            s.require_feature(MslFeature::BFloat16, "mma_zero(bfloat)");
        }
        let id = s.fresh_mma();
        if inst == MetalMmaInstruction::Simdgroup8x8 {
            s.require_feature(MslFeature::SimdgroupMatrix8x8, "mma_zero(simdgroup_matrix)");
            if s.indent > 1 {
                s.emit_prolog(&format!("simdgroup_matrix<{acc_ty}, 8, 8> sg_acc_{id};"));
                s.emit(&format!(
                    "sg_acc_{id} = make_filled_simdgroup_matrix<{acc_ty}, 8, 8>({acc_zero});"
                ));
            } else {
                s.emit(&format!(
                    "simdgroup_matrix<{acc_ty}, 8, 8> sg_acc_{id} = make_filled_simdgroup_matrix<{acc_ty}, 8, 8>({acc_zero});"
                ));
            }
            Ok(MslMmaAcc::Simdgroup8x8 {
                spec: spec.clone(),
                id,
            })
        } else {
            s.require_feature(MslFeature::NaxMatmul2d, "mma_zero(nax_matmul2d)");
            s.check_nax_collective(spec)?;
            s.nax_descs.push(NaxDescDecl {
                id,
                spec: spec.clone(),
                a_trans: false,
                b_trans: false,
                a_space: NaxAddrSpace::Threadgroup,
                b_space: NaxAddrSpace::Threadgroup,
                a_extents: NaxTensorExtents::Static {
                    d0: spec.k,
                    d1: spec.m,
                },
                b_extents: NaxTensorExtents::Static {
                    d0: spec.n,
                    d1: spec.k,
                },
                finalized: false,
            });
            s.emit(&format!(
                    "auto nax_acc_{id} = nax_op_{id}.get_destination_cooperative_tensor<nax_ta_t_{id}, nax_tb_t_{id}, {acc_ty}>();"
                ));
            s.emit("#pragma unroll");
            s.emit(&format!(
                    "for (uint16_t nax_i_{id} = 0; nax_i_{id} < nax_acc_{id}.get_capacity(); ++nax_i_{id}) {{ if (nax_acc_{id}.is_valid_element(nax_i_{id})) {{ nax_acc_{id}[nax_i_{id}] = {acc_zero}; }} }}"
                ));
            Ok(MslMmaAcc::NaxMatmul2d {
                spec: spec.clone(),
                id,
            })
        }
    }

    /// Hoist a `simdgroup_load` for one `8×8` tile operand (`A` or `B`) into a
    /// register-resident `simdgroup_matrix<T, 8, 8>` variable on Metal `Simdgroup8x8`.
    /// Returns `Ok(None)` for Metal 4.0 `NaxMatmul2d` (which consumes tensor views directly).
    pub fn mma_load_tile_atom(
        &self,
        spec: &MatrixAtomSpec,
        role: MmaFragRole,
        operand: &MmaOperand<Self>,
    ) -> Result<Option<MslMmaFrag>, String> {
        let mut s = self.state.borrow_mut();
        let inst = self.resolve_matrix_atom(s.version, spec)?;
        if inst != MetalMmaInstruction::Simdgroup8x8 {
            return Ok(None);
        }
        let (expected_elem, rows_logical, cols_logical, label) = match role {
            MmaFragRole::A => (spec.a, spec.m, spec.k, "A"),
            MmaFragRole::B => (spec.b, spec.k, spec.n, "B"),
        };
        let ty = msl_elem_type(expected_elem)?;
        let elem_bytes = msl_elem_bytes(expected_elem)?;
        match operand {
            MmaOperand::SmemTile {
                offset,
                row_stride_bytes,
                transpose,
                elem_dtype,
            } => {
                if *elem_dtype != expected_elem {
                    return Err(format!(
                        "Metal mma_load_tile {label} elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                    ));
                }
                if *row_stride_bytes == 0 || *row_stride_bytes % elem_bytes != 0 {
                    return Err(format!(
                        "Metal mma_load_tile {label} SmemTile row_stride_bytes ({row_stride_bytes}) must be a positive multiple of elem_bytes ({elem_bytes})"
                    ));
                }
                let d0 = if *transpose {
                    rows_logical
                } else {
                    cols_logical
                };
                let stride_elems = *row_stride_bytes / elem_bytes;
                if stride_elems < d0 {
                    return Err(format!(
                        "Metal mma_load_tile {label} SmemTile row_stride_bytes ({row_stride_bytes}B = {stride_elems} elems) is smaller than leading dim ({d0} elems)"
                    ));
                }
                let frag_id = s.fresh_tmp();
                let var_name = match role {
                    MmaFragRole::A => format!("sg_a_{frag_id}"),
                    MmaFragRole::B => format!("sg_b_{frag_id}"),
                };
                let ptr = s.smem_byte_ptr_expr(*offset);
                s.emit(&format!("simdgroup_matrix<{ty}, 8, 8> {var_name};"));
                s.emit(&format!(
                    "simdgroup_load({var_name}, reinterpret_cast<threadgroup const {ty}*>({ptr}), {stride_elems}ul, ulong2(0), {transpose});"
                ));
                Ok(Some(MslMmaFrag {
                    var_name,
                    role,
                    elem_dtype: expected_elem,
                    m: spec.m,
                    n: spec.n,
                    k: spec.k,
                }))
            }
            MmaOperand::DeviceTensorTile {
                base,
                byte_offset,
                row_stride_elems,
                transpose,
                elem_dtype,
                ..
            } => {
                if *elem_dtype != expected_elem {
                    return Err(format!(
                        "Metal mma_load_tile {label} elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                    ));
                }
                if s.base_coherence(*base).is_system_coherent() {
                    return Err(format!(
                        "Metal mma_load_tile {label} refuses non-coherent direct DeviceTensorTile read on {:?} storage",
                        s.base_coherence(*base)
                    ));
                }
                let frag_id = s.fresh_tmp();
                let var_name = match role {
                    MmaFragRole::A => format!("sg_a_{frag_id}"),
                    MmaFragRole::B => format!("sg_b_{frag_id}"),
                };
                let ptr = s.global_byte_ptr_u64_expr(*base, *byte_offset);
                s.emit(&format!("simdgroup_matrix<{ty}, 8, 8> {var_name};"));
                s.emit(&format!(
                    "simdgroup_load({var_name}, reinterpret_cast<device const {ty}*>({ptr}), ulong(u32_{}), ulong2(0), {transpose});",
                    row_stride_elems.0
                ));
                Ok(Some(MslMmaFrag {
                    var_name,
                    role,
                    elem_dtype: expected_elem,
                    m: spec.m,
                    n: spec.n,
                    k: spec.k,
                }))
            }
            MmaOperand::OpaqueFragment(frag) => Ok(Some(frag.clone())),
        }
    }

    /// Emit one Metal MMA multiply-accumulate step for a [`MatrixAtomSpec`].
    pub fn mma_step_atom(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: MslMmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<MslMmaAcc, String> {
        let mut s = self.state.borrow_mut();
        self.resolve_matrix_atom(s.version, spec)?;
        crate::require_accumulator_atom(spec, acc.spec())?;
        if scales.is_some() {
            return Err("Metal MMA does not accept hardware block scales".to_string());
        }
        let a_ty = msl_elem_type(spec.a)?;
        let b_ty = msl_elem_type(spec.b)?;
        let a_elem_bytes = msl_elem_bytes(spec.a)?;
        let b_elem_bytes = msl_elem_bytes(spec.b)?;
        let step_id = s.fresh_tmp();

        // Validate operand dtypes, address spaces, and explicit strides upfront.
        let describe_operand = |op: &MmaOperand<Self>,
                                expected_elem: MatrixElem,
                                elem_bytes: u32,
                                rows_logical: u32,
                                cols_logical: u32,
                                label: &str|
         -> Result<(bool, NaxAddrSpace, NaxTensorExtents), String> {
            match op {
                MmaOperand::SmemTile {
                    row_stride_bytes,
                    transpose,
                    elem_dtype,
                    ..
                } => {
                    let actual_elem = *elem_dtype;
                    if actual_elem != expected_elem {
                        return Err(format!(
                            "Metal mma_step {label} elem_dtype mismatch: expected {expected_elem:?}, got {actual_elem:?}"
                        ));
                    }
                    if *row_stride_bytes == 0 || *row_stride_bytes % elem_bytes != 0 {
                        return Err(format!(
                            "Metal mma_step {label} SmemTile row_stride_bytes ({row_stride_bytes}) must be a positive multiple of elem_bytes ({elem_bytes})"
                        ));
                    }
                    let (d0, d1) = if *transpose {
                        (rows_logical, cols_logical)
                    } else {
                        (cols_logical, rows_logical)
                    };
                    let stride_elems = *row_stride_bytes / elem_bytes;
                    if stride_elems < d0 {
                        return Err(format!(
                            "Metal mma_step {label} SmemTile row_stride_bytes ({row_stride_bytes}B = {stride_elems} elems) is smaller than leading dim ({d0} elems)"
                        ));
                    }
                    Ok((
                        *transpose,
                        NaxAddrSpace::Threadgroup,
                        NaxTensorExtents::Static {
                            d0: stride_elems,
                            d1,
                        },
                    ))
                }
                MmaOperand::DeviceTensorTile {
                    base,
                    transpose,
                    elem_dtype,
                    ..
                } => {
                    let actual_elem = *elem_dtype;
                    if actual_elem != expected_elem {
                        return Err(format!(
                            "Metal mma_step {label} elem_dtype mismatch: expected {expected_elem:?}, got {actual_elem:?}"
                        ));
                    }
                    if s.base_coherence(*base).is_system_coherent() {
                        return Err(format!(
                            "Metal mma_step {label} refuses non-coherent direct DeviceTensorTile read on {:?} storage; stage through coherent loads into threadgroup memory",
                            s.base_coherence(*base)
                        ));
                    }
                    Ok((*transpose, NaxAddrSpace::Device, NaxTensorExtents::Dynamic))
                }
                MmaOperand::OpaqueFragment(frag) => {
                    if !matches!(acc, MslMmaAcc::Simdgroup8x8 { .. }) {
                        return Err(format!(
                            "Metal ({}) NAX mma_step does not accept OpaqueFragment for {label}; pass SmemTile or DeviceTensorTile",
                            s.version.version_str()
                        ));
                    }
                    let expected_role = if label == "A" {
                        MmaFragRole::A
                    } else {
                        MmaFragRole::B
                    };
                    if frag.role != expected_role
                        || frag.elem_dtype != expected_elem
                        || (frag.m, frag.n, frag.k) != (spec.m, spec.n, spec.k)
                    {
                        return Err(format!(
                            "Metal mma_step {label} OpaqueFragment mismatch: expected ({expected_role:?}, {expected_elem:?}, {}x{}x{}), got ({:?}, {:?}, {}x{}x{})",
                            spec.m,
                            spec.n,
                            spec.k,
                            frag.role,
                            frag.elem_dtype,
                            frag.m,
                            frag.n,
                            frag.k
                        ));
                    }
                    Ok((false, NaxAddrSpace::Threadgroup, NaxTensorExtents::Dynamic))
                }
            }
        };

        let (a_trans, a_space, a_extents) =
            describe_operand(a, spec.a, a_elem_bytes, spec.m, spec.k, "A")?;
        let (b_trans, b_space, b_extents) =
            describe_operand(b, spec.b, b_elem_bytes, spec.k, spec.n, "B")?;

        let result = match (s.version, acc) {
            (
                MslVersion::Metal3_1 | MslVersion::Metal3_2 | MslVersion::Metal4_0,
                MslMmaAcc::Simdgroup8x8 { id, .. },
            ) => {
                let resolve_sg_var = |s: &mut MslState,
                                      fallback_name: String,
                                      ty: &str,
                                      elem_bytes: u32,
                                      op: &MmaOperand<Self>|
                 -> String {
                    match op {
                        MmaOperand::OpaqueFragment(frag) => frag.var_name.clone(),
                        MmaOperand::SmemTile {
                            offset,
                            row_stride_bytes,
                            transpose,
                            ..
                        } => {
                            let ptr = s.smem_byte_ptr_expr(*offset);
                            let stride_elems = *row_stride_bytes / elem_bytes;
                            s.emit(&format!("simdgroup_matrix<{ty}, 8, 8> {fallback_name};"));
                            s.emit(&format!(
                                "simdgroup_load({fallback_name}, reinterpret_cast<threadgroup const {ty}*>({ptr}), {stride_elems}ul, ulong2(0), {transpose});"
                            ));
                            fallback_name
                        }
                        MmaOperand::DeviceTensorTile {
                            base,
                            byte_offset,
                            row_stride_elems,
                            transpose,
                            ..
                        } => {
                            let ptr = s.global_byte_ptr_u64_expr(*base, *byte_offset);
                            s.emit(&format!("simdgroup_matrix<{ty}, 8, 8> {fallback_name};"));
                            s.emit(&format!(
                                "simdgroup_load({fallback_name}, reinterpret_cast<device const {ty}*>({ptr}), ulong(u32_{}), ulong2(0), {transpose});",
                                row_stride_elems.0
                            ));
                            fallback_name
                        }
                    }
                };
                let a_var =
                    resolve_sg_var(&mut s, format!("sg_a_{step_id}"), a_ty, a_elem_bytes, a);
                let b_var =
                    resolve_sg_var(&mut s, format!("sg_b_{step_id}"), b_ty, b_elem_bytes, b);
                s.emit(&format!(
                    "simdgroup_multiply_accumulate(sg_acc_{id}, {a_var}, {b_var}, sg_acc_{id});"
                ));
                Ok(MslMmaAcc::Simdgroup8x8 {
                    spec: spec.clone(),
                    id,
                })
            }
            (MslVersion::Metal4_0, MslMmaAcc::NaxMatmul2d { id, .. }) => {
                s.check_nax_collective(spec)?;
                if let Some(decl) = s.nax_descs.iter_mut().find(|d| d.id == id) {
                    if decl.finalized
                        && (decl.a_trans != a_trans
                            || decl.b_trans != b_trans
                            || decl.a_space != a_space
                            || decl.b_space != b_space
                            || decl.a_extents != a_extents
                            || decl.b_extents != b_extents)
                    {
                        return Err(format!(
                            "inconsistent NAX operand descriptor for accumulator {id}: \
                             expected (trans=({}, {}), space=({:?}, {:?}), extents=({:?}, {:?})), \
                             got (trans=({a_trans}, {b_trans}), space=({a_space:?}, {b_space:?}), extents=({a_extents:?}, {b_extents:?}))",
                            decl.a_trans,
                            decl.b_trans,
                            decl.a_space,
                            decl.b_space,
                            decl.a_extents,
                            decl.b_extents
                        ));
                    }
                    decl.a_trans = a_trans;
                    decl.b_trans = b_trans;
                    decl.a_space = a_space;
                    decl.b_space = b_space;
                    decl.a_extents = a_extents;
                    decl.b_extents = b_extents;
                    decl.finalized = true;
                }
                let (a_d0, a_d1) = if a_trans {
                    (spec.m, spec.k)
                } else {
                    (spec.k, spec.m)
                };
                let (b_d0, b_d1) = if b_trans {
                    (spec.k, spec.n)
                } else {
                    (spec.n, spec.k)
                };

                let emit_nax_tensor =
                    |s: &mut MslState,
                     prefix: &str,
                     type_alias: &str,
                     ext_alias: &str,
                     ty: &str,
                     elem_bytes: u32,
                     d0: u32,
                     d1: u32,
                     op: &MmaOperand<Self>| {
                        match op {
                            MmaOperand::SmemTile {
                                offset,
                                row_stride_bytes,
                                ..
                            } => {
                                let ptr = s.smem_byte_ptr_expr(*offset);
                                let stride_elems = *row_stride_bytes / elem_bytes;
                                if stride_elems == d0 {
                                    s.emit(&format!(
                                    "{type_alias} {prefix}_{step_id}(reinterpret_cast<threadgroup {ty}*>({ptr}), {ext_alias}());"
                                ));
                                } else {
                                    s.emit(&format!(
                                    "{type_alias} {prefix}_full_{step_id}(reinterpret_cast<threadgroup {ty}*>({ptr}), {ext_alias}());"
                                ));
                                    s.emit(&format!(
                                    "auto {prefix}_{step_id} = {prefix}_full_{step_id}.slice<{d0}, {d1}>(0, 0);"
                                ));
                                }
                            }
                            MmaOperand::DeviceTensorTile {
                                base,
                                byte_offset,
                                rows,
                                row_stride_elems,
                                ..
                            } => {
                                let ptr = s.global_byte_ptr_u64_expr(*base, *byte_offset);
                                s.emit(&format!(
                                "{type_alias} {prefix}_full_{step_id}(const_cast<device {ty}*>(reinterpret_cast<device const {ty}*>({ptr})), metal::dextents<int32_t, 2>(int32_t(u32_{}), int32_t(u32_{})));",
                                row_stride_elems.0, rows.0
                            ));
                                s.emit(&format!(
                                "auto {prefix}_{step_id} = {prefix}_full_{step_id}.slice<{d0}, {d1}>(0, 0);"
                            ));
                            }
                            MmaOperand::OpaqueFragment(_) => unreachable!("rejected above"),
                        }
                    };

                emit_nax_tensor(
                    &mut s,
                    "nax_ta",
                    &format!("nax_ta_t_{id}"),
                    &format!("nax_ta_ext_{id}"),
                    a_ty,
                    a_elem_bytes,
                    a_d0,
                    a_d1,
                    a,
                );
                emit_nax_tensor(
                    &mut s,
                    "nax_tb",
                    &format!("nax_tb_t_{id}"),
                    &format!("nax_tb_ext_{id}"),
                    b_ty,
                    b_elem_bytes,
                    b_d0,
                    b_d1,
                    b,
                );
                s.emit(&format!(
                    "nax_op_{id}.run(nax_ta_{step_id}, nax_tb_{step_id}, nax_acc_{id});"
                ));
                Ok(MslMmaAcc::NaxMatmul2d {
                    spec: spec.clone(),
                    id,
                })
            }
            _ => Err(format!(
                "mismatched Metal MMA accumulator for spec {spec:?}"
            )),
        }?;
        let exact = s.exact_math;
        s.verifier.matrix_sites.record(spec, exact);
        Ok(result)
    }
}
