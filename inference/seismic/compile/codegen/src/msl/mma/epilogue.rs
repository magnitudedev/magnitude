//! Cooperative accumulator folding and masked matrix stores.

use super::*;

impl MslEmitter<'_> {
    /// Apply a register-resident elementwise transform `(row, col, val) -> new_val`
    /// to every valid element of an F32 Metal 4.0 NAX `cooperative_tensor`
    /// accumulator without staging through threadgroup memory.
    pub fn mma_map_elements_f32_atom<F>(
        &self,
        spec: &MatrixAtomSpec,
        acc: MslMmaAcc,
        mut f: F,
    ) -> Result<MslMmaAcc, String>
    where
        F: FnMut(&Self, MslU32, MslU32, MslF32) -> Result<MslF32, String>,
    {
        if spec.acc != MatrixElem::F32 {
            return Err(format!(
                "Metal mma_map_elements_f32 requires F32 accumulator, got {:?}",
                spec.acc
            ));
        }
        let id = match acc {
            MslMmaAcc::NaxMatmul2d { id, .. } => id,
            MslMmaAcc::Simdgroup8x8 { .. } => {
                return Err(
                    "Metal mma_map_elements_f32 requires Metal 4.0 NAX cooperative_tensor accumulator"
                        .to_string(),
                );
            }
        };
        let (tmp, row, col, val) = {
            let mut s = self.state.borrow_mut();
            if s.version != MslVersion::Metal4_0 {
                return Err(
                    "Metal mma_map_elements_f32 requires Metal 4.0 NAX cooperative_tensor"
                        .to_string(),
                );
            }
            self.resolve_matrix_atom(s.version, spec)?;
            crate::require_accumulator_atom(spec, acc.spec())?;
            s.check_nax_geometry(spec)?;
            let tmp = s.fresh_tmp();
            s.emit("#pragma unroll");
            s.emit(&format!(
                "for (uint16_t nax_mi_{tmp} = 0; nax_mi_{tmp} < nax_acc_{id}.get_capacity(); ++nax_mi_{tmp}) {{"
            ));
            s.indent += 1;
            s.emit(&format!(
                "if (nax_acc_{id}.is_valid_element(nax_mi_{tmp})) {{"
            ));
            s.indent += 1;
            s.verifier.scopes.push_scope(Uniformity::Thread);
            s.emit(&format!(
                "auto nax_ix_{tmp} = nax_acc_{id}.get_multidimensional_index(nax_mi_{tmp});"
            ));
            let col = s.fresh_u32(Uniformity::Thread);
            let row = s.fresh_u32(Uniformity::Thread);
            let val = s.fresh_f32(Uniformity::Thread);
            s.emit_u32(col, &format!("uint(nax_ix_{tmp}[0])"));
            s.emit_u32(row, &format!("uint(nax_ix_{tmp}[1])"));
            s.emit_f32(val, &format!("nax_acc_{id}[nax_mi_{tmp}]"));
            (tmp, row, col, val)
        };
        let mapped = match f(self, row, col, val) {
            Ok(v) => v,
            Err(e) => {
                let mut s = self.state.borrow_mut();
                s.verifier.scopes.pop_scope();
                s.indent -= 2;
                return Err(e);
            }
        };
        {
            let mut s = self.state.borrow_mut();
            let _ = s.verifier.use_val(ValueKey::new(RegClass::F32, mapped.0));
            s.emit(&format!("nax_acc_{id}[nax_mi_{tmp}] = {mapped};"));
            s.verifier.scopes.pop_scope();
            s.indent -= 1;
            s.emit("}");
            s.indent -= 1;
            s.emit("}");
        }
        Ok(acc)
    }

    /// Fold an S32 NAX cooperative_tensor accumulator into an F32 accumulator
    /// for matching [`MatrixAtomSpec`]s.
    pub fn mma_fold_s32_to_f32_atom(
        &self,
        s32_spec: &MatrixAtomSpec,
        f32_spec: &MatrixAtomSpec,
        acc_s32: &mut MslMmaAcc,
        acc_f32: &mut MslMmaAcc,
        scales: crate::MmaFoldScales<Self>,
    ) -> Result<(), String> {
        {
            let s = self.state.borrow();
            if s.version != MslVersion::Metal4_0 {
                return Err(
                    "mma_fold_s32_to_f32 requires Metal 4.0 NAX cooperative_tensor accumulators"
                        .to_string(),
                );
            }
            self.resolve_matrix_atom(s.version, s32_spec)?;
            self.resolve_matrix_atom(s.version, f32_spec)?;
            crate::require_accumulator_atom(s32_spec, acc_s32.spec())?;
            crate::require_accumulator_atom(f32_spec, acc_f32.spec())?;
        }
        if s32_spec.acc != MatrixElem::S32 || f32_spec.acc != MatrixElem::F32 {
            return Err(format!(
                "mma_fold_s32_to_f32 requires (S32, F32) accumulators, got ({:?}, {:?})",
                s32_spec.acc, f32_spec.acc
            ));
        }
        if s32_spec.m != f32_spec.m || s32_spec.n != f32_spec.n {
            return Err(format!(
                "mma_fold_s32_to_f32 shape mismatch: {}x{} vs {}x{}",
                s32_spec.m, s32_spec.n, f32_spec.m, f32_spec.n
            ));
        }
        match (acc_s32, acc_f32) {
            (
                MslMmaAcc::NaxMatmul2d { id: s32_id, .. },
                MslMmaAcc::NaxMatmul2d { id: f32_id, .. },
            ) => {
                if s32_spec.scope != f32_spec.scope {
                    return Err("Metal NAX fold requires identical participant scopes".into());
                }
                // Astra mwvp53 #1: synchronize the F32 destination descriptor's
                // `(m, n, k, a_trans, b_trans, a_space, b_space, extents, simdgroups)`
                // with the finalized S32 descriptor so both `cooperative_tensor`
                // accumulators share identical `matmul2d_descriptor` geometry and
                // local element slot mapping.
                {
                    let mut s = self.state.borrow_mut();
                    if let Some(s32_decl) = s.nax_descs.iter().find(|d| d.id == *s32_id).cloned() {
                        if let Some(f32_decl) = s.nax_descs.iter_mut().find(|d| d.id == *f32_id) {
                            if !f32_decl.finalized {
                                f32_decl.spec.m = s32_decl.spec.m;
                                f32_decl.spec.n = s32_decl.spec.n;
                                f32_decl.spec.k = s32_decl.spec.k;
                                f32_decl.a_trans = s32_decl.a_trans;
                                f32_decl.b_trans = s32_decl.b_trans;
                                f32_decl.a_space = s32_decl.a_space;
                                f32_decl.b_space = s32_decl.b_space;
                                f32_decl.a_extents = s32_decl.a_extents;
                                f32_decl.b_extents = s32_decl.b_extents;
                                f32_decl.finalized = true;
                            }
                        }
                    }
                }
                match scales {
                    crate::MmaFoldScales::Uniform {
                        scale_a,
                        scale_b,
                        bias,
                    } => {
                        let scale = self.mul_f32(scale_a, scale_b);
                        let mut s = self.state.borrow_mut();
                        let tmp = s.fresh_tmp();
                        let fold_expr = match bias {
                            Some(bias) => format!(
                                "fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), f32_{}, nax_acc_{f32_id}[nax_fi_{tmp}]) + f32_{}",
                                scale.0, bias.0
                            ),
                            None => format!(
                                "fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), f32_{}, nax_acc_{f32_id}[nax_fi_{tmp}])",
                                scale.0
                            ),
                        };
                        s.emit("#pragma unroll");
                        s.emit(&format!(
                            "for (uint16_t nax_fi_{tmp} = 0; nax_fi_{tmp} < nax_acc_{s32_id}.get_capacity(); ++nax_fi_{tmp}) {{ if (nax_acc_{s32_id}.is_valid_element(nax_fi_{tmp})) {{ nax_acc_{f32_id}[nax_fi_{tmp}] = {fold_expr}; nax_acc_{s32_id}[nax_fi_{tmp}] = 0; }} }}"
                        ));
                        Ok(())
                    }
                    crate::MmaFoldScales::PerRowColGlobal {
                        scale_a_base,
                        scale_a_byte_off,
                        scale_b_base,
                        scale_b_byte_off,
                        bias,
                    } => {
                        let sa_off64 = self.cvt_u32_to_u64(scale_a_byte_off);
                        let sb_off64 = self.cvt_u32_to_u64(scale_b_byte_off);
                        let bias64 = bias.map(|(b_base, b_off, b_stride)| {
                            (b_base, self.cvt_u32_to_u64(b_off), b_stride)
                        });
                        let mut s = self.state.borrow_mut();
                        let tmp = s.fresh_tmp();
                        let sa_ptr = s.global_byte_ptr_u64_expr(scale_a_base, sa_off64);
                        let sb_ptr = s.global_byte_ptr_u64_expr(scale_b_base, sb_off64);
                        let bias_expr = bias64
                            .map(|(b_base, b_off64, b_stride)| {
                                let bp = s.global_byte_ptr_u64_expr(b_base, b_off64);
                                format!(
                                    " + *reinterpret_cast<device const float*>({bp} + (ulong(nax_r_{tmp}) * ulong(u32_{}) + ulong(nax_c_{tmp})) * 4ul)",
                                    b_stride.0
                                )
                            })
                            .unwrap_or_default();
                        s.emit("#pragma unroll");
                        s.emit(&format!(
                            "for (uint16_t nax_fi_{tmp} = 0; nax_fi_{tmp} < nax_acc_{s32_id}.get_capacity(); ++nax_fi_{tmp}) {{ if (nax_acc_{s32_id}.is_valid_element(nax_fi_{tmp})) {{ auto nax_ix_{tmp} = nax_acc_{s32_id}.get_multidimensional_index(nax_fi_{tmp}); const uint nax_c_{tmp} = uint(nax_ix_{tmp}[0]); const uint nax_r_{tmp} = uint(nax_ix_{tmp}[1]); const float nax_sa_{tmp} = *reinterpret_cast<device const float*>({sa_ptr} + ulong(nax_r_{tmp}) * 4ul); const float nax_sb_{tmp} = *reinterpret_cast<device const float*>({sb_ptr} + ulong(nax_c_{tmp}) * 4ul); nax_acc_{f32_id}[nax_fi_{tmp}] = fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), nax_sa_{tmp} * nax_sb_{tmp}, nax_acc_{f32_id}[nax_fi_{tmp}]){bias_expr}; nax_acc_{s32_id}[nax_fi_{tmp}] = 0; }} }}"
                        ));
                        Ok(())
                    }
                    crate::MmaFoldScales::PerRowColShared {
                        scale_a_smem_off,
                        scale_b_smem_off,
                        min_bias,
                    } => {
                        let mut s = self.state.borrow_mut();
                        let tmp = s.fresh_tmp();
                        let sa_ptr = s.smem_byte_ptr_expr(scale_a_smem_off);
                        let sb_ptr = s.smem_byte_ptr_expr(scale_b_smem_off);
                        let fold_rhs = match min_bias {
                            Some((sum_a_off, bias_b_off)) => {
                                let sum_a_ptr = s.smem_byte_ptr_expr(sum_a_off);
                                let bias_b_ptr = s.smem_byte_ptr_expr(bias_b_off);
                                format!(
                                    "fma(*reinterpret_cast<threadgroup const float*>({bias_b_ptr} + nax_c_{tmp} * 4u), *reinterpret_cast<threadgroup const float*>({sum_a_ptr} + nax_r_{tmp} * 4u), fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), nax_sa_{tmp} * nax_sb_{tmp}, nax_acc_{f32_id}[nax_fi_{tmp}]))"
                                )
                            }
                            None => format!(
                                "fma(float(nax_acc_{s32_id}[nax_fi_{tmp}]), nax_sa_{tmp} * nax_sb_{tmp}, nax_acc_{f32_id}[nax_fi_{tmp}])"
                            ),
                        };
                        s.emit("#pragma unroll");
                        s.emit(&format!(
                            "for (uint16_t nax_fi_{tmp} = 0; nax_fi_{tmp} < nax_acc_{s32_id}.get_capacity(); ++nax_fi_{tmp}) {{ if (nax_acc_{s32_id}.is_valid_element(nax_fi_{tmp})) {{ auto nax_ix_{tmp} = nax_acc_{s32_id}.get_multidimensional_index(nax_fi_{tmp}); const uint nax_c_{tmp} = uint(nax_ix_{tmp}[0]); const uint nax_r_{tmp} = uint(nax_ix_{tmp}[1]); const float nax_sa_{tmp} = *reinterpret_cast<threadgroup const float*>({sa_ptr} + nax_r_{tmp} * 4u); const float nax_sb_{tmp} = *reinterpret_cast<threadgroup const float*>({sb_ptr} + nax_c_{tmp} * 4u); nax_acc_{f32_id}[nax_fi_{tmp}] = {fold_rhs}; nax_acc_{s32_id}[nax_fi_{tmp}] = 0; }} }}"
                        ));
                        Ok(())
                    }
                    crate::MmaFoldScales::Fragment2x2 { .. } => Err(
                        "mma_fold_s32_to_f32 Fragment2x2 is PTX-specific; use Uniform, PerRowColGlobal, or PerRowColShared on Metal 4 NAX cooperative_tensor".to_string(),
                    ),
                }
            }
            _ => Err(
                "mma_fold_s32_to_f32 requires Metal 4.0 NAX cooperative_tensor accumulators"
                    .to_string(),
            ),
        }
    }

    /// Store a Metal MMA accumulator into threadgroup memory for a [`MatrixAtomSpec`].
    pub fn mma_store_shared_atom(
        &self,
        spec: &MatrixAtomSpec,
        acc: &MslMmaAcc,
        smem_offset: MslU32,
        row_stride_bytes: MslU32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        self.resolve_matrix_atom(s.version, spec)?;
        crate::require_accumulator_atom(spec, acc.spec())?;
        let acc_ty = msl_elem_type(spec.acc)?;
        let acc_elem_bytes = msl_elem_bytes(spec.acc)?;
        let ptr = s.smem_byte_ptr_expr(smem_offset);
        match acc {
            MslMmaAcc::Simdgroup8x8 { id, .. } => {
                s.emit(&format!(
                    "simdgroup_store(sg_acc_{id}, reinterpret_cast<threadgroup {acc_ty}*>({ptr}), ulong(u32_{} / {acc_elem_bytes}u));",
                    row_stride_bytes.0
                ));
                Ok(())
            }
            MslMmaAcc::NaxMatmul2d { id, .. } => {
                s.check_nax_collective(spec)?;
                let tmp = s.fresh_tmp();
                s.emit(&format!(
                    "auto nax_smem_full_{tmp} = metal::tensor<threadgroup {acc_ty}, metal::dextents<int32_t, 2>, metal::tensor_inline>(reinterpret_cast<threadgroup {acc_ty}*>({ptr}), metal::dextents<int32_t, 2>(int32_t(u32_{} / {acc_elem_bytes}u), {}));",
                    row_stride_bytes.0, spec.m
                ));
                s.emit(&format!(
                    "auto nax_smem_dst_{tmp} = nax_smem_full_{tmp}.slice<{}, {}>(0, 0);",
                    spec.n, spec.m
                ));
                s.emit(&format!("nax_acc_{id}.store(nax_smem_dst_{tmp});"));
                Ok(())
            }
        }
    }

    /// Store a Metal MMA accumulator into global memory with `(valid_m, valid_n)` masking
    /// for a [`MatrixAtomSpec`].
    pub fn mma_store_global_masked_atom(
        &self,
        spec: &MatrixAtomSpec,
        acc: &MslMmaAcc,
        dst_base: MslU64,
        dst_byte_offset: MslU32,
        row_stride_bytes: MslU64,
        valid_m: MslU32,
        valid_n: MslU32,
    ) -> Result<(), String> {
        self.mma_store_as(spec, acc, spec.acc, dst_base, dst_byte_offset, row_stride_bytes, valid_m, valid_n)
    }

    pub(in crate::msl) fn mma_store_as(
        &self,
        spec: &MatrixAtomSpec,
        acc: &MslMmaAcc,
        output: MatrixElem,
        dst_base: MslU64,
        dst_byte_offset: MslU32,
        row_stride_bytes: MslU64,
        valid_m: MslU32,
        valid_n: MslU32,
    ) -> Result<(), String> {
        let version = self.state.borrow().version;
        self.resolve_matrix_atom(version, spec)?;
        crate::require_accumulator_atom(spec, acc.spec())?;

        // Metal 4.0 NAX: zero-TG-SRAM, zero-barrier register-resident cooperative_tensor store.
        if let &MslMmaAcc::NaxMatmul2d { id, .. } = acc {
            let out_ty = msl_elem_type(output)?;
            let out_elem_bytes = msl_elem_bytes(output)?;
            let mut s = self.state.borrow_mut();
            s.check_nax_collective(spec)?;
            s.mark_buf_written(dst_base);
            let dst_ptr = s.global_byte_ptr_expr(dst_base, dst_byte_offset);
            let stride_expr = s.base_expr(row_stride_bytes);
            let store_qual = s.global_store_qual(dst_base);
            if output == MatrixElem::BF16 {
                s.require_feature(MslFeature::BFloat16, "NAX accumulator conversion");
            }
            let bulk_store = output == spec.acc && !s.base_coherence(dst_base).is_system_coherent();
            let epi = s.fresh_tmp();
            if bulk_store {
                s.emit(&format!(
                    "if (u32_{} >= {}u && u32_{} >= {}u && ({stride_expr} / {out_elem_bytes}ul) <= 2147483647ul) {{",
                    valid_m.0, spec.m, valid_n.0, spec.n
                ));
                s.indent += 1;
                s.emit(&format!(
                    "auto nax_full_{epi} = metal::tensor<device {out_ty}, metal::dextents<int32_t, 2>, metal::tensor_inline>(reinterpret_cast<device {out_ty}*>({dst_ptr}), metal::dextents<int32_t, 2>(int32_t({stride_expr} / {out_elem_bytes}ul), {}));",
                    spec.m
                ));
                s.emit(&format!(
                    "auto nax_dst_{epi} = nax_full_{epi}.slice<{}, {}>(0, 0);",
                    spec.n, spec.m
                ));
                s.emit(&format!("nax_acc_{id}.store(nax_dst_{epi});"));
                s.indent -= 1;
                s.emit("} else {");
                s.indent += 1;
            }
            s.emit("#pragma unroll");
            s.emit(&format!(
                "for (uint16_t epi_i_{epi} = 0; epi_i_{epi} < nax_acc_{id}.get_capacity(); ++epi_i_{epi}) {{"
            ));
            s.indent += 1;
            s.emit(&format!(
                "if (nax_acc_{id}.is_valid_element(epi_i_{epi})) {{"
            ));
            s.indent += 1;
            s.emit(&format!(
                "auto epi_ix_{epi} = nax_acc_{id}.get_multidimensional_index(epi_i_{epi});"
            ));
            s.emit(&format!("const uint epi_c_{epi} = uint(epi_ix_{epi}[0]);"));
            s.emit(&format!("const uint epi_r_{epi} = uint(epi_ix_{epi}[1]);"));
            s.emit(&format!(
                "if (epi_r_{epi} < u32_{} && epi_c_{epi} < u32_{}) {{",
                valid_m.0, valid_n.0
            ));
            s.indent += 1;
            s.emit(&format!(
                "const ulong epi_off_{epi} = ulong(epi_r_{epi}) * {stride_expr} + ulong(epi_c_{epi}) * {out_elem_bytes}ul;"
            ));
            let value = format!("nax_acc_{id}[epi_i_{epi}]");
            let value = if output == spec.acc {
                value
            } else {
                format!("{out_ty}(float({value}))")
            };
            s.emit(&format!(
                "*reinterpret_cast<{store_qual} {out_ty}*>({dst_ptr} + epi_off_{epi}) = {value};"
            ));
            s.indent -= 1;
            s.emit("}");
            s.indent -= 1;
            s.emit("}");
            s.indent -= 1;
            s.emit("}");
            if bulk_store {
                s.indent -= 1;
                s.emit("}");
            }
            return Ok(());
        }

        // Metal 3.2 simdgroup_matrix: direct store on full interior tiles,
        // planned per-simdgroup staging + simdgroup_barrier on boundary tails
        // (zero inter-simdgroup races, zero threadgroup barrier divergence,
        // and zero backend-internal raw `shared_alloc` bypass).
        let &MslMmaAcc::Simdgroup8x8 { id, .. } = acc else {
            return Err(format!(
                "mismatched Metal MMA accumulator for spec {spec:?}"
            ));
        };
        if output != spec.acc {
            return Err(format!(
                "Metal Simdgroup8x8 store does not support register cast from {:?} accumulator to {:?} output",
                spec.acc, output
            ));
        }
        let acc_ty = msl_elem_type(spec.acc)?;
        let acc_elem_bytes = msl_elem_bytes(spec.acc)?;
        let (is_sys_coherent, static_full_tile) = {
            let s = self.state.borrow();
            let coherent = s.base_coherence(dst_base).is_system_coherent();
            let full = !coherent
                && s.const_u32s.get(&valid_m.0).is_some_and(|&vm| vm >= spec.m)
                && s.const_u32s.get(&valid_n.0).is_some_and(|&vn| vn >= spec.n);
            (coherent, full)
        };
        if static_full_tile {
            let mut s = self.state.borrow_mut();
            s.mark_buf_written(dst_base);
            let dst_ptr = s.global_byte_ptr_expr(dst_base, dst_byte_offset);
            let stride_expr = s.base_expr(row_stride_bytes);
            s.emit(&format!(
                "simdgroup_store(sg_acc_{id}, reinterpret_cast<device {acc_ty}*>({dst_ptr}), {stride_expr} / {acc_elem_bytes}ul);"
            ));
            return Ok(());
        }

        let tile_elems = spec.m * spec.n;
        let per_sg_bytes = tile_elems * acc_elem_bytes;
        let num_sgs = self
            .state
            .borrow()
            .meta
            .map(|m| m.block_threads.div_ceil(32))
            .unwrap_or(1)
            .max(1);
        let required_bytes = num_sgs.saturating_mul(per_sg_bytes);
        let stage_off = {
            let existing = self.state.borrow().mma_epilogue_stage;
            match existing {
                Some((off, bound_bytes)) if bound_bytes >= required_bytes => off,
                Some((_, bound_bytes)) => {
                    return Err(format!(
                        "Metal 3.x mma_store_global_masked requires a planned mma_sg_stage slot of at least {required_bytes} bytes ({num_sgs} simdgroups * {per_sg_bytes} B), but only {bound_bytes} bytes were bound"
                    ));
                }
                None => {
                    return Err(format!(
                        "Metal 3.x mma_store_global_masked requires a planned mma_sg_stage slot ({required_bytes} bytes) bound via PlannedSmemArena / bind_mma_subgroup_stage (raw shared_alloc bypass is forbidden)"
                    ));
                }
            }
        };

        let mut s = self.state.borrow_mut();
        s.mark_buf_written(dst_base);
        s.uses_simd_lane = true;
        if num_sgs > 1 {
            s.uses_simdgroup_id = true;
        }
        let dst_ptr = s.global_byte_ptr_expr(dst_base, dst_byte_offset);
        let stride_expr = s.base_expr(row_stride_bytes);
        let stage_base_ptr = s.smem_byte_ptr_expr(stage_off);
        let store_qual = s.global_store_qual(dst_base);
        let epi = s.fresh_tmp();
        if !is_sys_coherent {
            s.emit(&format!(
                "if (u32_{} >= {}u && u32_{} >= {}u) {{",
                valid_m.0, spec.m, valid_n.0, spec.n
            ));
            s.indent += 1;
            s.emit(&format!(
                "simdgroup_store(sg_acc_{id}, reinterpret_cast<device {acc_ty}*>({dst_ptr}), {stride_expr} / {acc_elem_bytes}ul);"
            ));
            s.indent -= 1;
            s.emit("} else {");
            s.indent += 1;
        }
        if num_sgs > 1 {
            s.emit(&format!(
                "threadgroup {acc_ty}* epi_sg_{epi} = reinterpret_cast<threadgroup {acc_ty}*>({stage_base_ptr} + simd_id * {per_sg_bytes}u);"
            ));
        } else {
            s.emit(&format!(
                "threadgroup {acc_ty}* epi_sg_{epi} = reinterpret_cast<threadgroup {acc_ty}*>({stage_base_ptr});"
            ));
        }
        s.emit(&format!(
            "simdgroup_store(sg_acc_{id}, epi_sg_{epi}, {}ul);",
            spec.n
        ));
        s.verifier.check_barrier(ExecScope::Subgroup);
        s.emit("simdgroup_barrier(mem_flags::mem_threadgroup);");
        s.emit(&format!(
            "for (uint epi_i_{epi} = simd_lane; epi_i_{epi} < {tile_elems}u; epi_i_{epi} += 32u) {{"
        ));
        s.indent += 1;
        s.emit(&format!(
            "const uint epi_r_{epi} = epi_i_{epi} / {}u;",
            spec.n
        ));
        s.emit(&format!(
            "const uint epi_c_{epi} = epi_i_{epi} % {}u;",
            spec.n
        ));
        s.emit(&format!(
            "if (epi_r_{epi} < u32_{} && epi_c_{epi} < u32_{}) {{",
            valid_m.0, valid_n.0
        ));
        s.indent += 1;
        s.emit(&format!(
            "const ulong epi_off_{epi} = ulong(epi_r_{epi}) * {stride_expr} + ulong(epi_c_{epi}) * {acc_elem_bytes}ul;"
        ));
        s.emit(&format!(
            "*reinterpret_cast<{store_qual} {acc_ty}*>({dst_ptr} + epi_off_{epi}) = epi_sg_{epi}[epi_i_{epi}];"
        ));
        s.indent -= 1;
        s.emit("}");
        s.indent -= 1;
        s.emit("}");
        s.verifier.check_barrier(ExecScope::Subgroup);
        s.emit("simdgroup_barrier(mem_flags::mem_threadgroup);");
        if !is_sys_coherent {
            s.indent -= 1;
            s.emit("}");
        }
        Ok(())
    }
}
