//! Cooperative matrix fragments, subgroup staging, multiply-add, scale folding and stores.

use super::*;

/// Opaque Vulkan `SPV_KHR_cooperative_matrix` accumulator held in a
/// `Function`-storage-class `OpVariable`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvMmaAcc {
    spec: MatrixAtomSpec,
    var_id: u32,
    mat_type_id: u32,
}

/// Opaque Vulkan `SPV_KHR_cooperative_matrix` operand fragment holding the SSA
/// result ID of a hoisted `OpCooperativeMatrixLoadKHR`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvMmaFrag {
    pub(crate) val_id: u32,
    pub(crate) mat_type_id: u32,
    pub(crate) role: MmaFragRole,
    pub(crate) elem_dtype: MatrixElem,
    pub(crate) rows: u32,
    pub(crate) cols: u32,
}

impl<'d> SpirvState<'d> {
    fn validate_matrix_atom(&self, spec: &MatrixAtomSpec) -> Result<(), String> {
        self.target.matrix_support.require(spec, self.subgroup_width())?;
        // SPV_KHR_cooperative_matrix requires SPIR-V 1.3 + Vulkan memory
        // model, which is core in the emitter's minimum SPIR-V 1.5.
        if !self.target.caps.contains(SpirvCapFlags::COOP_MAT_KHR)
            || self.target.max_spirv_version < (1, 5)
        {
            return Err(format!(
                "SPV_KHR_cooperative_matrix is not enabled on Vulkan target for MatrixAtomSpec {spec:?}"
            ));
        }
        if spec.scope != MatrixAtomScope::Subgroup
            || spec.layout != MatrixLayoutTransparency::OpaqueCooperative
            || spec.m == 0 || spec.n == 0 || spec.k == 0
        {
            return Err(format!("invalid Vulkan subgroup cooperative matrix {spec:?}"));
        }
        if spec.scale_support != MatrixScaleSupport::None {
            return Err(format!("block-scaled MMA {spec:?} is unsupported on Vulkan SPIR-V"));
        }
        for elem in [spec.a, spec.b, spec.acc] {
            let (flag, name) = match elem {
                MatrixElem::F16 => (SpirvCapFlags::FLOAT16, "Float16"),
                MatrixElem::U8 | MatrixElem::S8 => (SpirvCapFlags::INT8, "Int8"),
                MatrixElem::BF16 => (SpirvCapFlags::BF16_KHR, "SPV_KHR_bfloat16"),
                MatrixElem::MxFp8 | MatrixElem::F8E4M3 => (SpirvCapFlags::FLOAT8_EXT, "SPV_EXT_float8"),
                MatrixElem::F32 | MatrixElem::S32 | MatrixElem::U32 => continue,
                _ => return Err(format!(
                    "unsupported Vulkan SPV_KHR_cooperative_matrix element {elem:?} in {spec:?}"
                )),
            };
            if !self.target.caps.contains(flag) {
                return Err(format!("{name} is not enabled on Vulkan target for {spec:?}"));
            }
        }
        Ok(())
    }

    fn validate_accumulator(&self, spec: &MatrixAtomSpec, acc: &SpirvMmaAcc) -> Result<(), String> {
        self.validate_matrix_atom(spec)?;
        crate::require_accumulator_atom(spec, &acc.spec)
    }

    pub(super) fn elem_type_id(&mut self, elem: MatrixElem) -> u32 {
        match elem {
            MatrixElem::F16 => self.ty_f16(),
            MatrixElem::BF16 => self.ty_bf16(),
            MatrixElem::MxFp8 | MatrixElem::F8E4M3 => self.ty_fp8_e4m3(),
            MatrixElem::F32 => self.ty_f32(),
            MatrixElem::S8 | MatrixElem::U8 => self.ty_u8(),
            MatrixElem::S32 => self.ty_s32(),
            MatrixElem::U32 => self.ty_u32(),
            _ => unreachable!("validated before elem_type_id"),
        }
    }
}

impl<'d> SpirvEmitter<'d> {
    /// Emit `OpCooperativeMatrixLengthKHR` returning the per-lane component count
    /// of the cooperative matrix accumulator type.
    pub fn coop_mat_length(&self, acc: &SpirvMmaAcc) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let u32_ty = s.ty_u32();
        let dst = s.fresh_id();
        s.define_ssa(RegClass::U32, dst, Uniformity::Workgroup);
        s.emit_body(
            op::COOPERATIVE_MATRIX_LENGTH_KHR,
            &[u32_ty, dst, acc.mat_type_id],
        );
        SpirvU32(SpirvRef::Ssa(dst))
    }

    /// Validate explicit `KernelMeta.block_threads > 0` and `subgroup_size > 0`
    /// and return `(block_threads, sg_size, num_subgroups)`.
    fn resolve_coopmat_sg_geometry(&self, caller: &str) -> Result<(u32, u32, u32), String> {
        let s = self.state.borrow();
        let bt = s
            .meta
            .and_then(|m| (m.block_threads > 0).then_some(m.block_threads))
            .ok_or_else(|| {
                format!(
                    "SPIR-V {caller} requires explicit KernelMeta.block_threads > 0 \
                     (cannot silently default to 64)"
                )
            })?;
        let sg = s.subgroup_width();
        if sg == 0 {
            return Err(format!("SPIR-V {caller} requires subgroup_size > 0"));
        }
        let num_subgroups = bt.div_ceil(sg).max(1);
        Ok((bt, sg, num_subgroups))
    }

    /// Resolve the planned per-subgroup Workgroup SMEM staging slot bound via
    /// [`PlannedSmemArena`] / [`SimtBuilder::bind_mma_subgroup_stage`], verifying
    /// it provides at least `stage_bytes` (rounded up to 16 B, min 1024 B) per
    /// subgroup. Fails closed if unbound or undersized (zero raw `shared_alloc`
    /// bypass).
    fn get_planned_coopmat_sg_stage(
        &self,
        stage_bytes: u32,
        caller: &str,
    ) -> Result<(SpirvU32, u32, u32, u32), String> {
        let (_block_threads, sg_size, num_subgroups) = self.resolve_coopmat_sg_geometry(caller)?;
        let req_slot_bytes = align_up(stage_bytes.max(1024), 16);
        let required_total_bytes = num_subgroups.saturating_mul(req_slot_bytes);
        match self.state.borrow().coopmat_sg_stage {
            Some((base_u, bound_total_bytes)) if bound_total_bytes >= required_total_bytes => {
                Ok((base_u, req_slot_bytes, num_subgroups, sg_size))
            }
            Some((_, bound_total_bytes)) => Err(format!(
                "SPIR-V {caller} requires a planned coopmat_sg_stage slot of at least {required_total_bytes} bytes ({num_subgroups} subgroups * {req_slot_bytes} B), but only {bound_total_bytes} bytes were bound"
            )),
            None => Err(format!(
                "SPIR-V {caller} requires a planned coopmat_sg_stage slot ({required_total_bytes} bytes) bound via PlannedSmemArena / bind_mma_subgroup_stage (raw shared_alloc bypass is forbidden)"
            )),
        }
    }

    /// Compute `(this_subgroup_smem_stage, lane_in_subgroup)` for a per-subgroup
    /// CoopMat staging buffer using real SPIR-V `BuiltIn SubgroupId` (40) and
    /// `BuiltIn SubgroupLocalInvocationId` (41) (`Capability GroupNonUniform`),
    /// correct by construction across any workgroup shape, Wave32/Wave64, and
    /// partial subgroup occupancy.
    fn subgroup_stage_slot_and_lane(
        &self,
        smem_stage_base: SpirvU32,
        per_sg_slot_bytes: u32,
        num_subgroups: u32,
    ) -> (SpirvU32, SpirvU32) {
        let lane = self.state.borrow_mut().load_subgroup_builtin_u32(false);
        let smem_stage = if num_subgroups == 1 {
            smem_stage_base
        } else {
            let sg_id = self.state.borrow_mut().load_subgroup_builtin_u32(true);
            self.add_u32(
                smem_stage_base,
                self.mul_u32(sg_id, self.const_u32(per_sg_slot_bytes)),
            )
        };
        (smem_stage, lane)
    }

    /// Zero-initialize a Vulkan `SPV_KHR_cooperative_matrix` accumulator for `spec`.
    pub fn coop_mat_zero(&self, spec: &MatrixAtomSpec) -> Result<SpirvMmaAcc, String> {
        let mut s = self.state.borrow_mut();
        s.validate_matrix_atom(spec)?;
        let mat_ty = s.ty_coop_mat(spec.acc, spec.m, spec.n, COOP_USE_ACCUMULATOR);
        let null_val = s.get_const_null(mat_ty);
        let var_id = s.alloc_func_var(mat_ty, None);
        s.emit_body(op::STORE, &[var_id, null_val]);
        Ok(SpirvMmaAcc {
            spec: spec.clone(),
            var_id,
            mat_type_id: mat_ty,
        })
    }

    /// Hoist an `OpCooperativeMatrixLoadKHR` for one tile operand (`A` or `B`)
    /// into a register-resident SSA value ([`SpirvMmaFrag`]) so inner `mp × np`
    /// MMA loops reuse the loaded cooperative matrix without redundant loads.
    pub fn coop_mat_load_tile(
        &self,
        spec: &MatrixAtomSpec,
        role: MmaFragRole,
        operand: &MmaOperand<Self>,
    ) -> Result<Option<SpirvMmaFrag>, String> {
        let mut s = self.state.borrow_mut();
        s.validate_matrix_atom(spec)?;
        let (expected_elem, rows, cols, use_kind, label) = match role {
            MmaFragRole::A => (spec.a, spec.m, spec.k, COOP_USE_MATRIX_A, "A"),
            MmaFragRole::B => (spec.b, spec.k, spec.n, COOP_USE_MATRIX_B, "B"),
        };
        let mat_ty = s.ty_coop_mat(expected_elem, rows, cols, use_kind);
        let val_id = load_coop_mat_operand(
            &mut s,
            mat_ty,
            role,
            expected_elem,
            rows,
            cols,
            operand,
            label,
        )?;
        Ok(Some(SpirvMmaFrag {
            val_id,
            mat_type_id: mat_ty,
            role,
            elem_dtype: expected_elem,
            rows,
            cols,
        }))
    }

    /// Execute one Vulkan `OpCooperativeMatrixMulAddKHR` step for `spec`.
    pub fn coop_mat_step(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: SpirvMmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<SpirvMmaAcc, String> {
        let mut s = self.state.borrow_mut();
        s.validate_accumulator(spec, &acc)?;
        if scales.is_some() {
            return Err(
                "block-scaled MMA is SM120-only and unsupported on Vulkan SPV_KHR_cooperative_matrix"
                    .to_string(),
            );
        }

        let mat_a_ty = s.ty_coop_mat(spec.a, spec.m, spec.k, COOP_USE_MATRIX_A);
        let mat_b_ty = s.ty_coop_mat(spec.b, spec.k, spec.n, COOP_USE_MATRIX_B);

        let mat_a = load_coop_mat_operand(
            &mut s,
            mat_a_ty,
            MmaFragRole::A,
            spec.a,
            spec.m,
            spec.k,
            a,
            "A",
        )?;
        let mat_b = load_coop_mat_operand(
            &mut s,
            mat_b_ty,
            MmaFragRole::B,
            spec.b,
            spec.k,
            spec.n,
            b,
            "B",
        )?;

        let cur_acc = s.fresh_id();
        s.emit_body(op::LOAD, &[acc.mat_type_id, cur_acc, acc.var_id]);

        let next_acc = s.fresh_id();
        let mut operands = 0u32;
        if matches!(spec.a, MatrixElem::S8 | MatrixElem::S32) {
            operands |= COOP_MATRIX_A_SIGNED;
        }
        if matches!(spec.b, MatrixElem::S8 | MatrixElem::S32) {
            operands |= COOP_MATRIX_B_SIGNED;
        }
        if matches!(spec.acc, MatrixElem::S8 | MatrixElem::S32) {
            operands |= COOP_MATRIX_C_SIGNED | COOP_MATRIX_RESULT_SIGNED;
        }
        if spec.saturating_accumulation {
            operands |= COOP_SATURATING_ACCUMULATION;
        }
        if operands != 0 {
            s.emit_body(
                op::COOPERATIVE_MATRIX_MUL_ADD_KHR,
                &[
                    acc.mat_type_id,
                    next_acc,
                    mat_a,
                    mat_b,
                    cur_acc,
                    operands,
                ],
            );
        } else {
            s.emit_body(
                op::COOPERATIVE_MATRIX_MUL_ADD_KHR,
                &[acc.mat_type_id, next_acc, mat_a, mat_b, cur_acc],
            );
        }
        s.emit_body(op::STORE, &[acc.var_id, next_acc]);
        let exact = s.exact_math;
        s.fn_scope.verifier.matrix_sites.record(spec, exact);
        Ok(acc)
    }

    /// Fold an `S32` cooperative matrix accumulator into an `F32` cooperative matrix
    /// accumulator with uniform or per-row/per-col scales and reset `acc_s32` to zero.
    pub fn coop_mat_fold_s32_to_f32(
        &self,
        s32_spec: &MatrixAtomSpec,
        f32_spec: &MatrixAtomSpec,
        acc_s32: &mut SpirvMmaAcc,
        acc_f32: &mut SpirvMmaAcc,
        scales: crate::MmaFoldScales<Self>,
    ) -> Result<(), String> {
        {
            let s = self.state.borrow();
            s.validate_accumulator(s32_spec, acc_s32)?;
            s.validate_accumulator(f32_spec, acc_f32)?;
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
        match scales {
            crate::MmaFoldScales::Uniform {
                scale_a,
                scale_b,
                bias,
            } => {
                let scale = self.mul_f32(scale_a, scale_b);
                let mut s = self.state.borrow_mut();
                let _ = s.use_f32(scale);
                let scale_id = s.read_f32(scale);
                let s32_val = s.fresh_id();
                s.emit_body(op::LOAD, &[acc_s32.mat_type_id, s32_val, acc_s32.var_id]);

                let f32_from_s32 = s.fresh_id();
                s.emit_body(op::CONVERT_S_TO_F, &[acc_f32.mat_type_id, f32_from_s32, s32_val]);

                let scaled = s.fresh_id();
                s.emit_body(
                    op::MATRIX_TIMES_SCALAR,
                    &[acc_f32.mat_type_id, scaled, f32_from_s32, scale_id],
                );

                let cur_f32 = s.fresh_id();
                s.emit_body(op::LOAD, &[acc_f32.mat_type_id, cur_f32, acc_f32.var_id]);

                let mut next_f32 = s.fresh_id();
                s.emit_body(op::F_ADD, &[acc_f32.mat_type_id, next_f32, cur_f32, scaled]);

                if let Some(bias_v) = bias {
                    let _ = s.use_f32(bias_v);
                    let bias_id = s.read_f32(bias_v);
                    let bias_mat = s.fresh_id();
                    s.emit_body(
                        op::COMPOSITE_CONSTRUCT,
                        &[acc_f32.mat_type_id, bias_mat, bias_id],
                    );
                    let with_bias = s.fresh_id();
                    s.emit_body(
                        op::F_ADD,
                        &[acc_f32.mat_type_id, with_bias, next_f32, bias_mat],
                    );
                    next_f32 = with_bias;
                }

                s.emit_body(op::STORE, &[acc_f32.var_id, next_f32]);

                let null_s32 = s.get_const_null(acc_s32.mat_type_id);
                s.emit_body(op::STORE, &[acc_s32.var_id, null_s32]);
                Ok(())
            }
            crate::MmaFoldScales::Fragment2x2 { .. } => Err(
                "mma_fold_s32_to_f32 Fragment2x2 per-lane register scales are unsupported on SPV_KHR_cooperative_matrix (opaque element coordinate mapping)"
                    .to_string(),
            ),
            per_rc @ (crate::MmaFoldScales::PerRowColShared { .. }
            | crate::MmaFoldScales::PerRowColGlobal { .. }) => {
                let stage_bytes = s32_spec.m.saturating_mul(s32_spec.n).saturating_mul(4);
                let (smem_stage_base, per_sg_slot_bytes, num_subgroups, sg_size) =
                    self.get_planned_coopmat_sg_stage(stage_bytes, "mma_fold_s32_to_f32")?;
                let (smem_stage, lane) = self.subgroup_stage_slot_and_lane(
                    smem_stage_base,
                    per_sg_slot_bytes,
                    num_subgroups,
                );

                // 1. Store S32 cooperative matrix row-major to this subgroup's disjoint SMEM slot.
                let tile_row_stride = self.const_u32(s32_spec.n * 4);
                self.coop_mat_store_shared(s32_spec, acc_s32, smem_stage, tile_row_stride)?;
                // Uniform subgroup barrier: all lanes see stored S32 words before folding.
                self.subgroup_barrier_shared();

                // 2. Cooperatively convert S32 -> F32 and apply per-row/per-col scales
                //    in-place in SMEM (coordinate-exact across Wave32 & Wave64, zero
                //    OpCompositeExtract lane-mapping assumptions).
                let total = self.const_u32(s32_spec.m * s32_spec.n);
                let step = self.const_u32(sg_size);
                let n_is_pow2 = s32_spec.n.is_power_of_two();
                let n_shift = self.const_u32(s32_spec.n.trailing_zeros());
                let n_mask = self.const_u32(s32_spec.n.saturating_sub(1));
                let n_u = self.const_u32(s32_spec.n);
                let c2 = self.const_u32(2);

                self.for_loop_u32(lane, total, step, None, |b, elem_idx| {
                    let (r, c) = if n_is_pow2 {
                        (b.shr_u32(elem_idx, n_shift), b.and_u32(elem_idx, n_mask))
                    } else {
                        (b.div_u32(elem_idx, n_u), b.rem_u32(elem_idx, n_u))
                    };
                    let elem_off = b.add_u32(smem_stage, b.shl_u32(elem_idx, c2));
                    let raw_u32 = b.ld_shared_u32(elem_off);
                    let raw_s32 = {
                        let mut s = b.state.borrow_mut();
                        let u = s.use_u32(raw_u32);
                        let s32_ty = s.ty_s32();
                        let u32_id = s.read_u32(raw_u32);
                        let dst = s.fresh_id();
                        s.define_ssa(RegClass::S32, dst, u);
                        s.emit_body(op::BITCAST, &[s32_ty, dst, u32_id]);
                        SpirvS32(dst)
                    };
                    let dot_f32 = b.cvt_s32_to_f32(raw_s32);
                    let scaled = match per_rc {
                        crate::MmaFoldScales::PerRowColShared {
                            scale_a_smem_off,
                            scale_b_smem_off,
                            min_bias,
                        } => {
                            let sa = b.ld_shared_f32(b.add_u32(scale_a_smem_off, b.shl_u32(r, c2)));
                            let sb = b.ld_shared_f32(b.add_u32(scale_b_smem_off, b.shl_u32(c, c2)));
                            let mut v = b.mul_f32(dot_f32, b.mul_f32(sa, sb));
                            if let Some((sum_a_off, bias_b_off)) = min_bias {
                                let sum_a = b.ld_shared_f32(b.add_u32(sum_a_off, b.shl_u32(r, c2)));
                                let bias_b = b.ld_shared_f32(b.add_u32(bias_b_off, b.shl_u32(c, c2)));
                                v = b.fma_f32(sum_a, bias_b, v);
                            }
                            v
                        }
                        crate::MmaFoldScales::PerRowColGlobal {
                            scale_a_base,
                            scale_a_byte_off,
                            scale_b_base,
                            scale_b_byte_off,
                            bias,
                        } => {
                            let sa = b.ld_global_f32(
                                scale_a_base,
                                b.add_u32(scale_a_byte_off, b.shl_u32(r, c2)),
                            );
                            let sb = b.ld_global_f32(
                                scale_b_base,
                                b.add_u32(scale_b_byte_off, b.shl_u32(c, c2)),
                            );
                            let mut v = b.mul_f32(dot_f32, b.mul_f32(sa, sb));
                            if let Some((bias_base, bias_byte_off, row_stride_elems)) = bias {
                                let b_idx = b.add_u32(b.mul_u32(r, row_stride_elems), c);
                                let bv = b.ld_global_f32(
                                    bias_base,
                                    b.add_u32(bias_byte_off, b.shl_u32(b_idx, c2)),
                                );
                                v = b.add_f32(v, bv);
                            }
                            v
                        }
                        _ => unreachable!(),
                    };
                    b.st_shared_f32(elem_off, scaled);
                    Ok(())
                })?;

                // Uniform subgroup barrier: all folded F32 elements visible before CoopMat load.
                self.subgroup_barrier_shared();

                // 3. Reload folded F32 tile into CooperativeMatrixKHR, accumulate into acc_f32,
                //    and zero acc_s32 for the next K-group.
                {
                    let mut s = self.state.borrow_mut();
                    let _ = s.use_u32(smem_stage);
                    let stage_off_id = s.read_u32(smem_stage);
                    let ptr = s.smem_word_ptr(stage_off_id);
                    let row_major = s.get_const_u32(COOP_LAYOUT_ROW_MAJOR);
                    let stride_words = s.get_const_u32(f32_spec.n);
                    let scaled_mat = s.fresh_id();
                    s.emit_body(
                        op::COOPERATIVE_MATRIX_LOAD_KHR,
                        &[
                            acc_f32.mat_type_id,
                            scaled_mat,
                            ptr,
                            row_major,
                            stride_words,
                            MEM_ACCESS_NON_PRIVATE_POINTER,
                        ],
                    );
                    let cur_f32 = s.fresh_id();
                    s.emit_body(op::LOAD, &[acc_f32.mat_type_id, cur_f32, acc_f32.var_id]);
                    let next_f32 = s.fresh_id();
                    s.emit_body(op::F_ADD, &[acc_f32.mat_type_id, next_f32, cur_f32, scaled_mat]);
                    s.emit_body(op::STORE, &[acc_f32.var_id, next_f32]);
                    let null_s32 = s.get_const_null(acc_s32.mat_type_id);
                    s.emit_body(op::STORE, &[acc_s32.var_id, null_s32]);
                }

                // Uniform subgroup barrier: protect SMEM staging slot from WAR race on reuse.
                self.subgroup_barrier_shared();
                Ok(())
            }
        }
    }

    /// Store a Vulkan `SPV_KHR_cooperative_matrix` accumulator to Workgroup shared memory.
    pub fn coop_mat_store_shared(
        &self,
        spec: &MatrixAtomSpec,
        acc: &SpirvMmaAcc,
        smem_offset: SpirvU32,
        row_stride_bytes: SpirvU32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.validate_accumulator(spec, acc)?;
        let _ = s.use_u32(smem_offset);
        let _ = s.use_u32(row_stride_bytes);
        let off_id = s.read_u32(smem_offset);
        let stride_bytes = s.read_u32(row_stride_bytes);
        let acc_is_16bit = matches!(spec.acc, MatrixElem::F16 | MatrixElem::BF16);
        let use_u16_ptr = acc_is_16bit
            && s.use_explicit_layout_smem()
            && s.target.caps.contains(SpirvCapFlags::INT16);
        let (ptr, stride_shift) = if use_u16_ptr {
            if let Some(&sb) = s.const_u32_rev.get(&stride_bytes) {
                if sb % 2 != 0 {
                    return Err(format!(
                        "SPIR-V mma_store_shared: 16-bit accumulator row_stride_bytes ({sb}) must be 2-byte aligned"
                    ));
                }
            }
            (s.smem_u16_ptr(off_id, "mma_store_shared")?, 1u32)
        } else {
            if let Some(&sb) = s.const_u32_rev.get(&stride_bytes) {
                if sb % 4 != 0 {
                    return Err(format!(
                        "SPIR-V mma_store_shared: u32-backed Workgroup pointer requires row_stride_bytes ({sb}) to be 4-byte aligned"
                    ));
                }
            }
            (s.smem_word_ptr(off_id), 2u32)
        };
        let u32_ty = s.ty_u32();
        let shift_c = s.get_const_u32(stride_shift);
        let stride_elems = s.fresh_id();
        s.emit_body(
            op::SHIFT_RIGHT_LOGICAL,
            &[u32_ty, stride_elems, stride_bytes, shift_c],
        );

        let val = s.fresh_id();
        s.emit_body(op::LOAD, &[acc.mat_type_id, val, acc.var_id]);
        let row_major = s.get_const_u32(COOP_LAYOUT_ROW_MAJOR);
        s.emit_body(
            op::COOPERATIVE_MATRIX_STORE_KHR,
            &[
                ptr,
                val,
                row_major,
                stride_elems,
                MEM_ACCESS_NON_PRIVATE_POINTER,
            ],
        );
        Ok(())
    }

    /// Predicated cooperative matrix epilogue store to global memory with explicit valid
    /// tail bounds `(valid_m, valid_n)`.
    pub fn coop_mat_store_global_masked(
        &self,
        spec: &MatrixAtomSpec,
        acc: &SpirvMmaAcc,
        dst_base: SpirvU64,
        dst_byte_offset: SpirvU32,
        row_stride_bytes: SpirvU64,
        valid_m: SpirvU32,
        valid_n: SpirvU32,
    ) -> Result<(), String> {
        {
            let s = self.state.borrow();
            s.validate_accumulator(spec, acc)?;
        }
        self.resolve_coopmat_sg_geometry("mma_store_global_masked")?;

        let elem_bytes = match spec.acc {
            MatrixElem::F16 | MatrixElem::BF16 => 2u32,
            _ => 4u32,
        };
        let emit_direct_full_store = |b: &Self| -> Result<(), String> {
            let mut s = b.state.borrow_mut();
            let _ = s.use_u64(dst_base);
            let _ = s.use_u32(dst_byte_offset);
            let _ = s.use_u64(row_stride_bytes);
            let elem_ty = s.elem_type_id(spec.acc);
            let ptr = s.bda_coop_elem_ptr(elem_ty, elem_bytes, dst_base, dst_byte_offset);
            let stride_bytes = s.read_u64(row_stride_bytes);
            let u64_ty = s.ty_u64();
            let u32_ty = s.ty_u32();
            let shift = if elem_bytes == 2 { 1u64 } else { 2u64 };
            let sh_c = s.get_const_u64(shift);
            let stride_elems_64 = s.fresh_id();
            s.emit_body(
                op::SHIFT_RIGHT_LOGICAL,
                &[u64_ty, stride_elems_64, stride_bytes, sh_c],
            );
            let stride_elems = s.fresh_id();
            s.emit_body(op::U_CONVERT, &[u32_ty, stride_elems, stride_elems_64]);
            let val = s.fresh_id();
            s.emit_body(op::LOAD, &[acc.mat_type_id, val, acc.var_id]);
            let row_major = s.get_const_u32(COOP_LAYOUT_ROW_MAJOR);
            let mem_access = s.global_store_mem_access(dst_base);
            s.emit_body(
                op::COOPERATIVE_MATRIX_STORE_KHR,
                &[
                    ptr,
                    val,
                    row_major,
                    stride_elems,
                    mem_access,
                    elem_bytes,
                ],
            );
            Ok(())
        };

        // Statically proven full interior tile: emit direct `OpCooperativeMatrixStoreKHR`
        // with zero Workgroup staging SMEM.
        let static_full_tile = {
            let s = self.state.borrow();
            let const_val = |v: SpirvU32| match v.0 {
                SpirvRef::Ssa(id) => s.const_u32_rev.get(&id).copied(),
                SpirvRef::Var(_) => None,
            };
            const_val(valid_m).is_some_and(|vm| vm >= spec.m)
                && const_val(valid_n).is_some_and(|vn| vn >= spec.n)
        };
        if static_full_tile {
            return emit_direct_full_store(self);
        }

        // Fast path when the entire tile is in-bounds: direct `OpCooperativeMatrixStoreKHR`
        // to PhysicalStorageBuffer. Tail path: stage to Workgroup shared memory and
        // copy only in-bounds `(r < valid_m && c < valid_n)` elements so odd M/N tails
        // never over-store.
        let m_c = self.const_u32(spec.m);
        let n_c = self.const_u32(spec.n);
        let full_m = self.cmp_u32(SimtCmp::Ge, valid_m, m_c);
        let full_n = self.cmp_u32(SimtCmp::Ge, valid_n, n_c);
        let full_tile = self.and_pred(full_m, full_n);

        let stage_bytes = spec.m * spec.n * elem_bytes;
        let (smem_stage_base, per_sg_slot_bytes, num_subgroups, sg_size) =
            self.get_planned_coopmat_sg_stage(stage_bytes, "mma_store_global_masked")?;

        self.if_else(
            full_tile,
            emit_direct_full_store,
            |b| {
                let (smem_stage, lane) = b.subgroup_stage_slot_and_lane(
                    smem_stage_base,
                    per_sg_slot_bytes,
                    num_subgroups,
                );

                let tile_row_stride = b.const_u32(spec.n * elem_bytes);
                b.coop_mat_store_shared(spec, acc, smem_stage, tile_row_stride)?;
                // Subgroup-only barrier: safe even when sibling subgroups took the
                // `full_tile` fast path (zero workgroup barrier divergence).
                b.subgroup_barrier_shared();

                let total = b.const_u32(spec.m * spec.n);
                let step = b.const_u32(sg_size);
                let n_is_pow2 = spec.n.is_power_of_two();
                let n_shift = b.const_u32(spec.n.trailing_zeros());
                let n_mask = b.const_u32(spec.n.saturating_sub(1));
                let n_u = b.const_u32(spec.n);
                let c_elem = b.const_u32(elem_bytes);

                let base_ptr = b.add_base_u64(dst_base, b.cvt_u32_to_u64(dst_byte_offset));
                b.for_loop_u32(lane, total, step, None, |b, elem_idx| {
                    let (r, c) = if n_is_pow2 {
                        (b.shr_u32(elem_idx, n_shift), b.and_u32(elem_idx, n_mask))
                    } else {
                        (b.div_u32(elem_idx, n_u), b.rem_u32(elem_idx, n_u))
                    };
                    let p_m = b.cmp_u32(SimtCmp::Lt, r, valid_m);
                    let p_n = b.cmp_u32(SimtCmp::Lt, c, valid_n);
                    let in_bounds = b.and_pred(p_m, p_n);
                    b.if_else(
                        in_bounds,
                        |b| {
                            let row_bytes = {
                                let mut s = b.state.borrow_mut();
                                let u = s.use_u32(r).join(s.use_u64(row_stride_bytes));
                                let u64_ty = s.ty_u64();
                                let r_id = s.read_u32(r);
                                let r64 = s.fresh_id();
                                s.emit_body(op::U_CONVERT, &[u64_ty, r64, r_id]);
                                let stride_id = s.read_u64(row_stride_bytes);
                                let prod = s.fresh_id();
                                s.register_u64(prod, StorageCoherence::DeviceLocal, None);
                                s.define_ssa(RegClass::U64, prod, u);
                                s.emit_body(op::I_MUL, &[u64_ty, prod, r64, stride_id]);
                                SpirvU64(SpirvRef::Ssa(prod))
                            };
                            let row_ptr = b.add_base_u64(base_ptr, row_bytes);
                            let col_off = b.mul_u32(c, c_elem);
                            match spec.acc {
                                MatrixElem::F32 => {
                                    let src_off = b.add_u32(smem_stage, b.mul_u32(elem_idx, c_elem));
                                    let v = b.ld_shared_f32(src_off);
                                    b.st_global_f32(row_ptr, col_off, v);
                                }
                                MatrixElem::F16 | MatrixElem::BF16 => {
                                    let c1 = b.const_u32(1);
                                    let c2 = b.const_u32(2);
                                    let c16 = b.const_u32(16);
                                    let word_off =
                                        b.add_u32(smem_stage, b.shl_u32(b.shr_u32(elem_idx, c1), c2));
                                    let word = b.ld_shared_u32(word_off);
                                    let hi_bit = b.and_u32(elem_idx, c1);
                                    let shift = b.mul_u32(hi_bit, c16);
                                    let shifted = b.shr_u32(word, shift);
                                    let h16 = {
                                        let mut s = b.state.borrow_mut();
                                        let u = s.use_u32(shifted);
                                        let u16_ty = s.ty_u16();
                                        let sh_id = s.read_u32(shifted);
                                        let dst = s.fresh_id();
                                        s.define_ssa(RegClass::U16, dst, u);
                                        s.emit_body(op::U_CONVERT, &[u16_ty, dst, sh_id]);
                                        SpirvU16(dst)
                                    };
                                    b.st_global_u16(row_ptr, col_off, h16);
                                }
                                _ => {
                                    let src_off = b.add_u32(smem_stage, b.mul_u32(elem_idx, c_elem));
                                    let v = b.ld_shared_u32(src_off);
                                    b.st_global_u32(row_ptr, col_off, v);
                                }
                            }
                            Ok(())
                        },
                        |_| Ok(()),
                    )
                })?;
                // Trailing subgroup barrier: protect per-subgroup SMEM slot from WAR race
                // when the same subgroup executes consecutive tail stores (`m_passes`/`n_passes > 1`).
                b.subgroup_barrier_shared();
                Ok(())
            },
        )
    }
}

fn load_coop_mat_operand(
    s: &mut SpirvState,
    mat_ty: u32,
    expected_role: MmaFragRole,
    expected_elem: MatrixElem,
    rows: u32,
    cols: u32,
    operand: &MmaOperand<SpirvEmitter>,
    operand_label: &str,
) -> Result<u32, String> {
    let elem_bytes = MatrixAtomSpec::elem_min_bytes(expected_elem);
    match operand {
        MmaOperand::SmemTile {
            offset,
            row_stride_bytes,
            transpose,
            elem_dtype,
        } => {
            if *elem_dtype != expected_elem {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                ));
            }
            if *row_stride_bytes == 0 || *row_stride_bytes % 4 != 0 {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} SmemTile row_stride_bytes ({row_stride_bytes}) must be a positive multiple of 4 bytes"
                ));
            }
            let leading_dim = if *transpose { rows } else { cols };
            let min_row_bytes = leading_dim * elem_bytes;
            if *row_stride_bytes < min_row_bytes {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} SmemTile row_stride_bytes ({row_stride_bytes}) is smaller than minimum row size ({min_row_bytes}B)"
                ));
            }
            let _ = s.use_u32(*offset);
            let off_id = s.read_u32(*offset);
            let ptr = s.smem_word_ptr(off_id);
            let layout_c = s.get_const_u32(if *transpose {
                COOP_LAYOUT_COL_MAJOR
            } else {
                COOP_LAYOUT_ROW_MAJOR
            });
            let stride_words = *row_stride_bytes >> 2;
            let stride_c = s.get_const_u32(stride_words);
            let mat = s.fresh_id();
            s.emit_body(
                op::COOPERATIVE_MATRIX_LOAD_KHR,
                &[
                    mat_ty,
                    mat,
                    ptr,
                    layout_c,
                    stride_c,
                    MEM_ACCESS_NON_PRIVATE_POINTER,
                ],
            );
            Ok(mat)
        }
        MmaOperand::DeviceTensorTile {
            base,
            byte_offset,
            row_stride_elems,
            transpose,
            elem_dtype,
            access_mode,
            ..
        } => {
            if *elem_dtype != expected_elem {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} elem_dtype mismatch: expected {expected_elem:?}, got {elem_dtype:?}"
                ));
            }
            let _ = s.use_u64(*base);
            let _ = s.use_u64(*byte_offset);
            let _ = s.use_u32(*row_stride_elems);
            let elem_ty = s.elem_type_id(expected_elem);
            let ptr = s.bda_coop_elem_ptr_u64(elem_ty, elem_bytes, *base, *byte_offset);
            let layout_c = s.get_const_u32(if *transpose {
                COOP_LAYOUT_COL_MAJOR
            } else {
                COOP_LAYOUT_ROW_MAJOR
            });
            let stride_id = s.read_u32(*row_stride_elems);
            let mem_access = s.global_load_mem_access(*base, *access_mode);
            let mat = s.fresh_id();
            s.emit_body(
                op::COOPERATIVE_MATRIX_LOAD_KHR,
                &[
                    mat_ty,
                    mat,
                    ptr,
                    layout_c,
                    stride_id,
                    mem_access,
                    elem_bytes,
                ],
            );
            Ok(mat)
        }
        MmaOperand::OpaqueFragment(frag) => {
            if frag.role != expected_role
                || frag.elem_dtype != expected_elem
                || (frag.rows, frag.cols) != (rows, cols)
                || frag.mat_type_id != mat_ty
            {
                return Err(format!(
                    "SPIR-V mma_step {operand_label} OpaqueFragment mismatch: expected ({expected_role:?}, {expected_elem:?}, {rows}x{cols}), got ({:?}, {:?}, {}x{})",
                    frag.role, frag.elem_dtype, frag.rows, frag.cols
                ));
            }
            Ok(frag.val_id)
        }
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_ldmatrix_x4(
        &self,
        _smem_offset: SpirvU32,
        _trans: bool,
    ) -> Result<[SpirvU32; 4], String> {
        Err(
            "ldmatrix_x4 is PTX warp-only and unsupported on Vulkan SPIR-V; \
             pass MmaOperand::SmemTile or MmaOperand::DeviceTensorTile directly to mma_step"
                .to_string(),
        )
    }
}
