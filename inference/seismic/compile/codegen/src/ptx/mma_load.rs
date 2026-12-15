use super::*;

impl<'d> PtxEmitter<'d> {
    /// Pack backend-specific register words into a role-typed opaque [`PtxMmaFrag`]
    /// using [`MatrixElem`].
    pub fn mma_pack_fragment_elem(
        &self,
        role: MmaFragRole,
        elem_dtype: MatrixElem,
        words: &[PtxU32],
    ) -> Result<PtxMmaFrag, String> {
        let valid = match role {
            MmaFragRole::A => words.len() == 1 || words.len() == 2 || words.len() == 4,
            MmaFragRole::B => words.len() == 1 || words.len() == 2,
        };
        if !valid {
            return Err(format!(
                "PTX mma_pack_fragment({role:?}, {elem_dtype:?}) got unsupported word count {}",
                words.len()
            ));
        }
        let mut buf = [words[0]; 4];
        for (dst, &src) in buf.iter_mut().zip(words.iter()) {
            *dst = src;
        }
        Ok(PtxMmaFrag {
            role,
            elem_dtype,
            words: buf,
            word_count: words.len() as u8,
        })
    }

    pub(super) fn emit_ldmatrix_a(
        s: &mut PtxState,
        spec: &MatrixAtomSpec,
        offset: PtxU32,
        row_stride_bytes: u32,
        transpose: bool,
        elem_dtype: MatrixElem,
    ) -> Result<[PtxU32; 4], String> {
        s.check_isa_req(PtxInstReq::LDMATRIX_X4, "ldmatrix.sync.aligned.x4")?;
        if elem_dtype != spec.a {
            return Err(format!(
                "PTX mma_step A SmemTile elem_dtype mismatch: expected {:?}, got {:?}",
                spec.a, elem_dtype
            ));
        }
        if transpose
            && matches!(
                elem_dtype,
                MatrixElem::S8
                    | MatrixElem::U8
                    | MatrixElem::F8E4M3
                    | MatrixElem::F8E5M2
                    | MatrixElem::MxFp8
                    | MatrixElem::NvFp4
                    | MatrixElem::MxFp4
            )
        {
            return Err(format!(
                "PTX ldmatrix.trans.m8n8.shared.b16 transposes 16-bit pairs and corrupts 8-bit/4-bit A operand {elem_dtype:?}; store A K-contiguous (transpose=false)"
            ));
        }
        if row_stride_bytes < 32 || row_stride_bytes % 16 != 0 {
            return Err(format!(
                "PTX mma_step A SmemTile row_stride_bytes ({row_stride_bytes}) must be >= 32 and 16-byte aligned"
            ));
        }
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, offset.0));
        let lane = s.fresh_u32(Uniformity::Thread);
        s.emit(&format!("mov.u32 {lane}, %laneid;"));
        let row = s.fresh_u32(Uniformity::Thread);
        let col_byte = s.fresh_u32(Uniformity::Thread);
        if !transpose {
            s.emit(&format!("and.b32 {row}, {lane}, 15;"));
            s.emit(&format!("and.b32 {col_byte}, {lane}, 16;"));
        } else {
            let hi = s.fresh_u32(Uniformity::Thread);
            let lo = s.fresh_u32(Uniformity::Thread);
            s.emit(&format!("shr.u32 {hi}, {lane}, 4;"));
            s.emit(&format!("shl.b32 {hi}, {hi}, 3;"));
            s.emit(&format!("and.b32 {lo}, {lane}, 7;"));
            s.emit(&format!("or.b32 {row}, {hi}, {lo};"));
            let cbit = s.fresh_u32(Uniformity::Thread);
            s.emit(&format!("and.b32 {cbit}, {lane}, 8;"));
            s.emit(&format!("shl.b32 {col_byte}, {cbit}, 1;"));
        }
        let row_off = s.fresh_u32(Uniformity::Thread);
        s.emit(&format!(
            "mad.lo.u32 {row_off}, {row}, {row_stride_bytes}, {col_byte};"
        ));
        let addr = s.fresh_u32(Uniformity::Thread);
        s.emit(&format!("add.u32 {addr}, {offset}, {row_off};"));
        let r0 = s.fresh_u32(Uniformity::Thread);
        let r1 = s.fresh_u32(Uniformity::Thread);
        let r2 = s.fresh_u32(Uniformity::Thread);
        let r3 = s.fresh_u32(Uniformity::Thread);
        let suffix = if transpose { ".trans" } else { "" };
        s.emit(&format!(
            "ldmatrix.sync.aligned.x4{suffix}.m8n8.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{addr}];"
        ));
        Ok([r0, r1, r2, r3])
    }

    pub(super) fn emit_ldmatrix_b(
        s: &mut PtxState,
        spec: &MatrixAtomSpec,
        offset: PtxU32,
        row_stride_bytes: u32,
        transpose: bool,
        elem_dtype: MatrixElem,
    ) -> Result<[PtxU32; 2], String> {
        s.check_isa_req(PtxInstReq::LDMATRIX_X2, "ldmatrix.sync.aligned.x2")?;
        if elem_dtype != spec.b {
            return Err(format!(
                "PTX mma_step B SmemTile elem_dtype mismatch: expected {:?}, got {:?}",
                spec.b, elem_dtype
            ));
        }
        if !transpose
            && matches!(
                elem_dtype,
                MatrixElem::S8
                    | MatrixElem::U8
                    | MatrixElem::F8E4M3
                    | MatrixElem::F8E5M2
                    | MatrixElem::MxFp8
                    | MatrixElem::NvFp4
                    | MatrixElem::MxFp4
            )
        {
            return Err(format!(
                "PTX ldmatrix.trans.m8n8.shared.b16 transposes 16-bit pairs and corrupts 8-bit/4-bit B operand {elem_dtype:?}; store B K-contiguous [N, K] (transpose=true)"
            ));
        }
        let min_stride = if transpose { 32u32 } else { 16u32 };
        if row_stride_bytes < min_stride || row_stride_bytes % 16 != 0 {
            return Err(format!(
                "PTX mma_step B SmemTile row_stride_bytes ({row_stride_bytes}) must be >= {min_stride} and 16-byte aligned"
            ));
        }
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, offset.0));
        let lane = s.fresh_u32(Uniformity::Thread);
        s.emit(&format!("mov.u32 {lane}, %laneid;"));
        let addr = s.fresh_u32(Uniformity::Thread);
        if transpose {
            // SMEM stores B as [N=8, K=32B] -> rows are N, cols are K.
            // `mma.row.col` expects B column-major, so no `.trans` is needed!
            let row = s.fresh_u32(Uniformity::Thread);
            let cbit = s.fresh_u32(Uniformity::Thread);
            let col_byte = s.fresh_u32(Uniformity::Thread);
            let row_off = s.fresh_u32(Uniformity::Thread);
            s.emit(&format!("and.b32 {row}, {lane}, 7;"));
            s.emit(&format!("and.b32 {cbit}, {lane}, 8;"));
            s.emit(&format!("shl.b32 {col_byte}, {cbit}, 1;"));
            s.emit(&format!(
                "mad.lo.u32 {row_off}, {row}, {row_stride_bytes}, {col_byte};"
            ));
            s.emit(&format!("add.u32 {addr}, {offset}, {row_off};"));
        } else {
            // SMEM stores B as [K=16, N=16B] -> transpose into column-major B fragment.
            let row = s.fresh_u32(Uniformity::Thread);
            s.emit(&format!("and.b32 {row}, {lane}, 15;"));
            s.emit(&format!(
                "mad.lo.u32 {addr}, {row}, {row_stride_bytes}, {offset};"
            ));
        }
        let b0 = s.fresh_u32(Uniformity::Thread);
        let b1 = s.fresh_u32(Uniformity::Thread);
        let suffix = if transpose { "" } else { ".trans" };
        s.emit(&format!(
            "ldmatrix.sync.aligned.x2{suffix}.m8n8.shared.b16 {{{b0}, {b1}}}, [{addr}];"
        ));
        Ok([b0, b1])
    }

    /// Hoist a PTX `ldmatrix.sync.aligned.x4` (A) or `ldmatrix.sync.aligned.x2[.trans]` (B)
    /// tile load out of the inner `mi × ni` MMA loop into a register-resident [`PtxMmaFrag`].
    pub fn mma_load_tile_atom(
        &self,
        spec: &MatrixAtomSpec,
        role: MmaFragRole,
        operand: &MmaOperand<Self>,
    ) -> Result<Option<PtxMmaFrag>, String> {
        if spec.scope != MatrixAtomScope::Subgroup
            || !matches!(spec.scale_support, MatrixScaleSupport::None)
        {
            return Ok(None);
        }
        let (need_a_words, need_b_words): (u8, u8) = match (spec.m, spec.n, spec.k) {
            (16, 8, 16) | (16, 8, 32) | (16, 8, 64) => (4, 2),
            _ => return Ok(None),
        };
        let MmaOperand::SmemTile {
            offset,
            row_stride_bytes,
            transpose,
            elem_dtype,
        } = operand
        else {
            return Ok(None);
        };
        let mut s = self.state.borrow_mut();
        validate_matrix_atom(s.target, spec)?;
        match role {
            MmaFragRole::A if need_a_words == 4 => {
                let words = Self::emit_ldmatrix_a(
                    &mut s,
                    spec,
                    *offset,
                    *row_stride_bytes,
                    *transpose,
                    *elem_dtype,
                )?;
                Ok(Some(PtxMmaFrag {
                    role: MmaFragRole::A,
                    elem_dtype: *elem_dtype,
                    words,
                    word_count: 4,
                }))
            }
            MmaFragRole::B if need_b_words == 2 => {
                let [b0, b1] = Self::emit_ldmatrix_b(
                    &mut s,
                    spec,
                    *offset,
                    *row_stride_bytes,
                    *transpose,
                    *elem_dtype,
                )?;
                Ok(Some(PtxMmaFrag {
                    role: MmaFragRole::B,
                    elem_dtype: *elem_dtype,
                    words: [b0, b1, b0, b0],
                    word_count: 2,
                }))
            }
            _ => Ok(None),
        }
    }

    /// Zero-initialize a PTX MMA accumulator for a hardware [`MatrixAtomSpec`].
    pub fn mma_zero_atom(&self, spec: &MatrixAtomSpec) -> Result<PtxMmaAcc, String> {
        match spec.scope {
            MatrixAtomScope::Warpgroup { warps: 4 } => {
                return Ok(PtxMmaAcc::Wgmma(self.wgmma_zero_acc(spec)?));
            }
            MatrixAtomScope::CtaGroup { .. } => {
                return Err(format!(
                    "tcgen05 CtaGroup atom {spec:?} requires TMEM allocation (tcgen05_alloc/tcgen05_mma on sm_100a), not register PtxMmaAcc"
                ));
            }
            MatrixAtomScope::Subgroup => {}
            other => {
                return Err(format!(
                    "unsupported PTX MMA scope {other:?} in mma_zero_atom for {spec:?}"
                ));
            }
        }
        let req = {
            let s = self.state.borrow();
            validate_matrix_atom(s.target, spec)?
        };
        let mut s = self.state.borrow_mut();
        s.check_isa_req(req, "mma_zero")?;
        match (spec.m, spec.n, spec.k, spec.acc) {
            (8, 8, 4, MatrixElem::F32) => Ok(PtxMmaAcc::F32x8 {
                spec: spec.clone(),
                regs: std::array::from_fn(|_| s.zero_acc_f32()),
            }),
            (_, _, _, MatrixElem::F32) => Ok(PtxMmaAcc::F32x4 {
                spec: spec.clone(),
                regs: std::array::from_fn(|_| s.zero_acc_f32()),
            }),
            (_, _, _, MatrixElem::F16) => Ok(PtxMmaAcc::F16x2 {
                spec: spec.clone(),
                regs: std::array::from_fn(|_| s.zero_acc_f16x2()),
            }),
            (8, 8, 16, MatrixElem::S32) => Ok(PtxMmaAcc::S32x2 {
                spec: spec.clone(),
                regs: std::array::from_fn(|_| s.zero_acc_s32()),
            }),
            (_, _, _, MatrixElem::S32) => Ok(PtxMmaAcc::S32x4 {
                spec: spec.clone(),
                regs: std::array::from_fn(|_| s.zero_acc_s32()),
            }),
            (_, _, _, other) => Err(format!("unsupported PTX MMA accumulator type {other:?}")),
        }
    }
}

impl PtxEmitter<'_> {
    pub(super) fn emit_ldmatrix_x4(
        &self,
        smem_offset: PtxU32,
        trans: bool,
    ) -> Result<[PtxU32; 4], String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::LDMATRIX_X4, "ldmatrix.sync.aligned.x4")?;
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let r0 = s.fresh_u32(Uniformity::Thread);
        let r1 = s.fresh_u32(Uniformity::Thread);
        let r2 = s.fresh_u32(Uniformity::Thread);
        let r3 = s.fresh_u32(Uniformity::Thread);
        let suffix = if trans { ".trans" } else { "" };
        s.emit(&format!(
            "ldmatrix.sync.aligned.x4{suffix}.m8n8.shared.b16 {{{r0}, {r1}, {r2}, {r3}}}, [{smem_offset}];"
        ));
        Ok([r0, r1, r2, r3])
    }
}
