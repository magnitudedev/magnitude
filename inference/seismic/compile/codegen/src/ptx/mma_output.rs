use super::*;

/// Exact PTX ISA 6.4+ (`sm_70`) GF(2) store coordinate map for
/// `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` across the 4 independent
/// QuadPairs of a 32-thread warp tiled as a 16×16 macro-tile:
/// - `lane ∈ 0..32`, `reg_idx ∈ 0..8`
/// - `row = (lane & 1) | (reg_idx & 2) | ((lane & 16) >> 2) | (lane & 8)`
/// - `col = (reg_idx & 1) | (lane & 2) | (reg_idx & 4) | ((lane & 4) << 1)`
pub const fn sm70_m8n8k4_store_coord(lane: u32, reg_idx: u32) -> (u32, u32) {
    let row = (lane & 1) | (reg_idx & 2) | ((lane & 16) >> 2) | (lane & 8);
    let col = (reg_idx & 1) | (lane & 2) | (reg_idx & 4) | ((lane & 4) << 1);
    (row, col)
}

impl<'d> PtxEmitter<'d> {
    /// Scale an F32 MMA accumulator's two row halves by `(scale_row0, scale_row1)`
    /// for a hardware [`MatrixAtomSpec`].
    pub fn mma_scale_rows_atom(
        &self,
        spec: &MatrixAtomSpec,
        acc: PtxMmaAcc,
        scale_row0: PtxF32,
        scale_row1: PtxF32,
    ) -> Result<PtxMmaAcc, String> {
        let target = self.state.borrow().target;
        validate_matrix_atom(target, spec)?;
        crate::require_accumulator_atom(spec, acc.spec())?;
        let regs: &[PtxF32] = match &acc {
            PtxMmaAcc::F32x4 { regs, .. } => regs,
            PtxMmaAcc::F32x8 { regs, .. } => regs,
            PtxMmaAcc::Wgmma(PtxWgmmaAcc::F32 { regs, .. }) => regs,
            _ => return Err("mma_scale_rows requires F32 MMA accumulator".to_string()),
        };
        // Preserve accumulator identities across back-edges. Explicit rounding
        // makes the product independent of any following arithmetic even on
        // the driver PTX route, which has no PTX contraction switch.
        let mut state = self.state.borrow_mut();
        let op = if state.exact_math {
            "mul.rn.f32"
        } else {
            "mul.f32"
        };
        for (i, r) in regs.iter().enumerate() {
            let scale = if (i % 4) < 2 { scale_row0 } else { scale_row1 };
            state.emit(&format!("{op} {r}, {r}, {scale};"));
        }
        Ok(acc)
    }

    /// Fold an `S32` MMA accumulator into an `F32` MMA accumulator in registers
    /// for a hardware [`MatrixAtomSpec`] pair.
    pub fn mma_fold_s32_to_f32_atom(
        &self,
        s32_spec: &MatrixAtomSpec,
        f32_spec: &MatrixAtomSpec,
        acc_s32: &mut PtxMmaAcc,
        acc_f32: &mut PtxMmaAcc,
        scales: crate::MmaFoldScales<Self>,
    ) -> Result<(), String> {
        let target = self.state.borrow().target;
        validate_matrix_atom(target, s32_spec)?;
        validate_matrix_atom(target, f32_spec)?;
        crate::require_accumulator_atom(s32_spec, acc_s32.spec())?;
        crate::require_accumulator_atom(f32_spec, acc_f32.spec())?;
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
            (PtxMmaAcc::S32x4 { regs: s32_regs, .. }, PtxMmaAcc::F32x4 { regs: f32_regs, .. }) => {
                let (frag_scales, frag_biases): ([PtxF32; 4], [Option<PtxF32>; 4]) = match scales {
                    crate::MmaFoldScales::Uniform {
                        scale_a,
                        scale_b,
                        bias,
                    } => {
                        let s = self.mul_f32(scale_a, scale_b);
                        ([s, s, s, s], [bias, bias, bias, bias])
                    }
                    crate::MmaFoldScales::Fragment2x2 {
                        a_scales: [a0, a1],
                        b_scales: [b0, b1],
                        biases,
                    } => {
                        let s00 = self.mul_f32(a0, b0);
                        let s01 = self.mul_f32(a0, b1);
                        let s10 = self.mul_f32(a1, b0);
                        let s11 = self.mul_f32(a1, b1);
                        let b_arr = match biases {
                            Some([b00, b01, b10, b11]) => {
                                [Some(b00), Some(b01), Some(b10), Some(b11)]
                            }
                            None => [None, None, None, None],
                        };
                        ([s00, s01, s10, s11], b_arr)
                    }
                    crate::MmaFoldScales::PerRowColGlobal {
                        scale_a_base,
                        scale_a_byte_off,
                        scale_b_base,
                        scale_b_byte_off,
                        bias,
                    } => {
                        let lane = self.and_u32(self.tid_x(), self.const_u32(31));
                        let r0 = self.shr_u32(lane, self.const_u32(2));
                        let r1 = self.add_u32(r0, self.const_u32(8));
                        let c0 =
                            self.shl_u32(self.and_u32(lane, self.const_u32(3)), self.const_u32(1));
                        let c1 = self.add_u32(c0, self.const_u32(1));
                        let c2 = self.const_u32(2);
                        let a0 = self.ld_global_f32(
                            scale_a_base,
                            self.add_u32(scale_a_byte_off, self.shl_u32(r0, c2)),
                        );
                        let a1 = self.ld_global_f32(
                            scale_a_base,
                            self.add_u32(scale_a_byte_off, self.shl_u32(r1, c2)),
                        );
                        let b0 = self.ld_global_f32(
                            scale_b_base,
                            self.add_u32(scale_b_byte_off, self.shl_u32(c0, c2)),
                        );
                        let b1 = self.ld_global_f32(
                            scale_b_base,
                            self.add_u32(scale_b_byte_off, self.shl_u32(c1, c2)),
                        );
                        let s00 = self.mul_f32(a0, b0);
                        let s01 = self.mul_f32(a0, b1);
                        let s10 = self.mul_f32(a1, b0);
                        let s11 = self.mul_f32(a1, b1);
                        let b_arr = if let Some((b_base, b_off, b_stride)) = bias {
                            let ld_b = |r: PtxU32, c: PtxU32| {
                                let idx = self.add_u32(self.mul_u32(r, b_stride), c);
                                let off = self.add_u32(b_off, self.shl_u32(idx, c2));
                                self.ld_global_f32(b_base, off)
                            };
                            [
                                Some(ld_b(r0, c0)),
                                Some(ld_b(r0, c1)),
                                Some(ld_b(r1, c0)),
                                Some(ld_b(r1, c1)),
                            ]
                        } else {
                            [None, None, None, None]
                        };
                        ([s00, s01, s10, s11], b_arr)
                    }
                    crate::MmaFoldScales::PerRowColShared {
                        scale_a_smem_off,
                        scale_b_smem_off,
                        min_bias,
                    } => {
                        let lane = self.and_u32(self.tid_x(), self.const_u32(31));
                        let r0 = self.shr_u32(lane, self.const_u32(2));
                        let r1 = self.add_u32(r0, self.const_u32(8));
                        let c0 =
                            self.shl_u32(self.and_u32(lane, self.const_u32(3)), self.const_u32(1));
                        let c1 = self.add_u32(c0, self.const_u32(1));
                        let c2 = self.const_u32(2);
                        let a0 = self
                            .ld_shared_f32(self.add_u32(scale_a_smem_off, self.shl_u32(r0, c2)));
                        let a1 = self
                            .ld_shared_f32(self.add_u32(scale_a_smem_off, self.shl_u32(r1, c2)));
                        let b0 = self
                            .ld_shared_f32(self.add_u32(scale_b_smem_off, self.shl_u32(c0, c2)));
                        let b1 = self
                            .ld_shared_f32(self.add_u32(scale_b_smem_off, self.shl_u32(c1, c2)));
                        let s00 = self.mul_f32(a0, b0);
                        let s01 = self.mul_f32(a0, b1);
                        let s10 = self.mul_f32(a1, b0);
                        let s11 = self.mul_f32(a1, b1);
                        let b_arr = if let Some((sum_a_off, bias_b_off)) = min_bias {
                            let sa0 =
                                self.ld_shared_f32(self.add_u32(sum_a_off, self.shl_u32(r0, c2)));
                            let sa1 =
                                self.ld_shared_f32(self.add_u32(sum_a_off, self.shl_u32(r1, c2)));
                            let mb0 =
                                self.ld_shared_f32(self.add_u32(bias_b_off, self.shl_u32(c0, c2)));
                            let mb1 =
                                self.ld_shared_f32(self.add_u32(bias_b_off, self.shl_u32(c1, c2)));
                            [
                                Some(self.mul_f32(mb0, sa0)),
                                Some(self.mul_f32(mb1, sa0)),
                                Some(self.mul_f32(mb0, sa1)),
                                Some(self.mul_f32(mb1, sa1)),
                            ]
                        } else {
                            [None, None, None, None]
                        };
                        ([s00, s01, s10, s11], b_arr)
                    }
                };
                for i in 0..4 {
                    let s32_f = self.cvt_s32_to_f32(s32_regs[i]);
                    let mut s = self.state.borrow_mut();
                    s.emit(&format!(
                        "fma.rn.f32 %f{}, %f{}, %f{}, %f{};",
                        f32_regs[i].0, s32_f.0, frag_scales[i].0, f32_regs[i].0
                    ));
                    if let Some(bias) = frag_biases[i] {
                        s.emit(&format!(
                            "add.rn.f32 %f{}, %f{}, %f{};",
                            f32_regs[i].0, f32_regs[i].0, bias.0
                        ));
                    }
                    s.emit(&format!("mov.s32 %rs{}, 0;", s32_regs[i].0));
                }
                Ok(())
            }
            _ => Err("mma_fold_s32_to_f32 requires (S32x4, F32x4) PTX accumulators".to_string()),
        }
    }

    /// Store an MMA accumulator to shared memory for a hardware [`MatrixAtomSpec`].
    pub fn mma_store_shared_atom(
        &self,
        spec: &MatrixAtomSpec,
        acc: &PtxMmaAcc,
        smem_offset: PtxU32,
        row_stride_bytes: PtxU32,
    ) -> Result<(), String> {
        let target = self.state.borrow().target;
        validate_matrix_atom(target, spec)?;
        crate::require_accumulator_atom(spec, acc.spec())?;
        let tid = self.tid_x();
        let c31 = self.const_u32(31);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c4 = self.const_u32(4);
        let c8 = self.const_u32(8);
        let lane = self.and_u32(tid, c31);

        if let PtxMmaAcc::Wgmma(wgmma_acc) = acc {
            // Exact PTX ISA 8.0+ Hopper `wgmma` 4-warp (`64 × N`) store map matching
            // `PtxWgmmaAcc::lane_coord(warp_in_wg, lane, reg_idx)`.
            let c3 = self.const_u32(3);
            let c5 = self.const_u32(5);
            let c16 = self.const_u32(16);
            let warp_in_wg = self.and_u32(self.shr_u32(tid, c5), c3);
            let row0 = self.add_u32(self.mul_u32(warp_in_wg, c16), self.shr_u32(lane, c2));
            let row1 = self.add_u32(row0, c8);
            let tig = self.and_u32(lane, c3);
            let col_in_blk = self.shl_u32(tig, c1);
            match wgmma_acc {
                PtxWgmmaAcc::F32 { regs, .. } => {
                    let n_blocks = regs.len() / 4;
                    for nb in 0..n_blocks {
                        let nb_base = self.const_u32((nb as u32) * 8);
                        let col0 = self.add_u32(nb_base, col_in_blk);
                        let col1 = self.add_u32(col0, c1);
                        let coords = [(row0, col0), (row0, col1), (row1, col0), (row1, col1)];
                        for (sub, &(r, c)) in coords.iter().enumerate() {
                            let row_bytes = self.mul_u32(r, row_stride_bytes);
                            let col_bytes = self.mul_u32(c, c4);
                            let addr =
                                self.add_u32(smem_offset, self.add_u32(row_bytes, col_bytes));
                            self.st_shared_f32(addr, regs[nb * 4 + sub]);
                        }
                    }
                }
                PtxWgmmaAcc::F16x2 { regs, .. } => {
                    let n_blocks = regs.len() / 2;
                    for nb in 0..n_blocks {
                        let nb_base = self.const_u32((nb as u32) * 8);
                        let col0 = self.add_u32(nb_base, col_in_blk);
                        let col_bytes = self.mul_u32(col0, c2);
                        for (sub, &r) in [row0, row1].iter().enumerate() {
                            let row_bytes = self.mul_u32(r, row_stride_bytes);
                            let addr =
                                self.add_u32(smem_offset, self.add_u32(row_bytes, col_bytes));
                            let u = {
                                let mut s = self.state.borrow_mut();
                                let u = s
                                    .verifier
                                    .use_val(ValueKey::new(RegClass::F16x2, regs[nb * 2 + sub].0));
                                let dst = s.fresh_u32(u);
                                s.emit(&format!("mov.b32 {dst}, {};", regs[nb * 2 + sub]));
                                dst
                            };
                            self.st_shared_u32(addr, u);
                        }
                    }
                }
                PtxWgmmaAcc::S32 { regs, .. } => {
                    let n_blocks = regs.len() / 4;
                    for nb in 0..n_blocks {
                        let nb_base = self.const_u32((nb as u32) * 8);
                        let col0 = self.add_u32(nb_base, col_in_blk);
                        let col1 = self.add_u32(col0, c1);
                        let coords = [(row0, col0), (row0, col1), (row1, col0), (row1, col1)];
                        for (sub, &(r, c)) in coords.iter().enumerate() {
                            let row_bytes = self.mul_u32(r, row_stride_bytes);
                            let col_bytes = self.mul_u32(c, c4);
                            let addr =
                                self.add_u32(smem_offset, self.add_u32(row_bytes, col_bytes));
                            let u = {
                                let mut s = self.state.borrow_mut();
                                let u = s
                                    .verifier
                                    .use_val(ValueKey::new(RegClass::S32, regs[nb * 4 + sub].0));
                                let dst = s.fresh_u32(u);
                                s.emit(&format!(
                                    "mov.b32 %r{}, %rs{};",
                                    dst.0,
                                    regs[nb * 4 + sub].0
                                ));
                                dst
                            };
                            self.st_shared_u32(addr, u);
                        }
                    }
                }
            }
            return Ok(());
        }

        if let PtxMmaAcc::F32x8 { regs, .. } = acc {
            // Exact PTX ISA 6.4+ (`sm_70`) GF(2) store map across the 4 QuadPairs
            // tiled as a 16x16 macro-tile (see `sm70_m8n8k4_store_coord`).
            let c16 = self.const_u32(16);
            let row_base = self.or_u32(
                self.or_u32(
                    self.and_u32(lane, c1),
                    self.shr_u32(self.and_u32(lane, c16), c2),
                ),
                self.and_u32(lane, c8),
            );
            let row_plus2 = self.or_u32(row_base, c2);
            let col_base = self.or_u32(
                self.and_u32(lane, c2),
                self.shl_u32(self.and_u32(lane, c4), c1),
            );
            let col_base_1 = self.or_u32(col_base, c1);
            let col_plus4 = self.or_u32(col_base, c4);
            let col_plus4_1 = self.or_u32(col_plus4, c1);

            let coords = [
                (row_base, col_base),
                (row_base, col_base_1),
                (row_plus2, col_base),
                (row_plus2, col_base_1),
                (row_base, col_plus4),
                (row_base, col_plus4_1),
                (row_plus2, col_plus4),
                (row_plus2, col_plus4_1),
            ];
            for (i, &(r, c)) in coords.iter().enumerate() {
                let row_bytes = self.mul_u32(r, row_stride_bytes);
                let col_bytes = self.mul_u32(c, c4);
                let rel = self.add_u32(row_bytes, col_bytes);
                let addr = self.add_u32(smem_offset, rel);
                self.st_shared_f32(addr, regs[i]);
            }
            return Ok(());
        }

        let c3 = self.const_u32(3);
        let row0 = self.shr_u32(lane, c2);
        let row1 = self.add_u32(row0, c8);
        let tig = self.and_u32(lane, c3);
        let col0 = self.shl_u32(tig, c1);
        let col1 = self.add_u32(col0, c1);

        if let PtxMmaAcc::F16x2 { regs, .. } = acc {
            // Each `.b32` holds 2 adjacent `.f16` elements (`col0`, `col0 + 1`) = 4 bytes.
            let col_bytes = self.mul_u32(col0, c2);
            for (i, &r) in [row0, row1].iter().enumerate() {
                let row_bytes = self.mul_u32(r, row_stride_bytes);
                let rel = self.add_u32(row_bytes, col_bytes);
                let addr = self.add_u32(smem_offset, rel);
                let u = {
                    let mut s = self.state.borrow_mut();
                    let u = s
                        .verifier
                        .use_val(ValueKey::new(RegClass::F16x2, regs[i].0));
                    let dst = s.fresh_u32(u);
                    s.emit(&format!("mov.b32 {dst}, {};", regs[i]));
                    dst
                };
                self.st_shared_u32(addr, u);
            }
            return Ok(());
        }

        if let PtxMmaAcc::S32x2 { regs, .. } = acc {
            for (i, &c) in [col0, col1].iter().enumerate() {
                let row_bytes = self.mul_u32(row0, row_stride_bytes);
                let col_bytes = self.mul_u32(c, c4);
                let rel = self.add_u32(row_bytes, col_bytes);
                let addr = self.add_u32(smem_offset, rel);
                let u = {
                    let mut s = self.state.borrow_mut();
                    let u = s.verifier.use_val(ValueKey::new(RegClass::S32, regs[i].0));
                    let dst = s.fresh_u32(u);
                    s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, regs[i].0));
                    dst
                };
                self.st_shared_u32(addr, u);
            }
            return Ok(());
        }

        let coords = [(row0, col0), (row0, col1), (row1, col0), (row1, col1)];
        for (i, &(r, c)) in coords.iter().enumerate() {
            let row_bytes = self.mul_u32(r, row_stride_bytes);
            let col_bytes = self.mul_u32(c, c4);
            let rel = self.add_u32(row_bytes, col_bytes);
            let addr = self.add_u32(smem_offset, rel);
            match acc {
                PtxMmaAcc::F32x4 { regs, .. } => self.st_shared_f32(addr, regs[i]),
                PtxMmaAcc::F32x8 { .. }
                | PtxMmaAcc::F16x2 { .. }
                | PtxMmaAcc::S32x2 { .. }
                | PtxMmaAcc::Wgmma(_) => {
                    unreachable!("handled above")
                }
                PtxMmaAcc::S32x4 { regs, .. } => {
                    let u = {
                        let mut s = self.state.borrow_mut();
                        let u = s.verifier.use_val(ValueKey::new(RegClass::S32, regs[i].0));
                        let dst = s.fresh_u32(u);
                        s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, regs[i].0));
                        dst
                    };
                    self.st_shared_u32(addr, u);
                }
            }
        }
        Ok(())
    }

    /// Predicated MMA epilogue store to global memory for a hardware [`MatrixAtomSpec`].
    pub fn mma_store_global_masked_atom(
        &self,
        spec: &MatrixAtomSpec,
        acc: &PtxMmaAcc,
        dst_base: PtxU64,
        dst_byte_offset: PtxU32,
        row_stride_bytes: PtxU64,
        valid_m: PtxU32,
        valid_n: PtxU32,
    ) -> Result<(), String> {
        let target = self.state.borrow().target;
        validate_matrix_atom(target, spec)?;
        crate::require_accumulator_atom(spec, acc.spec())?;
        let tid = self.tid_x();
        let c31 = self.const_u32(31);
        let c1 = self.const_u32(1);
        let c2 = self.const_u32(2);
        let c4 = self.const_u32(4);
        let c7 = self.const_u32(7);
        let c8 = self.const_u32(8);
        let zero = self.const_u32(0);

        let lane = self.and_u32(tid, c31);
        let base_ptr = self.add_base_u64(dst_base, self.cvt_u32_to_u64(dst_byte_offset));
        let row_ptr_64 = |b: &Self, r: PtxU32| -> PtxU64 {
            let row_off = {
                let mut s = b.state.borrow_mut();
                let u = s.verifier.join_uses(&[
                    ValueKey::new(RegClass::U32, r.0),
                    ValueKey::new(RegClass::U64, row_stride_bytes.0),
                ]);
                let r64 = s.fresh_u64(u, StorageCoherence::DeviceLocal);
                let prod = s.fresh_u64(u, StorageCoherence::DeviceLocal);
                s.emit(&format!("cvt.u64.u32 {r64}, {r};"));
                s.emit(&format!("mul.lo.u64 {prod}, {r64}, {row_stride_bytes};"));
                prod
            };
            b.add_base_u64(base_ptr, row_off)
        };

        if let PtxMmaAcc::Wgmma(wgmma_acc) = acc {
            // Exact PTX ISA 8.0+ Hopper `wgmma` 4-warp (`64 × N`) predicated global store map
            // matching `PtxWgmmaAcc::lane_coord(warp_in_wg, lane, reg_idx)`.
            let c3 = self.const_u32(3);
            let c5 = self.const_u32(5);
            let c16 = self.const_u32(16);
            let warp_in_wg = self.and_u32(self.shr_u32(tid, c5), c3);
            let row0 = self.add_u32(self.mul_u32(warp_in_wg, c16), self.shr_u32(lane, c2));
            let row1 = self.add_u32(row0, c8);
            let tig = self.and_u32(lane, c3);
            let col_in_blk = self.shl_u32(tig, c1);
            match wgmma_acc {
                PtxWgmmaAcc::F32 { regs, .. } => {
                    let n_blocks = regs.len() / 4;
                    let stride_lo = self.cvt_u64_to_u32(row_stride_bytes);
                    let base_lo = self.cvt_u64_to_u32(base_ptr);
                    let is_aligned8 = self.cmp_u32(
                        SimtCmp::Eq,
                        self.and_u32(self.or_u32(stride_lo, base_lo), c7),
                        zero,
                    );
                    let row0_ptr = row_ptr_64(self, row0);
                    let row1_ptr = row_ptr_64(self, row1);
                    let p_m0 = self.cmp_u32(SimtCmp::Lt, row0, valid_m);
                    let p_m1 = self.cmp_u32(SimtCmp::Lt, row1, valid_m);
                    for nb in 0..n_blocks {
                        let nb_base = self.const_u32((nb as u32) * 8);
                        let col0 = self.add_u32(nb_base, col_in_blk);
                        let col1 = self.add_u32(col0, c1);
                        let both_cols_valid = self.cmp_u32(SimtCmp::Lt, col1, valid_n);
                        let can_v2 = self.and_pred(is_aligned8, both_cols_valid);
                        let base_idx = nb * 4;
                        self.if_else(
                            can_v2,
                            |b| {
                                let col_bytes = b.mul_u32(col0, c4);
                                for (r_idx, &(p_m, r_ptr)) in
                                    [(p_m0, row0_ptr), (p_m1, row1_ptr)].iter().enumerate()
                                {
                                    let r_lo = regs[base_idx + r_idx * 2];
                                    let r_hi = regs[base_idx + r_idx * 2 + 1];
                                    b.state.borrow_mut().store_vector(
                                        r_ptr,
                                        col_bytes,
                                        [
                                            ValueKey::new(RegClass::F32, r_lo.0),
                                            ValueKey::new(RegClass::F32, r_hi.0),
                                        ],
                                        Some(p_m),
                                    );
                                }
                                Ok(())
                            },
                            |b| {
                                let coords = [
                                    (p_m0, row0_ptr, col0, regs[base_idx]),
                                    (p_m0, row0_ptr, col1, regs[base_idx + 1]),
                                    (p_m1, row1_ptr, col0, regs[base_idx + 2]),
                                    (p_m1, row1_ptr, col1, regs[base_idx + 3]),
                                ];
                                for &(p_m, r_ptr, c, val) in &coords {
                                    let in_bounds =
                                        b.and_pred(p_m, b.cmp_u32(SimtCmp::Lt, c, valid_n));
                                    b.if_else(
                                        in_bounds,
                                        |b| {
                                            let col_bytes = b.mul_u32(c, c4);
                                            b.st_global_f32(r_ptr, col_bytes, val);
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )?;
                                }
                                Ok(())
                            },
                        )?;
                    }
                }
                PtxWgmmaAcc::F16x2 { regs, .. } => {
                    let n_blocks = regs.len() / 2;
                    let row0_ptr = row_ptr_64(self, row0);
                    let row1_ptr = row_ptr_64(self, row1);
                    let p_m0 = self.cmp_u32(SimtCmp::Lt, row0, valid_m);
                    let p_m1 = self.cmp_u32(SimtCmp::Lt, row1, valid_m);
                    for nb in 0..n_blocks {
                        let nb_base = self.const_u32((nb as u32) * 8);
                        let col0 = self.add_u32(nb_base, col_in_blk);
                        let col1 = self.add_u32(col0, c1);
                        let p_c0 = self.cmp_u32(SimtCmp::Lt, col0, valid_n);
                        let p_c1 = self.cmp_u32(SimtCmp::Lt, col1, valid_n);
                        let col0_bytes = self.mul_u32(col0, c2);
                        for (sub, &(p_m, r_ptr)) in
                            [(p_m0, row0_ptr), (p_m1, row1_ptr)].iter().enumerate()
                        {
                            let reg = regs[nb * 2 + sub];
                            let both_valid = self.and_pred(p_m, p_c1);
                            let lo_only = self.and_pred(p_m, p_c0);
                            self.if_else(
                                both_valid,
                                |b| {
                                    let u = {
                                        let mut s = b.state.borrow_mut();
                                        let u = s
                                            .verifier
                                            .use_val(ValueKey::new(RegClass::F16x2, reg.0));
                                        let dst = s.fresh_u32(u);
                                        s.emit(&format!("mov.b32 {dst}, {reg};"));
                                        dst
                                    };
                                    b.st_global_u32(r_ptr, col0_bytes, u);
                                    Ok(())
                                },
                                |b| {
                                    b.if_else(
                                        lo_only,
                                        |b| {
                                            let lo = {
                                                let mut s = b.state.borrow_mut();
                                                let u = s
                                                    .verifier
                                                    .use_val(ValueKey::new(RegClass::F16x2, reg.0));
                                                let lo = s.fresh_u16(u);
                                                let hi = s.fresh_u16(u);
                                                s.emit(&format!("mov.b32 {{{lo}, {hi}}}, {reg};"));
                                                lo
                                            };
                                            b.st_global_u16(r_ptr, col0_bytes, lo);
                                            Ok(())
                                        },
                                        |_| Ok(()),
                                    )
                                },
                            )?;
                        }
                    }
                }
                PtxWgmmaAcc::S32 { regs, .. } => {
                    let n_blocks = regs.len() / 4;
                    let row0_ptr = row_ptr_64(self, row0);
                    let row1_ptr = row_ptr_64(self, row1);
                    let p_m0 = self.cmp_u32(SimtCmp::Lt, row0, valid_m);
                    let p_m1 = self.cmp_u32(SimtCmp::Lt, row1, valid_m);
                    for nb in 0..n_blocks {
                        let nb_base = self.const_u32((nb as u32) * 8);
                        let col0 = self.add_u32(nb_base, col_in_blk);
                        let col1 = self.add_u32(col0, c1);
                        let base_idx = nb * 4;
                        let coords = [
                            (p_m0, row0_ptr, col0, regs[base_idx]),
                            (p_m0, row0_ptr, col1, regs[base_idx + 1]),
                            (p_m1, row1_ptr, col0, regs[base_idx + 2]),
                            (p_m1, row1_ptr, col1, regs[base_idx + 3]),
                        ];
                        for &(p_m, r_ptr, c, val) in &coords {
                            let in_bounds =
                                self.and_pred(p_m, self.cmp_u32(SimtCmp::Lt, c, valid_n));
                            self.if_else(
                                in_bounds,
                                |b| {
                                    let col_bytes = b.mul_u32(c, c4);
                                    let u = {
                                        let mut s = b.state.borrow_mut();
                                        let u = s
                                            .verifier
                                            .use_val(ValueKey::new(RegClass::S32, val.0));
                                        let dst = s.fresh_u32(u);
                                        s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, val.0));
                                        dst
                                    };
                                    b.st_global_u32(r_ptr, col_bytes, u);
                                    Ok(())
                                },
                                |_| Ok(()),
                            )?;
                        }
                    }
                }
            }
            return Ok(());
        }

        if let PtxMmaAcc::F32x8 { regs, .. } = acc {
            // Exact PTX ISA 6.4+ (`sm_70`) GF(2) store map across the 4 QuadPairs
            // tiled as a 16x16 macro-tile. Adjacent pairs `(d0,d1)`, `(d2,d3)`,
            // `(d4,d5)`, `(d6,d7)` are contiguous `(row, col_even..col_even+1)`
            // so 8-byte aligned in-bounds stores lower to 4x `st.global.v2.f32`.
            let c16 = self.const_u32(16);
            let row_base = self.or_u32(
                self.or_u32(
                    self.and_u32(lane, c1),
                    self.shr_u32(self.and_u32(lane, c16), c2),
                ),
                self.and_u32(lane, c8),
            );
            let row_plus2 = self.or_u32(row_base, c2);
            let col_base = self.or_u32(
                self.and_u32(lane, c2),
                self.shl_u32(self.and_u32(lane, c4), c1),
            );
            let col_base_1 = self.or_u32(col_base, c1);
            let col_plus4 = self.or_u32(col_base, c4);
            let col_plus4_1 = self.or_u32(col_plus4, c1);

            let stride_lo = self.cvt_u64_to_u32(row_stride_bytes);
            let base_lo = self.cvt_u64_to_u32(base_ptr);
            let align_or = self.or_u32(stride_lo, base_lo);
            let is_aligned8 = self.cmp_u32(SimtCmp::Eq, self.and_u32(align_or, c7), zero);
            let all_cols_valid = self.cmp_u32(SimtCmp::Lt, col_plus4_1, valid_n);
            let can_v2 = self.and_pred(is_aligned8, all_cols_valid);
            self.if_else(
                can_v2,
                |b| {
                    let pairs = [
                        (row_base, col_base, regs[0], regs[1]),
                        (row_plus2, col_base, regs[2], regs[3]),
                        (row_base, col_plus4, regs[4], regs[5]),
                        (row_plus2, col_plus4, regs[6], regs[7]),
                    ];
                    for &(r, c_even, r_lo, r_hi) in &pairs {
                        let p_m = b.cmp_u32(SimtCmp::Lt, r, valid_m);
                        let row_ptr = row_ptr_64(b, r);
                        let col_bytes = b.mul_u32(c_even, c4);
                        b.state.borrow_mut().store_vector(
                            row_ptr,
                            col_bytes,
                            [
                                ValueKey::new(RegClass::F32, r_lo.0),
                                ValueKey::new(RegClass::F32, r_hi.0),
                            ],
                            Some(p_m),
                        );
                    }
                    Ok(())
                },
                |b| {
                    let coords = [
                        (row_base, col_base),
                        (row_base, col_base_1),
                        (row_plus2, col_base),
                        (row_plus2, col_base_1),
                        (row_base, col_plus4),
                        (row_base, col_plus4_1),
                        (row_plus2, col_plus4),
                        (row_plus2, col_plus4_1),
                    ];
                    for (i, &(r, c)) in coords.iter().enumerate() {
                        let p_m = b.cmp_u32(SimtCmp::Lt, r, valid_m);
                        let p_n = b.cmp_u32(SimtCmp::Lt, c, valid_n);
                        let in_bounds = b.and_pred(p_m, p_n);
                        b.if_else(
                            in_bounds,
                            |b| {
                                let row_ptr = row_ptr_64(b, r);
                                let col_bytes = b.mul_u32(c, c4);
                                b.st_global_f32(row_ptr, col_bytes, regs[i]);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                    }
                    Ok(())
                },
            )?;
            return Ok(());
        }

        let c3 = self.const_u32(3);
        let row0 = self.shr_u32(lane, c2);
        let row1 = self.add_u32(row0, c8);
        let tig = self.and_u32(lane, c3);
        let col0 = self.shl_u32(tig, c1);
        let col1 = self.add_u32(col0, c1);

        // Fast vectorized 8-byte `st.global.v2.f32` path when both `row_stride_bytes`
        // and `dst_byte_offset` are 8-byte aligned and both adjacent columns
        // `(col0, col1)` are in bounds; falls back to masked scalar stores on
        // odd-N or unaligned tails.
        if let PtxMmaAcc::F32x4 { regs, .. } = acc {
            let stride_lo = self.cvt_u64_to_u32(row_stride_bytes);
            let base_lo = self.cvt_u64_to_u32(base_ptr);
            let align_or = self.or_u32(stride_lo, base_lo);
            let is_aligned8 = self.cmp_u32(SimtCmp::Eq, self.and_u32(align_or, c7), zero);
            let both_cols_valid = self.cmp_u32(SimtCmp::Lt, col1, valid_n);
            let can_v2 = self.and_pred(is_aligned8, both_cols_valid);
            self.if_else(
                can_v2,
                |b| {
                    let col_bytes = b.mul_u32(col0, c4);
                    for (row_idx, &r) in [row0, row1].iter().enumerate() {
                        let p_m = b.cmp_u32(SimtCmp::Lt, r, valid_m);
                        let row_ptr = row_ptr_64(b, r);
                        let r_lo = regs[row_idx * 2];
                        let r_hi = regs[row_idx * 2 + 1];
                        b.state.borrow_mut().store_vector(
                            row_ptr,
                            col_bytes,
                            [
                                ValueKey::new(RegClass::F32, r_lo.0),
                                ValueKey::new(RegClass::F32, r_hi.0),
                            ],
                            Some(p_m),
                        );
                    }
                    Ok(())
                },
                |b| {
                    let coords = [(row0, col0), (row0, col1), (row1, col0), (row1, col1)];
                    for (i, &(r, c)) in coords.iter().enumerate() {
                        let p_m = b.cmp_u32(SimtCmp::Lt, r, valid_m);
                        let p_n = b.cmp_u32(SimtCmp::Lt, c, valid_n);
                        let in_bounds = b.and_pred(p_m, p_n);
                        b.if_else(
                            in_bounds,
                            |b| {
                                let row_ptr = row_ptr_64(b, r);
                                let col_bytes = b.mul_u32(c, c4);
                                b.st_global_f32(row_ptr, col_bytes, regs[i]);
                                Ok(())
                            },
                            |_| Ok(()),
                        )?;
                    }
                    Ok(())
                },
            )?;
            return Ok(());
        }

        if let PtxMmaAcc::F16x2 { regs, .. } = acc {
            for (row_idx, &r) in [row0, row1].iter().enumerate() {
                let p_m = self.cmp_u32(SimtCmp::Lt, r, valid_m);
                let p_c0 = self.cmp_u32(SimtCmp::Lt, col0, valid_n);
                let p_c1 = self.cmp_u32(SimtCmp::Lt, col1, valid_n);
                let both_valid = self.and_pred(p_m, p_c1);
                let lo_only = self.and_pred(p_m, p_c0);
                let row_ptr = row_ptr_64(self, r);
                let col0_bytes = self.mul_u32(col0, c2);
                self.if_else(
                    both_valid,
                    |b| {
                        let u = {
                            let mut s = b.state.borrow_mut();
                            let u = s
                                .verifier
                                .use_val(ValueKey::new(RegClass::F16x2, regs[row_idx].0));
                            let dst = s.fresh_u32(u);
                            s.emit(&format!("mov.b32 {dst}, {};", regs[row_idx]));
                            dst
                        };
                        b.st_global_u32(row_ptr, col0_bytes, u);
                        Ok(())
                    },
                    |b| {
                        b.if_else(
                            lo_only,
                            |b| {
                                let lo = {
                                    let mut s = b.state.borrow_mut();
                                    let u = s
                                        .verifier
                                        .use_val(ValueKey::new(RegClass::F16x2, regs[row_idx].0));
                                    let lo = s.fresh_u16(u);
                                    let hi = s.fresh_u16(u);
                                    s.emit(&format!("mov.b32 {{{lo}, {hi}}}, {};", regs[row_idx]));
                                    lo
                                };
                                b.st_global_u16(row_ptr, col0_bytes, lo);
                                Ok(())
                            },
                            |_| Ok(()),
                        )
                    },
                )?;
            }
            return Ok(());
        }

        if let PtxMmaAcc::S32x2 { regs, .. } = acc {
            for (i, &c) in [col0, col1].iter().enumerate() {
                let p_m = self.cmp_u32(SimtCmp::Lt, row0, valid_m);
                let p_n = self.cmp_u32(SimtCmp::Lt, c, valid_n);
                let in_bounds = self.and_pred(p_m, p_n);
                self.if_else(
                    in_bounds,
                    |b| {
                        let row_ptr = row_ptr_64(b, row0);
                        let col_bytes = b.mul_u32(c, c4);
                        let u = {
                            let mut s = b.state.borrow_mut();
                            let u = s.verifier.use_val(ValueKey::new(RegClass::S32, regs[i].0));
                            let dst = s.fresh_u32(u);
                            s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, regs[i].0));
                            dst
                        };
                        b.st_global_u32(row_ptr, col_bytes, u);
                        Ok(())
                    },
                    |_| Ok(()),
                )?;
            }
            return Ok(());
        }

        let coords = [(row0, col0), (row0, col1), (row1, col0), (row1, col1)];
        for (i, &(r, c)) in coords.iter().enumerate() {
            let p_m = self.cmp_u32(SimtCmp::Lt, r, valid_m);
            let p_n = self.cmp_u32(SimtCmp::Lt, c, valid_n);
            let in_bounds = self.and_pred(p_m, p_n);
            self.if_else(
                in_bounds,
                |b| {
                    let row_ptr = row_ptr_64(b, r);
                    let col_bytes = b.mul_u32(c, c4);
                    match acc {
                        PtxMmaAcc::F32x4 { regs, .. } => {
                            b.st_global_f32(row_ptr, col_bytes, regs[i])
                        }
                        PtxMmaAcc::F32x8 { .. }
                        | PtxMmaAcc::F16x2 { .. }
                        | PtxMmaAcc::S32x2 { .. }
                        | PtxMmaAcc::Wgmma(_) => unreachable!("handled above"),
                        PtxMmaAcc::S32x4 { regs, .. } => {
                            let u = {
                                let mut s = b.state.borrow_mut();
                                let u = s.verifier.use_val(ValueKey::new(RegClass::S32, regs[i].0));
                                let dst = s.fresh_u32(u);
                                s.emit(&format!("mov.b32 %r{}, %rs{};", dst.0, regs[i].0));
                                dst
                            };
                            b.st_global_u32(row_ptr, col_bytes, u);
                        }
                    }
                    Ok(())
                },
                |_| Ok(()),
            )?;
        }
        Ok(())
    }
}
