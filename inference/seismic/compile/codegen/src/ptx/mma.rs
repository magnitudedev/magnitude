use super::*;

impl<'d> PtxEmitter<'d> {
    /// Emit one PTX `mma.sync.aligned` step for a hardware [`MatrixAtomSpec`].
    pub fn mma_step_atom(
        &self,
        spec: &MatrixAtomSpec,
        a: &MmaOperand<Self>,
        b: &MmaOperand<Self>,
        acc: PtxMmaAcc,
        scales: Option<MmaScaleOperand<Self>>,
    ) -> Result<PtxMmaAcc, String> {
        match spec.scope {
            MatrixAtomScope::Subgroup => {}
            MatrixAtomScope::Warpgroup { .. } => {
                return Err(format!(
                    "Hopper Warpgroup wgmma atom {spec:?} must be lowered via mma_step_warpgroup, not warp-level mma_step"
                ));
            }
            MatrixAtomScope::CtaGroup { .. } => {
                return Err(format!(
                    "Datacenter Blackwell tcgen05 CtaGroup atom {spec:?} requires sm_100a TMEM tcgen05_mma, not warp-level mma_step"
                ));
            }
            other => {
                return Err(format!(
                    "unsupported PTX MMA scope {other:?} in mma_step_atom for {spec:?}"
                ));
            }
        }
        let mut s = self.state.borrow_mut();
        let req = validate_matrix_atom(s.target, spec)?;
        crate::require_accumulator_atom(spec, acc.spec())?;
        s.check_isa_req(req, "mma.sync.aligned")?;
        let block_scaled = !matches!(spec.scale_support, MatrixScaleSupport::None);

        let (need_a_words, need_b_words): (u8, u8) = match (spec.m, spec.n, spec.k) {
            (8, 8, 4) => (2, 2),
            (8, 8, 16) => (1, 1),
            (16, 8, 8) => (2, 1),
            (16, 8, 16) | (16, 8, 32) | (16, 8, 64) => (4, 2),
            _ => {
                return Err(format!(
                    "unsupported PTX MMA shape m{}n{}k{}",
                    spec.m, spec.n, spec.k
                ));
            }
        };

        // Resolve A fragment registers (either OpaqueFragment or PTX-internal ldmatrix.x4).
        let a_words: [PtxU32; 4] = match a {
            MmaOperand::OpaqueFragment(frag) => {
                if frag.role != MmaFragRole::A {
                    return Err(format!(
                        "PTX mma_step A operand requires MmaFragRole::A, got {:?}",
                        frag.role
                    ));
                }
                if frag.elem_dtype != spec.a {
                    return Err(format!(
                        "PTX mma_step A fragment elem_dtype mismatch: expected {:?}, got {:?}",
                        spec.a, frag.elem_dtype
                    ));
                }
                if frag.word_count != need_a_words {
                    return Err(format!(
                        "PTX mma_step A fragment for m{}n{}k{} requires {} words, got {}",
                        spec.m, spec.n, spec.k, need_a_words, frag.word_count
                    ));
                }
                frag.words
            }
            MmaOperand::SmemTile {
                offset,
                row_stride_bytes,
                transpose,
                elem_dtype,
            } => {
                if need_a_words != 4 {
                    return Err(format!(
                        "PTX mma_step SmemTile A requires 4-word fragment shape (m16n8k16+); use OpaqueFragment for m{}n{}k{}",
                        spec.m, spec.n, spec.k
                    ));
                }
                if block_scaled {
                    return Err(
                        "PTX block-scaled mma_step requires OpaqueFragment for A".to_string()
                    );
                }
                Self::emit_ldmatrix_a(
                    &mut s,
                    spec,
                    *offset,
                    *row_stride_bytes,
                    *transpose,
                    *elem_dtype,
                )?
            }
            MmaOperand::DeviceTensorTile { .. } => {
                return Err(
                    "PTX Tensor Cores do not support direct DeviceTensorTile for A; stage into SmemTile first"
                        .to_string(),
                );
            }
        };

        // Resolve B fragment registers (either OpaqueFragment or PTX-internal ldmatrix.x2).
        let b_words: [PtxU32; 2] = match b {
            MmaOperand::OpaqueFragment(frag) => {
                if frag.role != MmaFragRole::B {
                    return Err(format!(
                        "PTX mma_step B operand requires MmaFragRole::B, got {:?}",
                        frag.role
                    ));
                }
                if frag.elem_dtype != spec.b {
                    return Err(format!(
                        "PTX mma_step B fragment elem_dtype mismatch: expected {:?}, got {:?}",
                        spec.b, frag.elem_dtype
                    ));
                }
                if frag.word_count != need_b_words {
                    return Err(format!(
                        "PTX mma_step B fragment for m{}n{}k{} requires {} words, got {}",
                        spec.m, spec.n, spec.k, need_b_words, frag.word_count
                    ));
                }
                [frag.words[0], frag.words[1]]
            }
            MmaOperand::SmemTile {
                offset,
                row_stride_bytes,
                transpose,
                elem_dtype,
            } => {
                if need_b_words != 2 {
                    return Err(format!(
                        "PTX mma_step SmemTile B requires 2-word fragment shape (m16n8k16+); use OpaqueFragment for m{}n{}k{}",
                        spec.m, spec.n, spec.k
                    ));
                }
                if block_scaled {
                    return Err(
                        "PTX block-scaled mma_step requires OpaqueFragment for B".to_string()
                    );
                }
                Self::emit_ldmatrix_b(
                    &mut s,
                    spec,
                    *offset,
                    *row_stride_bytes,
                    *transpose,
                    *elem_dtype,
                )?
            }
            MmaOperand::DeviceTensorTile { .. } => {
                return Err(
                    "PTX Tensor Cores do not support direct DeviceTensorTile for B; stage into SmemTile first"
                        .to_string(),
                );
            }
        };

        if !block_scaled && scales.is_some() {
            return Err("non-block-scaled PTX mma_step does not accept scales".to_string());
        }

        let fp8_suffix = |elem: MatrixElem| -> Result<&'static str, String> {
            match elem {
                MatrixElem::F8E5M2 => Ok("e5m2"),
                MatrixElem::F8E4M3 | MatrixElem::MxFp8 => Ok("e4m3"),
                MatrixElem::F32
                | MatrixElem::TF32
                | MatrixElem::F16
                | MatrixElem::BF16
                | MatrixElem::S8
                | MatrixElem::U8
                | MatrixElem::S32
                | MatrixElem::U32
                | MatrixElem::NvFp4
                | MatrixElem::MxFp4 => Err(format!(
                    "PTX FP8 MMA requires F8E4M3/F8E5M2/MxFp8 operand, got {elem:?}"
                )),
            }
        };

        let result = match (
            spec.m,
            spec.n,
            spec.k,
            spec.a,
            spec.b,
            spec.acc,
            block_scaled,
            acc,
        ) {
            (
                8,
                8,
                4,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                false,
                PtxMmaAcc::F32x8 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 \
                     {{{}, {}, {}, {}, {}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}, {}, {}, {}, {}}};",
                    regs[0], regs[1], regs[2], regs[3], regs[4], regs[5], regs[6], regs[7],
                    a_words[0], a_words[1],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3], regs[4], regs[5], regs[6], regs[7],
                ));
                Ok(PtxMmaAcc::F32x8 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                8,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                false,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 \
                     {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}}}, {{{}, {}, {}, {}}};",
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                    a_words[0],
                    a_words[1],
                    b_words[0],
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                ));
                Ok(PtxMmaAcc::F32x4 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                8,
                8,
                16,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                false,
                PtxMmaAcc::S32x2 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 \
                     {{{}, {}}}, {{{}}}, {{{}}}, {{{}, {}}};",
                    regs[0], regs[1], a_words[0], b_words[0], regs[0], regs[1],
                ));
                Ok(PtxMmaAcc::S32x2 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F32,
                false,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                    a_words[0],
                    a_words[1],
                    a_words[2],
                    a_words[3],
                    b_words[0],
                    b_words[1],
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                ));
                Ok(PtxMmaAcc::F32x4 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                16,
                MatrixElem::F16,
                MatrixElem::F16,
                MatrixElem::F16,
                false,
                PtxMmaAcc::F16x2 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 \
                     {{{}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}}};",
                    regs[0],
                    regs[1],
                    a_words[0],
                    a_words[1],
                    a_words[2],
                    a_words[3],
                    b_words[0],
                    b_words[1],
                    regs[0],
                    regs[1],
                ));
                Ok(PtxMmaAcc::F16x2 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                16,
                MatrixElem::BF16,
                MatrixElem::BF16,
                MatrixElem::F32,
                false,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                    a_words[0],
                    a_words[1],
                    a_words[2],
                    a_words[3],
                    b_words[0],
                    b_words[1],
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                ));
                Ok(PtxMmaAcc::F32x4 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                32,
                MatrixElem::S8,
                MatrixElem::S8,
                MatrixElem::S32,
                false,
                PtxMmaAcc::S32x4 { regs, .. },
            ) => {
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                    a_words[0],
                    a_words[1],
                    a_words[2],
                    a_words[3],
                    b_words[0],
                    b_words[1],
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                ));
                Ok(PtxMmaAcc::S32x4 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                32,
                a_elem @ (MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2),
                b_elem @ (MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2),
                MatrixElem::F32,
                false,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                let aty = fp8_suffix(a_elem)?;
                let bty = fp8_suffix(b_elem)?;
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k32.row.col.f32.{aty}.{bty}.f32 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}};",
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                    a_words[0],
                    a_words[1],
                    a_words[2],
                    a_words[3],
                    b_words[0],
                    b_words[1],
                    regs[0],
                    regs[1],
                    regs[2],
                    regs[3],
                ));
                Ok(PtxMmaAcc::F32x4 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                32,
                a_elem @ (MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2),
                b_elem @ (MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2),
                MatrixElem::F16,
                false,
                PtxMmaAcc::F16x2 { regs, .. },
            ) => {
                let aty = fp8_suffix(a_elem)?;
                let bty = fp8_suffix(b_elem)?;
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k32.row.col.f16.{aty}.{bty}.f16 \
                     {{{}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}}};",
                    regs[0],
                    regs[1],
                    a_words[0],
                    a_words[1],
                    a_words[2],
                    a_words[3],
                    b_words[0],
                    b_words[1],
                    regs[0],
                    regs[1],
                ));
                Ok(PtxMmaAcc::F16x2 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                64,
                MatrixElem::NvFp4,
                MatrixElem::NvFp4,
                MatrixElem::F32,
                true,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                let sc = scales.ok_or_else(|| {
                    "NVFP4 block-scaled m16n8k64 MMA requires MmaScaleOperand".to_string()
                })?;
                if sc.mode != ScaleVecMode::NvFp4Vec4xUe4m3 {
                    return Err(format!(
                        "NVFP4 block-scaled m16n8k64 MMA requires ScaleVecMode::NvFp4Vec4xUe4m3, got {:?}",
                        sc.mode
                    ));
                }
                // PTX ISA 8.7 tuple order is `{byte_id, thread_id}` (`selector[0] = byte_id`, `selector[1] = tid`).
                validate_block_scale_selectors(sc.mode, sc.a_selector, sc.b_selector)?;
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}}, {}, {{{}, {}}}, {}, {{{}, {}}};",
                    regs[0], regs[1], regs[2], regs[3],
                    a_words[0], a_words[1], a_words[2], a_words[3],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3],
                    sc.scale_a, sc.a_selector[0], sc.a_selector[1],
                    sc.scale_b, sc.b_selector[0], sc.b_selector[1],
                ));
                Ok(PtxMmaAcc::F32x4 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                64,
                MatrixElem::MxFp4,
                MatrixElem::MxFp4,
                MatrixElem::F32,
                true,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                let sc = scales.ok_or_else(|| {
                    "MXFP4 block-scaled m16n8k64 MMA requires MmaScaleOperand".to_string()
                })?;
                if sc.mode != ScaleVecMode::MxVec2xUe8m0 {
                    return Err(format!(
                        "MXFP4 block-scaled m16n8k64 MMA requires ScaleVecMode::MxVec2xUe8m0, got {:?}",
                        sc.mode
                    ));
                }
                // PTX ISA 8.7 tuple order is `{byte_id, thread_id}` (`selector[0] = byte_id`, `selector[1] = tid`).
                validate_block_scale_selectors(sc.mode, sc.a_selector, sc.b_selector)?;
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}}, {}, {{{}, {}}}, {}, {{{}, {}}};",
                    regs[0], regs[1], regs[2], regs[3],
                    a_words[0], a_words[1], a_words[2], a_words[3],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3],
                    sc.scale_a, sc.a_selector[0], sc.a_selector[1],
                    sc.scale_b, sc.b_selector[0], sc.b_selector[1],
                ));
                Ok(PtxMmaAcc::F32x4 {
                    spec: spec.clone(),
                    regs,
                })
            }
            (
                16,
                8,
                32,
                a_elem @ (MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2),
                b_elem @ (MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2),
                MatrixElem::F32,
                true,
                PtxMmaAcc::F32x4 { regs, .. },
            ) => {
                let sc = scales.ok_or_else(|| {
                    "MXFP8 block-scaled m16n8k32 MMA requires MmaScaleOperand".to_string()
                })?;
                if sc.mode != ScaleVecMode::MxVec1xUe8m0 {
                    return Err(format!(
                        "MXFP8 block-scaled m16n8k32 MMA requires ScaleVecMode::MxVec1xUe8m0, got {:?}",
                        sc.mode
                    ));
                }
                // PTX ISA 8.7 tuple order is `{byte_id, thread_id}` (`selector[0] = byte_id`, `selector[1] = tid`).
                validate_block_scale_selectors(sc.mode, sc.a_selector, sc.b_selector)?;
                let aty = fp8_suffix(a_elem)?;
                let bty = fp8_suffix(b_elem)?;
                s.emit(&format!(
                    "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.{aty}.{bty}.f32.ue8m0 \
                     {{{}, {}, {}, {}}}, {{{}, {}, {}, {}}}, {{{}, {}}}, {{{}, {}, {}, {}}}, {}, {{{}, {}}}, {}, {{{}, {}}};",
                    regs[0], regs[1], regs[2], regs[3],
                    a_words[0], a_words[1], a_words[2], a_words[3],
                    b_words[0], b_words[1],
                    regs[0], regs[1], regs[2], regs[3],
                    sc.scale_a, sc.a_selector[0], sc.a_selector[1],
                    sc.scale_b, sc.b_selector[0], sc.b_selector[1],
                ));
                Ok(PtxMmaAcc::F32x4 {
                    spec: spec.clone(),
                    regs,
                })
            }
            _ => Err(format!("mismatched MMA accumulator for spec {spec:?}")),
        }?;
        let exact = s.exact_math;
        s.verifier.matrix_sites.record(spec, exact);
        Ok(result)
    }
}
