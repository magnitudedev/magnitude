use super::*;

/// Opaque PTX warp-level MMA accumulator (`m16n8` f32/s32 = 4 regs/lane;
/// `m16n8` f16 = 2 packed `f16x2` regs/lane; `sm_75` `m8n8k16` s32 = 2 regs/lane;
/// `sm_70` `m8n8k4` = 8 regs/lane).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PtxMmaAcc {
    F32x4 {
        spec: MatrixAtomSpec,
        regs: [PtxF32; 4],
    },
    F32x8 {
        spec: MatrixAtomSpec,
        regs: [PtxF32; 8],
    },
    F16x2 {
        spec: MatrixAtomSpec,
        regs: [PtxF16x2; 2],
    },
    S32x4 {
        spec: MatrixAtomSpec,
        regs: [PtxS32; 4],
    },
    S32x2 {
        spec: MatrixAtomSpec,
        regs: [PtxS32; 2],
    },
    /// Hopper `sm_90a` 4-warp warpgroup `wgmma.mma_async` accumulator (`64 × N`).
    Wgmma(PtxWgmmaAcc),
}

impl PtxMmaAcc {
    pub(super) fn spec(&self) -> &MatrixAtomSpec {
        match self {
            Self::F32x4 { spec, .. }
            | Self::F32x8 { spec, .. }
            | Self::F16x2 { spec, .. }
            | Self::S32x4 { spec, .. }
            | Self::S32x2 { spec, .. } => spec,
            Self::Wgmma(acc) => acc.spec(),
        }
    }
}

/// Opaque role-typed PTX warp register fragment (`A` = 4 words, `B` = 2 words).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxMmaFrag {
    pub(super) role: MmaFragRole,
    pub(super) elem_dtype: MatrixElem,
    pub(super) words: [PtxU32; 4],
    pub(super) word_count: u8,
}

fn matrix_atom_isa_req(spec: &MatrixAtomSpec) -> Option<PtxInstReq> {
    let block_scaled = !matches!(spec.scale_support, MatrixScaleSupport::None);
    match spec.scope {
        MatrixAtomScope::Subgroup => {
            match (
                spec.m,
                spec.n,
                spec.k,
                spec.a,
                spec.b,
                spec.acc,
                block_scaled,
            ) {
                (8, 8, 4, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false) => {
                    Some(PtxInstReq::MMA_F16_SM70)
                }
                (16, 8, 8, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32, false)
                | (8, 8, 16, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, false) => {
                    Some(PtxInstReq::MMA_SM75)
                }
                (
                    16,
                    8,
                    16,
                    MatrixElem::F16,
                    MatrixElem::F16,
                    MatrixElem::F32 | MatrixElem::F16,
                    false,
                )
                | (16, 8, 32, MatrixElem::S8, MatrixElem::S8, MatrixElem::S32, false) => {
                    Some(PtxInstReq::MMA_SM80)
                }
                (16, 8, 16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32, false) => {
                    Some(PtxInstReq::BF16)
                }
                (
                    16,
                    8,
                    32,
                    MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                    MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                    MatrixElem::F32 | MatrixElem::F16,
                    false,
                ) => Some(PtxInstReq::MMA_FP8_SM89),
                (
                    16,
                    8,
                    32,
                    MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                    MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                    MatrixElem::F32,
                    true,
                ) if matches!(
                    spec.scale_support,
                    MatrixScaleSupport::BlockScaled {
                        group_elems: 32,
                        scale_vec_factor: 1,
                        scale_format: MatrixScaleFormat::Ue8m0,
                    }
                ) =>
                {
                    Some(PtxInstReq::BLACKWELL_FP4)
                }
                (16, 8, 64, MatrixElem::NvFp4, MatrixElem::NvFp4, MatrixElem::F32, true)
                    if matches!(
                        spec.scale_support,
                        MatrixScaleSupport::BlockScaled {
                            group_elems: 16,
                            scale_vec_factor: 4,
                            scale_format: MatrixScaleFormat::Ue4m3,
                        }
                    ) =>
                {
                    Some(PtxInstReq::BLACKWELL_FP4)
                }
                (16, 8, 64, MatrixElem::MxFp4, MatrixElem::MxFp4, MatrixElem::F32, true)
                    if matches!(
                        spec.scale_support,
                        MatrixScaleSupport::BlockScaled {
                            group_elems: 32,
                            scale_vec_factor: 2,
                            scale_format: MatrixScaleFormat::Ue8m0,
                        }
                    ) =>
                {
                    Some(PtxInstReq::BLACKWELL_FP4)
                }
                _ => None,
            }
        }
        MatrixAtomScope::Warpgroup { warps: 4 } => {
            if block_scaled || spec.m != 64 || spec.n == 0 || spec.n > 256 || spec.n % 8 != 0 {
                return None;
            }
            match (spec.k, spec.a, spec.b, spec.acc) {
                (16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32 | MatrixElem::F16)
                | (16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32)
                | (
                    32,
                    MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                    MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                    MatrixElem::F32 | MatrixElem::F16,
                )
                | (
                    32,
                    MatrixElem::S8 | MatrixElem::U8,
                    MatrixElem::S8 | MatrixElem::U8,
                    MatrixElem::S32,
                ) => Some(PtxInstReq::WGMMA_SM90A),
                _ => None,
            }
        }
        MatrixAtomScope::CtaGroup { ctas: 1 | 2 } => {
            let ctas = match spec.scope {
                MatrixAtomScope::CtaGroup { ctas } => ctas,
                _ => unreachable!(),
            };
            if !block_scaled {
                let (m_ok, n_step) = if ctas == 1 {
                    (matches!(spec.m, 64 | 128), 8u32)
                } else {
                    (matches!(spec.m, 128 | 256), 16u32)
                };
                if !m_ok || spec.n == 0 || spec.n > 256 || spec.n % n_step != 0 {
                    return None;
                }
                match (spec.k, spec.a, spec.b, spec.acc) {
                    (16, MatrixElem::F16, MatrixElem::F16, MatrixElem::F32 | MatrixElem::F16)
                    | (16, MatrixElem::BF16, MatrixElem::BF16, MatrixElem::F32)
                    | (8, MatrixElem::TF32, MatrixElem::TF32, MatrixElem::F32)
                    | (
                        32,
                        MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                        MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                        MatrixElem::F32 | MatrixElem::F16,
                    )
                    | (
                        32,
                        MatrixElem::S8 | MatrixElem::U8,
                        MatrixElem::S8 | MatrixElem::U8,
                        MatrixElem::S32,
                    ) => Some(PtxInstReq::TCGEN05_SM100A),
                    _ => None,
                }
            } else {
                let (m_ok, n_step) = if ctas == 1 {
                    (spec.m == 128, 8u32)
                } else {
                    (spec.m == 256, 16u32)
                };
                if !m_ok || spec.n == 0 || spec.n > 256 || spec.n % n_step != 0 {
                    return None;
                }
                let MatrixScaleSupport::BlockScaled {
                    group_elems,
                    scale_vec_factor,
                    scale_format,
                } = spec.scale_support
                else {
                    return None;
                };
                match (
                    spec.k,
                    spec.a,
                    spec.b,
                    spec.acc,
                    group_elems,
                    scale_vec_factor,
                    scale_format,
                ) {
                    (
                        32,
                        MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                        MatrixElem::MxFp8 | MatrixElem::F8E4M3 | MatrixElem::F8E5M2,
                        MatrixElem::F32,
                        32,
                        1,
                        MatrixScaleFormat::Ue8m0,
                    )
                    | (
                        64,
                        MatrixElem::MxFp4,
                        MatrixElem::MxFp4,
                        MatrixElem::F32,
                        32,
                        2,
                        MatrixScaleFormat::Ue8m0,
                    )
                    | (
                        64,
                        MatrixElem::NvFp4,
                        MatrixElem::NvFp4,
                        MatrixElem::F32,
                        16,
                        4,
                        MatrixScaleFormat::Ue4m3,
                    ) => Some(PtxInstReq::TCGEN05_SM100A),
                    _ => None,
                }
            }
        }
        _ => None,
    }
}

pub fn validate_matrix_atom(
    target: PtxTarget,
    spec: &MatrixAtomSpec,
) -> Result<PtxInstReq, String> {
    target.matrix_support.require(spec, 32)?;
    if spec.saturating_accumulation
        && (spec.scope == MatrixAtomScope::Subgroup || spec.acc != MatrixElem::S32)
    {
        return Err(format!("unsupported PTX saturating matrix atom {spec:?}"));
    }
    let Some(req) = matrix_atom_isa_req(spec) else {
        return Err(format!(
            "unsupported PTX MatrixAtomSpec {:?} on {}",
            spec,
            target.target_str(false)
        ));
    };
    if !req.is_supported_on(target) {
        return Err(format!(
            "PTX MatrixAtomSpec {:?} requires {} / ptx {}.{}, unsupported on {} (driver_max_ptx={}.{})",
            spec,
            req.arch,
            req.min_ptx.0,
            req.min_ptx.1,
            target.target_str(false),
            target.driver_max_ptx.0,
            target.driver_max_ptx.1,
        ));
    }
    Ok(req)
}

/// Validate PTX ISA 8.7+ block-scaled MMA scale selectors.
///
/// **PTX Operand Order Contract:** The PTX tuple is ALWAYS **`{byte_id, thread_id}`**
/// (`selector[0] = byte_id`, `selector[1] = thread_id`), NOT `{tid, byte_id}`:
/// - `scale_vec::4X` (`NvFp4Vec4xUe4m3`): `a_selector` in `{0} × {0..=1}`,
///   `b_selector` in `{0} × {0..=3}`.
/// - `scale_vec::2X` (`MxVec2xUe8m0`): `a_selector` in `{0, 2} × {0..=1}`,
///   `b_selector` in `{0, 2} × {0..=3}`.
pub(super) fn validate_block_scale_selectors(
    mode: ScaleVecMode,
    a_selector: [u8; 2],
    b_selector: [u8; 2],
) -> Result<(), String> {
    let [byte_id_a, tid_a] = a_selector;
    let [byte_id_b, tid_b] = b_selector;
    match mode {
        ScaleVecMode::NvFp4Vec4xUe4m3 => {
            if byte_id_a != 0 || tid_a > 1 {
                return Err(format!(
                    "PTX scale_vec::4X a_selector {{byte_id, tid}} must be in {{0}} x {{0..=1}}, got {{{byte_id_a}, {tid_a}}}"
                ));
            }
            if byte_id_b != 0 || tid_b > 3 {
                return Err(format!(
                    "PTX scale_vec::4X b_selector {{byte_id, tid}} must be in {{0}} x {{0..=3}}, got {{{byte_id_b}, {tid_b}}}"
                ));
            }
        }
        ScaleVecMode::MxVec2xUe8m0 => {
            if (byte_id_a != 0 && byte_id_a != 2) || tid_a > 1 {
                return Err(format!(
                    "PTX scale_vec::2X a_selector {{byte_id, tid}} must be in {{0, 2}} x {{0..=1}}, got {{{byte_id_a}, {tid_a}}}"
                ));
            }
            if (byte_id_b != 0 && byte_id_b != 2) || tid_b > 3 {
                return Err(format!(
                    "PTX scale_vec::2X b_selector {{byte_id, tid}} must be in {{0, 2}} x {{0..=3}}, got {{{byte_id_b}, {tid_b}}}"
                ));
            }
        }
        ScaleVecMode::MxVec1xUe8m0 => {
            if byte_id_a > 3 || tid_a > 1 {
                return Err(format!(
                    "PTX scale_vec::1X a_selector {{byte_id, tid}} must be in {{0..=3}} x {{0..=1}}, got {{{byte_id_a}, {tid_a}}}"
                ));
            }
            if byte_id_b > 3 || tid_b > 3 {
                return Err(format!(
                    "PTX scale_vec::1X b_selector {{byte_id, tid}} must be in {{0..=3}} x {{0..=3}}, got {{{byte_id_b}, {tid_b}}}"
                ));
            }
        }
    }
    Ok(())
}

impl<'d> PtxEmitter<'d> {
    /// Packed unsigned bytes use an unsigned addend and result.
    pub fn udot_4x8_packed(&self, a: PtxU32, b: PtxU32, acc: PtxU32) -> Result<PtxU32, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::DP4A, "dp4a")?;
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
            ValueKey::new(RegClass::U32, acc.0),
        ]);
        let dst = s.fresh_u32(u);
        s.emit(&format!("dp4a.u32.u32 {dst}, {a}, {b}, {acc};"));
        Ok(dst)
    }

    /// Signed first operand, unsigned second operand, signed accumulation.
    pub fn sudot_4x8_packed(&self, a: PtxU32, b: PtxU32, acc: PtxS32) -> Result<PtxS32, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::DP4A, "dp4a")?;
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, a.0),
            ValueKey::new(RegClass::U32, b.0),
            ValueKey::new(RegClass::S32, acc.0),
        ]);
        let dst = s.fresh_s32(u);
        s.emit(&format!("dp4a.s32.u32 {dst}, {a}, {b}, {acc};"));
        Ok(dst)
    }

    /// True iff `spec` is a supported hardware matrix atom on this emitter's [`PtxTarget`].
    pub fn supports_matrix_atom(&self, spec: &MatrixAtomSpec) -> bool {
        validate_matrix_atom(self.state.borrow().target, spec).is_ok()
    }

    pub(super) fn supports_matrix_family(&self, family: PtxInstReq) -> bool {
        let target = self.target();
        match target.matrix_support {
            crate::MatrixSupport::Dialect => family.is_supported_on(target),
            crate::MatrixSupport::Device(caps) => caps.matrix_atoms.iter().any(|atom| {
                matrix_atom_isa_req(atom) == Some(family)
                    && validate_matrix_atom(target, atom).is_ok()
            }),
        }
    }
}
