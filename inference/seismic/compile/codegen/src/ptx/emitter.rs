use super::occupancy::cap_min_ctas_per_sm_for_regs;
use super::*;
use std::fmt::Write as _;

impl<'d> PtxEmitter<'d> {
    pub fn new(
        target: impl Into<PtxTarget<'d>>,
        kernel_name: impl Into<String>,
        abi: DirectLaunchAbi,
    ) -> Self {
        Self {
            state: RefCell::new(PtxState::new(
                target.into(),
                kernel_name.into(),
                PtxAbi::Direct(abi),
            )),
        }
    }

    /// An ordered CUDA argument list without the packed runtime word block.
    /// Buffer and scalar indices are independent of their launch positions.
    pub fn with_params(
        target: PtxTarget<'d>,
        kernel_name: impl Into<String>,
        params: Vec<PtxParam>,
    ) -> Result<Self, String> {
        let name = kernel_name.into();
        if name.is_empty()
            || !name.bytes().enumerate().all(|(i, c)| {
                c.is_ascii_alphabetic() || c == b'_' || (i != 0 && c.is_ascii_digit())
            })
        {
            return Err(format!("invalid PTX entry name `{name}`"));
        }
        let mut ids = HashSet::new();
        for &param in &params {
            let key = match param {
                PtxParam::Buf(n) => (true, n),
                PtxParam::U32(n) | PtxParam::U64(n) => (false, n),
                _ => return Err(format!("runtime-only parameter {param:?} on `{name}`")),
            };
            if !ids.insert(key) {
                return Err(format!("duplicate parameter {param:?} on `{name}`"));
            }
        }
        let mut state = PtxState::new(target, name, PtxAbi::Explicit(params));
        if target.sm_code() == 80 {
            state.min_ptx_version = state.min_ptx_version.max((7, 5));
        }
        Ok(Self {
            state: RefCell::new(state),
        })
    }

    pub fn target(&self) -> PtxTarget<'d> {
        self.state.borrow().target
    }

    pub fn arch(&self) -> PtxArch {
        if self.state.borrow().target.is_blackwell_or_newer() {
            PtxArch::Sm120
        } else {
            PtxArch::Sm86
        }
    }

    pub fn abi(&self) -> DirectLaunchAbi {
        match &self.state.borrow().abi {
            PtxAbi::Direct(abi) => *abi,
            PtxAbi::Explicit(_) => panic!("explicit CUDA kernels use signature()"),
        }
    }

    /// Return the exact typed [`PtxSignature`] for the kernel currently built in
    /// this emitter without text formatting or parsing.
    pub fn signature(&self) -> PtxSignature {
        let s = self.state.borrow();
        let (_, total_smem, _) = s.dynamic_smem_layout();
        let dynamic_smem_bytes = if total_smem > 49_152 { total_smem } else { 0 };
        s.build_signature(dynamic_smem_bytes)
    }

    /// Assemble the complete PTX module text paired with its exact typed
    /// [`PtxSignature`] derived directly from emitter-side state (zero post-hoc
    /// string patching or text parsing).
    ///
    /// Fails closed if the kernel's aligned `.param` space exceeds the target's
    /// `max_param_bytes` limit (derived from `DeviceSpec::limits()`, defaulting
    /// to `CUDA_MAX_PARAM_BYTES`).
    pub fn try_finish_module(&self) -> Result<PtxModule, String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        let (dyn_offsets, total_smem, max_align) = s.dynamic_smem_layout();
        let max_smem = s.target.try_max_smem_bytes().ok_or_else(|| {
            format!(
                "CUDA kernel `{}` target {} has no known shared-memory limit; supply via DeviceSpec",
                s.kernel_name,
                s.target.target_str(false),
            )
        })?;
        if total_smem > max_smem {
            return Err(format!(
                "CUDA kernel `{}` shared memory ({total_smem} bytes) exceeds {} limit ({max_smem} bytes)",
                s.kernel_name,
                s.target.target_str(false),
            ));
        }
        if s.min_ptx_version > s.target.driver_max_ptx {
            return Err(format!(
                "CUDA kernel `{}` requires PTX {}.{}, exceeding driver_max_ptx {}.{}",
                s.kernel_name,
                s.min_ptx_version.0,
                s.min_ptx_version.1,
                s.target.driver_max_ptx.0,
                s.target.driver_max_ptx.1,
            ));
        }
        let use_dynamic_smem = total_smem > 49_152;
        let dynamic_smem_bytes = if use_dynamic_smem { total_smem } else { 0 };

        if matches!(s.abi, PtxAbi::Explicit(_)) && !s.tma_ordinals.is_empty() {
            return Err("tensor maps require the direct launch ABI".into());
        }
        let signature = s.build_signature(dynamic_smem_bytes);
        let max_param_bytes = s.target.max_param_bytes();
        let total_param_bytes = signature.total_param_bytes();
        if total_param_bytes > max_param_bytes {
            return Err(format!(
                "CUDA kernel `{}` parameter space size ({total_param_bytes} bytes across {} params) exceeds {max_param_bytes}-byte limit",
                signature.entry_name,
                signature.params.len(),
            ));
        }

        let explicit_pdl = s.pdl_phase != PdlPhase::Disabled;
        let policy_pdl = PtxInstReq::PDL_SM90.is_supported_on(s.target)
            && s.meta.is_some_and(|m| m.pdl_policy.should_emit());
        let emit_pdl = policy_pdl || explicit_pdl;

        let mut min_ptx_version = s.min_ptx_version;
        if emit_pdl && PtxInstReq::PDL_SM90.min_ptx > min_ptx_version {
            min_ptx_version = PtxInstReq::PDL_SM90.min_ptx;
        }

        let mut out = String::with_capacity(s.prolog.len() + s.body.len() + 1024);
        let (ver_maj, ver_min) = min_ptx_version;
        let _ = writeln!(out, ".version {ver_maj}.{ver_min}");
        let _ = writeln!(
            out,
            ".target {}",
            s.target.target_str(s.requires_arch_suffix)
        );
        let _ = writeln!(out, ".address_size 64\n");

        let standalone_entry_start =
            (!use_dynamic_smem && !emit_pdl && s.const_u32_tables.is_empty()).then_some(out.len());

        // CUDA caps static `.shared` allocations at 48 KiB (49,152 B). When total
        // shared allocations exceed 48 KiB, promote all allocations into a single
        // `.extern .shared` dynamic SMEM arena so SM120's 99 KiB SMEM is usable
        // via `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES`.
        if use_dynamic_smem {
            let _ = writeln!(
                out,
                ".extern .shared .align {max_align} .b8 __seismic_dyn_smem[];\n"
            );
        }

        // Export module-level PDL opt-in symbol once per PTX module so
        // `DirectModule::load` enables `CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC`.
        if emit_pdl {
            let _ = writeln!(
                out,
                ".visible .global .align 4 .u32 seismic_programmatic_dependency = 1;\n"
            );
        }

        for (name, values) in &s.const_u32_tables {
            let _ = write!(out, ".const .align 4 .b32 {name}[{}] = {{", values.len());
            for (i, &v) in values.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "0x{v:08x}");
            }
            let _ = writeln!(out, "}};\n");
        }

        let _ = writeln!(out, ".visible .entry {}(", signature.entry_name);
        for (idx, param) in signature.params.iter().enumerate() {
            let comma = if idx + 1 < signature.params.len() {
                ","
            } else {
                ""
            };
            match *param {
                PtxParam::Buf(ord) => {
                    let _ = writeln!(out, "    .param .u64 buf_{ord}{comma}");
                }
                PtxParam::U32(ord) => {
                    let _ = writeln!(out, "    .param .u32 arg_{ord}{comma}");
                }
                PtxParam::U64(ord) => {
                    let _ = writeln!(out, "    .param .u64 arg_{ord}{comma}");
                }
                PtxParam::TensorMap(ord) => {
                    let _ = writeln!(out, "    .param .align 64 .b8 tma_desc_{ord}[128]{comma}");
                }
                PtxParam::RuntimeWords { bytes } => {
                    let _ = writeln!(out, "    .param .align 8 .b8 seismic_words[{bytes}]{comma}");
                }
                PtxParam::RuntimeScalarResults => {
                    let _ = writeln!(out, "    .param .u64 seismic_scalar_results{comma}");
                }
            }
        }
        let _ = writeln!(out, ")");

        if let Some(meta) = s.meta {
            if meta.block_threads > 0 {
                if s.uses_setmaxnreg {
                    let _ = writeln!(out, ".reqntid {}, 1, 1", meta.block_threads);
                } else {
                    let _ = writeln!(out, ".maxntid {}, 1, 1", meta.block_threads);
                }
            }
            if meta.min_ctas_per_sm > 0 {
                if s.target.try_max_ctas_per_sm().is_none()
                    || s.target.try_max_warps_per_sm().is_none()
                {
                    return Err(format!(
                        "CUDA kernel `{}` target {} has no known residency limits; supply via DeviceSpec",
                        s.kernel_name,
                        s.target.target_str(false),
                    ));
                }
                let effective_min_ctas = cap_min_ctas_per_sm_for_regs(
                    s.target,
                    &s.body,
                    meta.block_threads,
                    meta.min_ctas_per_sm,
                    meta.required_min_ctas_per_sm,
                );
                let _ = writeln!(out, ".minnctapersm {effective_min_ctas}");
            }
        }
        let _ = writeln!(out, "{{");

        if s.u16_cnt > 0 {
            let _ = writeln!(out, "    .reg .b16 %rh<{}>;", s.u16_cnt);
        }
        if s.u32_cnt > 0 {
            let _ = writeln!(out, "    .reg .b32 %r<{}>;", s.u32_cnt);
        }
        if s.s32_cnt > 0 {
            let _ = writeln!(out, "    .reg .s32 %rs<{}>;", s.s32_cnt);
        }
        if s.u64_cnt > 0 {
            let _ = writeln!(out, "    .reg .u64 %rd<{}>;", s.u64_cnt);
        }
        if s.f32_cnt > 0 {
            let _ = writeln!(out, "    .reg .f32 %f<{}>;", s.f32_cnt);
        }
        if s.f16x2_cnt > 0 {
            let _ = writeln!(out, "    .reg .b32 %h2_<{}>;", s.f16x2_cnt);
        }
        if s.bf16x2_cnt > 0 {
            let _ = writeln!(out, "    .reg .b32 %bf2_<{}>;", s.bf16x2_cnt);
        }
        if s.pred_cnt > 0 {
            let _ = writeln!(out, "    .reg .pred %p<{}>;", s.pred_cnt);
        }
        if s.b8_cnt > 0 {
            let _ = writeln!(out, "    .reg .b8 %rb<{}>;", s.b8_cnt);
        }
        if !use_dynamic_smem {
            for (name, align, bytes, _) in &s.shared_decls {
                let _ = writeln!(out, "    .shared .align {align} .b8 {name}[{bytes}];");
            }
        }
        out.push('\n');
        if policy_pdl && !explicit_pdl && !s.explicit_pdl_wait_emitted {
            let _ = writeln!(out, "    griddepcontrol.wait;");
        }
        if use_dynamic_smem {
            let mut prolog = s.prolog.clone();
            for ((name, _, _, dst_reg), &off) in s.shared_decls.iter().zip(dyn_offsets.iter()) {
                let needle = format!("mov.u32 %r{dst_reg}, {name};");
                let replacement = if off == 0 {
                    format!("mov.u32 %r{dst_reg}, __seismic_dyn_smem;")
                } else {
                    format!(
                        "mov.u32 %r{dst_reg}, __seismic_dyn_smem;\n    add.u32 %r{dst_reg}, %r{dst_reg}, {off};"
                    )
                };
                prolog = prolog.replacen(&needle, &replacement, 1);
            }
            out.push_str(&prolog);
        } else {
            out.push_str(&s.prolog);
        }
        out.push_str(&s.body);
        if policy_pdl && !explicit_pdl && !s.explicit_pdl_launch_emitted {
            let _ = writeln!(out, "    griddepcontrol.launch_dependents;");
        }
        let _ = writeln!(out, "    ret;");
        let _ = writeln!(out, "}}");
        Ok(PtxModule {
            barrier_sites: s.verifier.barrier_sites,
            matrix_sites: s.verifier.matrix_sites.clone(),
            ptx: out,
            standalone_entry_start,
            signature,
            disable_fmad: s.exact_math,
        })
    }

    /// Assemble the complete PTX module text, returning `Err` if architectural
    /// limits (such as the 4 KiB `.param` space cap) are exceeded.
    pub fn try_finish(&self) -> Result<String, String> {
        self.try_finish_module().map(|m| m.ptx)
    }

    /// Assemble the complete PTX module text paired with its exact typed
    /// [`PtxSignature`]. Panics on architectural invariant violations; use
    /// [`Self::try_finish_module`] to handle them as `Err`.
    pub fn finish_module(&self) -> PtxModule {
        self.try_finish_module()
            .unwrap_or_else(|e| panic!("PtxEmitter::finish_module invariant violation: {e}"))
    }

    /// Assemble the complete PTX module text with exact `.version` and `.target`
    /// derived directly from emitter-side ISA tracking (zero post-hoc string patching).
    pub fn finish(&self) -> String {
        self.finish_module().ptx
    }
}
