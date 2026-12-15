//! Kernel construction, ABI validation and final source assembly.

use super::mma::{NaxTensorExtents, msl_elem_type};
use super::*;
use std::fmt::Write as _;

/// Emitted Metal Shading Language module paired with runtime compilation
/// requirements (dialect version floor and `MTLMathModeSafe` flag).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MslModule {
    pub barrier_sites: crate::BarrierSites,
    pub matrix_sites: crate::MatrixSites,
    /// Complete MSL source text.
    pub msl: String,
    /// Minimum MSL dialect version required by the emitted kernel.
    pub required_version: MslVersion,
    /// Set to `true` when `exact_math` is enabled (`AdmitContract::Exact`),
    /// instructing the Metal runtime to compile with `MTLMathModeSafe`
    /// (`fastMathEnabled = NO`).
    pub require_safe_math: bool,
}

impl<'d> MslEmitter<'d> {
    pub fn new(version: MslVersion, kernel_name: impl Into<String>, abi: DirectLaunchAbi) -> Self {
        Self {
            matrix_support: crate::MatrixSupport::Dialect,
            word_functions: RefCell::new(WordFunctions::new()),
            state: RefCell::new(MslState::new(version, kernel_name.into(), abi)),
        }
    }

    /// Construct an [`MslEmitter`] directly from a single-owner [`DeviceSpec`],
    /// deriving [`MslVersion`] via [`MslVersion::from_device_spec`].
    pub fn from_device_spec(
        spec: &'d DeviceSpec,
        kernel_name: impl Into<String>,
        abi: DirectLaunchAbi,
    ) -> Result<Self, String> {
        let version = MslVersion::from_device_spec(spec)?;
        Ok(Self {
            matrix_support: crate::MatrixSupport::Device(spec.capabilities()),
            ..Self::new(version, kernel_name, abi)
        })
    }

    pub fn version(&self) -> MslVersion {
        self.state.borrow().version
    }

    pub fn abi(&self) -> DirectLaunchAbi {
        self.state.borrow().abi
    }
    /// Total threadgroup shared-memory bytes allocated in `smem_arena`.
    pub fn smem_total_bytes(&self) -> u32 {
        self.state.borrow().smem_total_bytes
    }
    /// Assemble the complete Metal Shading Language module along with runtime
    /// compilation metadata (`required_version`, `require_safe_math`), failing
    /// closed when Apple Silicon hardware ABI ceilings are exceeded.
    pub fn try_finish_module(&self) -> Result<MslModule, String> {
        let s = self.state.borrow();
        s.verifier.finish()?;
        if let Some(meta) = s.meta {
            if meta.block_threads > 1024 {
                return Err(format!(
                    "Metal kernel `{}` block_threads ({}) exceeds Apple Silicon 1024-thread ceiling",
                    s.kernel_name, meta.block_threads
                ));
            }
        }
        for decl in &s.nax_descs {
            s.check_nax_geometry(&decl.spec)?;
        }
        if s.smem_total_bytes > METAL_MAX_THREADGROUP_MEMORY_BYTES {
            return Err(format!(
                "Metal kernel `{}` threadgroup memory {}B exceeds Apple Silicon {}B (32 KiB) ceiling, planned {:?}B, allocations (name, offset, bytes) {:?}",
                s.kernel_name,
                s.smem_total_bytes,
                METAL_MAX_THREADGROUP_MEMORY_BYTES,
                s.meta.as_ref().map(|meta| meta.max_smem_bytes),
                s.shared_decls,
            ));
        }
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = s.abi;
        let total_buffer_slots = buffer_count
            .checked_add(usize::from(word_count > 0))
            .ok_or_else(|| {
                format!(
                    "Metal kernel `{}` buffer slot count overflowed",
                    s.kernel_name
                )
            })?;
        if total_buffer_slots > METAL_MAX_BUFFER_SLOTS {
            return Err(format!(
                "Metal kernel `{}` requires {total_buffer_slots} [[buffer(...)]] slots, exceeding Apple Silicon {METAL_MAX_BUFFER_SLOTS}-slot ABI ceiling",
                s.kernel_name
            ));
        }
        let word_bytes = word_count
            .checked_mul(8)
            .ok_or_else(|| format!("Metal kernel `{}` word byte size overflowed", s.kernel_name))?;
        if word_bytes > METAL_MAX_WORD_BYTES {
            return Err(format!(
                "Metal kernel `{}` requires {word_bytes}B of seismic_words ({word_count} x 8B), exceeding Metal's {METAL_MAX_WORD_BYTES}B (4 KiB) setBytes limit",
                s.kernel_name
            ));
        }

        // Escape analysis for nested (`indent > 1`) SSA and pointer declarations:
        // only hoist variables that are referenced outside their defining lexical
        // block. Non-escaping temporaries remain lexically scoped (`const T x = ...`)
        // inside loops/branches so AIR->AGX can recycle registers cleanly without
        // paying the Apple7-Apple10 register-union-tax.
        let mut next_block_id: usize = 1;
        let mut scope_stack: Vec<usize> = vec![0];
        let mut prev_indent: usize = 1;
        let mut stmt_scopes: Vec<Vec<usize>> = Vec::with_capacity(s.body_stmts.len());
        let mut nested_defs: HashMap<String, usize> = HashMap::new();
        for stmt in &s.body_stmts {
            let ind = match stmt {
                BodyStmt::Raw { indent, .. }
                | BodyStmt::SsaDecl { indent, .. }
                | BodyStmt::PtrDecl { indent, .. } => *indent,
            };
            if ind > prev_indent {
                for _ in 0..(ind - prev_indent) {
                    scope_stack.push(next_block_id);
                    next_block_id += 1;
                }
            } else if ind < prev_indent {
                let pops = (prev_indent - ind).min(scope_stack.len().saturating_sub(1));
                for _ in 0..pops {
                    scope_stack.pop();
                }
            }
            prev_indent = ind;
            let cur_block = *scope_stack.last().expect("root block");
            if ind > 1 {
                match stmt {
                    BodyStmt::SsaDecl { name, .. } => {
                        nested_defs.insert(name.clone(), cur_block);
                    }
                    BodyStmt::PtrDecl { id, .. } => {
                        nested_defs.insert(format!("ptr_{id}"), cur_block);
                    }
                    BodyStmt::Raw { .. } => {}
                }
            }
            stmt_scopes.push(scope_stack.clone());
        }
        let mut escaped: HashSet<String> = HashSet::new();
        if !nested_defs.is_empty() {
            for (stmt, scopes) in s.body_stmts.iter().zip(stmt_scopes.iter()) {
                let rhs = match stmt {
                    BodyStmt::Raw { line, .. } => line.as_str(),
                    BodyStmt::SsaDecl { expr, .. } => expr.as_str(),
                    BodyStmt::PtrDecl { expr, .. } => expr.as_str(),
                };
                for_each_ident(rhs, |ident| {
                    if let Some(&def_block) = nested_defs.get(ident) {
                        if !scopes.contains(&def_block) {
                            escaped.insert(ident.to_string());
                        }
                    }
                });
            }
        }

        let mut out = String::with_capacity(s.prolog.len() + s.body_stmts.len() * 48 + 1024);

        let _ = writeln!(
            out,
            "// Seismic Metal floor emitter ({})",
            s.version.version_str()
        );
        let _ = writeln!(out, "#include <metal_stdlib>");
        let _ = writeln!(out, "#include <metal_simdgroup_matrix>");
        let _ = writeln!(out, "#include <metal_atomic>");
        if s.uses_nax_headers || s.version == MslVersion::Metal4_0 {
            let _ = writeln!(out, "#include <metal_tensor>");
            let _ = writeln!(
                out,
                "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>"
            );
        }
        if s.uses_metal_internals {
            let _ = writeln!(out, "#pragma METAL internals : enable");
        }
        let _ = writeln!(out, "using namespace metal;\n");
        for (_, source) in self.word_functions.borrow().definitions() {
            out.push_str(source);
        }
        if s.uses_e2m1_f32_lut {
            let _ = writeln!(
                out,
                "constant float seismic_e2m1_f32_lut[16] = {{ 0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f, -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f }};\n"
            );
        }
        if s.uses_e2m1_f16_lut {
            let _ = writeln!(
                out,
                "constant half seismic_e2m1_f16_lut[16] = {{ 0.0h, 0.5h, 1.0h, 1.5h, 2.0h, 3.0h, 4.0h, 6.0h, -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h }};\n"
            );
        }
        for (name, values) in &s.const_u32_tables {
            let _ = write!(out, "constant uint32_t {name}[{}] = {{", values.len());
            for (i, &v) in values.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                let _ = write!(out, "0x{v:08X}u");
            }
            let _ = writeln!(out, "}};\n");
        }

        if let Some(meta) = s.meta {
            if meta.block_threads > 0 {
                let _ = writeln!(
                    out,
                    "[[max_total_threads_per_threadgroup({})]]",
                    meta.block_threads
                );
            }
        }

        let _ = writeln!(out, "kernel void {}(", s.kernel_name);

        let mut arg_lines: Vec<String> = Vec::new();
        for ord in 0..buffer_count {
            let qual = s.buf_ptr_qual(ord);
            arg_lines.push(format!("    {qual} buf_{ord} [[buffer({ord})]]"));
        }
        if word_count > 0 {
            arg_lines.push(format!(
                "    constant const ulong* seismic_words [[buffer({buffer_count})]]"
            ));
        }
        if s.uses_tid_x {
            arg_lines.push("    uint tid_x [[thread_index_in_threadgroup]]".to_string());
        }
        if s.uses_ctaid {
            arg_lines.push("    uint3 tgid [[threadgroup_position_in_grid]]".to_string());
        }
        if s.uses_simd_lane {
            arg_lines.push("    uint simd_lane [[thread_index_in_simdgroup]]".to_string());
        }
        if s.uses_simdgroup_id {
            arg_lines.push("    uint simd_id [[simdgroup_index_in_threadgroup]]".to_string());
        }

        for (i, line) in arg_lines.iter().enumerate() {
            let comma = if i + 1 < arg_lines.len() { "," } else { "" };
            let _ = writeln!(out, "{line}{comma}");
        }
        let _ = writeln!(out, ") {{");

        if s.smem_total_bytes > 0 {
            for (name, off, bytes) in &s.shared_decls {
                let _ = writeln!(
                    out,
                    "    // shared \"{name}\": offset={off}B, size={bytes}B"
                );
            }
            let _ = writeln!(
                out,
                "    alignas({}) threadgroup uint8_t smem_arena[{}];",
                s.max_smem_align, s.smem_total_bytes
            );
        }

        for decl in &s.nax_descs {
            let a_ty = msl_elem_type(decl.spec.a).expect("validated NAX A elem");
            let b_ty = msl_elem_type(decl.spec.b).expect("validated NAX B elem");
            let (m, n, k) = (decl.spec.m, decl.spec.n, decl.spec.k);
            let a_space = decl.a_space.msl_str();
            let b_space = decl.b_space.msl_str();
            let id = decl.id;
            match decl.a_extents {
                NaxTensorExtents::Dynamic => {
                    let _ = writeln!(
                        out,
                        "    using nax_ta_ext_{id} = metal::dextents<int32_t, 2>;"
                    );
                }
                NaxTensorExtents::Static { d0, d1 } => {
                    let _ = writeln!(
                        out,
                        "    using nax_ta_ext_{id} = metal::extents<int32_t, {d0}, {d1}>;"
                    );
                }
            }
            match decl.b_extents {
                NaxTensorExtents::Dynamic => {
                    let _ = writeln!(
                        out,
                        "    using nax_tb_ext_{id} = metal::dextents<int32_t, 2>;"
                    );
                }
                NaxTensorExtents::Static { d0, d1 } => {
                    let _ = writeln!(
                        out,
                        "    using nax_tb_ext_{id} = metal::extents<int32_t, {d0}, {d1}>;"
                    );
                }
            }
            let _ = writeln!(
                out,
                "    using nax_ta_t_{id} = metal::tensor<{a_space} {a_ty}, nax_ta_ext_{id}, metal::tensor_inline>;"
            );
            let _ = writeln!(
                out,
                "    using nax_tb_t_{id} = metal::tensor<{b_space} {b_ty}, nax_tb_ext_{id}, metal::tensor_inline>;"
            );
            let _ = writeln!(
                out,
                "    constexpr auto nax_desc_{id} = mpp::tensor_ops::matmul2d_descriptor({m}, {n}, {k}, {}, {}, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);",
                decl.a_trans, decl.b_trans
            );
            let scope = match decl.spec.scope {
                MatrixAtomScope::Subgroup => "metal::execution_simdgroup".to_owned(),
                MatrixAtomScope::Threadgroup { simdgroups } => {
                    format!("metal::execution_simdgroups<{simdgroups}>")
                }
                _ => unreachable!("validated NAX descriptor"),
            };
            let _ = writeln!(out, "    mpp::tensor_ops::matmul2d<nax_desc_{id}, {scope}> nax_op_{id};");
        }
        if !escaped.is_empty() {
            for stmt in &s.body_stmts {
                if let BodyStmt::PtrDecl {
                    indent,
                    id,
                    buf_ordinal,
                    ..
                } = stmt
                {
                    if *indent > 1 && escaped.contains(&format!("ptr_{id}")) {
                        let qual = s.buf_ptr_qual(*buf_ordinal);
                        let _ = writeln!(out, "    {qual} ptr_{id} = nullptr;");
                    }
                }
            }
        }
        if !s.prolog.is_empty() {
            out.push_str(&s.prolog);
        }
        if !escaped.is_empty() {
            for stmt in &s.body_stmts {
                if let BodyStmt::SsaDecl {
                    indent,
                    ty,
                    zero,
                    name,
                    ..
                } = stmt
                {
                    if *indent > 1 && escaped.contains(name) {
                        let _ = writeln!(out, "    {ty} {name} = {zero};");
                    }
                }
            }
        }
        s.write_body(&mut out, &escaped);
        let _ = writeln!(out, "}}");
        Ok(MslModule {
            barrier_sites: s.verifier.barrier_sites,
            matrix_sites: s.verifier.matrix_sites.clone(),
            msl: out,
            required_version: s.required_version,
            require_safe_math: s.exact_math,
        })
    }

    /// Assemble the complete Metal Shading Language source module, failing closed
    /// when Apple Silicon threadgroup-memory (`32 KiB`) or `[[buffer(...)]]`
    /// slot (`31`) hardware ABI ceilings are exceeded.
    pub fn try_finish(&self) -> Result<String, String> {
        self.try_finish_module().map(|m| m.msl)
    }

    /// Assemble the complete [`MslModule`], panicking on emission/ABI errors.
    pub fn finish_module(&self) -> MslModule {
        self.try_finish_module()
            .unwrap_or_else(|e| panic!("MslEmitter::finish_module failed: {e}"))
    }

    /// Assemble the complete Metal Shading Language source module, panicking if
    /// Apple Silicon threadgroup-memory or `[[buffer(...)]]` ABI ceilings are exceeded.
    pub fn finish(&self) -> String {
        self.try_finish()
            .unwrap_or_else(|e| panic!("MslEmitter::finish failed: {e}"))
    }
}

fn for_each_ident(s: &str, mut f: impl FnMut(&str)) {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            f(&s[start..i]);
        } else {
            i += 1;
        }
    }
}
