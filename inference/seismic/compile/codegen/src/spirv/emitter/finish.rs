//! Finalize declarations, entry points and pipeline metadata from the emitted instructions.

use super::*;
use seismic_lang::device::SubgroupStageMode;

/// Complete emitted Vulkan SPIR-V 1.6 module + pipeline metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpirvModule {
    pub barrier_sites: crate::BarrierSites,
    pub matrix_sites: crate::MatrixSites,
    /// Valid SPIR-V 1.6 binary word stream.
    pub words: Vec<u32>,
    /// Compute shader entry point name.
    pub entry_point: String,
    /// Workgroup `LocalSize` `[x, y, z]`.
    pub local_size: [u32; 3],
    /// Width and participation contract for this shader.
    pub subgroup_mode: SubgroupStageMode,
    /// Total Push Constant block size in bytes (always 16 for `[arguments_addr, tables_addr]`).
    pub push_constant_bytes: u32,
    /// Total `Workgroup` shared memory allocated in bytes.
    pub smem_bytes: u32,
    /// Uniform direct-launch ABI used by this module's indirect BDA argument block.
    pub abi: DirectLaunchAbi,
    /// Whether this module executes any subgroup operation (shuffles, cooperative
    /// matrix, or subgroup-scoped barriers), recorded directly during emission so
    /// pipeline creation needs zero post-emit SPIR-V binary re-parsing.
    pub reads_subgroups: bool,
}

impl SpirvModule {
    /// Serialize the word stream into little-endian bytes for `vkCreateShaderModule`
    /// or `spirv-val`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.words.len() * 4);
        for &w in &self.words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }
}

impl<'d> SpirvEmitter<'d> {
    /// Assemble the complete, `spirv-val --target-env vulkan1.3`-clean binary SPIR-V module,
    /// failing closed if required kernel metadata (`KernelMeta.block_threads > 0`) was not set.
    pub fn try_finish(&self) -> Result<SpirvModule, String> {
        let mut s = self.state.borrow_mut();

        // Require explicit LocalSize from KernelMeta (never silently substitute 64).
        let local_x = s
            .meta
            .and_then(|m| (m.block_threads > 0).then_some(m.block_threads))
            .ok_or_else(|| {
                format!(
                    "SPIR-V finish('{}') requires explicit KernelMeta.block_threads > 0 \
                     (cannot silently default LocalSize to 64)",
                    s.kernel_name
                )
            })?;

        // Ensure void type and void function type exist.
        let t_void = s.ty_void();
        let fn_ty_id = s.fresh_id();

        // Prepare fixed 16-byte PushConstant struct `{ uint64_t arguments_addr; uint64_t tables_addr; }`.
        let u64_ty = s.ty_u64();
        let _ = s.ensure_pc_var();
        let pc_field_types = vec![u64_ty, u64_ty];
        let pc_field_offsets = vec![0u32, 8u32];
        let pc_offset = 16u32;
        let pc_ptr_id = s
            .pc_struct_id
            .map(|sid| s.ty_ptr(sc::PUSH_CONSTANT, sid));

        // Prepare Builtin Input pointer types.
        let lid_ptr_id = if s.lid_var_id.is_some() {
            let v3 = s.ty_v3u32();
            Some(s.ty_ptr(sc::INPUT, v3))
        } else {
            None
        };
        let wgid_ptr_id = if s.wgid_var_id.is_some() {
            let v3 = s.ty_v3u32();
            Some(s.ty_ptr(sc::INPUT, v3))
        } else {
            None
        };
        let sg_u32_ptr_id = if s.sgid_var_id.is_some() || s.sglid_var_id.is_some() {
            let u32_ty = s.ty_u32();
            Some(s.ty_ptr(sc::INPUT, u32_ty))
        } else {
            None
        };

        // Prepare Workgroup shared memory array/block types if allocated or referenced.
        let explicit_layout_smem = s.use_explicit_layout_smem();
        if !explicit_layout_smem && s.smem_var_id.is_some() && s.smem_u16_var_id.is_some() {
            return Err(format!(
                "SPIR-V kernel `{}` mixes 16-bit (`st_shared_u16`/`ld_shared_u16`) and 32-bit \
                 Workgroup shared memory accesses without `SpirvCapFlags::WORKGROUP_EXPLICIT_LAYOUT_16BIT`; \
                 non-Block Workgroup arrays do not alias in SPIR-V. Enable `WORKGROUP_EXPLICIT_LAYOUT_16BIT` \
                 or use `st_shared_u16x2` for exclusive paired 32-bit writes.",
                s.kernel_name
            ));
        }
        let smem_used = s.smem_allocated || s.smem_var_id.is_some() || s.smem_u16_var_id.is_some();
        let smem_total_bytes = if smem_used {
            align_up(s.smem_cursor_bytes.max(16), 16)
        } else {
            0
        };
        if smem_total_bytes > s.target.max_smem_bytes {
            return Err(format!(
                "SPIR-V kernel `{}` Workgroup shared memory ({smem_total_bytes} bytes) exceeds target max_smem_bytes ({} bytes)",
                s.kernel_name, s.target.max_smem_bytes
            ));
        }
        if s.function_var_bytes > s.target.max_thread_scratch_bytes {
            return Err(format!(
                "SPIR-V kernel `{}` private Function scratch ({} bytes) exceeds target max_thread_scratch_bytes ({} bytes)",
                s.kernel_name, s.function_var_bytes, s.target.max_thread_scratch_bytes
            ));
        }
        let maximal_reconvergence =
            s.enable_maximal_reconvergence && s.fn_scope.collective_after_branch;
        // Aligned full subgroups are implicit in SPIR-V 1.6. Select it
        // when the legacy stage flag is unavailable.
        if s.reads_subgroups && s.target.max_spirv_version >= (1, 6)
            && matches!(s.target.matrix_support, crate::MatrixSupport::Device(c)
                if !c.subgroup.supports_require_full_subgroups())
        {
            s.require_spirv_version((1, 6), "implicit_full_subgroups");
        }
        if maximal_reconvergence {
            s.require_spirv_version((1, 6), "vulkan1.3_feature");
        }
        s.fn_scope.verifier.finish()?;
        // Every module uses PhysicalStorageBuffer64 and a u64 push-constant
        // address pair, even when the kernel itself has no buffer accesses.
        if !s.target.caps.contains(SpirvCapFlags::BDA.union(SpirvCapFlags::INT64)) {
            return Err("Vulkan direct launch requires BDA and Int64".into());
        }
        let spirv_version_word = if s.required_spirv_version <= (1, 5) {
            SPIRV_VERSION_1_5
        } else {
            SPIRV_VERSION_1_6
        };
        let (smem_arr_ty, smem_arr_len_const, smem_struct_ty, smem_ptr_ty) =
            if s.smem_var_id.is_some() {
                let words = (smem_total_bytes / 4).max(4);
                let len_c = s.get_const_u32(words);
                let _ = s.ty_u32();
                let arr_ty = s.fresh_id();
                if explicit_layout_smem {
                    let struct_ty = s.fresh_id();
                    let ptr_ty = s.ty_ptr(sc::WORKGROUP, struct_ty);
                    (Some(arr_ty), Some(len_c), Some(struct_ty), Some(ptr_ty))
                } else {
                    let ptr_ty = s.ty_ptr(sc::WORKGROUP, arr_ty);
                    (Some(arr_ty), Some(len_c), None, Some(ptr_ty))
                }
            } else {
                (None, None, None, None)
            };
        let (smem_u16_arr_ty, smem_u16_arr_len_const, smem_u16_struct_ty, smem_u16_ptr_ty) =
            if s.smem_u16_var_id.is_some() {
                let halves = (smem_total_bytes / 2).max(8);
                let len_c = s.get_const_u32(halves);
                let _ = s.ty_u16();
                let arr_ty = s.fresh_id();
                if explicit_layout_smem {
                    let struct_ty = s.fresh_id();
                    let ptr_ty = s.ty_ptr(sc::WORKGROUP, struct_ty);
                    (Some(arr_ty), Some(len_c), Some(struct_ty), Some(ptr_ty))
                } else {
                    let ptr_ty = s.ty_ptr(sc::WORKGROUP, arr_ty);
                    (Some(arr_ty), Some(len_c), None, Some(ptr_ty))
                }
            } else {
                (None, None, None, None)
            };

        let local_size = [local_x, 1, 1];
        let width = s.subgroup_width();
        let needs_width = s.reads_subgroups
            || s.meta.is_some_and(|m| m.required_subgroup_size.is_some())
            || matches!(s.target.matrix_support, crate::MatrixSupport::Device(c)
                if width > 1 && c.subgroup.effective_unpinned_fixed_width() != Some(width));
        let subgroup_mode = if needs_width {
            if let crate::MatrixSupport::Device(caps) = s.target.matrix_support {
                caps.subgroup.launch_pin(Some(width))
                    .map_err(|e| format!("cannot guarantee Vulkan subgroup width {width}: {e}"))?;
                if s.reads_subgroups && (local_x == 0 || !local_x.is_multiple_of(width)
                    || (spirv_version_word < SPIRV_VERSION_1_6
                        && !caps.subgroup.supports_require_full_subgroups()))
                {
                    return Err(format!("cannot guarantee full Vulkan subgroups of width {width} for local X={local_x}"));
                }
            }
            SubgroupStageMode::Pinned { size: width, require_full_subgroups: s.reads_subgroups }
        } else if spirv_version_word >= SPIRV_VERSION_1_6 {
            SubgroupStageMode::Varying { require_full_subgroups: false }
        } else {
            SubgroupStageMode::DeviceDefault
        };

        // ---- Assemble SPIR-V binary word stream in strict logical section order ----
        let bound = s.next_id;
        let mut words =
            Vec::with_capacity(s.fn_scope.entry_prolog.len() + s.fn_scope.body.len() + 256);

        // 0. Header (5 words)
        words.push(SPIRV_MAGIC);
        words.push(spirv_version_word);
        words.push(0); // Generator magic
        words.push(bound);
        words.push(0); // Schema

        // Resolve exact-math float-control modes strictly against per-width
        // witnesses and joint cross-width independence (`FloatControlCapabilities`).
        let (
            fc_szinp_32,
            fc_szinp_16,
            fc_rte_32,
            fc_rte_16,
            fc_denorm_32,
            fc_denorm_16,
        ) = if s.exact_math {
            let fc = s.target.caps.to_float_control_capabilities();
            let uses_f16 = s.t_f16.is_some();
            let szinp_32 = fc.f32.signed_zero_inf_nan_preserve;
            let szinp_16 = uses_f16 && fc.f16.signed_zero_inf_nan_preserve;

            let (rte_32, rte_16) = if uses_f16 {
                if fc.supports_rounding_modes(
                    Some(FloatRoundingMode::Rte),
                    Some(FloatRoundingMode::Rte),
                    None,
                ) {
                    (true, true)
                } else if fc.rounding_mode_independence != FloatControlsIndependence::None {
                    (
                        fc.supports_rounding_modes(None, Some(FloatRoundingMode::Rte), None),
                        fc.supports_rounding_modes(Some(FloatRoundingMode::Rte), None, None),
                    )
                } else {
                    (false, false)
                }
            } else {
                (
                    fc.supports_rounding_modes(None, Some(FloatRoundingMode::Rte), None),
                    false,
                )
            };

            let (denorm_32, denorm_16) = if uses_f16 {
                if fc.supports_denorm_modes(
                    Some(FloatDenormMode::Preserve),
                    Some(FloatDenormMode::Preserve),
                    None,
                ) {
                    (true, true)
                } else if fc.denorm_behavior_independence != FloatControlsIndependence::None {
                    (
                        fc.supports_denorm_modes(None, Some(FloatDenormMode::Preserve), None),
                        fc.supports_denorm_modes(Some(FloatDenormMode::Preserve), None, None),
                    )
                } else {
                    (false, false)
                }
            } else {
                (
                    fc.supports_denorm_modes(None, Some(FloatDenormMode::Preserve), None),
                    false,
                )
            };

            (szinp_32, szinp_16, rte_32, rte_16, denorm_32, denorm_16)
        } else {
            (false, false, false, false, false, false)
        };
        let any_float_controls =
            fc_szinp_32 || fc_szinp_16 || fc_rte_32 || fc_rte_16 || fc_denorm_32 || fc_denorm_16;

        // 1. OpCapability
        let mut capabilities = s.capabilities.clone();
        if fc_denorm_32 || fc_denorm_16 {
            capabilities.insert(cap::DENORM_PRESERVE);
        }
        if fc_szinp_32 || fc_szinp_16 {
            capabilities.insert(cap::SIGNED_ZERO_INF_NAN_PRESERVE);
        }
        if fc_rte_32 || fc_rte_16 {
            capabilities.insert(cap::ROUNDING_MODE_RTE);
        }
        for &c in &capabilities {
            push_inst(&mut words, op::CAPABILITY, &[c]);
        }

        // 2. OpExtension
        let mut extensions = s.extensions.clone();
        if maximal_reconvergence {
            extensions.insert("SPV_KHR_maximal_reconvergence");
        }
        if any_float_controls && s.required_spirv_version <= (1, 5) {
            extensions.insert("SPV_KHR_float_controls");
        }
        for &ext in &extensions {
            push_inst_str(&mut words, op::EXTENSION, &[], ext);
        }

        // 3. OpExtInstImport
        push_inst_str(
            &mut words,
            op::EXT_INST_IMPORT,
            &[s.glsl_ext_id],
            "GLSL.std.450",
        );

        // 4. OpMemoryModel PhysicalStorageBuffer64 Vulkan
        push_inst(
            &mut words,
            op::MEMORY_MODEL,
            &[ADDR_MODEL_PHYSICAL_STORAGE_BUFFER_64, MEM_MODEL_VULKAN],
        );

        // 5. OpEntryPoint GLCompute %main "<name>" %interfaces...
        let mut iface = Vec::new();
        if let Some(id) = s.pc_var_id {
            iface.push(id);
        }
        if let Some(id) = s.lid_var_id {
            iface.push(id);
        }
        if let Some(id) = s.wgid_var_id {
            iface.push(id);
        }
        if let Some(id) = s.sgid_var_id {
            iface.push(id);
        }
        if let Some(id) = s.sglid_var_id {
            iface.push(id);
        }
        if let Some(id) = s.smem_var_id {
            iface.push(id);
        }
        if let Some(id) = s.smem_u16_var_id {
            iface.push(id);
        }
        push_entry_point(
            &mut words,
            EXEC_MODEL_GL_COMPUTE,
            s.main_fn_id,
            &s.kernel_name,
            &iface,
        );

        // 6. OpExecutionMode
        push_inst(
            &mut words,
            op::EXECUTION_MODE,
            &[
                s.main_fn_id,
                EXEC_MODE_LOCAL_SIZE,
                local_size[0],
                local_size[1],
                local_size[2],
            ],
        );
        if maximal_reconvergence {
            push_inst(
                &mut words,
                op::EXECUTION_MODE,
                &[s.main_fn_id, EXEC_MODE_MAXIMALLY_RECONVERGES_KHR],
            );
        }
        if any_float_controls {
            // SPV_KHR_float_controls (core in SPIR-V 1.4+): emit only the per-width
            // IEEE-754 modes that are witnessed and jointly legal under the target's
            // cross-width independence contract.
            for (bit_width, emit_szinp, emit_rte, emit_denorm) in [
                (32u32, fc_szinp_32, fc_rte_32, fc_denorm_32),
                (16u32, fc_szinp_16, fc_rte_16, fc_denorm_16),
            ] {
                if emit_szinp {
                    push_inst(
                        &mut words,
                        op::EXECUTION_MODE,
                        &[
                            s.main_fn_id,
                            EXEC_MODE_SIGNED_ZERO_INF_NAN_PRESERVE,
                            bit_width,
                        ],
                    );
                }
                if emit_rte {
                    push_inst(
                        &mut words,
                        op::EXECUTION_MODE,
                        &[s.main_fn_id, EXEC_MODE_ROUNDING_MODE_RTE, bit_width],
                    );
                }
                if emit_denorm {
                    push_inst(
                        &mut words,
                        op::EXECUTION_MODE,
                        &[s.main_fn_id, EXEC_MODE_DENORM_PRESERVE, bit_width],
                    );
                }
            }
        }

        // 7. Debug names (optional, aids spirv-dis readability)
        push_inst_str(&mut words, op::NAME, &[s.main_fn_id], &s.kernel_name);
        if let Some(id) = s.pc_var_id {
            push_inst_str(&mut words, op::NAME, &[id], "push_constants");
        }
        if let Some(id) = s.smem_var_id {
            push_inst_str(&mut words, op::NAME, &[id], "workgroup_smem");
        }
        if let Some(id) = s.smem_u16_var_id {
            push_inst_str(&mut words, op::NAME, &[id], "workgroup_smem_u16");
        }

        // 8. Annotations (OpDecorate / OpMemberDecorate)
        if let (Some(arr_ty), Some(struct_ty)) = (smem_arr_ty, smem_struct_ty) {
            push_inst(&mut words, op::DECORATE, &[arr_ty, dec::ARRAY_STRIDE, 4]);
            push_inst(&mut words, op::DECORATE, &[struct_ty, dec::BLOCK]);
            push_inst(
                &mut words,
                op::MEMBER_DECORATE,
                &[struct_ty, 0, dec::OFFSET, 0],
            );
            if let Some(var_id) = s.smem_var_id {
                push_inst(&mut words, op::DECORATE, &[var_id, dec::ALIASED]);
            }
        }
        if let (Some(arr_ty), Some(struct_ty)) = (smem_u16_arr_ty, smem_u16_struct_ty) {
            push_inst(&mut words, op::DECORATE, &[arr_ty, dec::ARRAY_STRIDE, 2]);
            push_inst(&mut words, op::DECORATE, &[struct_ty, dec::BLOCK]);
            push_inst(
                &mut words,
                op::MEMBER_DECORATE,
                &[struct_ty, 0, dec::OFFSET, 0],
            );
            if let Some(var_id) = s.smem_u16_var_id {
                push_inst(&mut words, op::DECORATE, &[var_id, dec::ALIASED]);
            }
        }
        let mut coop_bda_entries: Vec<((u32, u32), (u32, u32))> = s
            .coop_bda_buffers
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        coop_bda_entries.sort_by_key(|&(_, (_, struct_ty))| struct_ty);
        for &((_, elem_bytes), (rta_ty, struct_ty)) in &coop_bda_entries {
            push_inst(
                &mut words,
                op::DECORATE,
                &[rta_ty, dec::ARRAY_STRIDE, elem_bytes],
            );
            push_inst(&mut words, op::DECORATE, &[struct_ty, dec::BLOCK]);
            push_inst(
                &mut words,
                op::MEMBER_DECORATE,
                &[struct_ty, 0, dec::OFFSET, 0],
            );
        }
        if let Some(sid) = s.pc_struct_id {
            push_inst(&mut words, op::DECORATE, &[sid, dec::BLOCK]);
            for (idx, &off) in pc_field_offsets.iter().enumerate() {
                push_inst(
                    &mut words,
                    op::MEMBER_DECORATE,
                    &[sid, idx as u32, dec::OFFSET, off],
                );
            }
        }
        if let Some(id) = s.lid_var_id {
            push_inst(
                &mut words,
                op::DECORATE,
                &[id, dec::BUILT_IN, builtin::LOCAL_INVOCATION_ID],
            );
        }
        if let Some(id) = s.wgid_var_id {
            push_inst(
                &mut words,
                op::DECORATE,
                &[id, dec::BUILT_IN, builtin::WORKGROUP_ID],
            );
        }
        if let Some(id) = s.sgid_var_id {
            push_inst(
                &mut words,
                op::DECORATE,
                &[id, dec::BUILT_IN, builtin::SUBGROUP_ID],
            );
        }
        if let Some(id) = s.sglid_var_id {
            push_inst(
                &mut words,
                op::DECORATE,
                &[id, dec::BUILT_IN, builtin::SUBGROUP_LOCAL_INVOCATION_ID],
            );
        }
        for &id in &s.no_contraction_ids {
            push_inst(&mut words, op::DECORATE, &[id, dec::NO_CONTRACTION]);
        }

        // 9. Types, Constants, Global Variables (strict dependency order)

        // 9a. Scalar & vector types
        push_inst(&mut words, op::TYPE_VOID, &[t_void]);
        if let Some(id) = s.t_bool {
            push_inst(&mut words, op::TYPE_BOOL, &[id]);
        }
        if let Some(id) = s.t_u8 {
            push_inst(&mut words, op::TYPE_INT, &[id, 8, 0]);
        }
        if let Some(id) = s.t_u16 {
            push_inst(&mut words, op::TYPE_INT, &[id, 16, 0]);
        }
        if let Some(id) = s.t_u32 {
            push_inst(&mut words, op::TYPE_INT, &[id, 32, 0]);
        }
        if let Some(id) = s.t_s32 {
            push_inst(&mut words, op::TYPE_INT, &[id, 32, 1]);
        }
        if let Some(id) = s.t_u64 {
            push_inst(&mut words, op::TYPE_INT, &[id, 64, 0]);
        }
        if let Some(id) = s.t_f16 {
            push_inst(&mut words, op::TYPE_FLOAT, &[id, 16]);
        }
        if let Some(id) = s.t_bf16 {
            push_inst(
                &mut words,
                op::TYPE_FLOAT,
                &[id, 16, FP_ENCODING_BFLOAT16_KHR],
            );
        }
        if let Some(id) = s.t_fp8_e4m3 {
            push_inst(
                &mut words,
                op::TYPE_FLOAT,
                &[id, 8, FP_ENCODING_FLOAT8_E4M3_EXT],
            );
        }
        if let Some(id) = s.t_f32 {
            push_inst(&mut words, op::TYPE_FLOAT, &[id, 32]);
        }
        if let Some(id) = s.t_v2f16 {
            let f16_id = s.t_f16.expect("f16 type exists for v2f16");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, f16_id, 2]);
        }
        if let Some(id) = s.t_v2f32 {
            let f32_id = s.t_f32.expect("f32 type exists for v2f32");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, f32_id, 2]);
        }
        if let Some(id) = s.t_v2u32 {
            let u32_id = s.t_u32.expect("u32 type exists for v2u32");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, u32_id, 2]);
        }
        if let Some(id) = s.t_v3u32 {
            let u32_id = s.t_u32.expect("u32 type exists for v3u32");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, u32_id, 3]);
        }
        if let Some(id) = s.t_v4u32 {
            let u32_id = s.t_u32.expect("u32 type exists for v4u32");
            push_inst(&mut words, op::TYPE_VECTOR, &[id, u32_id, 4]);
        }

        // 9b. Scalar constants (deterministic order by value)
        if let Some(id) = s.const_bool[0] {
            let b_ty = s.t_bool.expect("bool type exists");
            push_inst(&mut words, op::CONSTANT_FALSE, &[b_ty, id]);
        }
        if let Some(id) = s.const_bool[1] {
            let b_ty = s.t_bool.expect("bool type exists");
            push_inst(&mut words, op::CONSTANT_TRUE, &[b_ty, id]);
        }
        if let Some(u32_ty) = s.t_u32 {
            let mut entries: Vec<(u32, u32)> = s.const_u32.iter().map(|(&v, &id)| (v, id)).collect();
            entries.sort_by_key(|&(v, _)| v);
            for (v, id) in entries {
                push_inst(&mut words, op::CONSTANT, &[u32_ty, id, v]);
            }
        }
        if let Some(s32_ty) = s.t_s32 {
            let mut entries: Vec<(i32, u32)> = s.const_s32.iter().map(|(&v, &id)| (v, id)).collect();
            entries.sort_by_key(|&(v, _)| v);
            for (v, id) in entries {
                push_inst(&mut words, op::CONSTANT, &[s32_ty, id, v as u32]);
            }
        }
        if let Some(u64_ty) = s.t_u64 {
            let mut entries: Vec<(u64, u32)> = s.const_u64.iter().map(|(&v, &id)| (v, id)).collect();
            entries.sort_by_key(|&(v, _)| v);
            for (v, id) in entries {
                push_inst(
                    &mut words,
                    op::CONSTANT,
                    &[u64_ty, id, v as u32, (v >> 32) as u32],
                );
            }
        }
        if let Some(f32_ty) = s.t_f32 {
            let mut entries: Vec<(u32, u32)> = s.const_f32.iter().map(|(&b, &id)| (b, id)).collect();
            entries.sort_by_key(|&(b, _)| b);
            for (bits, id) in entries {
                push_inst(&mut words, op::CONSTANT, &[f32_ty, id, bits]);
            }
        }

        // 9c. Composite types (Workgroup array/block, CooperativeMatrixKHR, PushConstant struct)
        if let (Some(arr_ty), Some(len_c)) = (smem_arr_ty, smem_arr_len_const) {
            let u32_ty = s.t_u32.expect("u32 type exists for smem array");
            push_inst(&mut words, op::TYPE_ARRAY, &[arr_ty, u32_ty, len_c]);
            if let Some(struct_ty) = smem_struct_ty {
                push_inst(&mut words, op::TYPE_STRUCT, &[struct_ty, arr_ty]);
            }
        }
        if let (Some(arr_ty), Some(len_c)) = (smem_u16_arr_ty, smem_u16_arr_len_const) {
            let u16_ty = s.t_u16.expect("u16 type exists for smem u16 array");
            push_inst(&mut words, op::TYPE_ARRAY, &[arr_ty, u16_ty, len_c]);
            if let Some(struct_ty) = smem_u16_struct_ty {
                push_inst(&mut words, op::TYPE_STRUCT, &[struct_ty, arr_ty]);
            }
        }

        for &(arr_ty, len_c, init_id, ref elem_ids) in s.const_u32_tables.values() {
            let u32_ty = s.t_u32.expect("u32 type exists for const u32 table");
            push_inst(&mut words, op::TYPE_ARRAY, &[arr_ty, u32_ty, len_c]);
            let mut ops = Vec::with_capacity(2 + elem_ids.len());
            ops.push(arr_ty);
            ops.push(init_id);
            ops.extend_from_slice(elem_ids);
            push_inst(&mut words, op::CONSTANT_COMPOSITE, &ops);
        }

        let mut coop_entries: Vec<(CoopMatKey, u32)> =
            s.coop_mat_types.iter().map(|(&k, &id)| (k, id)).collect();
        coop_entries.sort_by_key(|&(_, id)| id);
        for (key, mat_id) in coop_entries {
            let sc_c = s.const_u32[&scope::SUBGROUP];
            let r_c = s.const_u32[&key.rows];
            let c_c = s.const_u32[&key.cols];
            let u_c = s.const_u32[&key.use_kind];
            push_inst(
                &mut words,
                op::TYPE_COOPERATIVE_MATRIX_KHR,
                &[mat_id, key.elem_ty, sc_c, r_c, c_c, u_c],
            );
        }

        let mut null_entries: Vec<(u32, u32)> =
            s.const_nulls.iter().map(|(&ty, &id)| (ty, id)).collect();
        null_entries.sort_by_key(|&(_, id)| id);
        for (ty_id, null_id) in null_entries {
            push_inst(&mut words, op::CONSTANT_NULL, &[ty_id, null_id]);
        }

        if let Some(sid) = s.pc_struct_id {
            let mut ops = Vec::with_capacity(1 + pc_field_types.len());
            ops.push(sid);
            ops.extend_from_slice(&pc_field_types);
            push_inst(&mut words, op::TYPE_STRUCT, &ops);
        }

        for &((elem_ty, _), (rta_ty, struct_ty)) in &coop_bda_entries {
            push_inst(&mut words, op::TYPE_RUNTIME_ARRAY, &[rta_ty, elem_ty]);
            push_inst(&mut words, op::TYPE_STRUCT, &[struct_ty, rta_ty]);
        }

        // 9d. Pointer types
        let mut ptr_entries: Vec<((u32, u32), u32)> =
            s.ptr_types.iter().map(|(&k, &id)| (k, id)).collect();
        ptr_entries.sort_by_key(|&(_, id)| id);
        for ((storage_class, pointee), ptr_id) in ptr_entries {
            push_inst(
                &mut words,
                op::TYPE_POINTER,
                &[ptr_id, storage_class, pointee],
            );
        }

        // 9e. Function type
        push_inst(&mut words, op::TYPE_FUNCTION, &[fn_ty_id, t_void]);

        for (&arity, &signature) in &s.word_signatures {
            let mut operands = vec![s.t_u32.expect("word signature requires u32"); arity + 2];
            operands[0] = signature;
            push_inst(&mut words, op::TYPE_FUNCTION, &operands);
        }

        // 9f. Global variables
        if let (Some(var_id), Some(ptr_id)) = (s.pc_var_id, pc_ptr_id) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::PUSH_CONSTANT]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.lid_var_id, lid_ptr_id) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::INPUT]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.wgid_var_id, wgid_ptr_id) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::INPUT]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.sgid_var_id, sg_u32_ptr_id) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::INPUT]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.sglid_var_id, sg_u32_ptr_id) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::INPUT]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.smem_var_id, smem_ptr_ty) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::WORKGROUP]);
        }
        if let (Some(var_id), Some(ptr_id)) = (s.smem_u16_var_id, smem_u16_ptr_ty) {
            push_inst(&mut words, op::VARIABLE, &[ptr_id, var_id, sc::WORKGROUP]);
        }

        for function in self.word_functions.borrow().definitions() {
            words.extend_from_slice(&function.words);
        }

        // 10. Main compute function
        push_inst(
            &mut words,
            op::FUNCTION,
            &[t_void, s.main_fn_id, 0, fn_ty_id],
        );
        push_inst(&mut words, op::LABEL, &[s.entry_lbl_id]);
        for fv in &s.fn_scope.func_vars {
            words.extend_from_slice(fv);
        }
        words.extend_from_slice(&s.fn_scope.entry_prolog);
        words.extend_from_slice(&s.fn_scope.body);
        push_inst(&mut words, op::RETURN, &[]);
        push_inst(&mut words, op::FUNCTION_END, &[]);

        Ok(SpirvModule {
            barrier_sites: s.fn_scope.verifier.barrier_sites,
            matrix_sites: s.fn_scope.verifier.matrix_sites.clone(),
            words,
            entry_point: s.kernel_name.clone(),
            local_size,
            subgroup_mode,
            push_constant_bytes: align_up(pc_offset, 4),
            smem_bytes: smem_total_bytes,
            abi: s.abi,
            reads_subgroups: s.reads_subgroups,
        })
    }

    /// Assemble the complete, `spirv-val --target-env vulkan1.3`-clean binary SPIR-V module.
    ///
    /// Panics if required kernel metadata (`KernelMeta.block_threads > 0`) was not set;
    /// use [`Self::try_finish`] to handle missing metadata as `Err`.
    pub fn finish(&self) -> SpirvModule {
        self.try_finish()
            .unwrap_or_else(|err| panic!("SpirvEmitter::finish invariant violated: {err}"))
    }
}
