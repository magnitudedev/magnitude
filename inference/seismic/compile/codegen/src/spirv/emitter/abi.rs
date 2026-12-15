//! Entry-block loads of runtime arguments and definition of callable word recipes.

use super::*;

impl<'d> SpirvState<'d> {
    // ---- Push Constant & Builtin accessors ----

    pub(super) fn ensure_pc_var(&mut self) -> u32 {
        if self.pc_struct_id.is_none() {
            self.pc_struct_id = Some(self.fresh_id());
        }
        if let Some(id) = self.pc_var_id {
            id
        } else {
            let id = self.fresh_id();
            self.pc_var_id = Some(id);
            id
        }
    }

    fn load_runtime_arguments_addr_prolog(&mut self) -> u32 {
        let pc_var = self.ensure_pc_var();
        let u64_ty = self.ty_u64();
        let ptr_ty = self.ty_ptr(sc::PUSH_CONSTANT, u64_ty);
        let idx_0 = self.get_const_u32(0);
        let ptr = self.fresh_id();
        self.emit_prolog(op::ACCESS_CHAIN, &[ptr_ty, ptr, pc_var, idx_0]);
        let dst = self.fresh_id();
        self.emit_prolog(op::LOAD, &[u64_ty, dst, ptr]);
        dst
    }

    fn bda_ptr_const_offset_prolog(
        &mut self,
        pointee_ty: u32,
        base_id: u32,
        byte_offset: u64,
    ) -> u32 {
        let addr64 = if byte_offset == 0 {
            base_id
        } else {
            let u64_ty = self.ty_u64();
            let off64 = self.get_const_u64(byte_offset);
            let sum = self.fresh_id();
            self.emit_prolog(op::I_ADD, &[u64_ty, sum, base_id, off64]);
            sum
        };
        let ptr_ty = self.ty_ptr(sc::PHYSICAL_STORAGE_BUFFER, pointee_ty);
        let ptr = self.fresh_id();
        self.emit_prolog(op::CONVERT_U_TO_PTR, &[ptr_ty, ptr, addr64]);
        ptr
    }

    fn load_runtime_arg(&mut self, byte_offset: u64, value_ty: u32, align: u32) -> u32 {
        // Hoist runtime argument loads into the entry block so they dominate every branch/loop.
        let args_addr = self.load_runtime_arguments_addr_prolog();
        let ptr = self.bda_ptr_const_offset_prolog(value_ty, args_addr, byte_offset);
        let dst = self.fresh_id();
        self.emit_prolog(
            op::LOAD,
            &[
                value_ty,
                dst,
                ptr,
                MEM_ACCESS_ALIGNED | MEM_ACCESS_NON_PRIVATE_POINTER,
                align,
            ],
        );
        dst
    }
}

impl<'d> SpirvEmitter<'d> {
    pub(super) fn lower_word_recipe(
        &self,
        recipe: &Arc<ReferenceRecipe>,
        inputs: &[SpirvU32],
    ) -> Result<SpirvU32, String> {
        let function = self.word_functions.borrow_mut().intern(recipe, inputs.len(), |_| {
            let mut s = self.state.borrow_mut();
            let ty = s.ty_u32();
            let arity = inputs.len();
            let signature = match s.word_signatures.get(&arity) {
                Some(&id) => id,
                None => {
                    let id = s.fresh_id();
                    s.word_signatures.insert(arity, id);
                    id
                }
            };
            // Swap the entire per-function scope atomically so `func_vars`,
            // `entry_prolog`, `body`, verifier, and branch flags remain strictly
            // isolated between the helper function and its caller.
            let caller_scope =
                std::mem::replace(&mut s.fn_scope, SpirvFunctionScope::new_word_recipe());
            let id = s.fresh_id();
            let mut header = Vec::with_capacity(16 + arity * 3);
            push_inst(&mut header, op::FUNCTION, &[ty, id, 0, signature]);
            let mut params = Vec::with_capacity(arity);
            for _ in 0..arity {
                let arg = s.fresh_id();
                push_inst(&mut header, op::FUNCTION_PARAMETER, &[ty, arg]);
                s.define_ssa(RegClass::U32, arg, Uniformity::Thread);
                params.push(SpirvU32(SpirvRef::Ssa(arg)));
            }
            let label = s.fresh_id();
            push_inst(&mut header, op::LABEL, &[label]);
            drop(s);

            let result = crate::lower::reference::emit_inline(self, recipe, &params);

            s = self.state.borrow_mut();
            let helper_scope = std::mem::replace(&mut s.fn_scope, caller_scope);
            if !helper_scope.entry_prolog.is_empty() {
                return Err(
                    "SPIR-V pure word recipe illegally wrote to entry_prolog (host/runtime ABI loads are forbidden inside word recipes)"
                        .to_string(),
                );
            }
            helper_scope.verifier.finish_word_recipe()?;
            let ret_val = result?;
            let ret_id = match ret_val.0 {
                SpirvRef::Ssa(r) => r,
                SpirvRef::Var(_) => {
                    return Err("SPIR-V pure word recipe returned mutable storage".to_string());
                }
            };
            let mut words = header;
            for fv in &helper_scope.func_vars {
                words.extend_from_slice(fv);
            }
            words.extend_from_slice(&helper_scope.body);
            push_inst(&mut words, op::RETURN_VALUE, &[ret_id]);
            push_inst(&mut words, op::FUNCTION_END, &[]);
            Ok(WordFunction { id, words })
        })?.id;
        let mut s = self.state.borrow_mut();
        let ty = s.ty_u32();
        let dst = s.fresh_id();
        let mut call = vec![ty, dst, function];
        let mut uniformity = Uniformity::Workgroup;
        for &input in inputs {
            uniformity = uniformity.join(s.use_u32(input));
            call.push(s.read_u32(input));
        }
        s.define_ssa(RegClass::U32, dst, uniformity);
        s.emit_body(op::FUNCTION_CALL, &call);
        Ok(SpirvU32(SpirvRef::Ssa(dst)))
    }

    pub(super) fn lower_load_buf_base(&self, ordinal: usize) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let buffer_count = s.abi.buffer_count;
        assert!(
            ordinal < buffer_count,
            "load_buf_base({ordinal}) out of bounds for DirectLaunchAbi buffer_count={buffer_count}"
        );
        let u64_ty = s.ty_u64();
        let byte_offset = (ordinal as u64) * 8;
        let dst = s.load_runtime_arg(byte_offset, u64_ty, 8);
        let coh = s.buf_coherence[ordinal];
        s.register_u64(dst, coh, Some(ordinal));
        s.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst), Uniformity::Workgroup);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_load_param_u32(&self, word_idx: usize) -> SpirvU32 {
        let mut s = self.state.borrow_mut();
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = s.abi;
        assert!(
            word_idx < word_count,
            "load_param_u32({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let u32_ty = s.ty_u32();
        let byte_offset = ((buffer_count + 1 + word_idx) as u64) * 8;
        let dst = s.load_runtime_arg(byte_offset, u32_ty, 4);
        s.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::U32, dst), Uniformity::Workgroup);
        SpirvU32(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_load_param_u64(&self, word_idx: usize) -> SpirvU64 {
        let mut s = self.state.borrow_mut();
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = s.abi;
        assert!(
            word_idx < word_count,
            "load_param_u64({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let u64_ty = s.ty_u64();
        let byte_offset = ((buffer_count + 1 + word_idx) as u64) * 8;
        let dst = s.load_runtime_arg(byte_offset, u64_ty, 8);
        s.register_u64(dst, StorageCoherence::DeviceLocal, None);
        s.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::U64, dst), Uniformity::Workgroup);
        SpirvU64(SpirvRef::Ssa(dst))
    }

    pub(super) fn lower_load_param_f32(&self, word_idx: usize) -> SpirvF32 {
        let mut s = self.state.borrow_mut();
        let DirectLaunchAbi {
            buffer_count,
            word_count,
        } = s.abi;
        assert!(
            word_idx < word_count,
            "load_param_f32({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let f32_ty = s.ty_f32();
        let byte_offset = ((buffer_count + 1 + word_idx) as u64) * 8;
        let dst = s.load_runtime_arg(byte_offset, f32_ty, 4);
        s.fn_scope
            .verifier
            .define_at_entry(ValueKey::new(RegClass::F32, dst), Uniformity::Workgroup);
        SpirvF32(SpirvRef::Ssa(dst))
    }
}
