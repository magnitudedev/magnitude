//! Kernel arguments, constants and exact word functions.

use super::*;
use std::fmt::Write as _;

fn format_f32_lit(v: f32) -> String {
    if v.is_infinite() {
        return if v.is_sign_negative() {
            "(-INFINITY)".to_string()
        } else {
            "INFINITY".to_string()
        };
    }
    if v.is_nan() {
        return format!("as_type<float>(0x{:08X}u)", v.to_bits());
    }
    if v == 0.0 && v.is_sign_positive() {
        return "0.0f".to_string();
    }
    if v == 1.0 {
        return "1.0f".to_string();
    }
    if v == -1.0 {
        return "(-1.0f)".to_string();
    }
    if v == 2.0 {
        return "2.0f".to_string();
    }
    format!("as_type<float>(0x{:08X}u)", v.to_bits())
}

fn format_s32_lit(v: i32) -> String {
    if v == i32::MIN {
        "(-2147483647 - 1)".to_string()
    } else if v < 0 {
        format!("({v})")
    } else {
        format!("{v}")
    }
}

impl MslEmitter<'_> {
    pub(super) fn word_recipe(
        &self,
        recipe: &Arc<ReferenceRecipe>,
        inputs: &[MslU32],
    ) -> Result<MslU32, String> {
        let mut functions = self.word_functions.borrow_mut();
        let (name, _) = functions.intern(recipe, inputs.len(), |index| {
            // A fresh namespace keeps constants, declarations and SSA scopes
            // independent of the caller, including nested branches and loops.
            let name = format!("{}_word_{index}", self.state.borrow().kernel_name);
            let helper = Self::new(self.version(), &name, DirectLaunchAbi::new(0, 0));
            let mut source = format!("static inline uint {name}(");
            let mut params = Vec::with_capacity(inputs.len());
            for i in 0..inputs.len() {
                let arg = helper.state.borrow_mut().fresh_u32(Uniformity::Thread);
                if i != 0 {
                    source.push_str(", ");
                }
                write!(source, "uint {arg}").unwrap();
                params.push(arg);
            }
            source.push_str(") {\n");
            let value = crate::lower::reference::emit_inline(&helper, recipe, &params)?;
            let state = helper.state.into_inner();
            state.verifier.finish_word_recipe()?;
            source.push_str(&state.prolog);
            state.write_body(&mut source, &HashSet::new());
            writeln!(source, "    return {value};\n}}\n").unwrap();
            Ok((name, source))
        })?;
        let mut s = self.state.borrow_mut();
        let mut uniformity = Uniformity::Workgroup;
        let mut call = format!("{name}(");
        for (i, arg) in inputs.iter().enumerate() {
            uniformity = uniformity.join(s.verifier.use_val(ValueKey::new(RegClass::U32, arg.0)));
            if i != 0 {
                call.push_str(", ");
            }
            write!(call, "{arg}").unwrap();
        }
        call.push(')');
        let result = s.fresh_u32(uniformity);
        s.emit_u32(result, &call);
        Ok(result)
    }
}

impl MslState {
    pub(super) fn load_buf_base(&self, ordinal: usize) -> MslU64 {
        let buffer_count = self.abi.buffer_count;
        assert!(
            ordinal < buffer_count,
            "load_buf_base({ordinal}) out of bounds for DirectLaunchAbi buffer_count={buffer_count}"
        );
        // Direct reference to hoisted function parameter `buf_{ordinal}` (function-wide scope).
        MslU64::Buf(ordinal)
    }

    pub(super) fn load_param_u32(&mut self, word_idx: usize) -> MslU32 {
        let word_count = self.abi.word_count;
        assert!(
            word_idx < word_count,
            "load_param_u32({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let dst = self.fresh_u32_entry(Uniformity::Workgroup);
        self.emit_prolog(&format!(
            "const uint {dst} = (uint)seismic_words[{word_idx}];"
        ));
        dst
    }

    pub(super) fn load_param_u64(&mut self, word_idx: usize) -> MslU64 {
        let word_count = self.abi.word_count;
        assert!(
            word_idx < word_count,
            "load_param_u64({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let dst = self.fresh_u64_scalar_entry(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
        if let MslU64::Scalar(id) = dst {
            self.emit_prolog(&format!(
                "const ulong u64_{id} = seismic_words[{word_idx}];"
            ));
        }
        dst
    }

    pub(super) fn load_param_f32(&mut self, word_idx: usize) -> MslF32 {
        let word_count = self.abi.word_count;
        assert!(
            word_idx < word_count,
            "load_param_f32({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        let dst = self.fresh_f32_entry(Uniformity::Workgroup);
        self.emit_prolog(&format!(
            "const float {dst} = as_type<float>((uint)seismic_words[{word_idx}]);"
        ));
        dst
    }

    pub(super) fn const_u32(&mut self, v: u32) -> MslU32 {
        let dst = if self.indent > 1 {
            let d = self.fresh_u32_entry(Uniformity::Workgroup);
            self.emit_prolog(&format!("const uint {d} = 0x{v:08X}u;"));
            d
        } else {
            let d = self.fresh_u32(Uniformity::Workgroup);
            self.emit_u32(d, &format!("0x{v:08X}u"));
            d
        };
        self.const_u32s.insert(dst.0, v);
        dst
    }

    pub(super) fn const_s32(&mut self, v: i32) -> MslS32 {
        let lit = format_s32_lit(v);
        if self.indent > 1 {
            let dst = self.fresh_s32_entry(Uniformity::Workgroup);
            self.emit_prolog(&format!("const int s32_{} = {lit};", dst.0));
            dst
        } else {
            let dst = self.fresh_s32(Uniformity::Workgroup);
            self.emit_s32(dst, &lit);
            dst
        }
    }

    pub(super) fn const_u64(&mut self, v: u64) -> MslU64 {
        if self.indent > 1 {
            let dst =
                self.fresh_u64_scalar_entry(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
            if let MslU64::Scalar(id) = dst {
                self.emit_prolog(&format!("const ulong u64_{id} = 0x{v:016X}ul;"));
            }
            dst
        } else {
            let dst = self.fresh_u64_scalar(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
            if let MslU64::Scalar(id) = dst {
                self.emit_u64(id, &format!("0x{v:016X}ul"));
            }
            dst
        }
    }

    pub(super) fn const_f32(&mut self, v: f32) -> MslF32 {
        let lit = format_f32_lit(v);
        if self.indent > 1 {
            let dst = self.fresh_f32_entry(Uniformity::Workgroup);
            self.emit_prolog(&format!("const float f32_{} = {lit};", dst.0));
            dst
        } else {
            let dst = self.fresh_f32(Uniformity::Workgroup);
            self.emit_f32(dst, &lit);
            dst
        }
    }

    pub(super) fn const_pred(&mut self, v: bool) -> MslPred {
        if self.indent > 1 {
            let dst = self.fresh_pred_entry(Uniformity::Workgroup);
            self.emit_prolog(&format!("const bool pred_{} = {v};", dst.0));
            dst
        } else {
            let dst = self.fresh_pred(Uniformity::Workgroup);
            self.emit_pred(dst, &format!("{v}"));
            dst
        }
    }
}
