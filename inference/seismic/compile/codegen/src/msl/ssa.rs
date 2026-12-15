//! Statement recording, typed SSA declarations and escape-aware rendering.

use super::*;
use std::fmt::Write as _;

impl MslState {
    pub(super) fn emit(&mut self, line: &str) {
        self.body_stmts.push(BodyStmt::Raw {
            indent: self.indent,
            line: line.to_string(),
        });
    }

    pub(super) fn emit_prolog(&mut self, line: &str) {
        self.prolog.push_str("    ");
        self.prolog.push_str(line);
        self.prolog.push('\n');
    }
    pub(super) fn write_body(&self, out: &mut String, escaped: &HashSet<String>) {
        for stmt in &self.body_stmts {
            let ind = match stmt {
                BodyStmt::Raw { indent, .. }
                | BodyStmt::SsaDecl { indent, .. }
                | BodyStmt::PtrDecl { indent, .. } => *indent,
            };
            for _ in 0..ind {
                out.push_str("    ");
            }
            match stmt {
                BodyStmt::Raw { line, .. } => {
                    out.push_str(line);
                    out.push('\n');
                }
                BodyStmt::SsaDecl {
                    ty,
                    name,
                    expr,
                    is_const,
                    ..
                } => {
                    if ind > 1 && escaped.contains(name) {
                        let _ = writeln!(out, "{name} = {expr};");
                    } else if *is_const {
                        let _ = writeln!(out, "const {ty} {name} = {expr};");
                    } else {
                        let _ = writeln!(out, "{ty} {name} = {expr};");
                    }
                }
                BodyStmt::PtrDecl { id, expr, .. } => {
                    if ind > 1 && escaped.contains(&format!("ptr_{id}")) {
                        let _ = writeln!(out, "ptr_{id} = {expr};");
                    } else {
                        let _ = writeln!(out, "auto ptr_{id} = {expr};");
                    }
                }
            }
        }
    }

    fn emit_ssa(
        &mut self,
        ty: &'static str,
        zero: &'static str,
        name: &str,
        expr: &str,
        is_const: bool,
    ) {
        self.body_stmts.push(BodyStmt::SsaDecl {
            indent: self.indent,
            ty,
            zero,
            name: name.to_string(),
            expr: expr.to_string(),
            is_const,
        });
    }

    pub(super) fn emit_u16(&mut self, dst: MslU16, expr: &str) {
        let name = format!("u16_{}", dst.0);
        self.emit_ssa("ushort", "0u", &name, expr, true);
    }

    pub(super) fn emit_u32(&mut self, dst: MslU32, expr: &str) {
        let name = format!("u32_{}", dst.0);
        self.emit_ssa("uint", "0u", &name, expr, true);
    }

    pub(super) fn emit_u32_mut(&mut self, dst: MslU32, expr: &str) {
        let name = format!("u32_{}", dst.0);
        self.emit_ssa("uint", "0u", &name, expr, false);
    }

    pub(super) fn emit_s32(&mut self, dst: MslS32, expr: &str) {
        let name = format!("s32_{}", dst.0);
        self.emit_ssa("int", "0", &name, expr, true);
    }

    pub(super) fn emit_u64(&mut self, id: u32, expr: &str) {
        let name = format!("u64_{id}");
        self.emit_ssa("ulong", "0ul", &name, expr, true);
    }

    pub(super) fn emit_u64_mut(&mut self, id: u32, expr: &str) {
        let name = format!("u64_{id}");
        self.emit_ssa("ulong", "0ul", &name, expr, false);
    }

    pub(super) fn emit_ptr(&mut self, id: u32, buf_ordinal: usize, expr: &str) {
        self.body_stmts.push(BodyStmt::PtrDecl {
            indent: self.indent,
            id,
            buf_ordinal,
            expr: expr.to_string(),
        });
    }

    pub(super) fn emit_f32(&mut self, dst: MslF32, expr: &str) {
        let name = format!("f32_{}", dst.0);
        self.emit_ssa("float", "0.0f", &name, expr, true);
    }

    pub(super) fn emit_f32_mut(&mut self, dst: MslF32, expr: &str) {
        let name = format!("f32_{}", dst.0);
        self.emit_ssa("float", "0.0f", &name, expr, false);
    }

    pub(super) fn emit_f16x2(&mut self, dst: MslF16x2, expr: &str) {
        let name = format!("h2_{}", dst.0);
        self.emit_ssa("half2", "as_type<half2>(0u)", &name, expr, true);
    }

    pub(super) fn emit_f16x2_mut(&mut self, dst: MslF16x2, expr: &str) {
        let name = format!("h2_{}", dst.0);
        self.emit_ssa("half2", "as_type<half2>(0u)", &name, expr, false);
    }

    pub(super) fn emit_bf16x2(&mut self, dst: MslBF16x2, expr: &str) {
        let name = format!("bf2_{}", dst.0);
        self.emit_ssa("bfloat2", "as_type<bfloat2>(0u)", &name, expr, true);
    }

    pub(super) fn emit_pred(&mut self, dst: MslPred, expr: &str) {
        let name = format!("pred_{}", dst.0);
        self.emit_ssa("bool", "false", &name, expr, true);
    }
}
