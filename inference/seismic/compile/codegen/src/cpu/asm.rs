//! Structured floor-ISA assembly renderer (`ArmNeonSdot`, `ArmSme2`, `X86Avx512Vnni`).

use std::collections::HashMap;
use std::fmt::Write as _;

use seismic_operand::MmaElem;

use crate::{AtomicRmw, MemScope, SimtCmp};

use super::ir::{CpuMmaOperand, CpuOp, CpuState, ParamKind};
use super::CpuIsa;

// ===========================================================================
// Structured Floor-ISA Assembly Renderer
// ===========================================================================

pub(super) struct AsmRenderer<'a> {
    isa: CpuIsa,
    const_u32s: &'a HashMap<u32, u32>,
    out: String,
    indent: usize,
    label_cnt: u32,
}

impl<'a> AsmRenderer<'a> {
    pub(super) fn new(isa: CpuIsa, const_u32s: &'a HashMap<u32, u32>) -> Self {
        Self {
            isa,
            const_u32s,
            out: String::with_capacity(4096),
            indent: 1,
            label_cnt: 0,
        }
    }

    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.label_cnt;
        self.label_cnt += 1;
        format!("L_{prefix}_{id}")
    }

    fn emit(&mut self, line: &str) {
        for _ in 0..self.indent {
            self.out.push_str("    ");
        }
        self.out.push_str(line);
        self.out.push('\n');
    }

    pub(super) fn render_module(&mut self, s: &CpuState) -> String {
        let comment = if self.isa.is_aarch64() { "//" } else { ";" };
        let _ = writeln!(
            self.out,
            "{comment} target: {} (simd_lanes={}, vector_bits={})",
            self.isa.target_str(),
            self.isa.native_simd_lanes(),
            self.isa.vector_bits()
        );
        if let Some(meta) = s.meta {
            let _ = writeln!(
                self.out,
                "{comment} kernel_meta: block_threads={}, smem_bytes={}",
                meta.block_threads, meta.max_smem_bytes
            );
        }
        for param in &s.params {
            match *param {
                ParamKind::Buf(ord) => {
                    let _ = writeln!(self.out, "{comment} param buf_{ord}: *mut u8");
                }
                ParamKind::U32(i) => {
                    let _ = writeln!(self.out, "{comment} param param_u32_{i}: u32");
                }
                ParamKind::U64(i) => {
                    let _ = writeln!(self.out, "{comment} param param_u64_{i}: u64");
                }
                ParamKind::F32(i) => {
                    let _ = writeln!(self.out, "{comment} param param_f32_{i}: f32");
                }
            }
        }
        for (name, align, bytes, off) in &s.shared_decls {
            let _ = writeln!(
                self.out,
                "{comment} scratchpad {name}: align={align}, bytes={bytes}, offset={off}"
            );
        }
        let _ = writeln!(self.out, ".globl {}", s.kernel_name);
        let _ = writeln!(self.out, "{}:", s.kernel_name);

        if self.isa == CpuIsa::ArmSme2 {
            if s.uses_sme_za {
                self.emit("smstart za");
            } else {
                self.emit("smstart sm");
            }
            self.emit("ptrue p0.s");
        }

        self.render_ops(&s.block_stack[0]);

        if self.isa == CpuIsa::ArmSme2 {
            if s.uses_sme_za {
                self.emit("smstop za");
            } else {
                self.emit("smstop sm");
            }
        }
        self.emit("ret");
        std::mem::take(&mut self.out)
    }

    fn vreg(&self, idx: u32) -> String {
        match self.isa {
            CpuIsa::ArmNeonSdot => format!("v{idx}"),
            CpuIsa::ArmSme2 => format!("z{idx}"),
            CpuIsa::X86Avx512Vnni => format!("zmm{idx}"),
        }
    }

    fn greg64(&self, idx: u32) -> String {
        if self.isa.is_aarch64() {
            format!("x{idx}")
        } else {
            format!("r{idx}")
        }
    }

    fn render_ops(&mut self, ops: &[CpuOp]) {
        for op in ops {
            self.render_op(op);
        }
    }

    fn render_op(&mut self, op: &CpuOp) {
        match op {
            CpuOp::LoadBufBase { dst, ordinal } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("ldr x{}, [sp, #buf_{ordinal}]", dst.0));
                } else {
                    self.emit(&format!("mov r{}, qword ptr [rsp + buf_{ordinal}]", dst.0));
                }
            }
            CpuOp::LoadParamU32 { dst, word_idx } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ld1r {{v{}.4s}}, [sp, #param_u32_{word_idx}]", dst.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("ld1rw {{z{}.s}}, p0/z, [sp, #param_u32_{word_idx}]", dst.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!(
                        "vpbroadcastd zmm{}, dword ptr [rsp + param_u32_{word_idx}]",
                        dst.0
                    ));
                }
            },
            CpuOp::LoadParamU64 { dst, word_idx } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("ldr x{}, [sp, #param_u64_{word_idx}]", dst.0));
                } else {
                    self.emit(&format!(
                        "mov r{}, qword ptr [rsp + param_u64_{word_idx}]",
                        dst.0
                    ));
                }
            }
            CpuOp::LoadParamF32 { dst, word_idx } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ld1r {{v{}.4s}}, [sp, #param_f32_{word_idx}]", dst.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("ld1rw {{z{}.s}}, p0/z, [sp, #param_f32_{word_idx}]", dst.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!(
                        "vbroadcastss zmm{}, dword ptr [rsp + param_f32_{word_idx}]",
                        dst.0
                    ));
                }
            },
            CpuOp::ConstU32 { dst, val } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("dup v{}.4s, #0x{val:08x}", dst.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("dup z{}.s, #0x{val:08x}", dst.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpbroadcastd zmm{}, 0x{val:08x}", dst.0));
                }
            },
            CpuOp::ConstS32 { dst, val } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("dup v_s{}.4s, #{val}", dst.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("dup z_s{}.s, #{val}", dst.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vpbroadcastd zmm_s{}, {val}", dst.0)),
            },
            CpuOp::ConstU64 { dst, val } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("mov x{}, #0x{val:x}", dst.0));
                } else {
                    self.emit(&format!("mov r{}, 0x{val:x}", dst.0));
                }
            }
            CpuOp::ConstF32 { dst, val } => {
                let bits = val.to_bits();
                match self.isa {
                    CpuIsa::ArmNeonSdot => {
                        self.emit(&format!("fmov v_f{}.4s, #0x{bits:08x}", dst.0));
                    }
                    CpuIsa::ArmSme2 => {
                        self.emit(&format!("fdup z_f{}.s, #0x{bits:08x}", dst.0));
                    }
                    CpuIsa::X86Avx512Vnni => {
                        self.emit(&format!("vbroadcastss zmm_f{}, 0x{bits:08x}", dst.0));
                    }
                }
            }
            CpuOp::ConstPred { dst, val } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v_p{}.16b, #{}", dst.0, if *val { -1 } else { 0 }));
                }
                CpuIsa::ArmSme2 => {
                    if *val {
                        self.emit(&format!("ptrue p{}.s", dst.0));
                    } else {
                        self.emit(&format!("pfalse p{}.b", dst.0));
                    }
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("kmovw k{}, 0x{:04x}", dst.0, if *val { 0xFFFF } else { 0 }));
                }
            },
            CpuOp::MovF32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v_f{}.16b, v_f{}.16b", dst.0, src.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mov z_f{}.d, z_f{}.d", dst.0, src.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovaps zmm_f{}, zmm_f{}", dst.0, src.0));
                }
            },
            CpuOp::MovF16x2 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v_h{}.16b, v_h{}.16b", dst.0, src.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mov z_h{}.d, z_h{}.d", dst.0, src.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqa32 zmm_h{}, zmm_h{}", dst.0, src.0));
                }
            },
            CpuOp::MovU32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v{}.16b, v{}.16b", dst.0, src.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mov z{}.d, z{}.d", dst.0, src.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqa32 zmm{}, zmm{}", dst.0, src.0));
                }
            },
            CpuOp::MovU64 { dst, src } => {
                let d = self.greg64(dst.0);
                let s = self.greg64(src.0);
                self.emit(&format!("mov {d}, {s}"));
            }
            CpuOp::AddU32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("add v{}.4s, v{}.4s, v{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("add z{}.s, z{}.s, z{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpaddd zmm{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::SubU32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("sub v{}.4s, v{}.4s, v{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("sub z{}.s, z{}.s, z{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpsubd zmm{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::MulU32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mul v{}.4s, v{}.4s, v{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mul z{}.s, p0/m, z{}.s, z{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpmulld zmm{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::ShlU32 { dst, a, shift } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ushl v{}.4s, v{}.4s, v{}.4s", dst.0, a.0, shift.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("lsl z{}.s, p0/m, z{}.s, z{}.s", dst.0, a.0, shift.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpsllvd zmm{}, zmm{}, zmm{}", dst.0, a.0, shift.0));
                }
            },
            CpuOp::ShrU32 { dst, a, shift } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ushr v{}.4s, v{}.4s, v{}.4s", dst.0, a.0, shift.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("lsr z{}.s, p0/m, z{}.s, z{}.s", dst.0, a.0, shift.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpsrlvd zmm{}, zmm{}, zmm{}", dst.0, a.0, shift.0));
                }
            },
            CpuOp::ShrI32 { dst, a, shift } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("sshr v{}.4s, v{}.4s, v{}.4s", dst.0, a.0, shift.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("asr z{}.s, p0/m, z{}.s, z{}.s", dst.0, a.0, shift.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpsravd zmm{}, zmm{}, zmm{}", dst.0, a.0, shift.0));
                }
            },
            CpuOp::AndU32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("and v{}.16b, v{}.16b, v{}.16b", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("and z{}.d, z{}.d, z{}.d", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpandd zmm{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::OrU32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("orr v{}.16b, v{}.16b, v{}.16b", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("orr z{}.d, z{}.d, z{}.d", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpord zmm{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::XorU32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("eor v{}.16b, v{}.16b, v{}.16b", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("eor z{}.d, z{}.d, z{}.d", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpxord zmm{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::NotU32 { dst, a } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mvn v{}.16b, v{}.16b", dst.0, a.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("not z{}.s, p0/m, z{}.s", dst.0, a.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpternlogd zmm{}, zmm{}, zmm{}, 0x55", dst.0, a.0, a.0));
                }
            },
            CpuOp::DivU32 { dst, a, b } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("udiv w{}, w{}, w{}", dst.0, a.0, b.0));
                } else {
                    self.emit(&format!("// udiv zmm{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            }
            CpuOp::RemU32 { dst, a, b } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("udiv w_tmp, w{}, w{}", a.0, b.0));
                    self.emit(&format!("msub w{}, w_tmp, w{}, w{}", dst.0, b.0, a.0));
                } else {
                    self.emit(&format!("// urem zmm{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            }
            CpuOp::RemU64U32 { dst, lhs, rhs } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("mov x_rhs, #{rhs}"));
                    self.emit(&format!("udiv x_tmp, x{}, x_rhs", lhs.0));
                    self.emit(&format!("msub x_rem, x_tmp, x_rhs, x{}", lhs.0));
                    self.emit(&format!("mov w{}, w_rem", dst.0));
                } else {
                    self.emit(&format!("// urem64 w{}, r{}, #{rhs}", dst.0, lhs.0));
                }
            }
            CpuOp::SubU64 { dst, a, b } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("sub x{}, x{}, x{}", dst.0, a.0, b.0));
                } else {
                    self.emit(&format!("// sub64 r{}, r{}, r{}", dst.0, a.0, b.0));
                }
            }
            CpuOp::MulU64 { dst, a, b } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("mul x{}, x{}, x{}", dst.0, a.0, b.0));
                } else {
                    self.emit(&format!("// mul64 r{}, r{}, r{}", dst.0, a.0, b.0));
                }
            }
            CpuOp::ShrU64 { dst, a, shift } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("lsr x{}, x{}, x{}", dst.0, a.0, shift.0));
                } else {
                    self.emit(&format!("// shr64 r{}, r{}, r{}", dst.0, a.0, shift.0));
                }
            }
            CpuOp::DivU64 { dst, a, b } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("udiv x{}, x{}, x{}", dst.0, a.0, b.0));
                } else {
                    self.emit(&format!("// udiv64 r{}, r{}, r{}", dst.0, a.0, b.0));
                }
            }
            CpuOp::RemU64 { dst, a, b } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("udiv x_tmp, x{}, x{}", a.0, b.0));
                    self.emit(&format!("msub x{}, x_tmp, x{}, x{}", dst.0, b.0, a.0));
                } else {
                    self.emit(&format!("// urem64 r{}, r{}, r{}", dst.0, a.0, b.0));
                }
            }
            CpuOp::MulWideU32 { dst, a, b } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("umull x{}, w{}, w{}", dst.0, a.0, b.0));
                } else {
                    self.emit(&format!("// umull r{}, w{}, w{}", dst.0, a.0, b.0));
                }
            }
            CpuOp::Lop3U32 { dst, a, b, c, imm_lut } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("and v{}.16b, v{}.16b, v{}.16b", dst.0, a.0, b.0));
                    self.emit(&format!(
                        "orr v{}.16b, v{}.16b, v{}.16b // lop3 0x{imm_lut:02X}",
                        dst.0, dst.0, c.0
                    ));
                }
                CpuIsa::ArmSme2 => {
                    // 4-bit nibble SWAR decode lowers to hardware `luti4` on SME2.
                    if *imm_lut == 0xEA && self.const_u32s.get(&b.0) == Some(&0x000F_000F) {
                        self.emit(&format!("luti4 {{z{}.h}}, zt0, z{}[0]", dst.0, a.0));
                    } else {
                        self.emit(&format!("and z{}.d, z{}.d, z{}.d", dst.0, a.0, b.0));
                        self.emit(&format!(
                            "orr z{}.d, z{}.d, z{}.d // lop3 0x{imm_lut:02X}",
                            dst.0, dst.0, c.0
                        ));
                    }
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqa32 zmm{}, zmm{}", dst.0, c.0));
                    self.emit(&format!(
                        "vpternlogd zmm{}, zmm{}, zmm{}, 0x{imm_lut:02X}",
                        dst.0, a.0, b.0
                    ));
                }
            },
            CpuOp::PrmtU32 { dst, a, b, selector } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!(
                        "tbl v{}.16b, {{v{}.16b, v{}.16b}}, #0x{selector:04x}",
                        dst.0, a.0, b.0
                    ));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!(
                        "tbl z{}.b, {{z{}.b, z{}.b}}, #0x{selector:04x}",
                        dst.0, a.0, b.0
                    ));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!(
                        "vpshufb zmm{}, zmm{}, zmm{} ; prmt 0x{selector:04x}",
                        dst.0, a.0, b.0
                    ));
                }
            },
            CpuOp::AddF32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("fadd v_f{}.4s, v_f{}.4s, v_f{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("fadd z_f{}.s, z_f{}.s, z_f{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vaddps zmm_f{}, zmm_f{}, zmm_f{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::MulF32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("fmul v_f{}.4s, v_f{}.4s, v_f{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("fmul z_f{}.s, z_f{}.s, z_f{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmulps zmm_f{}, zmm_f{}, zmm_f{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::FmaF32 { dst, a, b, c } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v_f{}.16b, v_f{}.16b", dst.0, c.0));
                    self.emit(&format!("fmla v_f{}.4s, v_f{}.4s, v_f{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mov z_f{}.d, z_f{}.d", dst.0, c.0));
                    self.emit(&format!("fmla z_f{}.s, p0/m, z_f{}.s, z_f{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovaps zmm_f{}, zmm_f{}", dst.0, c.0));
                    self.emit(&format!("vfmadd231ps zmm_f{}, zmm_f{}, zmm_f{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::MinU32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("umin v_u{}.4s, v_u{}.4s, v_u{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("umin z_u{}.s, p0/m, z_u{}.s, z_u{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpminud zmm_u{}, zmm_u{}, zmm_u{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::MaxU32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("umax v_u{}.4s, v_u{}.4s, v_u{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("umax z_u{}.s, p0/m, z_u{}.s, z_u{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpmaxud zmm_u{}, zmm_u{}, zmm_u{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::MinI32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("smin v_u{}.4s, v_u{}.4s, v_u{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("smin z_u{}.s, p0/m, z_u{}.s, z_u{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpminsd zmm_u{}, zmm_u{}, zmm_u{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::MaxI32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("smax v_u{}.4s, v_u{}.4s, v_u{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("smax z_u{}.s, p0/m, z_u{}.s, z_u{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpmaxsd zmm_u{}, zmm_u{}, zmm_u{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::MaxF32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("fmaxnm v_f{}.4s, v_f{}.4s, v_f{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("fmaxnm z_f{}.s, p0/m, z_f{}.s, z_f{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmaxps zmm_f{}, zmm_f{}, zmm_f{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::Exp2F32 { dst, a } => {
                let d = self.vreg(dst.0);
                let s = self.vreg(a.0);
                self.emit(&format!("fexp2 {d}, {s}"));
            }
            CpuOp::ExpF32 { dst, a } => {
                let d = self.vreg(dst.0);
                let s = self.vreg(a.0);
                self.emit(&format!("fexp {d}, {s}"));
            }
            CpuOp::LogF32 { dst, a } => {
                let d = self.vreg(dst.0);
                let s = self.vreg(a.0);
                self.emit(&format!("flog {d}, {s}"));
            }
            CpuOp::CosF32 { dst, a } => {
                let d = self.vreg(dst.0);
                let s = self.vreg(a.0);
                self.emit(&format!("fcos {d}, {s}"));
            }
            CpuOp::SinF32 { dst, a } => {
                let d = self.vreg(dst.0);
                let s = self.vreg(a.0);
                self.emit(&format!("fsin {d}, {s}"));
            }
            CpuOp::RsqrtF32 { dst, a } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("frsqrte v_f{}.4s, v_f{}.4s", dst.0, a.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("frsqrte z_f{}.s, z_f{}.s", dst.0, a.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vrsqrt14ps zmm_f{}, zmm_f{}", dst.0, a.0));
                }
            },
            CpuOp::SqrtF32 { dst, a } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("fsqrt v_f{}.4s, v_f{}.4s", dst.0, a.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("fsqrt z_f{}.s, p0/m, z_f{}.s", dst.0, a.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vsqrtps zmm_f{}, zmm_f{}", dst.0, a.0));
                }
            },
            CpuOp::DivF32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("fdiv v_f{}.4s, v_f{}.4s, v_f{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("fdiv z_f{}.s, p0/m, z_f{}.s, z_f{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vdivps zmm_f{}, zmm_f{}, zmm_f{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::CvtU32ToU64 { dst, src } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("umov w_tmp, v{}.s[0]", src.0));
                    self.emit(&format!("uxtw x{}, w_tmp", dst.0));
                } else {
                    self.emit(&format!("vmovd r{}d, xmm{}", dst.0, src.0));
                }
            }
            CpuOp::CvtU64ToU32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("dup v{}.4s, w{}", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("dup z{}.s, w{}", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vpbroadcastd zmm{}, r{}d", dst.0, src.0)),
            },
            CpuOp::CvtF16ToF32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("fcvtl v_f{}.4s, v_h16_{}.4h", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("fcvt z_f{}.s, p0/m, z_h16_{}.h", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vcvtph2ps zmm_f{}, ymm_h16_{}", dst.0, src.0)),
            },
            CpuOp::CvtF32ToF16 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("fcvtn v_h16_{}.4h, v_f{}.4s", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("fcvt z_h16_{}.h, p0/m, z_f{}.s", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vcvtps2ph ymm_h16_{}, zmm_f{}, 0", dst.0, src.0)),
            },
            CpuOp::CvtBF16ToF32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("shll v_f{}.4s, v_h16_{}.4h, #16", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("lsl z_f{}.s, z_h16_{}.s, #16", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vpslld zmm_f{}, zmm_h16_{}, 16", dst.0, src.0)),
            },
            CpuOp::CvtF32ToBF16 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("bfcvtn v_h16_{}.4h, v_f{}.4s", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("bfcvt z_h16_{}.h, p0/m, z_f{}.s", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vcvtneps2bf16 ymm_h16_{}, zmm_f{}", dst.0, src.0)),
            },
            CpuOp::CvtS32ToF32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("scvtf v_f{}.4s, v_s{}.4s", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("scvtf z_f{}.s, p0/m, z_s{}.s", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vcvtdq2ps zmm_f{}, zmm_s{}", dst.0, src.0)),
            },
            CpuOp::CvtF32ToS32Rz { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("fcvtzs v_s{}.4s, v_f{}.4s", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("fcvtzs z_s{}.s, p0/m, z_f{}.s", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vcvttps2dq zmm_s{}, zmm_f{}", dst.0, src.0)),
            },
            CpuOp::BitcastU32ToF32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("mov v_f{}.16b, v{}.16b", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("mov z_f{}.d, z{}.d", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vmovaps zmm_f{}, zmm{}", dst.0, src.0)),
            },
            CpuOp::BitcastF32ToU32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("mov v{}.16b, v_f{}.16b", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("mov z{}.d, z_f{}.d", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vmovdqa32 zmm{}, zmm_f{}", dst.0, src.0)),
            },
            CpuOp::BitcastS32ToU32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("mov v{}.16b, v_s{}.16b", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("mov z{}.d, z_s{}.d", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vmovdqa32 zmm{}, zmm_s{}", dst.0, src.0)),
            },
            CpuOp::BitcastU32ToF16x2 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("mov v_h{}.16b, v{}.16b", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("mov z_h{}.d, z{}.d", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vmovdqa32 zmm_h{}, zmm{}", dst.0, src.0)),
            },
            CpuOp::BitcastU32ToBF16x2 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("mov v_bf{}.16b, v{}.16b", dst.0, src.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("mov z_bf{}.d, z{}.d", dst.0, src.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vmovdqa32 zmm_bf{}, zmm{}", dst.0, src.0)),
            },
            CpuOp::FmaF16x2 { dst, a, b, c } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v_h{}.16b, v_h{}.16b", dst.0, c.0));
                    self.emit(&format!("fmla v_h{}.8h, v_h{}.8h, v_h{}.8h", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mov z_h{}.d, z_h{}.d", dst.0, c.0));
                    self.emit(&format!("fmla z_h{}.h, p0/m, z_h{}.h, z_h{}.h", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqa32 zmm_h{}, zmm_h{}", dst.0, c.0));
                    self.emit(&format!("vfmadd231ph zmm_h{}, zmm_h{}, zmm_h{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::FmaBF16x2 { dst, a, b, c } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v_bf{}.16b, v_bf{}.16b", dst.0, c.0));
                    self.emit(&format!("bfdot v_bf{}.4s, v_bf{}.8h, v_bf{}.8h", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mov z_bf{}.d, z_bf{}.d", dst.0, c.0));
                    self.emit(&format!("bfdot z_bf{}.s, z_bf{}.h, z_bf{}.h", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqa32 zmm_bf{}, zmm_bf{}", dst.0, c.0));
                    self.emit(&format!("vdpbf16ps zmm_bf{}, zmm_bf{}, zmm_bf{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::F16x2SumToF32 { dst, src } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("faddp v_f{}.4s, v_h{}.4s, v_h{}.4s", dst.0, src.0, src.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("faddp z_f{}.s, p0/m, z_h{}.s, z_h{}.s", dst.0, src.0, src.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vhaddps zmm_f{}, zmm_h{}, zmm_h{}", dst.0, src.0, src.0));
                }
            },
            CpuOp::CmpU32 { dst, op, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("cm{} v_p{}.4s, v{}.4s, v{}.4s", aarch64_cmp(*op), dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("cmp{} p{}.s, p0/z, z{}.s, z{}.s", aarch64_cmp(*op), dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpcmpud k{}, zmm{}, zmm{}, {}", dst.0, a.0, b.0, x86_cmp_imm(*op)));
                }
            },
            CpuOp::CmpU64 { dst, op, a, b } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("cmp x{}, x{}", a.0, b.0));
                    self.emit(&format!("cset w_p{}, {}", dst.0, aarch64_cond(*op)));
                } else {
                    self.emit(&format!("cmp r{}, r{}", a.0, b.0));
                    self.emit(&format!("set{} b_p{}", x86_cond(*op), dst.0));
                }
            }
            CpuOp::AndPred { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("and v_p{}.16b, v_p{}.16b, v_p{}.16b", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("and p{}.b, p0/z, p{}.b, p{}.b", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("kandw k{}, k{}, k{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::SelpU32 { dst, t, f, pred } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("bsl v_p{}.16b, v{}.16b, v{}.16b", pred.0, t.0, f.0));
                    self.emit(&format!("mov v{}.16b, v_p{}.16b", dst.0, pred.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("sel z{}.s, p{}, z{}.s, z{}.s", dst.0, pred.0, t.0, f.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpblendmd zmm{}{{k{}}}, zmm{}, zmm{}", dst.0, pred.0, f.0, t.0));
                }
            },
            CpuOp::SelpF32 { dst, t, f, pred } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("bsl v_p{}.16b, v_f{}.16b, v_f{}.16b", pred.0, t.0, f.0));
                    self.emit(&format!("mov v_f{}.16b, v_p{}.16b", dst.0, pred.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("sel z_f{}.s, p{}, z_f{}.s, z_f{}.s", dst.0, pred.0, t.0, f.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vblendmps zmm_f{}{{k{}}}, zmm_f{}, zmm_f{}", dst.0, pred.0, f.0, t.0));
                }
            },
            CpuOp::IfElse { pred, then_ops, else_ops } => {
                let lbl_else = self.fresh_label("else");
                let lbl_end = self.fresh_label("endif");
                if self.isa.is_aarch64() {
                    self.emit(&format!("cbz w_p{}, {lbl_else}", pred.0));
                } else {
                    self.emit(&format!("ktestw k{}, k{}", pred.0, pred.0));
                    self.emit(&format!("jz {lbl_else}"));
                }
                self.indent += 1;
                self.render_ops(then_ops);
                self.indent -= 1;
                if !else_ops.is_empty() {
                    let jmp = if self.isa.is_aarch64() { "b" } else { "jmp" };
                    self.emit(&format!("{jmp} {lbl_end}"));
                }
                self.emit(&format!("{lbl_else}:"));
                if !else_ops.is_empty() {
                    self.indent += 1;
                    self.render_ops(else_ops);
                    self.indent -= 1;
                    self.emit(&format!("{lbl_end}:"));
                }
            }
            CpuOp::ForU32 { iter_reg, init, limit, step, unroll, body_ops } => {
                let lbl_head = self.fresh_label("for_head");
                let lbl_exit = self.fresh_label("for_exit");
                if let Some(u) = unroll {
                    let comment = if self.isa.is_aarch64() { "//" } else { ";" };
                    self.emit(&format!("{comment} pragma unroll {u}"));
                }
                self.render_op(&CpuOp::MovU32 { dst: *iter_reg, src: *init });
                self.emit(&format!("{lbl_head}:"));
                match self.isa {
                    CpuIsa::ArmNeonSdot => {
                        self.emit(&format!("cmhi v_loop.4s, v{}.4s, v{}.4s", limit.0, iter_reg.0));
                        self.emit(&format!("cbz w_loop, {lbl_exit}"));
                    }
                    CpuIsa::ArmSme2 => {
                        self.emit(&format!("cmplo p1.s, p0/z, z{}.s, z{}.s", iter_reg.0, limit.0));
                        self.emit(&format!("b.none {lbl_exit}"));
                    }
                    CpuIsa::X86Avx512Vnni => {
                        self.emit(&format!("vpcmpud k1, zmm{}, zmm{}, 1", iter_reg.0, limit.0));
                        self.emit(&format!("ktestw k1, k1"));
                        self.emit(&format!("jz {lbl_exit}"));
                    }
                }
                self.indent += 1;
                self.render_ops(body_ops);
                self.render_op(&CpuOp::AddU32 { dst: *iter_reg, a: *iter_reg, b: *step });
                let jmp = if self.isa.is_aarch64() { "b" } else { "jmp" };
                self.emit(&format!("{jmp} {lbl_head}"));
                self.indent -= 1;
                self.emit(&format!("{lbl_exit}:"));
            }
            CpuOp::While { cond_ops, cond_pred, body_ops } => {
                let lbl_head = self.fresh_label("while_head");
                let lbl_exit = self.fresh_label("while_exit");
                self.emit(&format!("{lbl_head}:"));
                self.indent += 1;
                self.render_ops(cond_ops);
                if self.isa.is_aarch64() {
                    self.emit(&format!("cbz w_p{}, {lbl_exit}", cond_pred.0));
                } else {
                    self.emit(&format!("test b_p{}, b_p{}", cond_pred.0, cond_pred.0));
                    self.emit(&format!("jz {lbl_exit}"));
                }
                self.render_ops(body_ops);
                let jmp = if self.isa.is_aarch64() { "b" } else { "jmp" };
                self.emit(&format!("{jmp} {lbl_head}"));
                self.indent -= 1;
                self.emit(&format!("{lbl_exit}:"));
            }
            CpuOp::AddBaseU64 { dst, base, delta } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("add x{}, x{}, x{}", dst.0, base.0, delta.0));
                } else {
                    self.emit(&format!("lea r{}, [r{} + r{}]", dst.0, base.0, delta.0));
                }
            }
            CpuOp::LdGlobalV4U32 { dst, base, byte_offset, streaming } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    if *streaming {
                        self.emit(&format!("prfm pldl1strm, [x{}, w{}, uxtw]", base.0, byte_offset.0));
                    }
                    self.emit(&format!(
                        "ld1 {{v{}.4s, v{}.4s, v{}.4s, v{}.4s}}, [x{}]",
                        dst[0].0, dst[1].0, dst[2].0, dst[3].0, base.0
                    ));
                }
                CpuIsa::ArmSme2 => {
                    if *streaming {
                        self.emit(&format!("prfm pldl1strm, [x{}, w{}, uxtw]", base.0, byte_offset.0));
                    }
                    self.emit(&format!(
                        "ld1w {{z{}.s, z{}.s, z{}.s, z{}.s}}, p0/z, [x{}]",
                        dst[0].0, dst[1].0, dst[2].0, dst[3].0, base.0
                    ));
                }
                CpuIsa::X86Avx512Vnni => {
                    if *streaming {
                        self.emit(&format!("prefetchnta [r{} + r{}]", base.0, byte_offset.0));
                    }
                    for (i, reg) in dst.iter().enumerate() {
                        let disp = i * 64;
                        self.emit(&format!("vmovdqu32 zmm{}, [r{} + {disp}]", reg.0, base.0));
                    }
                }
            },
            CpuOp::LdGlobalU8 { dst, base, byte_offset } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("ldrb w{}, [x{}, w{}, uxtw]", dst.0, base.0, byte_offset.0));
                } else {
                    self.emit(&format!("movzx r{}d, byte ptr [r{} + r{}]", dst.0, base.0, byte_offset.0));
                }
            }
            CpuOp::LdGlobalU16 { dst, base, byte_offset } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("ldrh w{}, [x{}, w{}, uxtw]", dst.0, base.0, byte_offset.0));
                } else {
                    self.emit(&format!("movzx r{}d, word ptr [r{} + r{}]", dst.0, base.0, byte_offset.0));
                }
            }
            CpuOp::LdGlobalU16Zext { dst, base, byte_offset } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("ldrh w{}, [x{}, w{}, uxtw]", dst.0, base.0, byte_offset.0));
                } else {
                    self.emit(&format!("movzx r{}d, word ptr [r{} + r{}]", dst.0, base.0, byte_offset.0));
                }
            }
            CpuOp::StGlobalU8 { base, byte_offset, val } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("strb w{}, [x{}, w{}, uxtw]", val.0, base.0, byte_offset.0));
                } else {
                    self.emit(&format!("mov byte ptr [r{} + r{}], r{}b", base.0, byte_offset.0, val.0));
                }
            }
            CpuOp::StGlobalU16 { base, byte_offset, val } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("strh w{}, [x{}, w{}, uxtw]", val.0, base.0, byte_offset.0));
                } else {
                    self.emit(&format!("mov word ptr [r{} + r{}], r{}w", base.0, byte_offset.0, val.0));
                }
            }
            CpuOp::LdGlobalU32 { dst, base, byte_offset, streaming } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    if *streaming {
                        self.emit(&format!("prfm pldl1strm, [x{}, w{}, uxtw]", base.0, byte_offset.0));
                    }
                    self.emit(&format!("ld1 {{v{}.4s}}, [x{}]", dst.0, base.0));
                }
                CpuIsa::ArmSme2 => {
                    if *streaming {
                        self.emit(&format!("prfm pldl1strm, [x{}, w{}, uxtw]", base.0, byte_offset.0));
                    }
                    self.emit(&format!("ld1w {{z{}.s}}, p0/z, [x{}]", dst.0, base.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    if *streaming {
                        self.emit(&format!("prefetchnta [r{} + r{}]", base.0, byte_offset.0));
                    }
                    self.emit(&format!("vmovdqu32 zmm{}, [r{}]", dst.0, base.0));
                }
            },
            CpuOp::StGlobalU32 { base, byte_offset, val } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("st1 {{v{}.4s}}, [x{}, w{}, uxtw]", val.0, base.0, byte_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("st1w {{z{}.s}}, p0, [x{}, w{}, uxtw]", val.0, base.0, byte_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqu32 [r{} + r{}], zmm{}", base.0, byte_offset.0, val.0));
                }
            },
            CpuOp::LdGlobalF32 { dst, base, byte_offset } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ld1 {{v_f{}.4s}}, [x{}, w{}, uxtw]", dst.0, base.0, byte_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("ld1w {{z_f{}.s}}, p0/z, [x{}, w{}, uxtw]", dst.0, base.0, byte_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovups zmm_f{}, [r{} + r{}]", dst.0, base.0, byte_offset.0));
                }
            },
            CpuOp::StGlobalF32 { base, byte_offset, val } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("st1 {{v_f{}.4s}}, [x{}, w{}, uxtw]", val.0, base.0, byte_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("st1w {{z_f{}.s}}, p0, [x{}, w{}, uxtw]", val.0, base.0, byte_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovups [r{} + r{}], zmm_f{}", base.0, byte_offset.0, val.0));
                }
            },
            CpuOp::SharedAlloc { dst, name, offset_bytes } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("dup v{}.4s, #{offset_bytes} // scratchpad {name}", dst.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("dup z{}.s, #{offset_bytes} // scratchpad {name}", dst.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpbroadcastd zmm{}, {offset_bytes} ; scratchpad {name}", dst.0));
                }
            },
            CpuOp::LdSharedU16 { dst, smem_offset } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ld1 {{v_h{}.8h}}, [sp, w{}, uxtw]", dst.0, smem_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("ld1h {{z_h{}.h}}, p0/z, [sp, w{}, uxtw]", dst.0, smem_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqu16 zmm_h{}, [rsp + r{}]", dst.0, smem_offset.0));
                }
            },
            CpuOp::StSharedU16 { smem_offset, val } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("st1 {{v_h{}.8h}}, [sp, w{}, uxtw]", val.0, smem_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("st1h {{z_h{}.h}}, p0, [sp, w{}, uxtw]", val.0, smem_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqu16 [rsp + r{}], zmm_h{}", smem_offset.0, val.0));
                }
            },
            CpuOp::LdSharedU32 { dst, smem_offset } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ld1 {{v{}.4s}}, [sp, w{}, uxtw]", dst.0, smem_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("ld1w {{z{}.s}}, p0/z, [sp, w{}, uxtw]", dst.0, smem_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqu32 zmm{}, [rsp + r{}]", dst.0, smem_offset.0));
                }
            },
            CpuOp::StSharedU32 { smem_offset, val } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("st1 {{v{}.4s}}, [sp, w{}, uxtw]", val.0, smem_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("st1w {{z{}.s}}, p0, [sp, w{}, uxtw]", val.0, smem_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqu32 [rsp + r{}], zmm{}", smem_offset.0, val.0));
                }
            },
            CpuOp::LdSharedF32 { dst, smem_offset } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ld1 {{v_f{}.4s}}, [sp, w{}, uxtw]", dst.0, smem_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("ld1w {{z_f{}.s}}, p0/z, [sp, w{}, uxtw]", dst.0, smem_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovups zmm_f{}, [rsp + r{}]", dst.0, smem_offset.0));
                }
            },
            CpuOp::StSharedF32 { smem_offset, val } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("st1 {{v_f{}.4s}}, [sp, w{}, uxtw]", val.0, smem_offset.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("st1w {{z_f{}.s}}, p0, [sp, w{}, uxtw]", val.0, smem_offset.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovups [rsp + r{}], zmm_f{}", smem_offset.0, val.0));
                }
            },
            CpuOp::LoadAcquireU32 { dst, scope, base, byte_offset } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("add x_addr, x{}, w{}, uxtw", base.0, byte_offset.0));
                    self.emit(&format!("ldar w{}, [x_addr] // acquire ({scope:?})", dst.0));
                } else {
                    self.emit(&format!(
                        "mov e{}, dword ptr [r{} + r{}] ; acquire ({scope:?})",
                        dst.0, base.0, byte_offset.0
                    ));
                    if matches!(scope, MemScope::System) {
                        self.emit("mfence");
                    }
                }
            }
            CpuOp::LdConstTableU32 { dst, name, idx, .. } => {
                self.emit(&format!("// ld_const_table_u32 w{} = {name}[w{}]", dst.0, idx.0));
            }
            CpuOp::LoadAcquireU64 { dst, scope, base, byte_offset } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("add x_addr, x{}, w{}, uxtw", base.0, byte_offset.0));
                    self.emit(&format!("ldar x{}, [x_addr] // acquire ({scope:?})", dst.0));
                } else {
                    self.emit(&format!(
                        "mov r{}, qword ptr [r{} + r{}] ; acquire ({scope:?})",
                        dst.0, base.0, byte_offset.0
                    ));
                    if matches!(scope, MemScope::System) {
                        self.emit("mfence");
                    }
                }
            }
            CpuOp::StoreReleaseU64 { scope, base, byte_offset, val } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("add x_addr, x{}, w{}, uxtw", base.0, byte_offset.0));
                    self.emit(&format!("stlr x{}, [x_addr] // release ({scope:?})", val.0));
                } else {
                    if matches!(scope, MemScope::System | MemScope::Device) {
                        self.emit("mfence");
                    }
                    self.emit(&format!(
                        "mov qword ptr [r{} + r{}], r{} ; release ({scope:?})",
                        base.0, byte_offset.0, val.0
                    ));
                }
            }
            CpuOp::AtomicRmwU32 { dst, op, scope, base, byte_offset, val, cmp } => {
                if self.isa.is_aarch64() {
                    self.emit(&format!("add x_addr, x{}, w{}, uxtw", base.0, byte_offset.0));
                    match op {
                        AtomicRmw::AddU32 => {
                            self.emit(&format!("ldaddal w{}, w{}, [x_addr] // {scope:?}", val.0, dst.0));
                        }
                        AtomicRmw::ExchU32 => {
                            self.emit(&format!("swpal w{}, w{}, [x_addr] // {scope:?}", val.0, dst.0));
                        }
                        AtomicRmw::CasU32 => {
                            let c = cmp.expect("CasU32 validated");
                            self.emit(&format!("mov w{}, w{}", dst.0, c.0));
                            self.emit(&format!("casal w{}, w{}, [x_addr] // {scope:?}", dst.0, val.0));
                        }
                        AtomicRmw::MaxU32 => {
                            self.emit(&format!("ldumaxal w{}, w{}, [x_addr] // {scope:?}", val.0, dst.0));
                        }
                        AtomicRmw::MinU32 => {
                            self.emit(&format!("lduminal w{}, w{}, [x_addr] // {scope:?}", val.0, dst.0));
                        }
                        AtomicRmw::MaxS32 => {
                            self.emit(&format!("ldsmaxal w{}, w{}, [x_addr] // signed max {scope:?}", val.0, dst.0));
                        }
                        AtomicRmw::MinS32 => {
                            self.emit(&format!("ldsminal w{}, w{}, [x_addr] // signed min {scope:?}", val.0, dst.0));
                        }
                    }
                } else {
                    self.emit(&format!("lea r_addr, [r{} + r{}]", base.0, byte_offset.0));
                    match op {
                        AtomicRmw::AddU32 => {
                            self.emit(&format!("lock xadd dword ptr [r_addr], r{}d", val.0));
                        }
                        AtomicRmw::ExchU32 => {
                            self.emit(&format!("xchg dword ptr [r_addr], r{}d", val.0));
                        }
                        AtomicRmw::CasU32 => {
                            let c = cmp.expect("CasU32 validated");
                            self.emit(&format!("mov eax, r{}d", c.0));
                            self.emit(&format!("lock cmpxchg dword ptr [r_addr], r{}d", val.0));
                            self.emit(&format!("mov r{}d, eax", dst.0));
                        }
                        AtomicRmw::MaxU32 | AtomicRmw::MinU32 | AtomicRmw::MaxS32 | AtomicRmw::MinS32 => {
                            let lbl = self.fresh_label("cas_rmw");
                            let cmov = match op {
                                AtomicRmw::MaxU32 => "cmova",
                                AtomicRmw::MinU32 => "cmovb",
                                AtomicRmw::MaxS32 => "cmovg",
                                AtomicRmw::MinS32 => "cmovl",
                                _ => unreachable!(),
                            };
                            self.emit("mov eax, dword ptr [r_addr]");
                            self.emit(&format!("{lbl}:"));
                            self.emit(&format!("mov ecx, r{}d", val.0));
                            self.emit("cmp eax, ecx");
                            self.emit(&format!("{cmov} ecx, eax"));
                            self.emit("lock cmpxchg dword ptr [r_addr], ecx");
                            self.emit(&format!("jnz {lbl}"));
                            self.emit(&format!("mov r{}d, eax", dst.0));
                        }
                    }
                }
            }
            CpuOp::Barrier { .. } | CpuOp::SubgroupBarrier { .. } => {
                if self.isa.is_aarch64() {
                    self.emit("dmb ish");
                } else {
                    self.emit("mfence");
                }
            }
            CpuOp::TidX { dst } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("index v{}.4s, w_tid, #1", dst.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("index z{}.s, w_tid, #1", dst.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vpaddd zmm{}, zmm_tid_base, zmm_lane_idx", dst.0)),
            },
            CpuOp::CtaIdX { dst } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("dup v{}.4s, w_ctaid_x", dst.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("dup z{}.s, w_ctaid_x", dst.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vpbroadcastd zmm{}, r_ctaid_x", dst.0)),
            },
            CpuOp::CtaIdY { dst } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("dup v{}.4s, w_ctaid_y", dst.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("dup z{}.s, w_ctaid_y", dst.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vpbroadcastd zmm{}, r_ctaid_y", dst.0)),
            },
            CpuOp::CtaIdZ { dst } => match self.isa {
                CpuIsa::ArmNeonSdot => self.emit(&format!("dup v{}.4s, w_ctaid_z", dst.0)),
                CpuIsa::ArmSme2 => self.emit(&format!("dup z{}.s, w_ctaid_z", dst.0)),
                CpuIsa::X86Avx512Vnni => self.emit(&format!("vpbroadcastd zmm{}, r_ctaid_z", dst.0)),
            },
            CpuOp::ShflBflyF32 { dst, val, offset } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("ext v_f{}.16b, v_f{}.16b, v_f{}.16b, #{}", dst.0, val.0, val.0, (offset * 4) % 16));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("tbl z_f{}.s, z_f{}.s, z_bfly_{offset}.s", dst.0, val.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpermps zmm_f{}, zmm_bfly_{offset}, zmm_f{}", dst.0, val.0));
                }
            },
            CpuOp::ShflIdxF32 { dst, val, src_lane } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("tbl v_f{}.16b, {{v_f{}.16b}}, v{}.16b", dst.0, val.0, src_lane.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("tbl z_f{}.s, z_f{}.s, z{}.s", dst.0, val.0, src_lane.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpermps zmm_f{}, zmm{}, zmm_f{}", dst.0, src_lane.0, val.0));
                }
            },
            CpuOp::Dp4aS32 { dst, a, b, acc } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v_s{}.16b, v_s{}.16b", dst.0, acc.0));
                    self.emit(&format!("sdot v_s{}.4s, v{}.16b, v{}.16b", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mov z_s{}.d, z_s{}.d", dst.0, acc.0));
                    self.emit(&format!("sdot z_s{}.s, z{}.b, z{}.b", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqa32 zmm_s{}, zmm_s{}", dst.0, acc.0));
                    self.emit(&format!("vpdpbusd zmm_s{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::Dp4aU8S8S32 { dst, a, b, acc } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("mov v_s{}.16b, v_s{}.16b", dst.0, acc.0));
                    self.emit(&format!("usdot v_s{}.4s, v{}.16b, v{}.16b", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("mov z_s{}.d, z_s{}.d", dst.0, acc.0));
                    self.emit(&format!("usdot z_s{}.s, z{}.b, z{}.b", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vmovdqa32 zmm_s{}, zmm_s{}", dst.0, acc.0));
                    self.emit(&format!("vpdpbusd zmm_s{}, zmm{}, zmm{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::AddS32 { dst, a, b } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!("add v_s{}.4s, v_s{}.4s, v_s{}.4s", dst.0, a.0, b.0));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("add z_s{}.s, z_s{}.s, z_s{}.s", dst.0, a.0, b.0));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpaddd zmm_s{}, zmm_s{}, zmm_s{}", dst.0, a.0, b.0));
                }
            },
            CpuOp::QuantizeSubblockI8 {
                group_elems,
                dst_scale,
                ..
            } => {
                self.emit(&format!(
                    "// quantize_subblock_i8 group_elems={group_elems} -> f{}",
                    dst_scale.0
                ));
            }
            CpuOp::PrefetchGlobal { base, byte_off } => {
                self.emit(&format!(
                    "prefetcht0 [x{} + w{}]",
                    base.0, byte_off.0
                ));
            }
            CpuOp::MmaZero { acc, .. } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!(
                        "movi v_acc{}.4s, #0 // 2D {}x{} ({} vecs/row)",
                        acc.tile_id, acc.mr, acc.nr, acc.nr_vecs
                    ));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("zero {{za{}.s}}", acc.za_tile));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!(
                        "vpxord zmm_acc{}, zmm_acc{}, zmm_acc{} // 2D {}x{} ({} vecs/row)",
                        acc.tile_id, acc.tile_id, acc.tile_id, acc.mr, acc.nr, acc.nr_vecs
                    ));
                }
            },
            CpuOp::MmaStep { spec, a, b, acc } => {
                let a0 = match a {
                    CpuMmaOperand::OpaqueFragment { words, .. } => words[0].0,
                    CpuMmaOperand::SmemTile { offset, .. } => offset.0,
                    CpuMmaOperand::DeviceTensorTile { base, .. } => base.0,
                };
                let b0 = match b {
                    CpuMmaOperand::OpaqueFragment { words, .. } => words[0].0,
                    CpuMmaOperand::SmemTile { offset, .. } => offset.0,
                    CpuMmaOperand::DeviceTensorTile { base, .. } => base.0,
                };
                let tile_id = acc.tile_id;
                let za_tile = acc.za_tile;
                match (self.isa, spec.a, spec.acc) {
                    (CpuIsa::ArmNeonSdot, MmaElem::S8, MmaElem::S32) => {
                        self.emit(&format!("smmla v_acc{tile_id}.4s, v{a0}.16b, v{b0}.16b"));
                    }
                    (CpuIsa::ArmNeonSdot, MmaElem::BF16, MmaElem::F32) => {
                        self.emit(&format!("bfmmla v_acc{tile_id}.4s, v{a0}.8h, v{b0}.8h"));
                    }
                    (CpuIsa::ArmNeonSdot, _, _) => {
                        self.emit(&format!("fmla v_acc{tile_id}.4s, v{a0}.4s, v{b0}.4s"));
                    }
                    (CpuIsa::ArmSme2, MmaElem::F16, MmaElem::F32) => {
                        self.emit(&format!("fmopa za{za_tile}.s, p0/m, p0/m, z{a0}.h, z{b0}.h"));
                    }
                    (CpuIsa::ArmSme2, MmaElem::BF16, MmaElem::F32) => {
                        self.emit(&format!("bfmopa za{za_tile}.s, p0/m, p0/m, z{a0}.h, z{b0}.h"));
                    }
                    (CpuIsa::ArmSme2, MmaElem::F32, MmaElem::F32) => {
                        self.emit(&format!("fmopa za{za_tile}.s, p0/m, p0/m, z{a0}.s, z{b0}.s"));
                    }
                    (CpuIsa::ArmSme2, MmaElem::S8, MmaElem::S32) => {
                        self.emit(&format!("smopa za{za_tile}.s, p0/m, p0/m, z{a0}.b, z{b0}.b"));
                    }
                    (CpuIsa::X86Avx512Vnni, MmaElem::S8, MmaElem::S32) => {
                        self.emit(&format!("vpdpbusd zmm_acc{tile_id}, zmm{a0}, zmm{b0}"));
                    }
                    (CpuIsa::X86Avx512Vnni, MmaElem::BF16, MmaElem::F32) => {
                        self.emit(&format!("vdpbf16ps zmm_acc{tile_id}, zmm{a0}, zmm{b0}"));
                    }
                    (CpuIsa::X86Avx512Vnni, _, _) => {
                        self.emit(&format!("vfmadd231ps zmm_acc{tile_id}, zmm{a0}, zmm{b0}"));
                    }
                    _ => unreachable!("validate_cpu_mma_spec filters unsupported MmaElem"),
                }
            }
            CpuOp::MmaMapElementsF32 {
                acc,
                row_var,
                col_var,
                val_var,
                out_var,
                body_ops,
                ..
            } => {
                self.emit(&format!(
                    "// mma_map_elements_f32 tile={} ({}x{}) row=u{} col=u{} val=f{} -> out=f{}",
                    acc.tile_id, acc.mr, acc.spec.n, row_var.0, col_var.0, val_var.0, out_var.0
                ));
                self.indent += 1;
                self.render_ops(body_ops);
                self.indent -= 1;
            }
            CpuOp::MmaStoreShared {
                acc,
                smem_offset,
                row_stride_bytes,
                ..
            } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!(
                        "st1 {{v_acc{}.4s}}, [sp, w{}, uxtw] // row_stride=w{}",
                        acc.tile_id, smem_offset.0, row_stride_bytes.0
                    ));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!(
                        "st1w {{za{}h.s[w12, 0]}}, p0, [sp, w{}, uxtw] // row_stride=w{}",
                        acc.za_tile, smem_offset.0, row_stride_bytes.0
                    ));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!(
                        "vmovdqu32 [rsp + r{}], zmm_acc{} // row_stride=r{}",
                        smem_offset.0, acc.tile_id, row_stride_bytes.0
                    ));
                }
            },
            CpuOp::MmaStoreGlobalMasked {
                acc,
                dst_base,
                dst_byte_offset,
                row_stride_bytes,
                valid_m,
                valid_n,
                ..
            } => match self.isa {
                CpuIsa::ArmNeonSdot => {
                    self.emit(&format!(
                        "// masked 2D store valid_m=v{}, valid_n=v{}, stride=x{}",
                        valid_m.0, valid_n.0, row_stride_bytes.0
                    ));
                    self.emit(&format!(
                        "st1 {{v_acc{}.4s}}, [x{}, w{}, uxtw]",
                        acc.tile_id, dst_base.0, dst_byte_offset.0
                    ));
                }
                CpuIsa::ArmSme2 => {
                    self.emit(&format!("whilelo p1.s, wzr, w{}", valid_n.0));
                    self.emit(&format!(
                        "st1w {{za{}h.s[w12, 0]}}, p1, [x{}, w{}, uxtw]",
                        acc.za_tile, dst_base.0, dst_byte_offset.0
                    ));
                }
                CpuIsa::X86Avx512Vnni => {
                    self.emit(&format!("vpcmpud k1, zmm_lane_idx, zmm{}, 1", valid_n.0));
                    self.emit(&format!(
                        "vmovdqu32 [r{} + r{}]{{k1}}, zmm_acc{}",
                        dst_base.0, dst_byte_offset.0, acc.tile_id
                    ));
                }
            },
        }
    }
}

fn aarch64_cmp(op: SimtCmp) -> &'static str {
    match op {
        SimtCmp::Eq => "eq",
        SimtCmp::Ne => "ne",
        SimtCmp::Lt => "lo",
        SimtCmp::Le => "ls",
        SimtCmp::Gt => "hi",
        SimtCmp::Ge => "hs",
    }
}

fn aarch64_cond(op: SimtCmp) -> &'static str {
    match op {
        SimtCmp::Eq => "eq",
        SimtCmp::Ne => "ne",
        SimtCmp::Lt => "lo",
        SimtCmp::Le => "ls",
        SimtCmp::Gt => "hi",
        SimtCmp::Ge => "hs",
    }
}

fn x86_cmp_imm(op: SimtCmp) -> u8 {
    match op {
        SimtCmp::Eq => 0,
        SimtCmp::Lt => 1,
        SimtCmp::Le => 2,
        SimtCmp::Ne => 4,
        SimtCmp::Ge => 5,
        SimtCmp::Gt => 6,
    }
}

fn x86_cond(op: SimtCmp) -> &'static str {
    match op {
        SimtCmp::Eq => "e",
        SimtCmp::Ne => "ne",
        SimtCmp::Lt => "b",
        SimtCmp::Le => "be",
        SimtCmp::Gt => "a",
        SimtCmp::Ge => "ae",
    }
}

