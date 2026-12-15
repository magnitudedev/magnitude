use super::*;
use std::fmt::Write as _;

/// Direction of a PTX global memory access enforced by [`PtxState::emit_global_mem`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PtxGlobalMemKind {
    Load,
    Store,
    AtomicRmw,
}

/// Addressing form required by a PTX global memory instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum PtxGlobalAddrMode {
    /// Standard memory operand `[%rd]` or `[%rd+imm]` or `mad.wide.u32` -> `[%rd_eff]`.
    MemOperand,
    /// Register-only memory operand `[%rd]` (required by `cp.async.cg`).
    RegOnly,
    /// Direct TMA descriptor register (no byte offset resolution).
    TmaDescriptor,
}

impl<'d> PtxState<'d> {
    pub(super) fn buf_coherence_of(&self, ordinal: usize) -> StorageCoherence {
        *self
            .buf_coherence
            .get(&ordinal)
            .expect("PTX buffer ordinal must be registered in kernel ABI")
    }

    pub(super) fn base_coherence(&self, base: PtxU64) -> StorageCoherence {
        let mut coh = self.u64_coherence[base.0 as usize];
        if let Some(ord) = self.u64_buf_ordinal[base.0 as usize] {
            coh = coh.merge(self.buf_coherence_of(ord));
        }
        coh
    }

    pub(super) fn is_system_coherent_base(&self, base: PtxU64) -> bool {
        self.base_coherence(base).is_system_coherent()
    }

    pub(super) fn propagate_u64_coherence(&mut self, dst: u32, src: PtxU64) {
        let src_coh = self.base_coherence(src);
        let dst_idx = dst as usize;
        self.u64_coherence[dst_idx] = self.u64_coherence[dst_idx].merge(src_coh);
        if let Some(src_ord) = self.u64_buf_ordinal[src.0 as usize] {
            match self.u64_buf_ordinal[dst_idx] {
                None => {
                    self.u64_buf_ordinal[dst_idx] = Some(src_ord);
                }
                Some(dst_ord) if dst_ord == src_ord => {}
                Some(dst_ord) => {
                    let dst_coh = self.buf_coherence_of(dst_ord);
                    self.u64_coherence[dst_idx] = self.u64_coherence[dst_idx].merge(dst_coh);
                    self.u64_buf_ordinal[dst_idx] = None;
                }
            }
        }
    }

    /// Single-owner PTX global memory emission gate.
    ///
    /// Unconditionally enforces PDL phase checks (`check_pdl_global_load` /
    /// `check_pdl_global_store`) and operand dominance/uniformity tracking before
    /// resolving any global address operand. `resolve_global_addr` and
    /// `resolve_global_reg` are private so no global load, store, atomic, TMA
    /// transfer, or MMA global store can bypass this gate.
    pub(super) fn emit_global_mem<R>(
        &mut self,
        kind: PtxGlobalMemKind,
        base: PtxU64,
        offset: Option<PtxU32>,
        addr_mode: PtxGlobalAddrMode,
        extra_uses: &[ValueKey],
        op: &'static str,
        emit_fn: impl FnOnce(&mut Self, &str, Uniformity) -> R,
    ) -> R {
        match kind {
            PtxGlobalMemKind::Load => self.check_pdl_global_load(base, op),
            PtxGlobalMemKind::Store => self.check_pdl_global_store(op),
            PtxGlobalMemKind::AtomicRmw => {
                self.check_pdl_global_load(base, op);
                self.check_pdl_global_store(op);
            }
        }
        let mut u = self.verifier.use_val(ValueKey::new(RegClass::U64, base.0));
        if let Some(off) = offset {
            u = u.join(self.verifier.use_val(ValueKey::new(RegClass::U32, off.0)));
        }
        u = u.join(self.verifier.join_uses(extra_uses));
        let addr = match addr_mode {
            PtxGlobalAddrMode::MemOperand => {
                self.resolve_global_addr(base, offset.expect("MemOperand requires byte offset"), u)
            }
            PtxGlobalAddrMode::RegOnly => {
                let reg =
                    self.resolve_global_reg(base, offset.expect("RegOnly requires byte offset"), u);
                format!("[{reg}]")
            }
            PtxGlobalAddrMode::TmaDescriptor => format!("{base}"),
        };
        emit_fn(self, &addr, u)
    }

    /// A hint can be omitted. A policy instruction requires both the target
    /// SM and the driver's PTX version, even when its result is reused.
    fn global_load_policy(
        &mut self,
        base: PtxU64,
        mode: seismic_schedule::AccessMode,
    ) -> (&'static str, Option<PtxU64>) {
        use seismic_schedule::AccessMode;
        if mode == AccessMode::Default || self.is_system_coherent_base(base) {
            return ("", None);
        }
        if !self.admit_isa(PtxInstReq::L2_CACHE_HINT) {
            return (".nc", None);
        }
        let (modifier, eviction, existing) = match mode {
            AccessMode::Streaming => (
                ".nc.L1::no_allocate.L2::cache_hint.L2::256B",
                "evict_first",
                self.evict_first_policy,
            ),
            AccessMode::RetainHint => (".nc.L2::cache_hint", "evict_last", self.evict_last_policy),
            AccessMode::Default => unreachable!(),
        };
        let policy = existing.unwrap_or_else(|| {
            let policy =
                self.fresh_u64_entry(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
            self.emit_prolog(&format!(
                "createpolicy.fractional.L2::{eviction}.b64 {policy}, 1.0;"
            ));
            match mode {
                AccessMode::Streaming => self.evict_first_policy = Some(policy),
                AccessMode::RetainHint => self.evict_last_policy = Some(policy),
                AccessMode::Default => unreachable!(),
            }
            policy
        });
        (modifier, Some(policy))
    }

    pub(super) fn store_vector<const N: usize>(
        &mut self,
        base: PtxU64,
        offset: PtxU32,
        values: [ValueKey; N],
        pred: Option<PtxPred>,
    ) {
        let mut uses: Vec<ValueKey> = values.to_vec();
        if let Some(p) = pred {
            uses.push(ValueKey::new(RegClass::Pred, p.0));
        }
        self.emit_global_mem(
            PtxGlobalMemKind::Store,
            base,
            Some(offset),
            PtxGlobalAddrMode::MemOperand,
            &uses,
            "st_global_vector",
            |s, addr, _| {
                let mut line = String::new();
                if let Some(p) = pred {
                    let _ = write!(line, "@{p} ");
                }
                let (ty, reg) = match values[0].class {
                    RegClass::F32 => ("f32", "%f"),
                    RegClass::U32 => ("u32", "%r"),
                    _ => unreachable!("vector stores require 32-bit lanes"),
                };
                let _ = write!(line, "st.global.v{N}.{ty} {addr}, {{");
                for (i, value) in values.into_iter().enumerate() {
                    if i != 0 {
                        line.push_str(", ");
                    }
                    let _ = write!(line, "{reg}{}", value.id);
                }
                line.push_str("};");
                s.emit(&line);
            },
        );
    }

    fn load_global_words<const N: usize>(
        &mut self,
        base: PtxU64,
        byte_offset: PtxU32,
        mode: seismic_schedule::AccessMode,
    ) -> [PtxU32; N] {
        let (width, op) = match N {
            1 => ("", "ld_global_u32"),
            2 => (".v2", "ld_global_v2_u32"),
            4 => (".v4", "ld_global_v4_u32"),
            _ => unreachable!("unsupported global word count"),
        };
        self.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            op,
            |s, addr, uniformity| {
                let (modifier, policy) = s.global_load_policy(base, mode);
                let mut line = String::with_capacity(112);
                let _ = write!(line, "ld.global{modifier}{width}.u32 ");
                if N > 1 {
                    line.push('{');
                }
                let result = std::array::from_fn(|i| {
                    let reg = s.fresh_u32(uniformity);
                    if i > 0 {
                        line.push_str(", ");
                    }
                    let _ = write!(line, "{reg}");
                    reg
                });
                if N > 1 {
                    line.push('}');
                }
                let _ = write!(line, ", {addr}");
                if let Some(policy) = policy {
                    let _ = write!(line, ", {policy}");
                }
                line.push(';');
                s.emit(&line);
                result
            },
        )
    }

    /// Resolve `(base: %rd, offset: %r)` into a PTX memory operand string
    /// without ever incrementing `base` via `add.u64`.
    /// Private to `memory.rs`: callers MUST go through [`Self::emit_global_mem`].
    fn resolve_global_addr(&mut self, base: PtxU64, byte_offset: PtxU32, u: Uniformity) -> String {
        if let Some(&c) = self.const_u32s.get(&byte_offset.0) {
            if c == 0 {
                return format!("[%rd{}]", base.0);
            }
            return format!("[%rd{}+{c}]", base.0);
        }
        let eff = self.fresh_u64_derived(u, base);
        self.emit(&format!(
            "mad.wide.u32 %rd{}, %r{}, 1, %rd{};",
            eff.0, byte_offset.0, base.0
        ));
        format!("[%rd{}]", eff.0)
    }

    /// Resolve `(base: %rd, offset: %r)` into a `%rd` register (required by
    /// `cp.async.cg.shared.global` which takes `[%rd]` without `+imm`).
    /// Private to `memory.rs`: callers MUST go through [`Self::emit_global_mem`].
    fn resolve_global_reg(&mut self, base: PtxU64, byte_offset: PtxU32, u: Uniformity) -> PtxU64 {
        if let Some(&0) = self.const_u32s.get(&byte_offset.0) {
            return base;
        }
        let eff = self.fresh_u64_derived(u, base);
        self.emit(&format!(
            "mad.wide.u32 %rd{}, %r{}, 1, %rd{};",
            eff.0, byte_offset.0, base.0
        ));
        eff
    }
}

impl<'d> PtxEmitter<'d> {
    pub fn ld_global_u64(&self, base: PtxU64, offset: PtxU32) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            "ld_global_u64",
            |s, addr, u| {
                let dst = s.fresh_u64(u, StorageCoherence::DeviceLocal);
                s.emit(&format!("ld.global.u64 {dst}, {addr};"));
                dst
            },
        )
    }

    pub fn ld_global_cv_v2_u32(&self, base: PtxU64, offset: PtxU32) -> [PtxU32; 2] {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            "ld_global_cv_v2_u32",
            |s, addr, u| {
                let [a, b] = std::array::from_fn(|_| s.fresh_u32(u));
                s.emit(&format!("ld.global.cv.v2.u32 {{{a}, {b}}}, {addr};"));
                [a, b]
            },
        )
    }

    /// Masked lanes return zero without touching memory. The cache-volatile
    /// form invalidates stale lines when reading a peer-published window.
    pub fn ld_global_v4_f32(
        &self,
        window: Window16B<PtxU64, PtxU32>,
        cv: bool,
        pred: Option<PtxPred>,
    ) -> [PtxF32; 4] {
        let mut s = self.state.borrow_mut();
        let (base, offset) = (window.base(), window.byte_offset());
        let extra: Vec<ValueKey> = pred
            .into_iter()
            .map(|p| ValueKey::new(RegClass::Pred, p.0))
            .collect();
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(offset),
            PtxGlobalAddrMode::MemOperand,
            &extra,
            "ld_global_v4_f32",
            |s, addr, u| {
                let mut prefix = String::new();
                if let Some(p) = pred {
                    let _ = write!(prefix, "@{p} ");
                }
                let [a, b, c, d] = std::array::from_fn(|_| {
                    let dst = s.fresh_f32(u);
                    if pred.is_some() {
                        s.emit(&format!("mov.f32 {dst}, 0f00000000;"));
                    }
                    dst
                });
                let cache = if cv { ".cv" } else { "" };
                s.emit(&format!(
                    "{prefix}ld.global{cache}.v4.f32 {{{a}, {b}, {c}, {d}}}, {addr};"
                ));
                [a, b, c, d]
            },
        )
    }

    pub fn st_global_v4_f32(
        &self,
        window: Window16B<PtxU64, PtxU32>,
        values: [PtxF32; 4],
        pred: Option<PtxPred>,
    ) {
        self.state.borrow_mut().store_vector(
            window.base(),
            window.byte_offset(),
            values.map(|v| ValueKey::new(RegClass::F32, v.0)),
            pred,
        );
    }

    pub fn st_global_v4_u32(&self, window: Window16B<PtxU64, PtxU32>, values: [PtxU32; 4]) {
        self.state.borrow_mut().store_vector(
            window.base(),
            window.byte_offset(),
            values.map(|v| ValueKey::new(RegClass::U32, v.0)),
            None,
        );
    }

    pub fn st_global_v2_u32(&self, base: PtxU64, offset: PtxU32, values: [PtxU32; 2]) {
        self.state.borrow_mut().store_vector(
            base,
            offset,
            values.map(|v| ValueKey::new(RegClass::U32, v.0)),
            None,
        );
    }
}

impl PtxEmitter<'_> {
    pub(super) fn emit_set_buffer_coherence(
        &self,
        buf_ordinal: usize,
        coherence: StorageCoherence,
    ) {
        let mut s = self.state.borrow_mut();
        let entry = s
            .buf_coherence
            .get_mut(&buf_ordinal)
            .expect("set_buffer_coherence: buffer ordinal out of bounds for kernel ABI");
        *entry = entry.merge(coherence);
    }

    pub(super) fn emit_mark_ptr_system_coherent(&self, ptr: PtxU64) {
        let mut s = self.state.borrow_mut();
        let idx = ptr.0 as usize;
        s.u64_coherence[idx] = s.u64_coherence[idx].merge(StorageCoherence::Awaited);
        if let Some(ord) = s.u64_buf_ordinal[idx] {
            let entry = s
                .buf_coherence
                .get_mut(&ord)
                .expect("mark_ptr_system_coherent: buffer ordinal must be registered");
            *entry = entry.merge(StorageCoherence::Awaited);
        }
    }

    // ---- Hoisted-Base Global & 32-Bit Shared Memory ----

    pub(super) fn emit_add_base_u64(&self, base: PtxU64, byte_delta: PtxU64) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U64, base.0),
            ValueKey::new(RegClass::U64, byte_delta.0),
        ]);
        let dst = s.fresh_u64_derived(u, base);
        s.emit(&format!("add.u64 {dst}, {base}, {byte_delta};"));
        dst
    }

    pub(super) fn emit_ld_global_v4_u32(
        &self,
        window: Window16B<PtxU64, PtxU32>,
        streaming: bool,
    ) -> [PtxU32; 4] {
        self.ld_global_v4_u32_with_mode(
            window,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    pub(super) fn emit_ld_global_v4_u32_with_mode(
        &self,
        window: Window16B<PtxU64, PtxU32>,
        mode: seismic_schedule::AccessMode,
    ) -> [PtxU32; 4] {
        self.state
            .borrow_mut()
            .load_global_words(window.base(), window.byte_offset(), mode)
    }

    pub(super) fn emit_ld_global_v2_u32_with_mode(
        &self,
        base: PtxU64,
        byte_offset: PtxU32,
        mode: seismic_schedule::AccessMode,
    ) -> [PtxU32; 2] {
        self.state
            .borrow_mut()
            .load_global_words(base, byte_offset, mode)
    }

    pub(super) fn emit_ld_global_u8(&self, base: PtxU64, byte_offset: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            "ld_global_u8",
            |s, addr, u| {
                let dst = s.fresh_u32(u);
                s.emit(&format!("ld.global.u8 {dst}, {addr};"));
                dst
            },
        )
    }

    pub(super) fn emit_st_global_u8(&self, base: PtxU64, byte_offset: PtxU32, val: PtxU32) {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Store,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[ValueKey::new(RegClass::U32, val.0)],
            "st_global_u8",
            |s, addr, _| {
                s.emit(&format!("st.global.u8 {addr}, {val};"));
            },
        );
    }

    pub(super) fn emit_ld_global_u16(&self, base: PtxU64, byte_offset: PtxU32) -> PtxU16 {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            "ld_global_u16",
            |s, addr, u| {
                let dst = s.fresh_u16(u);
                s.emit(&format!("ld.global.u16 {dst}, {addr};"));
                dst
            },
        )
    }

    pub(super) fn emit_ld_global_u16_zext(&self, base: PtxU64, byte_offset: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            "ld_global_u16_zext",
            |s, addr, u| {
                let dst = s.fresh_u32(u);
                s.emit(&format!("ld.global.u16 {dst}, {addr};"));
                dst
            },
        )
    }

    pub(super) fn emit_st_global_u16(&self, base: PtxU64, byte_offset: PtxU32, val: PtxU16) {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Store,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[ValueKey::new(RegClass::U16, val.0)],
            "st_global_u16",
            |s, addr, _| {
                s.emit(&format!("st.global.u16 {addr}, {val};"));
            },
        );
    }

    pub(super) fn emit_ld_global_u32(
        &self,
        base: PtxU64,
        byte_offset: PtxU32,
        streaming: bool,
    ) -> PtxU32 {
        self.ld_global_u32_with_mode(
            base,
            byte_offset,
            seismic_schedule::AccessMode::from_streaming(streaming),
        )
    }

    pub(super) fn emit_ld_global_u32_with_mode(
        &self,
        base: PtxU64,
        byte_offset: PtxU32,
        mode: seismic_schedule::AccessMode,
    ) -> PtxU32 {
        self.state
            .borrow_mut()
            .load_global_words::<1>(base, byte_offset, mode)[0]
    }

    pub(super) fn emit_st_global_u32(&self, base: PtxU64, byte_offset: PtxU32, val: PtxU32) {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Store,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[ValueKey::new(RegClass::U32, val.0)],
            "st_global_u32",
            |s, addr, _| {
                s.emit(&format!("st.global.u32 {addr}, {val};"));
            },
        );
    }

    pub(super) fn emit_ld_global_f32(&self, base: PtxU64, byte_offset: PtxU32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            "ld_global_f32",
            |s, addr, u| {
                let dst = s.fresh_f32(u);
                s.emit(&format!("ld.global.f32 {dst}, {addr};"));
                dst
            },
        )
    }

    pub(super) fn emit_st_global_f32(&self, base: PtxU64, byte_offset: PtxU32, val: PtxF32) {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Store,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[ValueKey::new(RegClass::F32, val.0)],
            "st_global_f32",
            |s, addr, _| {
                s.emit(&format!("st.global.f32 {addr}, {val};"));
            },
        );
    }

    pub(super) fn emit_shared_alloc(&self, name: &str, align: u32, bytes: u32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let sym = if s.shared_decls.iter().any(|(n, _, _, _)| n == name) {
            format!("{name}_{}", s.shared_decls.len())
        } else {
            name.to_string()
        };
        let dst = s.fresh_u32_entry(Uniformity::Workgroup);
        s.shared_decls
            .push((sym.clone(), align.max(4), bytes.max(4), dst.0));
        s.emit_prolog(&format!("mov.u32 {dst}, {sym};"));
        dst
    }

    pub(super) fn emit_ld_shared_u16(&self, smem_offset: PtxU32) -> Result<PtxU16, String> {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let dst = s.fresh_u16(u);
        s.emit(&format!("ld.shared.u16 {dst}, [{smem_offset}];"));
        Ok(dst)
    }

    pub(super) fn emit_st_shared_u16(
        &self,
        smem_offset: PtxU32,
        val: PtxU16,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        let _ = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_offset.0),
            ValueKey::new(RegClass::U16, val.0),
        ]);
        s.emit(&format!("st.shared.u16 [{smem_offset}], {val};"));
        Ok(())
    }

    pub(super) fn emit_ld_shared_u32(&self, smem_offset: PtxU32) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let dst = s.fresh_u32(u);
        s.emit(&format!("ld.shared.u32 {dst}, [{smem_offset}];"));
        dst
    }

    pub(super) fn emit_supports_native_ld_shared_u32x4(&self) -> bool {
        true
    }

    pub(super) fn emit_ld_shared_u32x4_native(
        &self,
        smem_offset: PtxU32,
    ) -> Result<[PtxU32; 4], String> {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let r0 = s.fresh_u32(u);
        let r1 = s.fresh_u32(u);
        let r2 = s.fresh_u32(u);
        let r3 = s.fresh_u32(u);
        s.emit(&format!(
            "ld.shared.v4.u32 {{{r0}, {r1}, {r2}, {r3}}}, [{smem_offset}];"
        ));
        Ok([r0, r1, r2, r3])
    }

    pub(super) fn emit_ld_shared_u32x4(&self, smem_offset: PtxU32) -> [PtxU32; 4] {
        self.ld_shared_u32x4_native(smem_offset)
            .expect("PTX supports native ld.shared.v4.u32")
    }

    pub(super) fn emit_st_shared_u32(&self, smem_offset: PtxU32, val: PtxU32) {
        let mut s = self.state.borrow_mut();
        let _ = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_offset.0),
            ValueKey::new(RegClass::U32, val.0),
        ]);
        s.emit(&format!("st.shared.u32 [{smem_offset}], {val};"));
    }

    pub(super) fn emit_ld_shared_f32(&self, smem_offset: PtxU32) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let u = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_offset.0));
        let dst = s.fresh_f32(u);
        s.emit(&format!("ld.shared.f32 {dst}, [{smem_offset}];"));
        dst
    }

    pub(super) fn emit_st_shared_f32(&self, smem_offset: PtxU32, val: PtxF32) {
        let mut s = self.state.borrow_mut();
        let _ = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_offset.0),
            ValueKey::new(RegClass::F32, val.0),
        ]);
        s.emit(&format!("st.shared.f32 [{smem_offset}], {val};"));
    }

    pub(super) fn emit_cp_async_g2s_16b(
        &self,
        smem_offset: PtxU32,
        window: Window16B<PtxU64, PtxU32>,
        pred: PtxPred,
    ) -> Result<(), String> {
        let global_base = window.base();
        let global_byte_offset = window.byte_offset();
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::CP_ASYNC, "cp.async.cg.shared.global")?;
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            global_base,
            Some(global_byte_offset),
            PtxGlobalAddrMode::RegOnly,
            &[
                ValueKey::new(RegClass::U32, smem_offset.0),
                ValueKey::new(RegClass::Pred, pred.0),
            ],
            "cp_async_g2s_16b",
            |s, g_addr, u| {
                let src_size = s.fresh_u32(u);
                // Use 4-operand `cp.async.cg` with `src-size = pred ? 16 : 0` so predicated-off
                // rows / K-tails are hardware zero-filled in SMEM without dereferencing `[%rd]`.
                s.emit(&format!("selp.u32 {src_size}, 16, 0, {pred};"));
                s.emit(&format!(
                    "cp.async.cg.shared.global [{smem_offset}], {g_addr}, 16, {src_size};"
                ));
            },
        );
        Ok(())
    }

    pub(super) fn emit_cp_async_commit(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::CP_ASYNC, "cp.async.commit_group")?;
        s.emit("cp.async.commit_group;");
        Ok(())
    }

    pub(super) fn emit_cp_async_wait_group(&self, max_pending: u32) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::CP_ASYNC, "cp.async.wait_group")?;
        s.emit(&format!("cp.async.wait_group {max_pending};"));
        Ok(())
    }

    pub(super) fn emit_ld_const_u32_table(
        &self,
        name: &str,
        values: &[u32],
        idx: PtxU32,
    ) -> Result<PtxU32, String> {
        let mut s = self.state.borrow_mut();
        let u = s.verifier.use_val(ValueKey::new(RegClass::U32, idx.0));
        s.const_u32_tables
            .entry(name.to_string())
            .or_insert_with(|| values.to_vec());
        let off = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        let base = s.fresh_u64(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
        let addr = s.fresh_u64(u, StorageCoherence::DeviceLocal);
        let dst = s.fresh_u32(u);
        s.emit(&format!("mul.wide.u32 {off}, {idx}, 4;"));
        s.emit(&format!("mov.u64 {base}, {name};"));
        s.emit(&format!("add.u64 {addr}, {base}, {off};"));
        s.emit(&format!("ld.const.u32 {dst}, [{addr}];"));
        Ok(dst)
    }
}
