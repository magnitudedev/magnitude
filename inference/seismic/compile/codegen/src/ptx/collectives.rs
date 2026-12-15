use super::memory::{PtxGlobalAddrMode, PtxGlobalMemKind};
use super::*;

fn scope_str(scope: MemScope) -> &'static str {
    match scope {
        MemScope::Subgroup | MemScope::Workgroup => "cta",
        MemScope::Device => "gpu",
        MemScope::System => "sys",
    }
}

impl<'d> PtxEmitter<'d> {
    pub fn nanosleep(&self, ns: u32) {
        self.state
            .borrow_mut()
            .emit(&format!("nanosleep.u32 {ns};"));
    }

    pub fn fence_sc(&self, scope: MemScope) {
        self.state
            .borrow_mut()
            .emit(&format!("fence.sc.{};", scope_str(scope)));
    }

    pub fn store_release_u32(
        &self,
        scope: MemScope,
        base: PtxU64,
        offset: PtxU32,
        val: PtxU32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Store,
            base,
            Some(offset),
            PtxGlobalAddrMode::MemOperand,
            &[ValueKey::new(RegClass::U32, val.0)],
            "store_release_u32",
            |s, addr, _| {
                s.emit(&format!(
                    "st.release.{}.global.u32 {addr}, {val};",
                    scope_str(scope)
                ));
            },
        );
        Ok(())
    }
}

impl PtxEmitter<'_> {
    // ---- Atomics, Protocol & Subgroup ----

    pub(super) fn emit_load_acquire_u32(
        &self,
        scope: MemScope,
        base: PtxU64,
        byte_offset: PtxU32,
    ) -> Result<PtxU32, String> {
        let mut s = self.state.borrow_mut();
        let dst = s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            "load_acquire_u32",
            |s, addr, _| {
                // Even identical addresses can observe different publication epochs.
                let dst = s.fresh_u32(Uniformity::Thread);
                s.emit(&format!(
                    "ld.acquire.{}.global.u32 {dst}, {addr};",
                    scope_str(scope),
                ));
                dst
            },
        );
        Ok(dst)
    }

    pub(super) fn emit_load_acquire_u64(
        &self,
        scope: MemScope,
        base: PtxU64,
        byte_offset: PtxU32,
    ) -> Result<PtxU64, String> {
        let mut s = self.state.borrow_mut();
        let dst = s.emit_global_mem(
            PtxGlobalMemKind::Load,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[],
            "load_acquire_u64",
            |s, addr, _| {
                // Even identical addresses can observe different publication epochs.
                let dst = s.fresh_u64(Uniformity::Thread, StorageCoherence::DeviceLocal);
                s.emit(&format!(
                    "ld.acquire.{}.global.u64 {dst}, {addr};",
                    scope_str(scope),
                ));
                dst
            },
        );
        Ok(dst)
    }

    pub(super) fn emit_store_release_u64(
        &self,
        scope: MemScope,
        base: PtxU64,
        byte_offset: PtxU32,
        val: PtxU64,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.emit_global_mem(
            PtxGlobalMemKind::Store,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &[ValueKey::new(RegClass::U64, val.0)],
            "store_release_u64",
            |s, addr, _| {
                s.emit(&format!(
                    "st.release.{}.global.u64 {addr}, {val};",
                    scope_str(scope),
                ));
            },
        );
        Ok(())
    }

    pub(super) fn emit_atomic_rmw_u32(
        &self,
        op: AtomicRmw,
        scope: MemScope,
        base: PtxU64,
        byte_offset: PtxU32,
        val: PtxU32,
        cmp: Option<PtxU32>,
    ) -> Result<PtxU32, String> {
        let cmp_reg = if op == AtomicRmw::CasU32 {
            Some(cmp.ok_or_else(|| "AtomicRmw::CasU32 requires cmp operand".to_string())?)
        } else {
            None
        };
        let mut extra_uses = vec![ValueKey::new(RegClass::U32, val.0)];
        if let Some(c) = cmp_reg {
            extra_uses.push(ValueKey::new(RegClass::U32, c.0));
        }
        let mut s = self.state.borrow_mut();
        let sc = scope_str(scope);
        let dst = s.emit_global_mem(
            PtxGlobalMemKind::AtomicRmw,
            base,
            Some(byte_offset),
            PtxGlobalAddrMode::MemOperand,
            &extra_uses,
            "atomic_rmw_u32",
            |s, addr, _| match op {
                AtomicRmw::AddU32 => {
                    let dst = s.fresh_u32(Uniformity::Thread);
                    s.emit(&format!(
                        "atom.acq_rel.{sc}.global.add.u32 {dst}, {addr}, {val};"
                    ));
                    dst
                }
                AtomicRmw::ExchU32 => {
                    let dst = s.fresh_u32(Uniformity::Thread);
                    s.emit(&format!(
                        "atom.acq_rel.{sc}.global.exch.b32 {dst}, {addr}, {val};"
                    ));
                    dst
                }
                AtomicRmw::CasU32 => {
                    let c = cmp_reg.expect("checked above");
                    let dst = s.fresh_u32(Uniformity::Thread);
                    s.emit(&format!(
                        "atom.acq_rel.{sc}.global.cas.b32 {dst}, {addr}, {c}, {val};"
                    ));
                    dst
                }
                AtomicRmw::MaxU32 => {
                    let dst = s.fresh_u32(Uniformity::Thread);
                    s.emit(&format!(
                        "atom.acq_rel.{sc}.global.max.u32 {dst}, {addr}, {val};"
                    ));
                    dst
                }
                AtomicRmw::MinU32 => {
                    let dst = s.fresh_u32(Uniformity::Thread);
                    s.emit(&format!(
                        "atom.acq_rel.{sc}.global.min.u32 {dst}, {addr}, {val};"
                    ));
                    dst
                }
                AtomicRmw::MaxS32 | AtomicRmw::MinS32 => {
                    let op_str = if op == AtomicRmw::MaxS32 {
                        "max.s32"
                    } else {
                        "min.s32"
                    };
                    let s_val = s.fresh_s32(Uniformity::Thread);
                    let s_dst = s.fresh_s32(Uniformity::Thread);
                    let dst = s.fresh_u32(Uniformity::Thread);
                    s.emit(&format!("mov.b32 {s_val}, {val};"));
                    s.emit(&format!(
                        "atom.acq_rel.{sc}.global.{op_str} {s_dst}, {addr}, {s_val};"
                    ));
                    s.emit(&format!("mov.b32 {dst}, {s_dst};"));
                    dst
                }
            },
        );
        Ok(dst)
    }

    pub(super) fn emit_barrier_explicit(
        &self,
        exec: ExecScope,
        mem: MemScope,
        _order: MemOrder,
        domain: MemDomain,
    ) {
        let mut s = self.state.borrow_mut();
        s.verifier.check_barrier(exec);
        let membar = if domain != MemDomain::Shared {
            match mem {
                MemScope::Subgroup | MemScope::Workgroup => None,
                MemScope::Device => Some("membar.gl;"),
                MemScope::System => Some("membar.sys;"),
            }
        } else {
            None
        };
        if let Some(mb) = membar {
            s.emit(mb);
        }
        match exec {
            ExecScope::Workgroup => s.emit("bar.sync 0;"),
            ExecScope::Subgroup => {
                let mask = s.active_warp_mask();
                s.emit(&format!("bar.warp.sync 0x{mask:08x};"));
            }
        }
        if let Some(mb) = membar {
            s.emit(mb);
        }
    }
}
