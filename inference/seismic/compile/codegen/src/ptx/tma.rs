use super::memory::{PtxGlobalAddrMode, PtxGlobalMemKind};
use super::*;

impl PtxEmitter<'_> {
    // ---- SM90a+ Hopper/Blackwell 1-CTA TMA, mbarrier & Warpgroup Register Reallocation ----

    pub(super) fn emit_supports_tma_warp_spec(&self) -> bool {
        let t = self.state.borrow().target;
        PtxInstReq::TMA_SM90.is_supported_on(t)
    }

    pub(super) fn emit_load_tma_desc(&self, ordinal: usize) -> Result<PtxU64, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "load_tma_desc")?;
        s.record_tma_desc(ordinal);
        let raw = s.fresh_u64(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
        let dst = s.fresh_u64(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
        s.emit(&format!("mov.u64 {raw}, tma_desc_{ordinal};"));
        s.emit(&format!("cvta.param.u64 {dst}, {raw};"));
        Ok(dst)
    }

    pub(super) fn emit_elect_one_sync(&self) -> Result<PtxPred, String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "elect.sync")?;
        s.verifier.check_subgroup_op("elect.sync");
        let mask = s.active_warp_mask();
        let dst = s.fresh_pred(Uniformity::Thread);
        s.emit(&format!("elect.sync _|{dst}, 0x{mask:08x};"));
        Ok(dst)
    }

    pub(super) fn emit_set_max_nreg_dec(&self, regs: u32) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::SETMAXNREG_SM90A, "setmaxnreg.dec")?;
        if !(24..=256).contains(&regs) || regs % 8 != 0 {
            return Err(format!(
                "setmaxnreg.dec requires regs in 24..=256 divisible by 8, got {regs}"
            ));
        }
        s.uses_setmaxnreg = true;
        s.emit(&format!("setmaxnreg.dec.sync.aligned.u32 {regs};"));
        Ok(())
    }

    pub(super) fn emit_set_max_nreg_inc(&self, regs: u32) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::SETMAXNREG_SM90A, "setmaxnreg.inc")?;
        if !(24..=256).contains(&regs) || regs % 8 != 0 {
            return Err(format!(
                "setmaxnreg.inc requires regs in 24..=256 divisible by 8, got {regs}"
            ));
        }
        s.uses_setmaxnreg = true;
        s.emit(&format!("setmaxnreg.inc.sync.aligned.u32 {regs};"));
        Ok(())
    }

    pub(super) fn emit_fence_proxy_async_shared_cta(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "fence.proxy.async.shared::cta")?;
        s.emit("fence.proxy.async.shared::cta;");
        Ok(())
    }

    pub(super) fn emit_mbarrier_init(
        &self,
        smem_mbar: PtxU32,
        arrive_count: u32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "mbarrier.init")?;
        if arrive_count == 0 || arrive_count >= (1 << 20) {
            return Err(format!(
                "mbarrier.init arrive_count must be in 1..(2^20), got {arrive_count}"
            ));
        }
        let _ = s
            .verifier
            .use_val(ValueKey::new(RegClass::U32, smem_mbar.0));
        s.emit(&format!(
            "mbarrier.init.shared::cta.b64 [{smem_mbar}], {arrive_count};"
        ));
        Ok(())
    }

    pub(super) fn emit_mbarrier_arrive_expect_tx(
        &self,
        smem_mbar: PtxU32,
        tx_bytes: u32,
        pred: PtxPred,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "mbarrier.arrive.expect_tx")?;
        let _ = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_mbar.0),
            ValueKey::new(RegClass::Pred, pred.0),
        ]);
        // `.relaxed` on `mbarrier.arrive.expect_tx` was introduced in PTX ISA 8.6.
        // Emit `.release` (PTX 8.0+) when `driver_max_ptx < (8, 6)` so `TMA_SM90`
        // never fails `ptxas` on PTX 8.0–8.5, and `.relaxed` only when `>= (8, 6)`.
        let sem = if s.target.driver_max_ptx >= (8, 6) {
            if (8, 6) > s.min_ptx_version {
                s.min_ptx_version = (8, 6);
            }
            "relaxed"
        } else {
            "release"
        };
        s.emit(&format!(
            "@{pred} mbarrier.arrive.expect_tx.{sem}.cta.shared::cta.b64 _, [{smem_mbar}], {tx_bytes};"
        ));
        Ok(())
    }

    pub(super) fn emit_mbarrier_arrive(
        &self,
        smem_mbar: PtxU32,
        pred: PtxPred,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "mbarrier.arrive")?;
        let _ = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_mbar.0),
            ValueKey::new(RegClass::Pred, pred.0),
        ]);
        s.emit(&format!(
            "@{pred} mbarrier.arrive.release.cta.shared::cta.b64 _, [{smem_mbar}];"
        ));
        Ok(())
    }

    pub(super) fn emit_mbarrier_wait_parity(
        &self,
        smem_mbar: PtxU32,
        phase: PtxU32,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "mbarrier.try_wait.parity")?;
        let _ = s.verifier.join_uses(&[
            ValueKey::new(RegClass::U32, smem_mbar.0),
            ValueKey::new(RegClass::U32, phase.0),
        ]);
        let sites = &mut s.verifier.barrier_sites.async_wait;
        *sites = sites
            .checked_add(1)
            .expect("too many emitted mbarrier wait sites");
        let lbl = s.fresh_label("mbar_wait");
        let rdy = s.fresh_pred(Uniformity::Thread);
        s.emit(&format!("{lbl}:"));
        s.emit(&format!(
            "mbarrier.try_wait.parity.acquire.cta.shared::cta.b64 {rdy}, [{smem_mbar}], {phase};"
        ));
        s.emit(&format!("@!{rdy} bra {lbl};"));
        Ok(())
    }

    pub(super) fn emit_cp_async_bulk_tensor_2d(
        &self,
        smem_dst: PtxU32,
        tma_desc: PtxU64,
        coord0: PtxU32,
        coord1: PtxU32,
        smem_mbar: PtxU32,
        pred: PtxPred,
    ) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::TMA_SM90, "cp.async.bulk.tensor.2d")?;
        s.emit_global_mem(
            PtxGlobalMemKind::Load,
            tma_desc,
            None,
            PtxGlobalAddrMode::TmaDescriptor,
            &[
                ValueKey::new(RegClass::U32, smem_dst.0),
                ValueKey::new(RegClass::U32, coord0.0),
                ValueKey::new(RegClass::U32, coord1.0),
                ValueKey::new(RegClass::U32, smem_mbar.0),
                ValueKey::new(RegClass::Pred, pred.0),
            ],
            "cp.async.bulk.tensor.2d",
            |s, desc_str, _| {
                s.emit(&format!(
                    "@{pred} cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [{smem_dst}], [{desc_str}, {{{coord0}, {coord1}}}], [{smem_mbar}];"
                ));
            },
        );
        Ok(())
    }
}
