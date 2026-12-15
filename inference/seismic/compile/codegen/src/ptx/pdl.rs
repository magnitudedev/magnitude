use super::*;

impl<'d> PtxState<'d> {
    pub(super) fn check_pdl_global_load(&mut self, base: PtxU64, op: &'static str) {
        if self.pdl_phase == PdlPhase::PreWait {
            let is_independent = self.u64_buf_ordinal[base.0 as usize]
                .is_some_and(|ord| self.pdl_independent_bufs.contains(&ord));
            if !is_independent {
                self.verifier
                    .record_error(VerifyError::PdlDependentLoadBeforeWait { op });
            }
        }
    }

    pub(super) fn check_pdl_global_store(&mut self, op: &'static str) {
        match self.pdl_phase {
            PdlPhase::PreWait => self
                .verifier
                .record_error(VerifyError::PdlStoreBeforeWait { op }),
            PdlPhase::PostLaunchDependents => self
                .verifier
                .record_error(VerifyError::PdlStoreAfterLaunchDependents { op }),
            PdlPhase::Disabled | PdlPhase::PostWait => {}
        }
    }
}

impl<'d> PtxEmitter<'d> {
    /// Current Programmatic Dependent Launch phase ([`PdlPhase`]).
    pub fn pdl_phase(&self) -> PdlPhase {
        self.state.borrow().pdl_phase
    }

    /// Enter `PdlPhase::PreWait` for phase-typed PDL prologue overlap (`sm_90+`, PTX 8.3+).
    ///
    /// Until [`Self::pdl_wait`] is called, only pure arithmetic, entry-hoisted param/base
    /// loads, `shared_alloc`, and loads from buffers explicitly marked via
    /// [`Self::mark_buf_pdl_independent`] are permitted; dependent global loads and
    /// all global stores fail closed.
    pub fn begin_pdl_prologue(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::PDL_SM90, "begin_pdl_prologue")?;
        s.pdl_phase = PdlPhase::PreWait;
        Ok(())
    }

    /// Mark buffer `ordinal` as PDL-independent (e.g., read-only model weights) so
    /// loads from it are legal during [`PdlPhase::PreWait`].
    pub fn mark_buf_pdl_independent(&self, ordinal: usize) {
        self.state.borrow_mut().pdl_independent_bufs.insert(ordinal);
    }

    /// Emit `griddepcontrol.wait;` inline and transition `PdlPhase::PreWait -> PostWait`.
    pub fn pdl_wait(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::PDL_SM90, "griddepcontrol.wait")?;
        s.emit("griddepcontrol.wait;");
        s.pdl_phase = PdlPhase::PostWait;
        s.explicit_pdl_wait_emitted = true;
        Ok(())
    }

    /// Emit `griddepcontrol.launch_dependents;` inline and transition to
    /// `PdlPhase::PostLaunchDependents` (forbidding any subsequent global stores).
    pub fn pdl_launch_dependents(&self) -> Result<(), String> {
        let mut s = self.state.borrow_mut();
        s.check_isa_req(PtxInstReq::PDL_SM90, "griddepcontrol.launch_dependents")?;
        s.emit("griddepcontrol.launch_dependents;");
        s.pdl_phase = PdlPhase::PostLaunchDependents;
        s.explicit_pdl_launch_emitted = true;
        Ok(())
    }
}
