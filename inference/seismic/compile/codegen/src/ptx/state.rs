use super::*;

impl<'d> PtxState<'d> {
    pub(super) fn new(target: PtxTarget<'d>, kernel_name: String, abi: PtxAbi) -> Self {
        let mut verifier = EmissionVerifier::new_strict();
        if !target.is_supported_floor() {
            verifier.record_error(VerifyError::UnsupportedIsa {
                target: target.target_str(false),
                required: format!("sm_{PTX_MIN_SM_FLOOR} (Volta semantic floor)"),
                op: "PtxEmitter::new",
            });
        }
        let baseline = match target.try_baseline_ptx_version() {
            Some(v) => v,
            None => {
                if target.is_supported_floor() {
                    verifier.record_error(VerifyError::UnsupportedIsa {
                        target: target.target_str(false),
                        required: "known SM architecture or explicit DeviceSpec".to_string(),
                        op: "PtxEmitter::new",
                    });
                }
                PtxInstReq::BASELINE_SM70.min_ptx
            }
        };
        let min_ptx_version = if target.driver_max_ptx < baseline {
            PtxInstReq::BASELINE_SM70.min_ptx
        } else {
            baseline
        };
        let mut buf_coherence = HashMap::new();
        match &abi {
            PtxAbi::Direct(d) => {
                for ord in 0..d.buffer_count {
                    buf_coherence.insert(ord, StorageCoherence::DeviceLocal);
                }
            }
            PtxAbi::Explicit(params) => {
                for &p in params {
                    if let PtxParam::Buf(ord) = p {
                        buf_coherence.insert(ord, StorageCoherence::DeviceLocal);
                    }
                }
            }
        }
        Self {
            target,
            requires_arch_suffix: false,
            min_ptx_version,
            abi,
            kernel_name,
            meta: None,
            buf_coherence,
            u64_buf_ordinal: Vec::new(),
            u64_coherence: Vec::new(),
            tma_ordinals: Vec::new(),
            shared_decls: Vec::new(),
            uses_setmaxnreg: false,
            u16_cnt: 0,
            u32_cnt: 0,
            s32_cnt: 0,
            u64_cnt: 0,
            f32_cnt: 0,
            f16x2_cnt: 0,
            bf16x2_cnt: 0,
            pred_cnt: 0,
            b8_cnt: 0,
            label_cnt: 0,
            const_u32s: HashMap::new(),
            const_u32_tables: std::collections::BTreeMap::new(),
            evict_first_policy: None,
            evict_last_policy: None,
            exact_math: false,
            prolog: String::with_capacity(512),
            body: String::with_capacity(4096),
            indent: 1,
            verifier,
            pdl_phase: PdlPhase::Disabled,
            pdl_independent_bufs: HashSet::new(),
            explicit_pdl_wait_emitted: false,
            explicit_pdl_launch_emitted: false,
        }
    }

    pub(super) fn emit_prolog(&mut self, line: &str) {
        self.prolog.push_str("    ");
        self.prolog.push_str(line);
        self.prolog.push('\n');
    }

    /// Central declarative ISA gate validating BOTH device SM (including
    /// non-monotonic `a`-suffix families) and `driver_max_ptx`, and
    /// monotonically raising `min_ptx_version` and `requires_arch_suffix`.
    pub(super) fn admit_isa(&mut self, req: PtxInstReq) -> bool {
        if !req.is_supported_on(self.target) {
            return false;
        }
        self.min_ptx_version = self.min_ptx_version.max(req.min_ptx);
        self.requires_arch_suffix |= req.requires_arch_suffix;
        true
    }

    pub(super) fn check_isa_req(
        &mut self,
        req: PtxInstReq,
        op: &'static str,
    ) -> Result<(), String> {
        if !self.admit_isa(req) {
            return Err(format!(
                "PTX op `{op}` requires {} / ptx {}.{}, unsupported on {} (driver_max_ptx={}.{})",
                req.arch,
                req.min_ptx.0,
                req.min_ptx.1,
                self.target.target_str(false),
                self.target.driver_max_ptx.0,
                self.target.driver_max_ptx.1,
            ));
        }
        Ok(())
    }

    /// Non-Result ISA gate for infallible `SimtBuilder` ops: records a verification
    /// error so `try_finish_module()` fails closed.
    pub(super) fn require_isa_or_record(&mut self, req: PtxInstReq, op: &'static str) {
        if !self.admit_isa(req) {
            self.verifier.record_error(VerifyError::UnsupportedIsa {
                target: format!(
                    "{} (driver_max_ptx={}.{})",
                    self.target.target_str(false),
                    self.target.driver_max_ptx.0,
                    self.target.driver_max_ptx.1,
                ),
                required: format!("{} / ptx {}.{}", req.arch, req.min_ptx.0, req.min_ptx.1),
                op,
            });
        }
    }

    /// Active warp lane mask `(1 << min(32, block_threads)) - 1` (single owner
    /// for `bar.warp.sync`, `elect.sync`, and `shfl.sync.idx`).
    pub(super) fn active_warp_mask(&self) -> u32 {
        let active_lanes = self
            .meta
            .map(|m| m.block_threads)
            .filter(|&bt| bt > 0 && bt < 32)
            .unwrap_or(32);
        if active_lanes >= 32 {
            0xffff_ffffu32
        } else {
            (1u32 << active_lanes) - 1
        }
    }

    pub(super) fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.label_cnt;
        self.label_cnt += 1;
        format!("L_{prefix}_{id}")
    }

    pub(super) fn emit(&mut self, line: &str) {
        for _ in 0..self.indent {
            self.body.push_str("    ");
        }
        self.body.push_str(line);
        self.body.push('\n');
    }
}
