//! Structural IR & emission verification primitives shared across all four
//! `seismic-codegen` targets (CUDA PTX, Vulkan SPIR-V, Apple Metal MSL, CPU SIMD).
//!
//! Single-owner enforcement of:
//! - [`Uniformity`] lattice (`Workgroup < Subgroup < Thread`) across structured control flow.
//! - [`ScopeTree`] lexical/CFG dominance (in strictly structured control flow,
//!   dominance is identical to scope-tree ancestry).
//! - Explicit masked-shuffle participation (`shfl_bfly_f32_masked`) without silent mask drops.
//! - [`PdlPhase`] phase-typed Programmatic Dependent Launch (`griddepcontrol.wait` /
//!   `griddepcontrol.launch_dependents`) preventing dependent global loads before `wait`.

use std::collections::HashMap;
use std::fmt;

use crate::ExecScope;

/// Execution uniformity lattice (`Workgroup < Subgroup < Thread`).
///
/// Join (least upper bound) is `max(a, b)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Uniformity {
    /// Identical across all threads in the CTA / workgroup (constants, kernel
    /// parameters, `ctaid_*`, uniform loads, arithmetic on Workgroup values).
    Workgroup = 0,
    /// Identical across all lanes in a subgroup / warp (`tid_x / subgroup_size`,
    /// subgroup broadcast).
    Subgroup = 1,
    /// Varies per thread (`tid_x`, thread-indexed loads, arithmetic on Thread values).
    Thread = 2,
}

impl Uniformity {
    /// Least upper bound in the uniformity lattice.
    #[inline]
    pub const fn join(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }
}

/// Identifier of a structured lexical / CFG scope inside an emitter.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ScopeId(pub u32);

/// Tree of structured lexical/CFG scopes (`parent[scope_id]`).
///
/// Because [`crate::SimtBuilder`] exposes only strictly structured control flow
/// (`if_else`, `for_loop_u32`, `while_loop`, no early return or unstructured `goto`),
/// CFG dominance is identical to ancestry in this tree.
#[derive(Clone, Debug)]
pub struct ScopeTree {
    parent: Vec<Option<ScopeId>>,
    uniformity: Vec<Uniformity>,
    stack: Vec<ScopeId>,
}

impl Default for ScopeTree {
    fn default() -> Self {
        Self::new()
    }
}

impl ScopeTree {
    pub fn new() -> Self {
        Self {
            parent: vec![None],
            uniformity: vec![Uniformity::Workgroup],
            stack: vec![ScopeId(0)],
        }
    }

    #[inline]
    pub const fn entry_scope(&self) -> ScopeId {
        ScopeId(0)
    }

    #[inline]
    pub fn current_scope(&self) -> ScopeId {
        *self.stack.last().expect("ScopeTree stack is never empty")
    }

    #[inline]
    pub fn current_uniformity(&self) -> Uniformity {
        self.uniformity[self.current_scope().0 as usize]
    }

    /// Nesting depth (`0` at kernel entry scope).
    #[inline]
    pub fn depth(&self) -> usize {
        self.stack.len().saturating_sub(1)
    }

    /// Push a new child scope whose control-flow uniformity is
    /// `current_uniformity().join(branch_uniformity)`.
    pub fn push_scope(&mut self, branch_uniformity: Uniformity) -> ScopeId {
        let cur = self.current_scope();
        let next_u = self.uniformity[cur.0 as usize].join(branch_uniformity);
        let id = ScopeId(self.parent.len() as u32);
        self.parent.push(Some(cur));
        self.uniformity.push(next_u);
        self.stack.push(id);
        id
    }

    /// Pop the active child scope back to its parent (no-op at root entry scope).
    pub fn pop_scope(&mut self) {
        if self.stack.len() > 1 {
            self.stack.pop();
        }
    }

    /// Returns `true` iff scope `a` dominates scope `b` (`a` is an ancestor of `b`
    /// in the structured scope tree).
    pub fn dominates(&self, a: ScopeId, mut b: ScopeId) -> bool {
        loop {
            if a == b {
                return true;
            }
            match self.parent.get(b.0 as usize).copied().flatten() {
                Some(p) => b = p,
                None => return false,
            }
        }
    }
}

/// Register class tag for emitter-agnostic dominance & uniformity tracking.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegClass {
    U16,
    U32,
    S32,
    U64,
    F32,
    F16x2,
    BF16x2,
    Pred,
}

/// Emitter-agnostic value identifier `(RegClass, id)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ValueKey {
    pub class: RegClass,
    pub id: u32,
}

impl ValueKey {
    #[inline]
    pub const fn new(class: RegClass, id: u32) -> Self {
        Self { class, id }
    }
}

/// Phase-typed Programmatic Dependent Launch (PDL) state for Hopper/Blackwell (`sm_90+`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PdlPhase {
    /// PDL disabled (or using legacy automatic prologue/epilogue wrapping).
    #[default]
    Disabled,
    /// Before `griddepcontrol.wait`: only pure arithmetic, `tid_x`/`ctaid_*`,
    /// `load_param_*`, `load_buf_base`, `shared_alloc`, and reads from buffers
    /// explicitly marked PDL-independent are legal. Any dependent global load
    /// or global store fails closed.
    PreWait,
    /// After `griddepcontrol.wait`: all memory operations are legal.
    PostWait,
    /// After `griddepcontrol.launch_dependents`: only epilogue cleanup / `ret`;
    /// any global store fails closed.
    PostLaunchDependents,
}

/// Structural verification violation caught by [`EmissionVerifier`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerifyError {
    DivergentBarrier {
        exec: ExecScope,
        cf_uniformity: Uniformity,
    },
    DivergentSubgroupOp {
        op: &'static str,
        cf_uniformity: Uniformity,
    },
    InvalidShuffleMask {
        backend: &'static str,
        offset: u32,
        subgroup_size: u32,
        member_mask: u32,
    },
    UnsupportedPartialShuffleMask {
        backend: &'static str,
        member_mask: u32,
        expected_full_mask: u32,
    },
    NonDominatingUse {
        key: ValueKey,
        def_scope: ScopeId,
        use_scope: ScopeId,
    },
    UndefinedValue {
        key: ValueKey,
        use_scope: ScopeId,
    },
    PdlDependentLoadBeforeWait {
        op: &'static str,
    },
    PdlStoreBeforeWait {
        op: &'static str,
    },
    PdlStoreAfterLaunchDependents {
        op: &'static str,
    },
    UnsupportedIsa {
        target: String,
        required: String,
        op: &'static str,
    },
    BudgetExceeded {
        resource: &'static str,
        used: u32,
        limit: u32,
    },
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DivergentBarrier {
                exec,
                cf_uniformity,
            } => write!(
                f,
                "divergent {exec:?} Barrier in {cf_uniformity:?}-uniform control flow"
            ),
            Self::DivergentSubgroupOp { op, cf_uniformity } => write!(
                f,
                "divergent subgroup op `{op}` in {cf_uniformity:?}-uniform control flow"
            ),
            Self::InvalidShuffleMask {
                backend,
                offset,
                subgroup_size,
                member_mask,
            } => write!(
                f,
                "invalid shuffle on {backend}: offset={offset}, subgroup_size={subgroup_size}, member_mask=0x{member_mask:08x}"
            ),
            Self::UnsupportedPartialShuffleMask {
                backend,
                member_mask,
                expected_full_mask,
            } => write!(
                f,
                "{backend} cannot silently drop partial shuffle member_mask 0x{member_mask:08x} (expected full active subgroup mask 0x{expected_full_mask:08x})"
            ),
            Self::NonDominatingUse {
                key,
                def_scope,
                use_scope,
            } => write!(
                f,
                "non-dominating use of {:?}#{} (defined in scope {}, used in scope {})",
                key.class, key.id, def_scope.0, use_scope.0
            ),
            Self::UndefinedValue { key, use_scope } => write!(
                f,
                "use of unregistered/undefined {:?}#{} in scope {}",
                key.class, key.id, use_scope.0
            ),
            Self::PdlDependentLoadBeforeWait { op } => write!(
                f,
                "PDL violation: dependent global load `{op}` attempted in PdlPhase::PreWait before griddepcontrol.wait"
            ),
            Self::PdlStoreBeforeWait { op } => write!(
                f,
                "PDL violation: global store/atomic `{op}` attempted in PdlPhase::PreWait before griddepcontrol.wait"
            ),
            Self::PdlStoreAfterLaunchDependents { op } => write!(
                f,
                "PDL violation: global store/atomic `{op}` attempted in PdlPhase::PostLaunchDependents after griddepcontrol.launch_dependents"
            ),
            Self::UnsupportedIsa {
                target,
                required,
                op,
            } => write!(
                f,
                "unsupported ISA op `{op}` on target `{target}` (requires {required})"
            ),
            Self::BudgetExceeded {
                resource,
                used,
                limit,
            } => write!(
                f,
                "{resource} budget exceeded: used {used} bytes > limit {limit} bytes"
            ),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct DefInfo {
    scope: ScopeId,
    uniformity: Uniformity,
    mutable: bool,
}

/// Shared structural verifier embedded inside each emitter's `*State`.
#[derive(Clone, Debug, Default)]
pub struct EmissionVerifier {
    pub scopes: ScopeTree,
    defs: HashMap<ValueKey, DefInfo>,
    errors: Vec<VerifyError>,
    strict_defs: bool,
}

impl EmissionVerifier {
    pub fn new() -> Self {
        Self {
            scopes: ScopeTree::new(),
            defs: HashMap::new(),
            errors: Vec::new(),
            strict_defs: false,
        }
    }

    /// Strict verifier where every `use_val` / `assign_mutable` target must have
    /// been registered via `define` / `define_at_entry` / `define_mutable` (zero
    /// silent fallback on unknown `ValueKey`s).
    pub fn new_strict() -> Self {
        Self {
            scopes: ScopeTree::new(),
            defs: HashMap::new(),
            errors: Vec::new(),
            strict_defs: true,
        }
    }

    /// Record a value defined in the current scope.
    pub fn define(&mut self, key: ValueKey, uniformity: Uniformity) {
        let scope = self.scopes.current_scope();
        let eff_u = uniformity.join(self.scopes.current_uniformity());
        self.defs.insert(
            key,
            DefInfo {
                scope,
                uniformity: eff_u,
                mutable: false,
            },
        );
    }

    /// Record a value defined in the current scope if not already registered.
    pub fn define_if_absent(&mut self, key: ValueKey, uniformity: Uniformity) {
        if !self.defs.contains_key(&key) {
            self.define(key, uniformity);
        }
    }

    /// Record a value hoisted to the kernel entry block (dominates all scopes).
    pub fn define_at_entry(&mut self, key: ValueKey, uniformity: Uniformity) {
        self.defs.insert(
            key,
            DefInfo {
                scope: self.scopes.entry_scope(),
                uniformity,
                mutable: false,
            },
        );
    }

    /// Record a mutable cell (`alloc_*`) defined in the current scope.
    pub fn define_mutable(&mut self, key: ValueKey, init_uniformity: Uniformity) {
        let scope = self.scopes.current_scope();
        let eff_u = init_uniformity.join(self.scopes.current_uniformity());
        self.defs.insert(
            key,
            DefInfo {
                scope,
                uniformity: eff_u,
                mutable: true,
            },
        );
    }

    /// Record a mutation (`assign_*`) to a mutable cell, verifying dominance and
    /// monotonically widening its uniformity by the value and active control flow.
    pub fn assign_mutable(&mut self, dst: ValueKey, val_uniformity: Uniformity) {
        let cur = self.scopes.current_scope();
        let cf_u = self.scopes.current_uniformity();
        if let Some(info) = self.defs.get_mut(&dst) {
            if !self.scopes.dominates(info.scope, cur) {
                let def_scope = info.scope;
                self.errors.push(VerifyError::NonDominatingUse {
                    key: dst,
                    def_scope,
                    use_scope: cur,
                });
            }
            info.uniformity = info.uniformity.join(val_uniformity).join(cf_u);
            info.mutable = true;
        } else if self.strict_defs {
            self.errors.push(VerifyError::UndefinedValue {
                key: dst,
                use_scope: cur,
            });
        }
    }

    /// Verify that `key`'s defining scope dominates the current scope and return
    /// its tracked [`Uniformity`].
    pub fn use_val(&mut self, key: ValueKey) -> Uniformity {
        let cur = self.scopes.current_scope();
        if let Some(&info) = self.defs.get(&key) {
            if !self.scopes.dominates(info.scope, cur) {
                self.errors.push(VerifyError::NonDominatingUse {
                    key,
                    def_scope: info.scope,
                    use_scope: cur,
                });
            }
            info.uniformity
        } else {
            if self.strict_defs {
                self.errors.push(VerifyError::UndefinedValue {
                    key,
                    use_scope: cur,
                });
            }
            // Fail closed: an untracked value is never assumed Workgroup-uniform.
            Uniformity::Thread
        }
    }

    /// Verify barrier uniformity against the active control-flow uniformity stack.
    pub fn check_barrier(&mut self, exec: ExecScope) {
        let cf_u = self.scopes.current_uniformity();
        let ok = match exec {
            ExecScope::Workgroup => cf_u == Uniformity::Workgroup,
            ExecScope::Subgroup => cf_u <= Uniformity::Subgroup,
        };
        if !ok {
            self.errors.push(VerifyError::DivergentBarrier {
                exec,
                cf_uniformity: cf_u,
            });
        }
    }

    /// Verify masked butterfly shuffle participation and mask validity.
    ///
    /// - Every backend rejects `member_mask == 0` and invalid `offset` (`0`, `>= subgroup_size`,
    ///   or non-power-of-two).
    /// - Backends without a hardware member-mask operand (`spirv`, `msl`, `cpu`) require
    ///   subgroup-uniform control flow AND `member_mask == expected_full_mask` (never
    ///   silently dropping a partial mask).
    /// - PTX (`supports_explicit_mask == true`) passes any valid non-zero `member_mask`
    ///   to `shfl.sync.bfly.b32`, and requires subgroup-uniform control flow when the
    ///   full active subgroup mask is requested.
    pub fn check_masked_shuffle(
        &mut self,
        backend: &'static str,
        subgroup_size: u32,
        block_threads: Option<u32>,
        offset: u32,
        member_mask: u32,
        supports_explicit_mask: bool,
    ) {
        let max_offset_bound = if backend == "cpu" {
            subgroup_size.max(32)
        } else {
            subgroup_size
        };
        if member_mask == 0
            || offset == 0
            || offset >= max_offset_bound
            || !offset.is_power_of_two()
        {
            self.errors.push(VerifyError::InvalidShuffleMask {
                backend,
                offset,
                subgroup_size,
                member_mask,
            });
            return;
        }
        let active_lanes = block_threads
            .filter(|&bt| bt > 0 && bt < subgroup_size)
            .unwrap_or(subgroup_size);
        let expected_full_mask = if active_lanes >= 32 {
            0xffff_ffffu32
        } else {
            (1u32 << active_lanes) - 1
        };
        let cf_u = self.scopes.current_uniformity();
        let covers_full_subgroup = (member_mask & expected_full_mask) == expected_full_mask;
        if !supports_explicit_mask {
            if cf_u > Uniformity::Subgroup {
                self.errors.push(VerifyError::DivergentSubgroupOp {
                    op: "shfl_bfly_f32_masked",
                    cf_uniformity: cf_u,
                });
            }
            if !covers_full_subgroup {
                self.errors
                    .push(VerifyError::UnsupportedPartialShuffleMask {
                        backend,
                        member_mask,
                        expected_full_mask,
                    });
            }
        } else if covers_full_subgroup && cf_u > Uniformity::Subgroup {
            self.errors.push(VerifyError::DivergentSubgroupOp {
                op: "shfl_bfly_f32_masked",
                cf_uniformity: cf_u,
            });
        }
    }

    pub fn record_error(&mut self, err: VerifyError) {
        self.errors.push(err);
    }

    pub fn errors(&self) -> &[VerifyError] {
        &self.errors
    }

    pub fn finish(&self) -> Result<(), String> {
        if self.errors.is_empty() {
            Ok(())
        } else {
            let joined = self
                .errors
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join("; ");
            Err(format!("emission verification failed: {joined}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use seismic_operand::{MmaElem, MmaSpec};

    use crate::cpu::{CpuIsa, CpuSimdEmitter};
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxEmitter, PtxTarget};
    use crate::spirv::{SpirvEmitter, SpirvTarget, SPIRV_VERSION_1_5, SPIRV_VERSION_1_6};
    use crate::{
        DirectLaunchAbi, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, PdlPhase,
        PdlPolicy, SimtBuilder, SimtCmp, Window16B,
    };

    fn meta_32() -> KernelMeta {
        KernelMeta {
            block_threads: 32,
            min_ctas_per_sm: 1,
            required_min_ctas_per_sm: 1,
            required_subgroup_size: Some(32),
            max_smem_bytes: 0,
            pdl_policy: PdlPolicy::disabled(),
        }
    }

    #[test]
    fn adversarial_divergent_workgroup_barrier_fails_closed_on_all_four_backends() {
        // 1. PTX
        let ptx = PtxEmitter::new(PtxTarget::SM86, "div_bar_ptx", DirectLaunchAbi::new(1, 0));
        ptx.set_kernel_meta(meta_32());
        let p = ptx.cmp_u32(SimtCmp::Lt, ptx.tid_x(), ptx.const_u32(16));
        ptx.if_else(
            p,
            |b| {
                b.barrier();
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let err = ptx.try_finish_module().unwrap_err();
        assert!(err.contains("divergent Workgroup Barrier"), "PTX: {err}");

        // 2. SPIR-V
        let spv = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "div_bar_spv",
            DirectLaunchAbi::new(1, 0),
        );
        spv.set_kernel_meta(meta_32());
        let p = spv.cmp_u32(SimtCmp::Lt, spv.tid_x(), spv.const_u32(16));
        spv.if_else(
            p,
            |b| {
                b.barrier();
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let err = spv.try_finish().unwrap_err();
        assert!(err.contains("divergent Workgroup Barrier"), "SPIR-V: {err}");

        // 3. MSL
        let msl = MslEmitter::new(
            MslVersion::Metal3_1,
            "div_bar_msl",
            DirectLaunchAbi::new(1, 0),
        );
        msl.set_kernel_meta(meta_32());
        let p = msl.cmp_u32(SimtCmp::Lt, msl.tid_x(), msl.const_u32(16));
        msl.if_else(
            p,
            |b| {
                b.barrier();
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let err = msl.try_finish().unwrap_err();
        assert!(err.contains("divergent Workgroup Barrier"), "MSL: {err}");

        // 4. CPU
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "div_bar_cpu");
        cpu.set_kernel_meta(meta_32());
        let p = cpu.cmp_u32(SimtCmp::Lt, cpu.tid_x(), cpu.const_u32(2));
        cpu.if_else(
            p,
            |b| {
                b.barrier();
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let err = cpu.try_finish().unwrap_err();
        assert!(err.contains("divergent Workgroup Barrier"), "CPU: {err}");

        // Uniform Workgroup barrier (branch on kernel param) succeeds on PTX.
        let ok_ptx = PtxEmitter::new(PtxTarget::SM86, "unif_bar_ptx", DirectLaunchAbi::new(1, 1));
        ok_ptx.set_kernel_meta(meta_32());
        let p_unif = ok_ptx.cmp_u32(SimtCmp::Gt, ok_ptx.load_param_u32(0), ok_ptx.const_u32(0));
        ok_ptx
            .if_else(
                p_unif,
                |b| {
                    b.barrier();
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        ok_ptx.try_finish_module().expect("workgroup-uniform barrier must pass");
    }

    #[test]
    fn adversarial_cross_branch_use_before_def_fails_closed_on_all_four_backends() {
        // PTX: value defined inside `then` used after `if_else`.
        let ptx = PtxEmitter::new(PtxTarget::SM86, "dom_ptx", DirectLaunchAbi::new(1, 1));
        ptx.set_kernel_meta(meta_32());
        let cond = ptx.cmp_u32(SimtCmp::Gt, ptx.load_param_u32(0), ptx.const_u32(0));
        let mut leaked = None;
        ptx.if_else(
            cond,
            |b| {
                leaked = Some(b.add_u32(b.const_u32(1), b.const_u32(2)));
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = ptx.add_u32(leaked.unwrap(), ptx.const_u32(3));
        let err = ptx.try_finish_module().unwrap_err();
        assert!(err.contains("non-dominating use"), "PTX: {err}");

        // SPIR-V: value defined inside `then` used after `if_else`.
        let spv = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "dom_spv",
            DirectLaunchAbi::new(1, 1),
        );
        spv.set_kernel_meta(meta_32());
        let cond = spv.cmp_u32(SimtCmp::Gt, spv.load_param_u32(0), spv.const_u32(0));
        let mut leaked = None;
        spv.if_else(
            cond,
            |b| {
                leaked = Some(b.add_u32(b.const_u32(1), b.const_u32(2)));
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = spv.add_u32(leaked.unwrap(), spv.const_u32(3));
        let err = spv.try_finish().unwrap_err();
        assert!(err.contains("non-dominating use"), "SPIR-V: {err}");

        // MSL: value defined inside `then` used after `if_else`.
        let msl = MslEmitter::new(MslVersion::Metal3_1, "dom_msl", DirectLaunchAbi::new(1, 1));
        msl.set_kernel_meta(meta_32());
        let cond = msl.cmp_u32(SimtCmp::Gt, msl.load_param_u32(0), msl.const_u32(0));
        let mut leaked = None;
        msl.if_else(
            cond,
            |b| {
                leaked = Some(b.add_u32(b.const_u32(1), b.const_u32(2)));
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = msl.add_u32(leaked.unwrap(), msl.const_u32(3));
        let err = msl.try_finish().unwrap_err();
        assert!(err.contains("non-dominating use"), "MSL: {err}");

        // CPU: value defined inside `then` used after `if_else`.
        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "dom_cpu");
        cpu.set_kernel_meta(meta_32());
        let cond = cpu.cmp_u32(SimtCmp::Gt, cpu.load_param_u32(0), cpu.const_u32(0));
        let mut leaked = None;
        cpu.if_else(
            cond,
            |b| {
                leaked = Some(b.add_u32(b.const_u32(1), b.const_u32(2)));
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let _ = cpu.add_u32(leaked.unwrap(), cpu.const_u32(3));
        let err = cpu.try_finish().unwrap_err();
        assert!(err.contains("non-dominating use"), "CPU: {err}");
    }

    #[test]
    fn entry_block_hoisting_keeps_buf_base_param_and_shared_alloc_dominating() {
        // PTX: load_buf_base, load_param_u32, shared_alloc called inside branch still dominate merge.
        let ptx = PtxEmitter::new(PtxTarget::SM86, "hoist_ptx", DirectLaunchAbi::new(1, 1));
        ptx.set_kernel_meta(meta_32());
        let cond = ptx.cmp_u32(SimtCmp::Lt, ptx.tid_x(), ptx.const_u32(16));
        let mut hoisted_buf = None;
        let mut hoisted_param = None;
        let mut hoisted_smem = None;
        ptx.if_else(
            cond,
            |b| {
                hoisted_buf = Some(b.load_buf_base(0));
                hoisted_param = Some(b.load_param_u32(0));
                hoisted_smem = Some(b.shared_alloc("s", 16, 64));
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        let v = ptx.add_u32(hoisted_param.unwrap(), hoisted_smem.unwrap());
        ptx.st_global_u32(hoisted_buf.unwrap(), ptx.const_u32(0), v);
        let module = ptx.try_finish_module().expect("hoisted entry defs must dominate");
        let ld_pos = module.ptx.find("ld.param.u64").expect("ld.param.u64");
        let bra_pos = module.ptx.find("bra L_else_").expect("branch");
        assert!(ld_pos < bra_pos, "load_buf_base must be hoisted before branch:\n{}", module.ptx);

        // SPIR-V: load_buf_base + load_param_u32 inside branch still pass dominance & spirv-val!
        let spv = SpirvEmitter::new(
            SpirvTarget::vulkan_1_2(),
            "hoist_spv",
            DirectLaunchAbi::new(1, 1),
        );
        spv.set_kernel_meta(meta_32());
        let cond = spv.cmp_u32(SimtCmp::Lt, spv.tid_x(), spv.const_u32(16));
        let mut hoisted_buf = None;
        let mut hoisted_param = None;
        spv.if_else(
            cond,
            |b| {
                hoisted_buf = Some(b.load_buf_base(0));
                hoisted_param = Some(b.load_param_u32(0));
                Ok(())
            },
            |_| Ok(()),
        )
        .unwrap();
        spv.st_global_u32(hoisted_buf.unwrap(), spv.const_u32(0), hoisted_param.unwrap());
        let module = spv.try_finish().expect("SPIR-V entry hoisting must pass");
        assert_eq!(module.words[1], SPIRV_VERSION_1_5);

        // If spirv-val is installed locally, validate the binary directly!
        if let Ok(status) = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
        {
            if status.status.success() {
                let mut child = std::process::Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.2", "-"])
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .expect("spawn spirv-val");
                use std::io::Write;
                child
                    .stdin
                    .as_mut()
                    .unwrap()
                    .write_all(&module.to_bytes())
                    .unwrap();
                let out = child.wait_with_output().unwrap();
                assert!(
                    out.status.success(),
                    "spirv-val rejected entry-hoisted SPIR-V 1.5 module: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }

    #[test]
    fn adversarial_sm70_floor_rejects_cp_async_ldmatrix_bf16_and_below_sm70() {
        // Below sm_70 (Pascal sm_61) fails closed.
        let pascal = PtxEmitter::new(
            PtxTarget::from_sm_code(61),
            "pascal_reject",
            DirectLaunchAbi::new(1, 0),
        );
        assert!(pascal.try_finish_module().is_err());

        // sm_70 baseline kernel succeeds with .version 6.0 and .target sm_70.
        let v100 = PtxEmitter::new(PtxTarget::SM70, "v100_ok", DirectLaunchAbi::new(1, 0));
        v100.set_kernel_meta(meta_32());
        let base = v100.load_buf_base(0);
        let z = v100.const_u32(0);
        let v = v100.ld_global_v4_u32(Window16B::verified(base, z, "v100_test"), true);
        v100.st_global_u32(base, z, v[0]);
        let m = v100.try_finish_module().expect("sm_70 baseline must pass");
        assert!(m.ptx.contains(".version 6.0"), "{}", m.ptx);
        assert!(m.ptx.contains(".target sm_70\n"), "{}", m.ptx);
        assert!(!m.ptx.contains("createpolicy"), "sm_70 must not emit SM80 createpolicy");

        // sm_70 rejects cp.async.
        let smem = v100.shared_alloc("s", 16, 64);
        assert!(v100
            .cp_async_g2s_16b(smem, Window16B::verified(base, z, "test"), v100.const_pred(true))
            .is_err());
        assert!(v100.cp_async_commit().is_err());
        assert!(v100.cp_async_wait_group(0).is_err());

        // sm_70 rejects ldmatrix_x4.
        assert!(v100.ldmatrix_x4(smem, false).is_err());

        // sm_70 rejects BF16 pack and BF16 MMA.
        let f0 = v100.const_f32(1.0);
        assert!(v100.pack_f32x2_to_bf16x2_u32(f0, f0).is_err());
        let bf16_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        assert!(v100.mma_zero(bf16_spec).is_err());

        // sm_70 rejects infallible cvt_f32_to_bf16 / fma_bf16x2 at try_finish_module().
        let v100_bf = PtxEmitter::new(PtxTarget::SM70, "v100_bf16", DirectLaunchAbi::new(1, 0));
        let _ = v100_bf.cvt_f32_to_bf16(v100_bf.const_f32(1.0));
        assert!(v100_bf.try_finish_module().is_err());
    }

    #[test]
    fn adversarial_driver_max_ptx_rejects_ptx87_op_on_ptx80_driver() {
        let target = PtxTarget::SM120.with_driver_max_ptx(8, 0);
        let e = PtxEmitter::new(target, "driver_cap_test", DirectLaunchAbi::new(1, 0));
        e.set_kernel_meta(meta_32());
        let raw = e.const_u32(0x1234_5678);
        // PTX 8.7 Blackwell FP4 unpack must fail closed on PTX 8.0 driver!
        let err = e.cvt_e2m1x2_f16x2(raw, 0).unwrap_err();
        assert!(
            err.contains("driver_max_ptx=8.0") && err.contains("ptx 8.7"),
            "unexpected error: {err}"
        );
        // NVFP4 block-scaled MMA (PTX 8.7) must also fail closed on PTX 8.0 driver!
        let fp4_spec = MmaSpec {
            m: 16,
            n: 8,
            k: 64,
            a: MmaElem::NvFp4,
            b: MmaElem::NvFp4,
            acc: MmaElem::F32,
            block_scaled: true,
        };
        assert!(e.mma_zero(fp4_spec).is_err());
    }

    #[test]
    fn adversarial_pdl_phase_enforces_wait_before_dependent_loads_and_no_store_after_launch() {
        // 1. Dependent load in PreWait fails closed.
        let bad = PtxEmitter::new(PtxTarget::SM90, "pdl_bad_load", DirectLaunchAbi::new(2, 0));
        bad.set_kernel_meta(meta_32());
        bad.begin_pdl_prologue().unwrap();
        assert_eq!(bad.pdl_phase(), PdlPhase::PreWait);
        let dep_buf = bad.load_buf_base(0);
        let _ = bad.ld_global_u32(dep_buf, bad.const_u32(0), false);
        let err = bad.try_finish_module().unwrap_err();
        assert!(err.contains("PdlPhase::PreWait"), "unexpected error: {err}");

        // 2. Store after PostLaunchDependents fails closed.
        let bad_store = PtxEmitter::new(PtxTarget::SM120, "pdl_bad_store", DirectLaunchAbi::new(1, 0));
        bad_store.set_kernel_meta(meta_32());
        bad_store.begin_pdl_prologue().unwrap();
        bad_store.pdl_wait().unwrap();
        bad_store.pdl_launch_dependents().unwrap();
        let b0 = bad_store.load_buf_base(0);
        bad_store.st_global_u32(b0, bad_store.const_u32(0), bad_store.const_u32(1));
        let err = bad_store.try_finish_module().unwrap_err();
        assert!(
            err.contains("PostLaunchDependents"),
            "unexpected error: {err}"
        );

        // 3. Valid PDL prologue: independent weight load -> pdl_wait -> dependent load -> store -> launch.
        let ok = PtxEmitter::new(PtxTarget::SM120, "pdl_good", DirectLaunchAbi::new(2, 0));
        ok.set_kernel_meta(meta_32());
        ok.mark_buf_pdl_independent(1);
        ok.begin_pdl_prologue().unwrap();
        let dep_buf = ok.load_buf_base(0);
        let wt_buf = ok.load_buf_base(1);
        let z = ok.const_u32(0);
        let w = ok.ld_global_u32(wt_buf, z, true);
        ok.pdl_wait().unwrap();
        let x = ok.ld_global_u32(dep_buf, z, false);
        let sum = ok.add_u32(w, x);
        ok.st_global_u32(dep_buf, z, sum);
        ok.pdl_launch_dependents().unwrap();
        let m = ok.try_finish_module().expect("valid PDL phase sequence must pass");
        assert_eq!(m.ptx.matches("griddepcontrol.wait;").count(), 1);
        assert_eq!(m.ptx.matches("griddepcontrol.launch_dependents;").count(), 1);
    }

    #[test]
    fn adversarial_spirv_scratch_and_smem_budgets_and_monotonic_version() {
        // 1. Thread scratch budget exceeded fails closed.
        let target = SpirvTarget::vulkan_1_3().with_max_thread_scratch_bytes(8);
        let e = SpirvEmitter::new(target, "scratch_blow", DirectLaunchAbi::new(1, 0));
        e.set_kernel_meta(meta_32());
        let z = e.const_u32(0);
        let _a = e.alloc_u32(z); // 4B
        let _b = e.alloc_u32(z); // 8B
        let _c = e.alloc_u32(z); // 12B > 8B
        let err = e.try_finish().unwrap_err();
        assert!(err.contains("max_thread_scratch_bytes"), "SPIR-V: {err}");

        // 2. Workgroup SMEM budget exceeded fails closed.
        let target = SpirvTarget::vulkan_1_2().with_max_smem_bytes(64);
        let e = SpirvEmitter::new(target, "smem_blow", DirectLaunchAbi::new(1, 0));
        e.set_kernel_meta(meta_32());
        let _ = e.shared_alloc("big", 16, 128);
        let err = e.try_finish().unwrap_err();
        assert!(err.contains("max_smem_bytes"), "SPIR-V: {err}");

        // 3. Monotonic SPIR-V 1.5 -> 1.6 header derivation.
        let e15 = SpirvEmitter::new(
            SpirvTarget::vulkan_1_2(),
            "v15_ok",
            DirectLaunchAbi::new(1, 0),
        );
        e15.set_kernel_meta(meta_32());
        let m15 = e15.try_finish().expect("Vulkan 1.2 baseline must emit SPIR-V 1.5");
        assert_eq!(m15.words[1], SPIRV_VERSION_1_5);

        let e16 = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "v16_ok",
            DirectLaunchAbi::new(1, 0),
        );
        e16.set_kernel_meta(meta_32());
        let m16 = e16.try_finish().expect("Vulkan 1.3 must emit SPIR-V 1.6");
        assert_eq!(m16.words[1], SPIRV_VERSION_1_6);
    }

    #[test]
    fn adversarial_msl_3_1_baseline_and_feature_gating() {
        let ok = MslEmitter::new(MslVersion::Metal3_1, "m31_ok", DirectLaunchAbi::new(1, 0));
        ok.set_kernel_meta(meta_32());
        let src = ok.try_finish().expect("Metal 3.1 baseline must pass");
        assert!(src.contains("metal3.1"));
        assert!(!src.contains("#pragma METAL internals : enable"));

        // Metal 3.1 rejects MemScope::System (requires Metal 3.2 coherent(system)).
        let bad = MslEmitter::new(MslVersion::Metal3_1, "m31_sys", DirectLaunchAbi::new(1, 0));
        bad.set_kernel_meta(meta_32());
        bad.barrier_explicit(
            ExecScope::Workgroup,
            MemScope::System,
            MemOrder::AcqRel,
            MemDomain::Device,
        );
        let err = bad.try_finish().unwrap_err();
        assert!(err.contains("metal3.2"), "MSL 3.1 must reject Metal 3.2 feature: {err}");
    }

    #[test]
    fn adversarial_masked_shuffle_parity_forbids_silent_mask_drop() {
        // Partial mask 0x0000_00ff on 32-lane subgroup:
        // - PTX emits explicit mask `0x000000ff` and succeeds.
        let ptx = PtxEmitter::new(PtxTarget::SM86, "shfl_ptx", DirectLaunchAbi::new(1, 0));
        ptx.set_kernel_meta(meta_32());
        let _ = ptx.shfl_bfly_f32_masked(ptx.const_f32(1.0), 1, 0x0000_00ff);
        let m = ptx.try_finish_module().expect("PTX supports explicit partial member_mask");
        assert!(m.ptx.contains("0x000000ff"), "{}", m.ptx);

        // - SPIR-V, MSL, CPU MUST NOT silently drop partial mask 0x0000_00ff!
        let spv = SpirvEmitter::new(
            SpirvTarget::vulkan_1_3(),
            "shfl_spv",
            DirectLaunchAbi::new(1, 0),
        );
        spv.set_kernel_meta(meta_32());
        let _ = spv.shfl_bfly_f32_masked(spv.const_f32(1.0), 1, 0x0000_00ff);
        assert!(
            spv.try_finish().unwrap_err().contains("partial shuffle member_mask"),
            "SPIR-V must reject partial member_mask"
        );

        let msl = MslEmitter::new(
            MslVersion::Metal3_1,
            "shfl_msl",
            DirectLaunchAbi::new(1, 0),
        );
        msl.set_kernel_meta(meta_32());
        let _ = msl.shfl_bfly_f32_masked(msl.const_f32(1.0), 1, 0x0000_00ff);
        assert!(
            msl.try_finish().unwrap_err().contains("partial shuffle member_mask"),
            "MSL must reject partial member_mask"
        );

        let cpu = CpuSimdEmitter::new(CpuIsa::ArmNeonSdot, "shfl_cpu");
        cpu.set_kernel_meta(meta_32());
        let _ = cpu.shfl_bfly_f32_masked(cpu.const_f32(1.0), 1, 0x0000_0003);
        assert!(
            cpu.try_finish().unwrap_err().contains("partial shuffle member_mask"),
            "CPU must reject partial member_mask"
        );

        // Zero mask fails closed on PTX too.
        let ptx_zero = PtxEmitter::new(PtxTarget::SM86, "shfl_zero", DirectLaunchAbi::new(1, 0));
        ptx_zero.set_kernel_meta(meta_32());
        let _ = ptx_zero.shfl_bfly_f32_masked(ptx_zero.const_f32(1.0), 1, 0);
        assert!(ptx_zero.try_finish_module().is_err());

        // Sealed Display formatting on PTX & MSL handles prevents %r/%rs mixups.
        let ptx_disp = PtxEmitter::new(PtxTarget::SM86, "disp_ptx", DirectLaunchAbi::new(1, 0));
        let u = ptx_disp.const_u32(7);
        let s = ptx_disp.const_s32(-7);
        assert!(format!("{u}").starts_with("%r"));
        assert!(format!("{s}").starts_with("%rs"));
    }

    #[test]
    fn sm70_emits_m8n8k4_rejects_ldmatrix_m16n8k16_cp_async_and_sm90a_accepts_tma() {
        use crate::{MmaFragRole, MmaOperand};

        // 1. sm_70 emits real m8n8k4 (PTX 6.4) and rejects m16n8k16 / ldmatrix / cp.async.
        let v100 = PtxEmitter::new(PtxTarget::SM70, "v100_m8n8k4", DirectLaunchAbi::new(1, 0));
        v100.set_kernel_meta(meta_32());
        let spec_m8n8k4 = MmaSpec {
            m: 8,
            n: 8,
            k: 4,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let acc = v100.mma_zero(spec_m8n8k4).expect("sm_70 supports m8n8k4");
        let w = v100.const_u32(0);
        let fa = v100
            .mma_pack_fragment(MmaFragRole::A, MmaElem::F16, &[w, w])
            .expect("2-word A frag");
        let fb = v100
            .mma_pack_fragment(MmaFragRole::B, MmaElem::F16, &[w, w])
            .expect("2-word B frag");
        let _acc = v100
            .mma_step(
                spec_m8n8k4,
                &MmaOperand::OpaqueFragment(fa),
                &MmaOperand::OpaqueFragment(fb),
                acc,
                None,
            )
            .expect("sm_70 m8n8k4 mma_step");
        let m = v100.try_finish_module().expect("sm_70 m8n8k4 finishes");
        assert!(m.ptx.contains(".version 6.4"), "{}", m.ptx);
        assert!(m.ptx.contains(".target sm_70\n"), "{}", m.ptx);
        assert!(
            m.ptx
                .contains("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"),
            "{}",
            m.ptx
        );

        // sm_70 rejects m16n8k16 (sm_80), ldmatrix (sm_75), cp.async (sm_80).
        let spec_m16n8k16 = MmaSpec {
            m: 16,
            n: 8,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        assert!(v100.mma_zero(spec_m16n8k16).is_err());
        let smem = v100.shared_alloc("s", 16, 64);
        assert!(v100.ldmatrix_x4(smem, false).is_err());
        let base = v100.load_buf_base(0);
        assert!(v100
            .cp_async_g2s_16b(
                smem,
                Window16B::verified(base, v100.const_u32(0), "v100"),
                v100.const_pred(true),
            )
            .is_err());

        // 2. sm_75 emits m16n8k8 (PTX 6.5) and rejects m16n8k16 (sm_80).
        let turing = PtxEmitter::new(PtxTarget::SM75, "turing_m16n8k8", DirectLaunchAbi::new(1, 0));
        turing.set_kernel_meta(meta_32());
        let spec_m16n8k8 = MmaSpec {
            m: 16,
            n: 8,
            k: 8,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        let acc75 = turing.mma_zero(spec_m16n8k8).expect("sm_75 supports m16n8k8");
        let w75 = turing.const_u32(0);
        let fa75 = turing
            .mma_pack_fragment(MmaFragRole::A, MmaElem::F16, &[w75, w75])
            .unwrap();
        let fb75 = turing
            .mma_pack_fragment(MmaFragRole::B, MmaElem::F16, &[w75])
            .unwrap();
        let _ = turing
            .mma_step(
                spec_m16n8k8,
                &MmaOperand::OpaqueFragment(fa75),
                &MmaOperand::OpaqueFragment(fb75),
                acc75,
                None,
            )
            .expect("sm_75 m16n8k8 mma_step");
        assert!(turing.mma_zero(spec_m16n8k16).is_err());
        let m75 = turing.try_finish_module().expect("sm_75 finishes");
        assert!(
            m75.ptx
                .contains("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"),
            "{}",
            m75.ptx
        );

        // 3. sm_90 (Hopper) accepts TMA and emits `.target sm_90a`.
        let hopper = PtxEmitter::new(PtxTarget::SM90, "hopper_tma", DirectLaunchAbi::new(1, 0));
        hopper.set_kernel_meta(meta_32());
        assert!(hopper.supports_tma_warp_spec());
        let tma_desc = hopper.load_tma_desc(0).expect("sm_90 accepts TMA desc");
        let smem_dst = hopper.shared_alloc("tile", 128, 1024);
        let smem_mbar = hopper.shared_alloc("mbar", 8, 8);
        let elect = hopper.elect_one_sync().expect("sm_90 accepts elect.sync");
        hopper.mbarrier_init(smem_mbar, 1).expect("mbarrier_init");
        let z = hopper.const_u32(0);
        hopper
            .cp_async_bulk_tensor_2d(smem_dst, tma_desc, z, z, smem_mbar, elect)
            .expect("sm_90 accepts cp.async.bulk.tensor.2d");
        let m90 = hopper.try_finish_module().expect("sm_90a TMA finishes");
        assert!(m90.ptx.contains(".target sm_90a\n"), "{}", m90.ptx);
        assert!(
            m90.ptx.contains("cp.async.bulk.tensor.2d.shared::cta.global.tile"),
            "{}",
            m90.ptx
        );
    }

    #[test]
    fn spirv_vulkan_1_2_rejects_dp4a_bf16_coopmat_and_emits_direct_fma_khr_and_reads_subgroups() {
        use crate::spirv::SpirvCapFlags;

        // 1. Vulkan 1.2 rejects dp4a_s32, CoopMat, and BF16 CoopMat.
        let v12 = SpirvEmitter::new(
            SpirvTarget::vulkan_1_2(),
            "v12_gate",
            DirectLaunchAbi::new(1, 0),
        );
        v12.set_kernel_meta(meta_32());
        let z = v12.const_u32(0);
        assert!(v12.dp4a_s32(z, z, v12.const_s32(0)).is_err());
        let f16_mma = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        assert!(v12.mma_zero(f16_mma).is_err());
        let bf16_mma = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::BF16,
            b: MmaElem::BF16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        assert!(v12.mma_zero(bf16_mma).is_err());

        // 2. Vulkan 1.2 + FMA_KHR emits direct OpFmaKHR (opcode 4427) + reads_subgroups=true
        //    and passes `spirv-val --target-env vulkan1.2`!
        let target_fma = SpirvTarget::vulkan_1_2()
            .with_caps(SpirvCapFlags::VULKAN_1_2_BASELINE.union(SpirvCapFlags::FMA_KHR));
        let e = SpirvEmitter::new(target_fma, "v12_fma_khr", DirectLaunchAbi::new(1, 0));
        e.set_kernel_meta(meta_32());
        let base = e.load_buf_base(0);
        let a = e.const_f32(1.5);
        let b = e.const_f32(2.0);
        let c = e.const_f32(3.0);
        let fma_val = e.fma_f32(a, b, c);
        let shfl_val = e.shfl_bfly_f32(fma_val, 1);
        e.st_global_f32(base, e.const_u32(0), shfl_val);
        let module = e.try_finish().expect("Vulkan 1.2 + FMA_KHR must succeed");
        assert_eq!(module.words[1], SPIRV_VERSION_1_5);
        assert!(module.reads_subgroups, "shfl_bfly_f32 must set reads_subgroups=true");
        let op_fma_khr_word = (6u32 << 16) | 4427u32;
        assert!(
            module.words.contains(&op_fma_khr_word),
            "expected direct OpFmaKHR instruction (no post-emit rewriting)"
        );

        // Validate directly with spirv-val if installed.
        if let Ok(status) = std::process::Command::new("spirv-val")
            .arg("--version")
            .output()
        {
            if status.status.success() {
                let mut child = std::process::Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.2", "-"])
                    .stdin(std::process::Stdio::piped())
                    .stdout(std::process::Stdio::piped())
                    .stderr(std::process::Stdio::piped())
                    .spawn()
                    .expect("spawn spirv-val");
                use std::io::Write;
                child
                    .stdin
                    .as_mut()
                    .unwrap()
                    .write_all(&module.to_bytes())
                    .unwrap();
                let out = child.wait_with_output().unwrap();
                assert!(
                    out.status.success(),
                    "spirv-val rejected direct OpFmaKHR Vulkan 1.2 module: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }

    #[test]
    fn msl_3_1_accepts_device_atomics_and_rejects_host_visible_and_nax_matmul2d() {
        use crate::StorageCoherence;

        // 1. Metal 3.1 accepts MemScope::Device atomics cleanly.
        let dev_ok = MslEmitter::new(MslVersion::Metal3_1, "m31_dev_atomic", DirectLaunchAbi::new(1, 0));
        dev_ok.set_kernel_meta(meta_32());
        let base = dev_ok.load_buf_base(0);
        let z = dev_ok.const_u32(0);
        let v = dev_ok.load_acquire_u64(MemScope::Device, base, z).expect("Device load_acquire_u64");
        dev_ok.store_release_u64(MemScope::Device, base, z, v).expect("Device store_release_u64");
        let src = dev_ok.try_finish().expect("Metal 3.1 must accept MemScope::Device atomics");
        assert!(src.contains("coherent(device) device uint8_t* buf_0"));

        // 2. Metal 3.1 rejects HostVisible coherent(system).
        let hv_bad = MslEmitter::new(MslVersion::Metal3_1, "m31_hv_reject", DirectLaunchAbi::new(1, 0));
        hv_bad.set_kernel_meta(meta_32());
        hv_bad.set_buffer_coherence(0, StorageCoherence::HostVisible);
        let b0 = hv_bad.load_buf_base(0);
        let _ = hv_bad.ld_global_u32(b0, hv_bad.const_u32(0), false);
        let err = hv_bad.try_finish().unwrap_err();
        assert!(err.contains("metal3.2"), "Metal 3.1 must reject HostVisible: {err}");

        // 3. Metal 3.1 rejects NAX matmul2d MmaSpec (16x16x16).
        let nax_bad = MslEmitter::new(MslVersion::Metal3_1, "m31_nax_reject", DirectLaunchAbi::new(1, 0));
        nax_bad.set_kernel_meta(meta_32());
        let nax_spec = MmaSpec {
            m: 16,
            n: 16,
            k: 16,
            a: MmaElem::F16,
            b: MmaElem::F16,
            acc: MmaElem::F32,
            block_scaled: false,
        };
        assert!(nax_bad.mma_zero(nax_spec).is_err());
    }

    #[test]
    fn strict_verifier_rejects_unregistered_value_keys() {
        use super::{EmissionVerifier, RegClass, Uniformity, ValueKey};

        let mut v = EmissionVerifier::new_strict();
        let u = v.use_val(ValueKey::new(RegClass::U32, 999));
        assert_eq!(u, Uniformity::Thread);
        v.assign_mutable(ValueKey::new(RegClass::U32, 888), Uniformity::Workgroup);
        let err = v.finish().unwrap_err();
        assert!(err.contains("unregistered/undefined"), "unexpected: {err}");
    }

    #[test]
    fn cpu_repack_weight_gguf_q8_0_to_rows8_passes_strict_verifier() {
        use crate::cpu::{CpuIsa, CpuSimdEmitter};
        use crate::lower::{lower_scheduled_kernel, LoweringContext};
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry;
        use seismic_loop_ir::{lift_entry, AdmitContract, RegionParam, RegionValue};
        use seismic_operand::{BackendTarget, TargetCapabilities};
        use seismic_schedule::{
            schedule_program_with_options, ScheduleProgramOptions, StepNode, TargetContext,
        };

        let src = "\
fn repack_weight[B, N, K](source: &tensor[B, N, K] E) -> tensor[B, N, K] U:
    return repack[U = U](source)
";
        let module = check_source(SourceSet::new(vec![SourceFile {
            path: "repack.seismic".into(),
            text: src.into(),
        }]))
        .expect("check repack_weight");
        let entry_info = &module.entries()[0];
        let bindings = ElementBindings::new()
            .bind("E", registry::representation("gguf_q8_0").unwrap())
            .bind("U", registry::representation("q8g32s@rows8").unwrap());
        let entry = module.entry(entry_info.id, &bindings).expect("instantiate");
        let program = lift_entry(&entry, AdmitContract::Standard);

        let target = TargetContext {
            name: "x86_64-avx512-vnni".to_string(),
            max_threads_per_cta: 256,
            max_ctas_per_sm: 1,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 64,
            max_regs_per_sm: 16384,
            reg_alloc_granularity: 1,
            supported_subgroup_sizes: [16, 16],
            supported_mmas: vec![],
            supports_in_dispatch_host_poll: true,
            supports_shared_u16: true,
            max_grid_dim: None,
        };
        let caps = TargetCapabilities {
            backend: BackendTarget::Cpu {
                has_avx512_vnni: true,
                has_neon_sdot: false,
                has_sme2: false,
            },
            batch_m: 1,
        };
        let artifact = schedule_program_with_options(
            &program,
            &target,
            caps,
            &ScheduleProgramOptions::for_tests(),
        )
        .expect("schedule repack_weight");
        let kernel = artifact
            .step_graph()
            .nodes()
            .iter()
            .find_map(|n| match n {
                StepNode::Kernel(k) => Some(k),
                _ => None,
            })
            .expect("scheduled kernel");

        let src_tid = match program.params[0] {
            RegionParam::Tensor(tid) => tid,
            _ => panic!("expected tensor param"),
        };
        let dst_tid = match program.result {
            RegionValue::Tensor(tid) => tid,
            _ => panic!("expected tensor result"),
        };
        let mut ctx = LoweringContext::default().with_program(&program);
        ctx.abi.tensor_ordinals.insert(src_tid, 0);
        ctx.abi.tensor_ordinals.insert(dst_tid, 1);
        for axis in 0..3 {
            ctx.abi.extent_params.insert((src_tid, axis), axis);
            ctx.abi.extent_params.insert((dst_tid, axis), axis);
        }

        let emitter = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "repack_weight");
        lower_scheduled_kernel(&emitter, kernel, &ctx).expect("lower repack_weight");
        emitter.try_finish().expect("cpu try_finish must pass verifier");
    }

    #[test]
    fn vulkan_attention_project_segmented_coords_dominate_sibling_guards() {
        use crate::lower::{lower_scheduled_kernel, LoweringContext};
        use crate::spirv::{SpirvCapFlags, SpirvEmitter, SpirvTarget};
        use seismic_lang::checked::{check_source, SourceFile, SourceSet};
        use seismic_lang::entry::ElementBindings;
        use seismic_lang::registry;
        use seismic_loop_ir::{AdmitContract, RegionParam};
        use seismic_operand::{BackendTarget, MmaElem, MmaSpec, TargetCapabilities};
        use seismic_schedule::{
            schedule_program_with_options, ScheduleProgramOptions, StepNode, TargetContext,
        };

        let std_linear = include_str!("../../../../seismic-std/lib/kernels/linear.seismic");
        let std_operand_rows =
            include_str!("../../../../seismic-std/lib/kernels/operand_rows.seismic");
        let std_rms_norm = include_str!("../../../../seismic-std/lib/kernels/rms_norm.seismic");
        let functions_full = include_str!("../../../../engine/kernels/kernels/functions.seismic");
        let fn_start = functions_full.find("fn form_input[").expect("form_input");
        let fn_end = functions_full[fn_start..]
            .find("\nfn rank_choices[")
            .unwrap_or_else(|| functions_full[fn_start..].find("\n# ").unwrap_or(functions_full.len() - fn_start));
        let functions_slice = &functions_full[fn_start..fn_start + fn_end];
        let attention_full = include_str!("../../../../engine/kernels/kernels/attention.seismic");
        let ap_start = attention_full
            .find("fn attention_project[")
            .expect("fn attention_project");
        let ap_end = attention_full[ap_start..]
            .find("\n# Metal:")
            .expect("end of fn attention_project");
        let attention_fn = &attention_full[ap_start..ap_start + ap_end];

        let module = check_source(SourceSet::new(vec![
            SourceFile {
                path: "operand_rows.seismic".into(),
                text: std_operand_rows.into(),
            },
            SourceFile {
                path: "rms_norm.seismic".into(),
                text: std_rms_norm.into(),
            },
            SourceFile {
                path: "linear.seismic".into(),
                text: std_linear.into(),
            },
            SourceFile {
                path: "functions.seismic".into(),
                text: functions_slice.into(),
            },
            SourceFile {
                path: "attention.seismic".into(),
                text: attention_fn.into(),
            },
        ]))
        .expect("check attention_project");
        let entry_info = module
            .entries()
            .iter()
            .find(|e| e.name == "attention_project")
            .expect("attention_project entry");
        let bf16 = registry::representation("bf16").unwrap();
        let q8 = registry::representation("q8g32s@rows16").unwrap();
        let bindings = ElementBindings::new()
            .bind("NW", bf16)
            .bind("QW", q8)
            .bind("GW", q8)
            .bind("KW", q8)
            .bind("VW", q8)
            .bind("IQW", q8)
            .bind("IKW", q8)
            .bind("A", bf16)
            .bind("Y", bf16)
            .bind("IY", bf16);
        let entry = module.entry(entry_info.id, &bindings).expect("instantiate");
        let mut statics = std::collections::BTreeMap::new();
        statics.insert("D".to_string(), 4096u64);
        statics.insert("PT".to_string(), 1u64);
        statics.insert("NM".to_string(), 4096u64);
        statics.insert("Q".to_string(), 4096u64);
        statics.insert("GR".to_string(), 0u64);
        statics.insert("K".to_string(), 1024u64);
        statics.insert("V".to_string(), 1024u64);
        statics.insert("IQ".to_string(), 0u64);
        statics.insert("IK".to_string(), 0u64);
        statics.insert("QS".to_string(), 0u64);
        statics.insert("GS".to_string(), 0u64);
        statics.insert("KS".to_string(), 0u64);
        statics.insert("VS".to_string(), 0u64);
        statics.insert("QB".to_string(), 0u64);
        statics.insert("GB".to_string(), 0u64);
        statics.insert("KB".to_string(), 0u64);
        statics.insert("VB".to_string(), 0u64);
        let program = seismic_loop_ir::lift::try_lift_entry_with_statics(
            &entry,
            AdmitContract::Standard,
            &statics,
        )
        .expect("lift with statics");

        let target = TargetContext {
            name: "vulkan-v710".to_string(),
            max_threads_per_cta: 256,
            max_ctas_per_sm: 8,
            max_smem_bytes_per_cta: 64 * 1024,
            max_smem_bytes_per_sm: 64 * 1024,
            max_regs_per_thread: 128,
            max_regs_per_sm: 65536,
            reg_alloc_granularity: 1,
            supported_subgroup_sizes: [32, 32],
            supported_mmas: vec![MmaSpec {
                m: 16,
                n: 16,
                k: 16,
                a: MmaElem::F16,
                b: MmaElem::F16,
                acc: MmaElem::F32,
                block_scaled: false,
            }],
            supports_in_dispatch_host_poll: false,
            supports_shared_u16: true,
            max_grid_dim: Some([65535, 65535, 65535]),
        };
        let mut ctx = LoweringContext::default().with_program(&program);
        let mut ord = 0usize;
        let mut word = 0usize;
        for p in &program.params {
            match p {
                RegionParam::Tensor(tid) => {
                    ctx.abi.tensor_ordinals.insert(*tid, ord);
                    ord += 1;
                    let rank = ctx.abi.tensor_extents.get(tid).map_or(0, |v| v.len());
                    for ax in 0..rank {
                        ctx.abi.extent_params.insert((*tid, ax), word);
                        word += 1;
                    }
                }
                RegionParam::Scalar(vid, _) => {
                    ctx.abi.param_words.insert(*vid, word);
                    word += 1;
                }
            }
        }
        for t in &program.tensors {
            let tid = t.id;
            if !ctx.abi.tensor_ordinals.contains_key(&tid) {
                ctx.abi.tensor_ordinals.insert(tid, ord);
                ord += 1;
                let rank = ctx.abi.tensor_extents.get(&tid).map_or(0, |v| v.len());
                for ax in 0..rank {
                    ctx.abi.extent_params.insert((tid, ax), word);
                    word += 1;
                }
            }
        }

        for &batch_m in &[1u32, 16, 64] {
            let caps = TargetCapabilities {
                backend: BackendTarget::Vulkan {
                    subgroup_size: 32,
                    has_coop_mat: true,
                    has_int8_coop_mat: false,
                    has_int_dot: true,
                    has_bf16: true,
                },
                batch_m,
            };
            let opts = ScheduleProgramOptions::for_tests();
            let artifact = schedule_program_with_options(&program, &target, caps, &opts)
                .expect("schedule attention_project");
            let kernels: Vec<_> = artifact
                .step_graph()
                .nodes()
                .iter()
                .filter_map(|n| match n {
                    StepNode::Kernel(k) => Some(k),
                    _ => None,
                })
                .collect();
            assert!(
                kernels.len() >= 2,
                "expected multi-kernel schedule for attention_project"
            );
            for (idx, kernel) in kernels.iter().enumerate() {
                let mut kctx = ctx.clone();
                if let Some(plan) = artifact.dag_scratch_plan() {
                    if let Ok(layout) = crate::lower::LaunchScratchLayout::from_dag_scratch_plan(
                        plan,
                        idx,
                        Some(ord),
                        seismic_loop_ir::SymExpr::Const(0),
                        None,
                    ) {
                        kctx.abi.launch_scratch = Some(layout);
                    }
                }
                let mut vk_target = SpirvTarget::vulkan_1_3_coop_mat();
                vk_target.subgroup_size = 32;
                vk_target.caps = vk_target.caps.union(SpirvCapFlags::BF16_KHR);
                let emitter = SpirvEmitter::new(
                    vk_target,
                    format!("attention_project_m{batch_m}_k{idx}"),
                    kctx.direct_launch_abi(),
                );
                lower_scheduled_kernel(&emitter, kernel, &kctx)
                    .unwrap_or_else(|e| panic!("lower m={batch_m} kernel[{idx}] failed: {e}"));
                emitter
                    .try_finish()
                    .unwrap_or_else(|e| panic!("try_finish m={batch_m} kernel[{idx}] failed: {e}"));
            }
        }
    }
}
