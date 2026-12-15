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

/// Canonical set of distinct `(MatrixAtomSpec, exact_math)` arithmetic sites
/// actually emitted inside one physical kernel.
///
/// Repeated uses of one `(atom, exact_math)` deduplicate into one entry;
/// distinct atoms or `exact_math` modes are preserved individually rather than
/// collapsing to an opaque `Mixed` sentinel.
#[derive(Clone, Debug, Default, Eq)]
pub struct MatrixSites {
    entries: Vec<(seismic_operand::MatrixAtomSpec, bool)>,
}

impl PartialEq for MatrixSites {
    fn eq(&self, other: &Self) -> bool {
        self.entries.len() == other.entries.len()
            && self.entries.iter().all(|(a, e)| other.contains(a, *e))
    }
}

impl MatrixSites {
    pub fn new() -> Self {
        Self { entries: Vec::new() }
    }

    pub fn record(&mut self, spec: &seismic_operand::MatrixAtomSpec, exact: bool) {
        if !self.contains(spec, exact) {
            self.entries.push((spec.clone(), exact));
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn entries(&self) -> &[(seismic_operand::MatrixAtomSpec, bool)] {
        &self.entries
    }

    pub fn contains(&self, expected: &seismic_operand::MatrixAtomSpec, exact: bool) -> bool {
        self.entries
            .iter()
            .any(|(atom, exact_math)| atom == expected && *exact_math == exact)
    }

    /// True iff this kernel emitted ONLY `(expected, exact)` (singleton exact match).
    pub fn matches(&self, expected: &seismic_operand::MatrixAtomSpec, exact: bool) -> bool {
        self.entries.len() == 1 && self.entries[0].0 == *expected && self.entries[0].1 == exact
    }
}

/// Shared structural verifier embedded inside each emitter's `*State`.
#[derive(Clone, Debug, Default)]
pub struct EmissionVerifier {
    pub(crate) barrier_sites: crate::BarrierSites,
    pub(crate) matrix_sites: MatrixSites,
    pub scopes: ScopeTree,
    defs: HashMap<ValueKey, DefInfo>,
    /// Values congruent to `tid_x (mod subgroup_size)`. Boolean is `true` iff the value
    /// is unshifted `tid_x` (bounded in `0..block_threads`), `false` if shifted by a
    /// compile-time multiple of `subgroup_size`.
    tid_aligned: HashMap<ValueKey, bool>,
    errors: Vec<VerifyError>,
    has_lane_exit: bool,
    has_collective: bool,
    strict_defs: bool,
}

impl EmissionVerifier {
    pub fn new() -> Self {
        Self {
            scopes: ScopeTree::new(),
            defs: HashMap::new(),
            tid_aligned: HashMap::new(),
            errors: Vec::new(),
            has_lane_exit: false,
            barrier_sites: Default::default(),
            matrix_sites: Default::default(),
            has_collective: false,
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
            tid_aligned: HashMap::new(),
            errors: Vec::new(),
            has_lane_exit: false,
            barrier_sites: Default::default(),
            matrix_sites: Default::default(),
            has_collective: false,
            strict_defs: true,
        }
    }

    /// Mark `key` as holding raw `tid_x` (`raw_tid == true`, in `0..block_threads`) or a
    /// value congruent to `tid_x (mod subgroup_size)` (`raw_tid == false`).
    pub fn mark_tid_aligned(&mut self, key: ValueKey, raw_tid: bool) {
        self.tid_aligned.insert(key, raw_tid);
    }

    /// Return `Some(raw_tid)` iff `key` is known congruent to `tid_x (mod subgroup_size)`.
    pub fn tid_alignment(&self, key: ValueKey) -> Option<bool> {
        self.tid_aligned.get(&key).copied()
    }

    /// Exact uniformity of `a >> shift_const` when `a` may be subgroup-aligned to `tid_x`.
    pub fn shr_u32_uniformity(
        &self,
        a: ValueKey,
        base_u: Uniformity,
        shift_const: Option<u32>,
        subgroup_size: u32,
        block_threads: Option<u32>,
    ) -> Uniformity {
        if let (Some(raw_tid), Some(s)) = (self.tid_alignment(a), shift_const) {
            let eff_s = s & 31;
            if subgroup_size.is_power_of_two() && eff_s >= subgroup_size.trailing_zeros() {
                if raw_tid
                    && block_threads.is_some_and(|bt| bt > 0 && ((bt - 1) >> eff_s) == 0)
                {
                    return Uniformity::Workgroup;
                }
                return Uniformity::Subgroup;
            }
        }
        base_u
    }

    /// Exact uniformity of `a / div_const` when `a` may be subgroup-aligned to `tid_x`.
    pub fn div_u32_uniformity(
        &self,
        a: ValueKey,
        base_u: Uniformity,
        div_const: Option<u32>,
        subgroup_size: u32,
        block_threads: Option<u32>,
    ) -> Uniformity {
        if let (Some(raw_tid), Some(d)) = (self.tid_alignment(a), div_const) {
            if subgroup_size > 0 && d >= subgroup_size && d % subgroup_size == 0 {
                if raw_tid && block_threads.is_some_and(|bt| bt > 0 && d >= bt) {
                    return Uniformity::Workgroup;
                }
                return Uniformity::Subgroup;
            }
        }
        base_u
    }

    /// Exact uniformity of `cmp(a, b)` when one operand is subgroup-aligned to `tid_x`
    /// and the other is a compile-time constant `k` aligned to a subgroup boundary.
    pub fn cmp_u32_uniformity(
        &self,
        op: crate::SimtCmp,
        a: ValueKey,
        b: ValueKey,
        base_u: Uniformity,
        a_const: Option<u32>,
        b_const: Option<u32>,
        subgroup_size: u32,
        block_threads: Option<u32>,
    ) -> Uniformity {
        use crate::SimtCmp;
        if subgroup_size == 0 || !subgroup_size.is_power_of_two() {
            return base_u;
        }
        let (raw_tid, k, norm_op) = if let (Some(raw), Some(k)) = (self.tid_alignment(a), b_const) {
            (raw, k, op)
        } else if let (Some(raw), Some(k)) = (self.tid_alignment(b), a_const) {
            let flipped = match op {
                SimtCmp::Eq => SimtCmp::Eq,
                SimtCmp::Ne => SimtCmp::Ne,
                SimtCmp::Lt => SimtCmp::Gt,
                SimtCmp::Le => SimtCmp::Ge,
                SimtCmp::Gt => SimtCmp::Lt,
                SimtCmp::Ge => SimtCmp::Le,
            };
            (raw, k, flipped)
        } else {
            return base_u;
        };
        match norm_op {
            SimtCmp::Lt | SimtCmp::Ge if k % subgroup_size == 0 => {
                if raw_tid && block_threads.is_some_and(|bt| bt > 0 && (k == 0 || k >= bt)) {
                    Uniformity::Workgroup
                } else {
                    Uniformity::Subgroup
                }
            }
            SimtCmp::Le | SimtCmp::Gt
                if k == u32::MAX || k.wrapping_add(1) % subgroup_size == 0 =>
            {
                if raw_tid && block_threads.is_some_and(|bt| bt > 0 && k >= bt - 1) {
                    Uniformity::Workgroup
                } else {
                    Uniformity::Subgroup
                }
            }
            _ => base_u,
        }
    }

    /// Propagate subgroup-aligned `tid_x` provenance across `a + k` or `a - k` when `k`
    /// is a compile-time multiple of `subgroup_size` (exact mod `2^32` for power-of-two `sg`).
    pub fn maybe_propagate_tid_add_sub(
        &mut self,
        dst: ValueKey,
        a: ValueKey,
        b: ValueKey,
        a_const: Option<u32>,
        b_const: Option<u32>,
        is_sub: bool,
        subgroup_size: u32,
    ) {
        if subgroup_size == 0 || !subgroup_size.is_power_of_two() {
            return;
        }
        let aligned = if self.tid_alignment(a).is_some()
            && b_const.is_some_and(|k| k % subgroup_size == 0)
        {
            true
        } else if !is_sub
            && self.tid_alignment(b).is_some()
            && a_const.is_some_and(|k| k % subgroup_size == 0)
        {
            true
        } else {
            false
        };
        if aligned {
            self.tid_aligned.insert(dst, false);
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

    /// Verify dominance of every operand and return their joined [`Uniformity`].
    pub fn join_uses(&mut self, operands: &[ValueKey]) -> Uniformity {
        let mut u = Uniformity::Workgroup;
        for &op in operands {
            u = u.join(self.use_val(op));
        }
        u
    }

    /// Verify dominance of `operands` and define `dst` in the current scope with
    /// their joined [`Uniformity`] (also joined with the active control-flow
    /// uniformity inside `define`).
    pub fn define_from_operands(&mut self, dst: ValueKey, operands: &[ValueKey]) -> Uniformity {
        let u = self.join_uses(operands);
        self.define(dst, u);
        u.join(self.scopes.current_uniformity())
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
        self.tid_aligned.remove(&dst);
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

    /// A barrier textually before an exit can still be reached again on a
    /// loop backedge. Require independent execution throughout this launch.
    pub(crate) fn record_lane_exit(&mut self, pred: u32) {
        self.use_val(ValueKey::new(RegClass::Pred, pred));
        self.has_lane_exit = true;
    }

    pub(crate) fn has_lane_exit(&self) -> bool {
        self.has_lane_exit
    }

    /// Outlined arithmetic recipes have independent verifiers. They may
    /// run under divergent callers and must never hide a collective.
    pub(crate) fn finish_word_recipe(&self) -> Result<(), String> {
        self.finish()?;
        if self.has_collective || self.barrier_sites.async_wait != 0 {
            return Err("collective in a scalar word recipe".into());
        }
        Ok(())
    }

    /// Verify barrier uniformity against the active control-flow uniformity stack.
    pub fn check_barrier(&mut self, exec: ExecScope) {
        let count = match exec {
            ExecScope::Workgroup => &mut self.barrier_sites.workgroup,
            ExecScope::Subgroup => &mut self.barrier_sites.subgroup,
        };
        *count = count.checked_add(1).expect("too many emitted barrier sites");
        self.has_collective = true;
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
        self.has_collective = true;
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

    /// Verify that a subgroup-collective operation is executed in at least
    /// `Subgroup`-uniform control flow.
    pub fn check_subgroup_op(&mut self, op: &'static str) {
        self.has_collective = true;
        let cf_u = self.scopes.current_uniformity();
        if cf_u > Uniformity::Subgroup {
            self.errors.push(VerifyError::DivergentSubgroupOp {
                op,
                cf_uniformity: cf_u,
            });
        }
    }

    /// Result uniformity of a subgroup indexed shuffle (`shfl_idx_f32`):
    /// - When `src_lane_u <= Uniformity::Subgroup`, every lane in a subgroup
    ///   reads the same lane: `Workgroup`-uniform for a single-subgroup CTA
    ///   (`0 < block_threads <= subgroup_size`), `Subgroup`-uniform otherwise.
    /// - When `src_lane_u == Uniformity::Thread`, lanes may read distinct source
    ///   lanes, so the result stays `Thread`-uniform.
    pub fn shfl_idx_result_uniformity(
        src_lane_u: Uniformity,
        subgroup_size: u32,
        block_threads: Option<u32>,
    ) -> Uniformity {
        if src_lane_u <= Uniformity::Subgroup {
            if block_threads.is_some_and(|bt| bt > 0 && bt <= subgroup_size) {
                Uniformity::Workgroup
            } else {
                Uniformity::Subgroup
            }
        } else {
            Uniformity::Thread
        }
    }

    pub fn record_error(&mut self, err: VerifyError) {
        self.errors.push(err);
    }

    pub fn errors(&self) -> &[VerifyError] {
        &self.errors
    }

    pub fn finish(&self) -> Result<(), String> {
        if self.has_lane_exit && self.has_collective {
            return Err("checked lane exit conflicts with collective participation".into());
        }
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
    use seismic_operand::recipe::{
        MatrixAtomScope, MatrixAtomSpec, MatrixElem, MatrixLayoutTransparency, MatrixScaleFormat,
        MatrixScaleSupport,
    };

    use crate::cpu::{CpuIsa, CpuSimdEmitter};
    use crate::msl::{MslEmitter, MslVersion};
    use crate::ptx::{PtxEmitter, PtxTarget};
    use crate::spirv::{SpirvEmitter, SpirvTarget, SPIRV_VERSION_1_5, SPIRV_VERSION_1_6};
    use crate::{
        DirectLaunchAbi, ExecScope, KernelMeta, MemDomain, MemOrder, MemScope, PdlPhase,
        PdlPolicy, SimtBuilder, SimtCmp, Window16B,
    };

    fn test_matrix_atom(
        m: u32,
        n: u32,
        k: u32,
        a: MatrixElem,
        b: MatrixElem,
        acc: MatrixElem,
        scale_support: MatrixScaleSupport,
    ) -> MatrixAtomSpec {
        MatrixAtomSpec {
            m,
            n,
            k,
            a,
            b,
            acc,
            scope: MatrixAtomScope::Subgroup,
            required_subgroup_size: Some(32),
            scale_support,
            layout: MatrixLayoutTransparency::ExplicitLaneMap,
            saturating_accumulation: false,
            mode_edge_index: None,
            loader_a: None,
            loader_b: None,
        }
    }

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
        let bf16_spec = test_matrix_atom(
            16,
            8,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );
        assert!(v100.mma_zero(&bf16_spec).is_err());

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
        let fp4_spec = test_matrix_atom(
            16,
            8,
            64,
            MatrixElem::NvFp4,
            MatrixElem::NvFp4,
            MatrixElem::F32,
            MatrixScaleSupport::BlockScaled {
                group_elems: 16,
                scale_vec_factor: 4,
                scale_format: MatrixScaleFormat::Ue4m3,
            },
        );
        assert!(e.mma_zero(&fp4_spec).is_err());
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
    fn sm70_emits_m8n8k4_rejects_ldmatrix_m16n8k16_cp_async_and_sm90_accepts_tma() {
        use crate::{MmaFragRole, MmaOperand};

        // 1. sm_70 emits real m8n8k4 (PTX 6.4) and rejects m16n8k16 / ldmatrix / cp.async.
        let v100 = PtxEmitter::new(PtxTarget::SM70, "v100_m8n8k4", DirectLaunchAbi::new(1, 0));
        v100.set_kernel_meta(meta_32());
        let spec_m8n8k4 = test_matrix_atom(
            8,
            8,
            4,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );
        let acc = v100.mma_zero(&spec_m8n8k4).expect("sm_70 supports m8n8k4");
        let w = v100.const_u32(0);
        let fa = v100
            .mma_pack_fragment(MmaFragRole::A, MatrixElem::F16, &[w, w])
            .expect("2-word A frag");
        let fb = v100
            .mma_pack_fragment(MmaFragRole::B, MatrixElem::F16, &[w, w])
            .expect("2-word B frag");
        let _acc = v100
            .mma_step(
                &spec_m8n8k4,
                &MmaOperand::OpaqueFragment(fa),
                &MmaOperand::OpaqueFragment(fb),
                acc,
                None,
            )
            .expect("sm_70 m8n8k4 mma_step");
        let m = v100.try_finish_module().expect("sm_70 m8n8k4 finishes");
        assert!(m.matrix_sites.matches(&spec_m8n8k4, false));
        assert!(!m.matrix_sites.matches(&spec_m8n8k4, true));
        assert!(m.ptx.contains(".version 6.4"), "{}", m.ptx);
        assert!(m.ptx.contains(".target sm_70\n"), "{}", m.ptx);
        assert!(
            m.ptx
                .contains("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32"),
            "{}",
            m.ptx
        );

        // sm_70 rejects m16n8k16 (sm_80), ldmatrix (sm_75), cp.async (sm_80).
        let spec_m16n8k16 = test_matrix_atom(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );
        assert!(v100.mma_zero(&spec_m16n8k16).is_err());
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
        let spec_m16n8k8 = test_matrix_atom(
            16,
            8,
            8,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );
        let acc75 = turing.mma_zero(&spec_m16n8k8).expect("sm_75 supports m16n8k8");
        let w75 = turing.const_u32(0);
        let fa75 = turing
            .mma_pack_fragment(MmaFragRole::A, MatrixElem::F16, &[w75, w75])
            .unwrap();
        let fb75 = turing
            .mma_pack_fragment(MmaFragRole::B, MatrixElem::F16, &[w75])
            .unwrap();
        let _ = turing
            .mma_step(
                &spec_m16n8k8,
                &MmaOperand::OpaqueFragment(fa75),
                &MmaOperand::OpaqueFragment(fb75),
                acc75,
                None,
            )
            .expect("sm_75 m16n8k8 mma_step");
        assert!(turing.mma_zero(&spec_m16n8k16).is_err());
        let m75 = turing.try_finish_module().expect("sm_75 finishes");
        assert!(
            m75.ptx
                .contains("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32"),
            "{}",
            m75.ptx
        );

        // 3. A single-CTA tensor copy uses the forward-compatible Hopper target.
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
        let m90 = hopper.try_finish_module().expect("sm_90 TMA finishes");
        assert!(m90.ptx.contains(".target sm_90\n"), "{}", m90.ptx);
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
        let f16_mma = test_matrix_atom(
            16,
            16,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );
        assert!(v12.mma_zero(&f16_mma).is_err());
        let bf16_mma = test_matrix_atom(
            16,
            16,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );
        assert!(v12.mma_zero(&bf16_mma).is_err());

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

        // 3. Metal 3.1 rejects NAX matmul2d MatrixAtomSpec (16x16x16).
        let nax_bad = MslEmitter::new(MslVersion::Metal3_1, "m31_nax_reject", DirectLaunchAbi::new(1, 0));
        nax_bad.set_kernel_meta(meta_32());
        let nax_spec = test_matrix_atom(
            16,
            16,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );
        assert!(nax_bad.mma_zero(&nax_spec).is_err());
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
    fn cpu_subgroup_id_uniformity_and_strict_rejection() {
        use crate::cpu::{CpuIsa, CpuSimdEmitter};
        use crate::{KernelMeta, SimtBuilder, SimtCmp};

        // AVX-512 has subgroup_size = 16 (log2 = 4). With block_threads = 64:
        // - `tid_x >> 4` and `tid_x / 16` are Subgroup-uniform: subgroup ops &
        //   subgroup barriers are legal, while workgroup barriers are rejected.
        // - `tid_x >> 3` is still Thread-uniform: subgroup ops are rejected.
        let meta = KernelMeta {
            block_threads: 64,
            ..meta_32()
        };

        // 1. Subgroup-uniform `tid_x >> 4` allows `shfl_bfly_f32_masked` + `subgroup_barrier`.
        let ok_shr = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "sg_id_shr_ok");
        ok_shr.set_kernel_meta(meta);
        let tid = ok_shr.tid_x();
        let sg_id = ok_shr.shr_u32(tid, ok_shr.const_u32(4));
        let pred = ok_shr.cmp_u32(SimtCmp::Eq, sg_id, ok_shr.const_u32(0));
        ok_shr
            .if_else(
                pred,
                |b| {
                    let _ = b.shfl_bfly_f32_masked(b.const_f32(1.0), 1, 0xffff);
                    b.subgroup_barrier();
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        ok_shr
            .try_finish()
            .expect("Subgroup-uniform tid_x >> 4 must allow subgroup shuffle and barrier");

        // 2. Subgroup-uniform `tid_x / 16` still rejects Workgroup `barrier()`.
        let bad_wg_bar = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "sg_id_div_bad_wg_bar");
        bad_wg_bar.set_kernel_meta(meta);
        let tid = bad_wg_bar.tid_x();
        let sg_id = bad_wg_bar.div_u32(tid, bad_wg_bar.const_u32(16));
        let pred = bad_wg_bar.cmp_u32(SimtCmp::Eq, sg_id, bad_wg_bar.const_u32(0));
        bad_wg_bar
            .if_else(
                pred,
                |b| {
                    b.barrier();
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        let err = bad_wg_bar
            .try_finish()
            .expect_err("Workgroup barrier under Subgroup-uniform branch must fail");
        assert!(
            err.contains("divergent Workgroup Barrier in Subgroup-uniform control flow"),
            "unexpected error: {err}"
        );

        // 3. Sub-subgroup shift `tid_x >> 3` stays Thread-uniform and rejects subgroup shuffle.
        let bad_sub_sg = CpuSimdEmitter::new(CpuIsa::X86Avx512Vnni, "sg_id_shr3_bad");
        bad_sub_sg.set_kernel_meta(meta);
        let tid = bad_sub_sg.tid_x();
        let half_sg = bad_sub_sg.shr_u32(tid, bad_sub_sg.const_u32(3));
        let pred = bad_sub_sg.cmp_u32(SimtCmp::Eq, half_sg, bad_sub_sg.const_u32(0));
        bad_sub_sg
            .if_else(
                pred,
                |b| {
                    let _ = b.shfl_bfly_f32_masked(b.const_f32(1.0), 1, 0xffff);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        let err = bad_sub_sg
            .try_finish()
            .expect_err("shfl_bfly under Thread-uniform tid_x >> 3 must fail");
        assert!(
            err.contains("divergent subgroup op `shfl_bfly_f32_masked` in Thread-uniform control flow"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn matrix_sites_preserves_distinct_atoms_and_modes_without_mixed_collapse() {
        use super::MatrixSites;
        use crate::{MmaFragRole, MmaOperand};
        use seismic_operand::{MatrixElem, MatrixScaleSupport};
        let atom_f16 = test_matrix_atom(
            16,
            8,
            16,
            MatrixElem::F16,
            MatrixElem::F16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );
        let atom_bf16 = test_matrix_atom(
            16,
            8,
            16,
            MatrixElem::BF16,
            MatrixElem::BF16,
            MatrixElem::F32,
            MatrixScaleSupport::None,
        );

        let mut ab = MatrixSites::new();
        assert!(ab.is_empty());
        ab.record(&atom_f16, false);
        ab.record(&atom_f16, false); // deduplicates identical (atom, exact)
        assert_eq!(ab.len(), 1);
        assert!(ab.matches(&atom_f16, false));

        // Recording a second distinct atom preserves BOTH entries (no Mixed collapse).
        ab.record(&atom_bf16, false);
        assert_eq!(ab.len(), 2);
        assert!(ab.contains(&atom_f16, false));
        assert!(ab.contains(&atom_bf16, false));
        assert!(!ab.contains(&atom_bf16, true));
        assert!(!ab.matches(&atom_f16, false), "singleton matches() must reject multi-atom set");

        // Recording in reversed order yields an equal canonical set.
        let mut ba = MatrixSites::new();
        ba.record(&atom_bf16, false);
        ba.record(&atom_f16, false);
        assert_eq!(ab, ba);

        // Distinct exact_math modes for the same atom remain distinct entries.
        let mut modes = MatrixSites::new();
        modes.record(&atom_f16, false);
        modes.record(&atom_f16, true);
        assert_eq!(modes.len(), 2);
        assert!(modes.contains(&atom_f16, false));
        assert!(modes.contains(&atom_f16, true));

        // Real PTX emission of two unlike MMA atoms in one kernel records both cleanly.
        let emitter = PtxEmitter::new(PtxTarget::SM86, "dual_mma", DirectLaunchAbi::new(1, 0));
        emitter.set_kernel_meta(meta_32());
        let w = emitter.const_u32(0);
        for spec in [&atom_f16, &atom_bf16] {
            let acc = emitter.mma_zero(spec).expect("sm_80 supports f16/bf16 m16n8k16");
            let fa = emitter
                .mma_pack_fragment(MmaFragRole::A, spec.a, &[w, w, w, w])
                .expect("4-word A frag");
            let fb = emitter
                .mma_pack_fragment(MmaFragRole::B, spec.b, &[w, w])
                .expect("2-word B frag");
            let _ = emitter
                .mma_step(
                    spec,
                    &MmaOperand::OpaqueFragment(fa),
                    &MmaOperand::OpaqueFragment(fb),
                    acc,
                    None,
                )
                .expect("mma_step");
        }
        let module = emitter.try_finish_module().expect("dual MMA PTX finishes");
        assert_eq!(module.matrix_sites.len(), 2);
        assert!(module.matrix_sites.contains(&atom_f16, false));
        assert!(module.matrix_sites.contains(&atom_bf16, false));
    }

    #[test]
    fn uniformity_non_laundering_across_alu_and_mutable_cells_on_ptx_msl_spirv() {
        fn run_alu_laundering<B: SimtBuilder>(b: &B) {
            let tid = b.tid_x();
            let parity = b.and_u32(tid, b.const_u32(1));
            let pred = b.cmp_u32(SimtCmp::Eq, parity, b.const_u32(0));
            b.if_else(
                pred,
                |b| {
                    b.barrier();
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        }

        fn run_mutable_cell_cf_laundering<B: SimtBuilder>(b: &B) {
            let cell = b.alloc_u32(b.const_u32(0));
            let div_pred = b.cmp_u32(SimtCmp::Lt, b.tid_x(), b.const_u32(16));
            b.if_else(
                div_pred,
                |b| {
                    b.assign_u32(cell, b.const_u32(1));
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
            let check = b.cmp_u32(SimtCmp::Eq, cell, b.const_u32(1));
            b.if_else(
                check,
                |b| {
                    b.barrier();
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        }

        fn run_subgroup_uniform_positive<B: SimtBuilder>(b: &B) {
            let tid = b.tid_x();
            let warp = b.shr_u32(tid, b.const_u32(5));
            let p_warp = b.cmp_u32(SimtCmp::Eq, warp, b.const_u32(0));
            b.if_else(
                p_warp,
                |b| {
                    b.subgroup_barrier();
                    let _ = b.shfl_bfly_f32(b.const_f32(1.0), 1);
                    Ok(())
                },
                |_| Ok(()),
            )
            .unwrap();
        }

        let meta64 = KernelMeta {
            block_threads: 64,
            ..meta_32()
        };

        // 1. PTX: both ALU (`tid_x & 1`) and mutable-cell CF laundering MUST fail closed;
        //    true subgroup-uniform `tid_x >> 5` allows subgroup barrier/shuffle.
        let ptx_alu = PtxEmitter::new(PtxTarget::SM90, "ptx_alu_launder", DirectLaunchAbi::new(1, 0));
        ptx_alu.set_kernel_meta(meta64);
        run_alu_laundering(&ptx_alu);
        assert!(ptx_alu.try_finish_module().unwrap_err().contains("divergent Workgroup Barrier"));

        let ptx_cell = PtxEmitter::new(PtxTarget::SM90, "ptx_cell_launder", DirectLaunchAbi::new(1, 0));
        ptx_cell.set_kernel_meta(meta64);
        run_mutable_cell_cf_laundering(&ptx_cell);
        assert!(ptx_cell.try_finish_module().unwrap_err().contains("divergent Workgroup Barrier"));

        let ptx_ok = PtxEmitter::new(PtxTarget::SM90, "ptx_sg_ok", DirectLaunchAbi::new(1, 0));
        ptx_ok.set_kernel_meta(meta64);
        run_subgroup_uniform_positive(&ptx_ok);
        ptx_ok.try_finish_module().expect("PTX subgroup-uniform tid_x >> 5 must pass");

        // 2. MSL: both ALU and mutable-cell CF laundering MUST fail closed;
        //    true subgroup-uniform `tid_x >> 5` allows subgroup barrier/shuffle.
        let msl_alu = MslEmitter::new(MslVersion::Metal3_2, "msl_alu_launder", DirectLaunchAbi::new(1, 0));
        msl_alu.set_kernel_meta(meta64);
        run_alu_laundering(&msl_alu);
        assert!(msl_alu.try_finish().unwrap_err().contains("divergent Workgroup Barrier"));

        let msl_cell = MslEmitter::new(MslVersion::Metal3_2, "msl_cell_launder", DirectLaunchAbi::new(1, 0));
        msl_cell.set_kernel_meta(meta64);
        run_mutable_cell_cf_laundering(&msl_cell);
        assert!(msl_cell.try_finish().unwrap_err().contains("divergent Workgroup Barrier"));

        let msl_ok = MslEmitter::new(MslVersion::Metal3_2, "msl_sg_ok", DirectLaunchAbi::new(1, 0));
        msl_ok.set_kernel_meta(meta64);
        run_subgroup_uniform_positive(&msl_ok);
        msl_ok.try_finish().expect("MSL subgroup-uniform tid_x >> 5 must pass");

        // 3. SPIR-V: both ALU and mutable-cell CF laundering MUST fail closed;
        //    true subgroup-uniform `tid_x >> 5` allows subgroup barrier/shuffle.
        let spv_alu = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "spv_alu_launder", DirectLaunchAbi::new(1, 0));
        spv_alu.set_kernel_meta(meta64);
        run_alu_laundering(&spv_alu);
        assert!(spv_alu.try_finish().unwrap_err().contains("divergent Workgroup Barrier"));

        let spv_cell = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "spv_cell_launder", DirectLaunchAbi::new(1, 0));
        spv_cell.set_kernel_meta(meta64);
        run_mutable_cell_cf_laundering(&spv_cell);
        assert!(spv_cell.try_finish().unwrap_err().contains("divergent Workgroup Barrier"));

        let spv_ok = SpirvEmitter::new(SpirvTarget::vulkan_1_3(), "spv_sg_ok", DirectLaunchAbi::new(1, 0));
        spv_ok.set_kernel_meta(meta64);
        run_subgroup_uniform_positive(&spv_ok);
        spv_ok.try_finish().expect("SPIR-V subgroup-uniform tid_x >> 5 must pass");
    }
}
