//! The emitter owns the module under construction. Its children share the same
//! ID allocator, capability gates and uniformity verifier.

use super::*;

mod abi;
mod arithmetic;
mod atomics;
mod builder;
mod control;
mod conversion;
mod finish;
mod memory;
mod mma;
mod pairing;
mod registers;
mod shared;
mod subgroup;
mod types;

pub use finish::SpirvModule;
pub use mma::{SpirvMmaAcc, SpirvMmaFrag};
pub use pairing::{PairIndexDomain, ParticipantHalfPair, ParticipantWordMapping, WholeWordPairProof};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct CoopMatKey {
    elem_ty: u32,
    rows: u32,
    cols: u32,
    use_kind: u32,
}

struct WordFunction {
    id: u32,
    words: Vec<u32>,
}

/// Complete per-function emission state swapped as a single atomic unit when
/// lowering nested helper functions (`lower_word_recipe`).
struct SpirvFunctionScope {
    /// Function-local `OpVariable` declarations (emitted right after entry `OpLabel`).
    func_vars: Vec<Vec<u32>>,
    /// Per-function `Function`-scoped variables backing deduplicated module-scope const tables.
    const_table_vars: HashMap<String, u32>,
    /// Entry-block hoisted instructions (e.g. `load_buf_base`, `load_param_*`),
    /// permitted only in the kernel entry function.
    entry_prolog: Vec<u32>,
    /// Function body instructions (encoded SPIR-V words).
    body: Vec<u32>,
    verifier: EmissionVerifier,
    saw_conditional_branch: bool,
    collective_after_branch: bool,
    allow_entry_prolog: bool,
}

impl SpirvFunctionScope {
    fn new_entry() -> Self {
        Self {
            func_vars: Vec::new(),
            const_table_vars: HashMap::new(),
            entry_prolog: Vec::with_capacity(64),
            body: Vec::with_capacity(1024),
            verifier: EmissionVerifier::new_strict(),
            saw_conditional_branch: false,
            collective_after_branch: false,
            allow_entry_prolog: true,
        }
    }

    fn new_word_recipe() -> Self {
        Self {
            func_vars: Vec::new(),
            const_table_vars: HashMap::new(),
            entry_prolog: Vec::new(),
            body: Vec::with_capacity(128),
            verifier: EmissionVerifier::new_strict(),
            saw_conditional_branch: false,
            collective_after_branch: false,
            allow_entry_prolog: false,
        }
    }
}

struct SpirvState<'d> {
    target: SpirvTarget<'d>,
    abi: DirectLaunchAbi,
    enable_maximal_reconvergence: bool,
    kernel_name: String,
    meta: Option<KernelMeta>,
    next_id: u32,

    capabilities: BTreeSet<u32>,
    extensions: BTreeSet<&'static str>,
    glsl_ext_id: u32,
    main_fn_id: u32,
    entry_lbl_id: u32,

    // Cached scalar/vector type IDs
    t_void: Option<u32>,
    t_bool: Option<u32>,
    t_u8: Option<u32>,
    t_u16: Option<u32>,
    t_u32: Option<u32>,
    t_s32: Option<u32>,
    t_u64: Option<u32>,
    t_f16: Option<u32>,
    t_bf16: Option<u32>,
    t_fp8_e4m3: Option<u32>,
    t_f32: Option<u32>,
    t_v2f16: Option<u32>,
    t_v2f32: Option<u32>,
    t_v2u32: Option<u32>,
    t_v3u32: Option<u32>,
    t_v4u32: Option<u32>,

    // Deduplicated constants
    const_u32: HashMap<u32, u32>,
    const_u32_rev: HashMap<u32, u32>,
    const_s32: HashMap<i32, u32>,
    const_u64: HashMap<u64, u32>,
    const_f32: HashMap<u32, u32>,
    const_bool: [Option<u32>; 2],

    // Cached composite / pointer / coopmat types
    ptr_types: HashMap<(u32, u32), u32>,
    coop_mat_types: HashMap<CoopMatKey, u32>,
    coop_bda_buffers: HashMap<(u32, u32), (u32, u32)>,
    const_nulls: HashMap<u32, u32>,
    /// Deduplicated module-scope read-only `u32` tables:
    /// `name -> (arr_ty, len_const_id, init_const_id, elem_const_ids)`.
    const_u32_tables: std::collections::BTreeMap<String, (u32, u32, u32, Vec<u32>)>,

    // Push constant ABI
    pc_struct_id: Option<u32>,
    pc_var_id: Option<u32>,

    // Built-in input variables
    lid_var_id: Option<u32>,
    wgid_var_id: Option<u32>,
    sgid_var_id: Option<u32>,
    sglid_var_id: Option<u32>,

    // Workgroup shared memory pool (`u32` and native `u16` views)
    smem_var_id: Option<u32>,
    smem_u16_var_id: Option<u32>,
    smem_allocated: bool,
    smem_cursor_bytes: u32,
    /// Planned per-subgroup CoopMat Workgroup SMEM staging slot `(base_offset, total_bytes)`,
    /// bound from [`PlannedSmemArena`] and shared across `mma_fold_s32_to_f32` (`PerRowCol*`)
    /// and `mma_store_global_masked` tail paths.
    coopmat_sg_stage: Option<(SpirvU32, u32)>,

    /// Total private `Function`-storage-class scratch bytes allocated across all `OpVariable`s.
    function_var_bytes: u32,
    /// Active function emission scope (swapped atomically by `lower_word_recipe`).
    fn_scope: SpirvFunctionScope,
    word_signatures: BTreeMap<usize, u32>,
    /// Mandatory per-buffer storage coherence indexed by ABI buffer ordinal.
    buf_coherence: Vec<StorageCoherence>,
    /// Mandatory coherence and optional buffer-ordinal provenance for every registered `SpirvU64`.
    u64_coherence: HashMap<u32, (StorageCoherence, Option<usize>)>,
    exact_math: bool,
    no_contraction_ids: Vec<u32>,
    /// Monotonically derived SPIR-V version: starts at `(1, 5)` (Vulkan 1.2) and
    /// bumps to `(1, 6)` only when a Vulkan 1.3 / SPIR-V 1.6 feature is emitted.
    required_spirv_version: (u8, u8),
    /// Recorded directly whenever any subgroup operation is emitted.
    reads_subgroups: bool,
}

impl<'d> SpirvState<'d> {
    fn new(target: SpirvTarget<'d>, kernel_name: String, abi: DirectLaunchAbi) -> Self {
        let mut capabilities = BTreeSet::new();
        capabilities.insert(cap::SHADER);
        capabilities.insert(cap::INT64);
        capabilities.insert(cap::VULKAN_MEMORY_MODEL);
        capabilities.insert(cap::PHYSICAL_STORAGE_BUFFER_ADDRESSES);

        let mut extensions = BTreeSet::new();
        extensions.insert("SPV_KHR_physical_storage_buffer");

        let enable_maximal_reconvergence = target.caps.contains(SpirvCapFlags::MAX_RECONVERGE)
            && target.max_spirv_version >= (1, 6);

        let buf_coherence = vec![StorageCoherence::DeviceLocal; abi.buffer_count];

        Self {
            target,
            abi,
            enable_maximal_reconvergence,
            kernel_name,
            meta: None,
            // Reserve IDs 1..=3 for glsl_ext, main_fn, entry_lbl.
            next_id: 4,
            capabilities,
            extensions,
            glsl_ext_id: 1,
            main_fn_id: 2,
            entry_lbl_id: 3,
            t_void: None,
            t_bool: None,
            t_u8: None,
            t_u16: None,
            t_u32: None,
            t_s32: None,
            t_u64: None,
            t_f16: None,
            t_bf16: None,
            t_fp8_e4m3: None,
            t_f32: None,
            t_v2f16: None,
            t_v2f32: None,
            t_v2u32: None,
            t_v3u32: None,
            t_v4u32: None,
            const_u32: HashMap::new(),
            const_u32_rev: HashMap::new(),
            const_s32: HashMap::new(),
            const_u64: HashMap::new(),
            const_f32: HashMap::new(),
            const_bool: [None, None],
            ptr_types: HashMap::new(),
            coop_mat_types: HashMap::new(),
            coop_bda_buffers: HashMap::new(),
            const_nulls: HashMap::new(),
            const_u32_tables: std::collections::BTreeMap::new(),
            pc_struct_id: None,
            pc_var_id: None,
            lid_var_id: None,
            wgid_var_id: None,
            sgid_var_id: None,
            sglid_var_id: None,
            smem_var_id: None,
            smem_u16_var_id: None,
            smem_allocated: false,
            smem_cursor_bytes: 0,
            coopmat_sg_stage: None,
            function_var_bytes: 0,
            fn_scope: SpirvFunctionScope::new_entry(),
            word_signatures: BTreeMap::new(),
            buf_coherence,
            u64_coherence: HashMap::new(),
            exact_math: false,
            no_contraction_ids: Vec::new(),
            required_spirv_version: (1, 5),
            reads_subgroups: false,
        }
    }

    /// Single-owner SPIR-V capability & version gate. Fails closed (recording a
    /// verifier error AND returning `Err`) if `flag` is absent from `target.caps`
    /// or `min_ver` exceeds `target.max_spirv_version`.
    fn require_cap(
        &mut self,
        flag: SpirvCapFlags,
        spv_cap: u32,
        min_ver: (u8, u8),
        op: &'static str,
    ) -> Result<(), String> {
        if !self.target.caps.contains(flag) || min_ver > self.target.max_spirv_version {
            let msg = format!(
                "SPIR-V op `{op}` requires cap {:?} / spirv {}.{}, unsupported on target (caps={:?}, max_spirv={}.{})",
                flag,
                min_ver.0,
                min_ver.1,
                self.target.caps,
                self.target.max_spirv_version.0,
                self.target.max_spirv_version.1,
            );
            self.fn_scope.verifier.record_error(VerifyError::UnsupportedIsa {
                target: format!(
                    "spirv {}.{}",
                    self.target.max_spirv_version.0, self.target.max_spirv_version.1
                ),
                required: format!("{op} (spirv {}.{})", min_ver.0, min_ver.1),
                op,
            });
            return Err(msg);
        }
        if min_ver > self.required_spirv_version {
            self.required_spirv_version = min_ver;
        }
        self.capabilities.insert(spv_cap);
        Ok(())
    }

    fn require_spirv_version(&mut self, ver: (u8, u8), op: &'static str) {
        if ver > self.target.max_spirv_version {
            self.fn_scope.verifier.record_error(VerifyError::UnsupportedIsa {
                target: format!(
                    "spirv {}.{}",
                    self.target.max_spirv_version.0, self.target.max_spirv_version.1
                ),
                required: format!("spirv {}.{}", ver.0, ver.1),
                op,
            });
            return;
        }
        if ver > self.required_spirv_version {
            self.required_spirv_version = ver;
        }
    }

    fn emit_prolog(&mut self, opcode: u16, operands: &[u32]) {
        if self.fn_scope.allow_entry_prolog && operands.len() >= 2 {
            if let Some(rc) = self.reg_class_for_ty(operands[0]) {
                self.fn_scope
                    .verifier
                    .define_at_entry(ValueKey::new(rc, operands[1]), Uniformity::Workgroup);
            }
        }
        push_inst(&mut self.fn_scope.entry_prolog, opcode, operands);
    }

    fn ref_id(r: SpirvRef) -> u32 {
        match r {
            SpirvRef::Ssa(id) | SpirvRef::Var(id) => id,
        }
    }

    fn fresh_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub(super) fn use_u16(&mut self, v: SpirvU16) -> Uniformity {
        self.fn_scope
            .verifier
            .use_val(ValueKey::new(RegClass::U16, v.0))
    }

    pub(super) fn use_u32(&mut self, v: SpirvU32) -> Uniformity {
        self.fn_scope
            .verifier
            .use_val(ValueKey::new(RegClass::U32, Self::ref_id(v.0)))
    }

    pub(super) fn use_s32(&mut self, v: SpirvS32) -> Uniformity {
        self.fn_scope
            .verifier
            .use_val(ValueKey::new(RegClass::S32, v.0))
    }

    pub(super) fn use_u64(&mut self, v: SpirvU64) -> Uniformity {
        self.fn_scope
            .verifier
            .use_val(ValueKey::new(RegClass::U64, Self::ref_id(v.0)))
    }

    pub(super) fn use_f32(&mut self, v: SpirvF32) -> Uniformity {
        self.fn_scope
            .verifier
            .use_val(ValueKey::new(RegClass::F32, Self::ref_id(v.0)))
    }

    pub(super) fn use_f16x2(&mut self, v: SpirvF16x2) -> Uniformity {
        self.fn_scope
            .verifier
            .use_val(ValueKey::new(RegClass::F16x2, Self::ref_id(v.0)))
    }

    pub(super) fn use_bf16x2(&mut self, v: SpirvBF16x2) -> Uniformity {
        self.fn_scope
            .verifier
            .use_val(ValueKey::new(RegClass::BF16x2, v.0))
    }

    pub(super) fn use_pred(&mut self, v: SpirvPred) -> Uniformity {
        self.fn_scope
            .verifier
            .use_val(ValueKey::new(RegClass::Pred, v.0))
    }

    pub(super) fn define_ssa(&mut self, class: RegClass, id: u32, uniformity: Uniformity) {
        self.fn_scope
            .verifier
            .define(ValueKey::new(class, id), uniformity);
    }

    pub(super) fn register_u64(
        &mut self,
        id: u32,
        coherence: StorageCoherence,
        buf_ordinal: Option<usize>,
    ) {
        self.u64_coherence.insert(id, (coherence, buf_ordinal));
    }

    fn emit_body(&mut self, opcode: u16, operands: &[u32]) {
        // Only execution-sensitive operations downstream of control flow
        // can observe a reconvergence choice. Builtins and type declarations
        // alone never require the execution mode.
        match opcode {
            op::BRANCH_CONDITIONAL => self.fn_scope.saw_conditional_branch = true,
            op::GROUP_NON_UNIFORM_SHUFFLE_XOR | op::GROUP_NON_UNIFORM_SHUFFLE
            | op::COOPERATIVE_MATRIX_LOAD_KHR | op::COOPERATIVE_MATRIX_STORE_KHR
            | op::COOPERATIVE_MATRIX_MUL_ADD_KHR => {
                self.fn_scope.collective_after_branch |= self.fn_scope.saw_conditional_branch;
            }
            _ => {}
        }
        push_inst(&mut self.fn_scope.body, opcode, operands);
    }
}

/// Thin Vulkan SPIR-V 1.6 emitter implementing [`SimtBuilder`].
pub struct SpirvEmitter<'d> {
    state: RefCell<SpirvState<'d>>,
    word_functions: RefCell<WordFunctions<WordFunction>>,
}

impl<'d> SpirvEmitter<'d> {
    pub fn new(
        target: SpirvTarget<'d>,
        kernel_name: impl Into<String>,
        abi: DirectLaunchAbi,
    ) -> Self {
        Self {
            state: RefCell::new(SpirvState::new(target, kernel_name.into(), abi)),
            word_functions: RefCell::new(WordFunctions::new()),
        }
    }

    pub fn target(&self) -> SpirvTarget<'d> {
        self.state.borrow().target
    }

    pub fn abi(&self) -> DirectLaunchAbi {
        self.state.borrow().abi
    }

    /// Enable or disable `SPV_KHR_maximal_reconvergence` (`MaximallyReconvergesKHR`).
    ///
    /// Callers targeting a live Vulkan device should pass
    /// `device_info.maximal_reconvergence` so drivers without
    /// `VK_KHR_shader_maximal_reconvergence` do not reject `vkCreateShaderModule`.
    pub fn with_maximal_reconvergence(self, enabled: bool) -> Self {
        self.set_maximal_reconvergence(enabled);
        self
    }

    /// Enable or disable `SPV_KHR_maximal_reconvergence` (`MaximallyReconvergesKHR`).
    pub fn set_maximal_reconvergence(&self, enabled: bool) {
        let mut s = self.state.borrow_mut();
        s.enable_maximal_reconvergence = enabled
            && s.target.caps.contains(SpirvCapFlags::MAX_RECONVERGE)
            && s.target.max_spirv_version >= (1, 6);
    }

    /// Whether `SPV_KHR_maximal_reconvergence` is enabled for this emitter.
    pub fn maximal_reconvergence_enabled(&self) -> bool {
        self.state.borrow().enable_maximal_reconvergence
    }
}

const fn align_up(v: u32, align: u32) -> u32 {
    debug_assert!(align > 0 && align.is_power_of_two());
    (v + (align - 1)) & !(align - 1)
}
