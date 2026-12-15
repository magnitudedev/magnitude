use super::*;

/// One typed kernel parameter in the exact order declared in `.visible .entry`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PtxParam {
    /// Device base pointer parameter `buf_<ordinal>`.
    Buf(usize),
    /// Individually passed scalar. U32 and U64 share one scalar index space.
    U32(usize),
    U64(usize),
    /// By-value 128-byte, 64-byte-aligned TMA descriptor `tma_desc_<ordinal>[128]`.
    TensorMap(usize),
    /// By-value 8-byte-aligned scalar word array `seismic_words[<bytes>]`.
    RuntimeWords {
        bytes: usize,
    },
    /// Device pointer to scalar result buffer `seismic_scalar_results`.
    RuntimeScalarResults,
}

/// Maximum CUDA kernel `.param` space size in bytes (4 KiB on SM80–SM120).
pub const CUDA_MAX_PARAM_BYTES: usize = 4096;

impl PtxParam {
    /// `(size_bytes, align_bytes)` of this parameter in CUDA `.param` space.
    pub const fn param_layout(self) -> (usize, usize) {
        match self {
            Self::Buf(_) | Self::U64(_) | Self::RuntimeScalarResults => (8, 8),
            Self::U32(_) => (4, 4),
            Self::TensorMap(_) => (128, 64),
            Self::RuntimeWords { bytes } => (bytes, 8),
        }
    }
}

/// Exact entry point name, ordered parameter ABI, and dynamic shared memory
/// requirement emitted directly by [`PtxEmitter`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxSignature {
    pub entry_name: String,
    pub params: Vec<PtxParam>,
    /// Static shared memory bytes declared by `.shared` buffers (0 when `.extern .shared` arena is used).
    pub static_smem_bytes: u32,
    /// Dynamic shared memory bytes required by `.extern .shared` arena (0 if static).
    pub dynamic_smem_bytes: u32,
}

impl PtxSignature {
    /// Total aligned byte size of all `.param` entries in CUDA parameter space.
    pub fn total_param_bytes(&self) -> usize {
        let mut offset = 0usize;
        for &param in &self.params {
            let (size, align) = param.param_layout();
            offset = (offset + align - 1) & !(align - 1);
            offset = offset.saturating_add(size);
        }
        offset
    }
}

/// Emitted PTX module text paired with its exact emitter-owned [`PtxSignature`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PtxModule {
    pub barrier_sites: crate::BarrierSites,
    pub matrix_sites: crate::MatrixSites,
    pub ptx: String,
    pub signature: PtxSignature,
    /// Require independent products and sums. The emitter uses explicit
    /// rounding for the driver and offline assembly requests `--fmad=false`.
    pub disable_fmad: bool,
    // Only entries with no module-global symbols can be packed independently.
    pub(super) standalone_entry_start: Option<usize>,
}

impl PtxModule {
    /// Combine independently verified entries with a common target and ISA.
    /// Each emitter records the boundary, so packing never parses instructions.
    pub fn pack(entries: &[Self]) -> Result<String, String> {
        let first = entries.first().ok_or("empty PTX module")?;
        let mut names = HashSet::new();
        let mut out = String::new();
        for entry in entries {
            let name = &entry.signature.entry_name;
            if !names.insert(name) {
                return Err(format!("duplicate PTX entry `{name}`"));
            }
            let offset = entry
                .standalone_entry_start
                .ok_or_else(|| format!("PTX entry `{name}` has module-level symbols"))?;
            let (header, body) = entry.ptx.split_at(offset);
            if out.is_empty() {
                out.push_str(header);
            } else if !out.starts_with(header) || entry.disable_fmad != first.disable_fmad {
                return Err(format!(
                    "incompatible PTX target, ISA or math policy for `{name}`"
                ));
            }
            out.push_str(body);
        }
        Ok(out)
    }
}

pub(super) enum PtxAbi {
    Direct(DirectLaunchAbi),
    Explicit(Vec<PtxParam>),
}

/// Imported PTX bypasses the emitter. The driver JIT can contract ordinary
/// floating-point instructions without a rounding modifier, even where the
/// recording requested separate rounding. Reject such archives before JIT.
pub fn validate_separate_rounding(ptx: &str) -> Result<(), String> {
    for line in ptx.lines() {
        let code = line.split_once("//").map_or(line, |(code, _)| code);
        for token in code.split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.') {
            let mut fields = token.split('.');
            if !matches!(fields.next(), Some("add" | "sub" | "mul" | "mad")) {
                continue;
            }
            if fields.clone().any(|f| {
                matches!(
                    f,
                    "f16" | "f16x2" | "bf16" | "bf16x2" | "f32" | "f32x2" | "f64"
                )
            }) && !fields.any(|f| matches!(f, "rn" | "rz" | "rm" | "rp"))
            {
                return Err(format!("exact PTX requires explicit rounding on {token}"));
            }
        }
    }
    Ok(())
}

impl<'d> PtxState<'d> {
    pub(super) fn record_tma_desc(&mut self, ordinal: usize) {
        if !self.tma_ordinals.contains(&ordinal) {
            self.tma_ordinals.push(ordinal);
        }
    }

    pub(super) fn dynamic_smem_layout(&self) -> (Vec<u32>, u32, u32) {
        let mut dyn_offsets: Vec<u32> = Vec::with_capacity(self.shared_decls.len());
        let mut total_smem: u32 = 0;
        let mut max_align: u32 = 16;
        for &(_, align, bytes, _) in &self.shared_decls {
            let a = align.max(16);
            max_align = max_align.max(a);
            total_smem = (total_smem + a - 1) & !(a - 1);
            dyn_offsets.push(total_smem);
            total_smem += bytes;
        }
        (dyn_offsets, total_smem, max_align)
    }

    pub(super) fn build_signature(&self, dynamic_smem_bytes: u32) -> PtxSignature {
        let static_smem_bytes = if dynamic_smem_bytes == 0 {
            self.dynamic_smem_layout().1
        } else {
            0
        };
        let (buffer_count, word_count) = match &self.abi {
            PtxAbi::Explicit(params) => {
                return PtxSignature {
                    entry_name: self.kernel_name.clone(),
                    params: params.clone(),
                    static_smem_bytes,
                    dynamic_smem_bytes,
                }
            }
            PtxAbi::Direct(abi) => (abi.buffer_count, abi.word_count),
        };
        let word_bytes = word_count.max(1) * 8;
        let mut params = Vec::with_capacity(buffer_count + 2 + self.tma_ordinals.len());
        for ord in 0..buffer_count {
            params.push(PtxParam::Buf(ord));
        }
        params.push(PtxParam::RuntimeWords { bytes: word_bytes });
        params.push(PtxParam::RuntimeScalarResults);
        for &ord in &self.tma_ordinals {
            params.push(PtxParam::TensorMap(ord));
        }
        PtxSignature {
            entry_name: self.kernel_name.clone(),
            params,
            static_smem_bytes,
            dynamic_smem_bytes,
        }
    }

    fn runtime_word_operand(&self, word_idx: usize, expected: PtxParam, fn_name: &str) -> String {
        let word_count = match &self.abi {
            PtxAbi::Explicit(params) => {
                assert!(
                    params.contains(&expected),
                    "{fn_name} requires {expected:?}"
                );
                return format!("[arg_{word_idx}]");
            }
            PtxAbi::Direct(abi) => abi.word_count,
        };
        assert!(
            word_idx < word_count,
            "{fn_name}({word_idx}) out of bounds for DirectLaunchAbi word_count={word_count}"
        );
        if word_idx == 0 {
            "[seismic_words]".to_string()
        } else {
            format!("[seismic_words+{}]", word_idx * 8)
        }
    }
}

impl PtxEmitter<'_> {
    pub(super) fn emit_load_buf_base(&self, ordinal: usize) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        match &s.abi {
            PtxAbi::Direct(abi) => assert!(
                ordinal < abi.buffer_count,
                "load_buf_base({ordinal}) out of bounds for DirectLaunchAbi buffer_count={}",
                abi.buffer_count
            ),
            PtxAbi::Explicit(params) => assert!(
                params.contains(&PtxParam::Buf(ordinal)),
                "load_buf_base({ordinal}) requires a buffer parameter"
            ),
        }
        let dst = s.fresh_u64_buf(ordinal);
        s.emit_prolog(&format!("ld.param.u64 {dst}, [buf_{ordinal}];"));
        dst
    }

    pub(super) fn emit_load_param_u32(&self, word_idx: usize) -> PtxU32 {
        let mut s = self.state.borrow_mut();
        let operand = s.runtime_word_operand(word_idx, PtxParam::U32(word_idx), "load_param_u32");
        let dst = s.fresh_u32_entry(Uniformity::Workgroup);
        s.emit_prolog(&format!("ld.param.u32 {dst}, {operand};"));
        dst
    }

    pub(super) fn emit_load_param_u64(&self, word_idx: usize) -> PtxU64 {
        let mut s = self.state.borrow_mut();
        let operand = s.runtime_word_operand(word_idx, PtxParam::U64(word_idx), "load_param_u64");
        let dst = s.fresh_u64_entry(Uniformity::Workgroup, StorageCoherence::DeviceLocal);
        s.emit_prolog(&format!("ld.param.u64 {dst}, {operand};"));
        dst
    }

    pub(super) fn emit_load_param_f32(&self, word_idx: usize) -> PtxF32 {
        let mut s = self.state.borrow_mut();
        let operand = s.runtime_word_operand(word_idx, PtxParam::U32(word_idx), "load_param_f32");
        let dst = s.fresh_f32_entry(Uniformity::Workgroup);
        s.emit_prolog(&format!("ld.param.f32 {dst}, {operand};"));
        dst
    }
}
