//! Collective kernels authored with Seismic's SIMT emitter. The generated image
//! is context independent. Each CUDA context loads its own module, retained by
//! graph operations through completion or quarantine.

mod argmax;
mod fused;
mod reduce;
mod storage;

use crate::dtype::CollectiveDType;
use crate::group::CollectiveWirePrecision;
use seismic_codegen::ptx::{PtxEmitter, PtxTarget, PtxU32, PtxU64};
use seismic_codegen::{KernelMeta, PdlPolicy, PtxModule, PtxParam, SimtBuilder, SimtCmp};
use seismic_cuda::peer::{DriverError, PeerContext, PeerFunction, PeerModule};
use std::sync::{Arc, OnceLock};

/// Thread count for copy, reduction and argmax.
pub const BLOCK_THREADS: u32 = 256;

/// At least one block even for an empty slice. The bounds predicate retires it.
pub const fn grid_for(elements: u32) -> [u32; 3] {
    let blocks = elements.div_ceil(BLOCK_THREADS);
    [if blocks == 0 { 1 } else { blocks }, 1, 1]
}

fn thread_index(b: &PtxEmitter<'_>, count: PtxU32) -> Result<PtxU32, String> {
    let index = b.add_u32(
        b.mul_u32(b.ctaid_x(), b.const_u32(BLOCK_THREADS)),
        b.tid_x(),
    );
    b.exit_unless(b.cmp_u32(SimtCmp::Lt, index, count))?;
    Ok(index)
}

fn offset(b: &PtxEmitter<'_>, base: PtxU64, index: PtxU32, stride: u32) -> PtxU64 {
    b.add_base_u64(base, b.mul_wide_u32(index, b.const_u32(stride)))
}

#[derive(Clone, Copy)]
enum Body {
    Transfer { vector: bool, bf16: bool },
    Reduce(reduce::Reduction),
    Argmax,
    Wait,
    Fused(CollectiveWirePrecision),
}

impl Body {
    fn compile(self, name: &str) -> Result<PtxModule, String> {
        let (buffers, words) = match self {
            Self::Transfer { .. } | Self::Argmax => (2, 1),
            Self::Wait => (1, 1),
            Self::Fused(_) => (6, 2),
            Self::Reduce(r) => (3, r.words()),
        };
        let params = (0..buffers)
            .map(PtxParam::Buf)
            .chain((0..words).map(PtxParam::U32))
            .collect();
        let b = PtxEmitter::with_params(PtxTarget::SM80, name, params)?;
        b.set_exact_math(true);
        b.set_kernel_meta(KernelMeta {
            block_threads: if matches!(self, Self::Wait) {
                1
            } else {
                BLOCK_THREADS
            },
            min_ctas_per_sm: 0,
            required_min_ctas_per_sm: 0,
            required_subgroup_size: None,
            max_smem_bytes: if matches!(self, Self::Argmax) {
                8 * BLOCK_THREADS
            } else {
                0
            },
            pdl_policy: PdlPolicy::disabled(),
        });
        match self {
            Self::Transfer { vector, bf16 } => storage::copy(&b, vector, bf16)?,
            Self::Reduce(r) => r.emit(&b)?,
            Self::Argmax => argmax::argmax(&b)?,
            Self::Wait => fused::wait(&b)?,
            Self::Fused(wire) => fused::fused(&b, wire == CollectiveWirePrecision::LossyBf16)?,
        }
        b.try_finish_module()
    }
}

// The same declaration defines the generated symbol, its body, and the
// function handle. Only graph-dispatched reductions need a dispatch tag.
macro_rules! kernels {
    ($($field:ident $([$tag:ident])? => $body:expr,)*) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum ReduceKernelKind {
            $($($tag,)?)*
        }

        const ENTRIES: &[(&str, Body)] = &[
            $((concat!("seismic_", stringify!($field)), $body),)*
        ];

        /// Kernel handles are local to the CUDA context that loaded the module.
        pub struct CollectiveKernels {
            module: Arc<PeerModule>,
            $(pub $field: PeerFunction,)*
        }

        impl CollectiveKernels {
            pub fn load(ctx: &PeerContext) -> Result<Self, DriverError> {
                let module = ctx.load_ptx(image())?;
                Ok(Self {
                    $($field: module.function(concat!("seismic_", stringify!($field)))?,)*
                    module: Arc::new(module),
                })
            }

            pub(crate) fn function(&self, kind: ReduceKernelKind) -> PeerFunction {
                match kind {
                    $($(ReduceKernelKind::$tag => self.$field,)?)*
                }
            }
        }
    }
}

fn image() -> &'static str {
    static IMAGE: OnceLock<String> = OnceLock::new();
    IMAGE.get_or_init(|| {
        let modules: Vec<_> = ENTRIES
            .iter()
            .map(|&(name, body)| {
                body.compile(name)
                    .unwrap_or_else(|e| panic!("invalid collective {name}: {e}"))
            })
            .collect();
        PtxModule::pack(&modules).expect("collective module must have one consistent ABI")
    })
}

#[cfg(test)]
fn generated_entry(name: &str) -> String {
    let (_, body) = ENTRIES
        .iter()
        .find(|(symbol, _)| *symbol == name)
        .expect("known symbol");
    body.compile(name).unwrap().ptx
}

use Body::{Argmax, Fused, Reduce, Transfer, Wait};
use CollectiveDType::{Bf16, F16};
use CollectiveWirePrecision::{ExactF32, LossyBf16};
use reduce::{
    Layout::{Pair, Table, Vector},
    Reduction::{Float, Native},
    Write::{Add, Mode, Store},
};

kernels! {
    copy_v4_u32 => Transfer { vector: true, bf16: false },
    copy_u16 => Transfer { vector: false, bf16: false },
    copy_f32_to_bf16_v4 => Transfer { vector: true, bf16: true },
    copy_f32_to_bf16 => Transfer { vector: false, bf16: true },
    argmax_f32 => Argmax,
    wait_u32_eq => Wait,
    all_reduce_add_fused_1cta_f32_2 [Fused1CtaF32_2] => Fused(ExactF32),
    all_reduce_add_fused_1cta_bf16_2 [Fused1CtaBf16_2] => Fused(LossyBf16),

    reduce_f32_2 [ReduceF32_2] => Reduce(Float(Pair, ExactF32, Store)),
    reduce_add_f32_2 [ReduceAddF32_2] => Reduce(Float(Pair, ExactF32, Add)),
    reduce_mode_f32_2 [ReduceModeF32_2] => Reduce(Float(Pair, ExactF32, Mode)),
    reduce_store_v4_f32_2 [ReduceStoreV4F32_2] => Reduce(Float(Vector, ExactF32, Store)),
    reduce_add_v4_f32_2 [ReduceAddV4F32_2] => Reduce(Float(Vector, ExactF32, Add)),
    reduce_mode_v4_f32_2 [ReduceModeV4F32_2] => Reduce(Float(Vector, ExactF32, Mode)),
    reduce_f32_n [ReduceF32N] => Reduce(Float(Table, ExactF32, Store)),
    reduce_add_f32_n [ReduceAddF32N] => Reduce(Float(Table, ExactF32, Add)),
    reduce_mode_f32_n [ReduceModeF32N] => Reduce(Float(Table, ExactF32, Mode)),

    reduce_store_f32_from_bf16_2 [ReduceStoreF32FromBf16_2] => Reduce(Float(Pair, LossyBf16, Store)),
    reduce_add_f32_from_bf16_2 [ReduceAddF32FromBf16_2] => Reduce(Float(Pair, LossyBf16, Add)),
    reduce_mode_f32_from_bf16_2 [ReduceModeF32FromBf16_2] => Reduce(Float(Pair, LossyBf16, Mode)),
    reduce_store_bf16_v4_2 [ReduceStoreBf16V4_2] => Reduce(Float(Vector, LossyBf16, Store)),
    reduce_add_bf16_v4_2 [ReduceAddBf16V4_2] => Reduce(Float(Vector, LossyBf16, Add)),
    reduce_mode_bf16_v4_2 [ReduceModeBf16V4_2] => Reduce(Float(Vector, LossyBf16, Mode)),
    reduce_store_f32_from_bf16_n [ReduceStoreF32FromBf16N] => Reduce(Float(Table, LossyBf16, Store)),
    reduce_add_f32_from_bf16_n [ReduceAddF32FromBf16N] => Reduce(Float(Table, LossyBf16, Add)),
    reduce_mode_f32_from_bf16_n [ReduceModeF32FromBf16N] => Reduce(Float(Table, LossyBf16, Mode)),

    reduce_f16_2 => Reduce(Native(Pair, F16, Store)),
    reduce_add_f16_2 => Reduce(Native(Pair, F16, Add)),
    reduce_f16_n => Reduce(Native(Table, F16, Store)),
    reduce_add_f16_n => Reduce(Native(Table, F16, Add)),
    reduce_bf16_2 => Reduce(Native(Pair, Bf16, Store)),
    reduce_add_bf16_2 => Reduce(Native(Pair, Bf16, Add)),
    reduce_bf16_n => Reduce(Native(Table, Bf16, Store)),
    reduce_add_bf16_n => Reduce(Native(Table, Bf16, Add)),
}

impl CollectiveKernels {
    /// Shared owning handle to the underlying loaded PTX module, retained by
    /// `DirectExternalOp::Kernel` through `DirectGraph` and `CompiledWholeStep`
    /// completion/quarantine.
    pub fn module(&self) -> Arc<PeerModule> {
        Arc::clone(&self.module)
    }

    /// Specialized 2-rank deterministic FP32 reduction kernel for `dtype`.
    pub fn reduce_2(&self, dtype: CollectiveDType) -> PeerFunction {
        match dtype {
            CollectiveDType::F32 => self.reduce_f32_2,
            CollectiveDType::F16 => self.reduce_f16_2,
            CollectiveDType::Bf16 => self.reduce_bf16_2,
        }
    }

    /// General `P`-rank deterministic FP32 rank-order reduction kernel for `dtype`.
    pub fn reduce_n(&self, dtype: CollectiveDType) -> PeerFunction {
        match dtype {
            CollectiveDType::F32 => self.reduce_f32_n,
            CollectiveDType::F16 => self.reduce_f16_n,
            CollectiveDType::Bf16 => self.reduce_bf16_n,
        }
    }

    /// Specialized 2-rank fused `residual[i] += sum(partial_0[i], partial_1[i])`
    /// kernel in deterministic FP32 rank order `0..P-1`.
    pub fn reduce_add_2(&self, dtype: CollectiveDType) -> PeerFunction {
        match dtype {
            CollectiveDType::F32 => self.reduce_add_f32_2,
            CollectiveDType::F16 => self.reduce_add_f16_2,
            CollectiveDType::Bf16 => self.reduce_add_bf16_2,
        }
    }

    /// General `P`-rank fused `residual[i] += sum_{r=0..P-1} partial_r[i]`
    /// kernel in deterministic FP32 rank order `0..P-1`.
    pub fn reduce_add_n(&self, dtype: CollectiveDType) -> PeerFunction {
        match dtype {
            CollectiveDType::F32 => self.reduce_add_f32_n,
            CollectiveDType::F16 => self.reduce_add_f16_n,
            CollectiveDType::Bf16 => self.reduce_add_bf16_n,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generated_module_matches_direct_and_graph_abis() {
        let source = image();
        assert_eq!(source.matches(".visible .entry ").count(), 34);
        for &(name, body) in ENTRIES {
            let module = body.compile(name).unwrap();
            let (pointers, scalars) = if name.contains("_fused_") {
                (6, 2)
            } else if name == "seismic_wait_u32_eq" {
                (1, 1)
            } else if name.starts_with("seismic_reduce_") {
                let count = if name.ends_with("_n") { 3 } else { 1 };
                (3, count + usize::from(name.contains("_mode_")))
            } else {
                (2, 1)
            };
            let params: Vec<_> = (0..pointers)
                .map(PtxParam::Buf)
                .chain((0..scalars).map(PtxParam::U32))
                .collect();
            assert_eq!(module.signature.params, params, "{name}");
            assert_eq!(module.signature.dynamic_smem_bytes, 0, "{name}");
            assert!(module.disable_fmad);
            assert!(source.contains(&format!(".visible .entry {name}(")));
            if name.contains("_mode_") || name.contains("_fused_") {
                assert!(module.ptx.contains("cvt.rn.bf16.f32"), "{name}");
                assert!(module.ptx.contains("cvt.rn.f16.f32"), "{name}");
            }
        }
    }

    #[test]
    fn rank_order_fold_consumes_only_remote_table_entries() {
        for &(name, body) in ENTRIES {
            if !name.ends_with("_n") {
                continue;
            }
            let ptx = body.compile(name).unwrap().ptx;
            let (guard, remote) = ptx
                .split_once("ld.global.u64")
                .expect("load a peer pointer");
            assert!(guard.contains("setp.eq.u32"), "{name}");
            assert!(guard.contains("bra "), "{name}");
            assert!(remote.contains("add.rn.f32"), "{name}");
            assert!(!remote.contains("ld.global.u64"), "{name}");
            if name.contains("_from_bf16") {
                assert!(guard.contains("cvt.rn.bf16.f32"), "{name}");
                assert!(
                    remote.contains("ld.global.u16") || remote.contains("ld.global.b16"),
                    "{name}"
                );
            }
        }
    }
}
