//! Minimal, self-contained PTX 7.5 (`sm_80` baseline) kernels for collective
//! staging copies and deterministic FP32 rank-order `0..P-1` reductions.
//!
//! Cross-device synchronization happens outside kernels via
//! `cuStreamBatchMemOp` / `cuGraphAddBatchMemOpNode` or `CUevent`, except for
//! the abortable whole-step `seismic_wait_u32_eq` start gate and the single-CTA
//! `P == 2` small-decode fused all-reduce fast path
//! (`seismic_all_reduce_add_fused_1cta_{f32,bf16}_2`), which spin with
//! `ld.acquire.sys` + `nanosleep` while guarded by `HostGatedFlightGuard` /
//! `WholeStepGate`.

use crate::dtype::CollectiveDType;
use seismic_cuda::peer::{PeerContext, PeerFunction, PeerModule};
use std::sync::Arc;

/// Block size (threads per CTA) for collective copy and reduce kernels.
pub const BLOCK_THREADS: u32 = 256;

/// Compute a 1D grid size covering `elements` with [`BLOCK_THREADS`].
#[inline]
pub const fn grid_for(elements: u32) -> [u32; 3] {
    let blocks = elements.div_ceil(BLOCK_THREADS);
    [if blocks == 0 { 1 } else { blocks }, 1, 1]
}

/// Kernel entry variant selected by collective reduction dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ReduceKernelKind {
    Fused1CtaF32_2,
    Fused1CtaBf16_2,
    ReduceAddV4F32_2,
    ReduceStoreV4F32_2,
    ReduceModeV4F32_2,
    ReduceAddF32_2,
    ReduceF32_2,
    ReduceModeF32_2,
    ReduceAddF32N,
    ReduceF32N,
    ReduceModeF32N,
    ReduceAddBf16V4_2,
    ReduceStoreBf16V4_2,
    ReduceModeBf16V4_2,
    ReduceAddF32FromBf16_2,
    ReduceStoreF32FromBf16_2,
    ReduceModeF32FromBf16_2,
    ReduceAddF32FromBf16N,
    ReduceStoreF32FromBf16N,
    ReduceModeF32FromBf16N,
}

/// Loaded collective PTX kernels for one CUDA context.
pub struct CollectiveKernels {
    module: Arc<PeerModule>,
    pub copy_v4_u32: PeerFunction,
    pub copy_u16: PeerFunction,
    pub copy_f32_to_bf16_v4: PeerFunction,
    pub copy_f32_to_bf16: PeerFunction,
    pub reduce_f32_2: PeerFunction,
    pub reduce_f16_2: PeerFunction,
    pub reduce_bf16_2: PeerFunction,
    pub reduce_f32_n: PeerFunction,
    pub reduce_f16_n: PeerFunction,
    pub reduce_bf16_n: PeerFunction,
    pub reduce_add_f32_2: PeerFunction,
    pub reduce_add_v4_f32_2: PeerFunction,
    pub reduce_store_v4_f32_2: PeerFunction,
    pub reduce_mode_v4_f32_2: PeerFunction,
    pub reduce_mode_f32_2: PeerFunction,
    pub reduce_mode_f32_n: PeerFunction,
    pub reduce_add_bf16_v4_2: PeerFunction,
    pub reduce_store_bf16_v4_2: PeerFunction,
    pub reduce_mode_bf16_v4_2: PeerFunction,
    pub reduce_add_f32_from_bf16_2: PeerFunction,
    pub reduce_store_f32_from_bf16_2: PeerFunction,
    pub reduce_mode_f32_from_bf16_2: PeerFunction,
    pub reduce_add_f32_from_bf16_n: PeerFunction,
    pub reduce_store_f32_from_bf16_n: PeerFunction,
    pub reduce_mode_f32_from_bf16_n: PeerFunction,
    pub reduce_add_f16_2: PeerFunction,
    pub reduce_add_bf16_2: PeerFunction,
    pub reduce_add_f32_n: PeerFunction,
    pub reduce_add_f16_n: PeerFunction,
    pub reduce_add_bf16_n: PeerFunction,
    pub argmax_f32: PeerFunction,
    pub wait_u32_eq: PeerFunction,
    pub all_reduce_add_fused_1cta_f32_2: PeerFunction,
    pub all_reduce_add_fused_1cta_bf16_2: PeerFunction,
}

impl CollectiveKernels {
    /// Load and JIT-compile the collective PTX module on `ctx`.
    pub fn load(ctx: &PeerContext) -> Result<Self, seismic_cuda::peer::DriverError> {
        let module = ctx.load_ptx(COLLECTIVE_PTX)?;
        Ok(Self {
            copy_v4_u32: module.function("seismic_copy_v4_u32")?,
            copy_u16: module.function("seismic_copy_u16")?,
            copy_f32_to_bf16_v4: module.function("seismic_copy_f32_to_bf16_v4")?,
            copy_f32_to_bf16: module.function("seismic_copy_f32_to_bf16")?,
            reduce_f32_2: module.function("seismic_reduce_f32_2")?,
            reduce_f16_2: module.function("seismic_reduce_f16_2")?,
            reduce_bf16_2: module.function("seismic_reduce_bf16_2")?,
            reduce_f32_n: module.function("seismic_reduce_f32_n")?,
            reduce_f16_n: module.function("seismic_reduce_f16_n")?,
            reduce_bf16_n: module.function("seismic_reduce_bf16_n")?,
            reduce_add_f32_2: module.function("seismic_reduce_add_f32_2")?,
            reduce_add_v4_f32_2: module.function("seismic_reduce_add_v4_f32_2")?,
            reduce_store_v4_f32_2: module.function("seismic_reduce_store_v4_f32_2")?,
            reduce_mode_v4_f32_2: module.function("seismic_reduce_mode_v4_f32_2")?,
            reduce_mode_f32_2: module.function("seismic_reduce_mode_f32_2")?,
            reduce_mode_f32_n: module.function("seismic_reduce_mode_f32_n")?,
            reduce_add_bf16_v4_2: module.function("seismic_reduce_add_bf16_v4_2")?,
            reduce_store_bf16_v4_2: module.function("seismic_reduce_store_bf16_v4_2")?,
            reduce_mode_bf16_v4_2: module.function("seismic_reduce_mode_bf16_v4_2")?,
            reduce_add_f32_from_bf16_2: module.function("seismic_reduce_add_f32_from_bf16_2")?,
            reduce_store_f32_from_bf16_2: module.function("seismic_reduce_store_f32_from_bf16_2")?,
            reduce_mode_f32_from_bf16_2: module.function("seismic_reduce_mode_f32_from_bf16_2")?,
            reduce_add_f32_from_bf16_n: module.function("seismic_reduce_add_f32_from_bf16_n")?,
            reduce_store_f32_from_bf16_n: module.function("seismic_reduce_store_f32_from_bf16_n")?,
            reduce_mode_f32_from_bf16_n: module.function("seismic_reduce_mode_f32_from_bf16_n")?,
            reduce_add_f16_2: module.function("seismic_reduce_add_f16_2")?,
            reduce_add_bf16_2: module.function("seismic_reduce_add_bf16_2")?,
            reduce_add_f32_n: module.function("seismic_reduce_add_f32_n")?,
            reduce_add_f16_n: module.function("seismic_reduce_add_f16_n")?,
            reduce_add_bf16_n: module.function("seismic_reduce_add_bf16_n")?,
            argmax_f32: module.function("seismic_argmax_f32")?,
            wait_u32_eq: module.function("seismic_wait_u32_eq")?,
            all_reduce_add_fused_1cta_f32_2: module.function("seismic_all_reduce_add_fused_1cta_f32_2")?,
            all_reduce_add_fused_1cta_bf16_2: module.function("seismic_all_reduce_add_fused_1cta_bf16_2")?,
            module: Arc::new(module),
        })
    }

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

    /// Resolve a [`ReduceKernelKind`] to its loaded CUDA kernel function.
    pub(crate) fn function(&self, kind: ReduceKernelKind) -> PeerFunction {
        match kind {
            ReduceKernelKind::Fused1CtaF32_2 => self.all_reduce_add_fused_1cta_f32_2,
            ReduceKernelKind::Fused1CtaBf16_2 => self.all_reduce_add_fused_1cta_bf16_2,
            ReduceKernelKind::ReduceAddV4F32_2 => self.reduce_add_v4_f32_2,
            ReduceKernelKind::ReduceStoreV4F32_2 => self.reduce_store_v4_f32_2,
            ReduceKernelKind::ReduceModeV4F32_2 => self.reduce_mode_v4_f32_2,
            ReduceKernelKind::ReduceAddF32_2 => self.reduce_add_f32_2,
            ReduceKernelKind::ReduceF32_2 => self.reduce_f32_2,
            ReduceKernelKind::ReduceModeF32_2 => self.reduce_mode_f32_2,
            ReduceKernelKind::ReduceAddF32N => self.reduce_add_f32_n,
            ReduceKernelKind::ReduceF32N => self.reduce_f32_n,
            ReduceKernelKind::ReduceModeF32N => self.reduce_mode_f32_n,
            ReduceKernelKind::ReduceAddBf16V4_2 => self.reduce_add_bf16_v4_2,
            ReduceKernelKind::ReduceStoreBf16V4_2 => self.reduce_store_bf16_v4_2,
            ReduceKernelKind::ReduceModeBf16V4_2 => self.reduce_mode_bf16_v4_2,
            ReduceKernelKind::ReduceAddF32FromBf16_2 => self.reduce_add_f32_from_bf16_2,
            ReduceKernelKind::ReduceStoreF32FromBf16_2 => self.reduce_store_f32_from_bf16_2,
            ReduceKernelKind::ReduceModeF32FromBf16_2 => self.reduce_mode_f32_from_bf16_2,
            ReduceKernelKind::ReduceAddF32FromBf16N => self.reduce_add_f32_from_bf16_n,
            ReduceKernelKind::ReduceStoreF32FromBf16N => self.reduce_store_f32_from_bf16_n,
            ReduceKernelKind::ReduceModeF32FromBf16N => self.reduce_mode_f32_from_bf16_n,
        }
    }
}

/// PTX 7.5 (`sm_80` baseline) source for collective copy and deterministic
/// rank-order FP32 sum reduction kernels.
pub const COLLECTIVE_PTX: &str = r#"
.version 7.5
.target sm_80
.address_size 64

.visible .entry seismic_copy_v4_u32(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<7>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    mul.wide.u32 %rd2, %r3, 16;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.v4.u32 {%r5, %r6, %r7, %r8}, [%rd3];
    st.global.v4.u32 [%rd4], {%r5, %r6, %r7, %r8};
DONE:
    ret;
}

.visible .entry seismic_copy_u16(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h0;
    .reg .u32 %r<5>;
    .reg .u64 %rd<5>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    mul.wide.u32 %rd2, %r3, 2;
    add.u64 %rd3, %rd1, %rd2;
    add.u64 %rd4, %rd0, %rd2;
    ld.global.b16 %h0, [%rd3];
    st.global.b16 [%rd4], %h0;
DONE:
    ret;
}

.visible .entry seismic_reduce_f32_2(
    .param .u64 p_dst,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.rn.f32 %f2, %f0, %f1;
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}

.visible .entry seismic_reduce_f16_2(
    .param .u64 p_dst,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h<3>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.b16 %h0, [%rd4];
    ld.global.b16 %h1, [%rd5];
    cvt.f32.f16 %f0, %h0;
    cvt.f32.f16 %f1, %h1;
    add.rn.f32 %f2, %f0, %f1;
    cvt.rn.f16.f32 %h2, %f2;
    st.global.b16 [%rd6], %h2;
DONE:
    ret;
}

.visible .entry seismic_reduce_bf16_2(
    .param .u64 p_dst,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h0;
    .reg .u32 %r<9>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.u16 %r5, [%rd4];
    ld.global.u16 %r6, [%rd5];
    shl.b32 %r7, %r5, 16;
    shl.b32 %r8, %r6, 16;
    mov.b32 %f0, %r7;
    mov.b32 %f1, %r8;
    add.rn.f32 %f2, %f0, %f1;
    cvt.rn.bf16.f32 %h0, %f2;
    st.global.b16 [%rd6], %h0;
DONE:
    ret;
}

.visible .entry seismic_reduce_f32_n(
    .param .u64 p_dst,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r7, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    setp.eq.u32 %p2, %r6, %r7;
    @%p2 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    bra LOAD_ELEM;
USE_LOCAL:
    mov.u64 %rd5, %rd3;
LOAD_ELEM:
    add.u64 %rd6, %rd5, %rd2;
    ld.global.f32 %f1, [%rd6];
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    add.u64 %rd7, %rd0, %rd2;
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

.visible .entry seismic_reduce_f16_n(
    .param .u64 p_dst,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<3>;
    .reg .b16 %h<2>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r7, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    setp.eq.u32 %p2, %r6, %r7;
    @%p2 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    bra LOAD_ELEM;
USE_LOCAL:
    mov.u64 %rd5, %rd3;
LOAD_ELEM:
    add.u64 %rd6, %rd5, %rd2;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    cvt.rn.f16.f32 %h1, %f0;
    add.u64 %rd7, %rd0, %rd2;
    st.global.b16 [%rd7], %h1;
DONE:
    ret;
}

.visible .entry seismic_reduce_bf16_n(
    .param .u64 p_dst,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<3>;
    .reg .b16 %h0;
    .reg .u32 %r<10>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r7, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    setp.eq.u32 %p2, %r6, %r7;
    @%p2 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    bra LOAD_ELEM;
USE_LOCAL:
    mov.u64 %rd5, %rd3;
LOAD_ELEM:
    add.u64 %rd6, %rd5, %rd2;
    ld.global.u16 %r8, [%rd6];
    shl.b32 %r9, %r8, 16;
    mov.b32 %f1, %r9;
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    cvt.rn.bf16.f32 %h0, %f0;
    add.u64 %rd7, %rd0, %rd2;
    st.global.b16 [%rd7], %h0;
DONE:
    ret;
}

.visible .entry seismic_reduce_add_f32_2(
    .param .u64 p_res,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<5>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    ld.global.f32 %f2, [%rd6];
    add.rn.f32 %f3, %f0, %f1;
    add.rn.f32 %f4, %f2, %f3;
    st.global.f32 [%rd6], %f4;
DONE:
    ret;
}

.visible .entry seismic_reduce_add_v4_f32_2(
    .param .u64 p_res,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count_v4
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count_v4];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 16;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd4];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd5];
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd6];
    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    add.rn.f32 %fc0, %fc0, %fa0;
    add.rn.f32 %fc1, %fc1, %fa1;
    add.rn.f32 %fc2, %fc2, %fa2;
    add.rn.f32 %fc3, %fc3, %fa3;
    st.global.v4.f32 [%rd6], {%fc0, %fc1, %fc2, %fc3};
DONE:
    ret;
}

.visible .entry seismic_reduce_store_v4_f32_2(
    .param .u64 p_dst,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count_v4
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count_v4];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 16;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd4];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd5];
    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    st.global.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};
DONE:
    ret;
}

.visible .entry seismic_reduce_add_f16_2(
    .param .u64 p_res,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h<4>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<5>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.b16 %h0, [%rd4];
    ld.global.b16 %h1, [%rd5];
    ld.global.b16 %h2, [%rd6];
    cvt.f32.f16 %f0, %h0;
    cvt.f32.f16 %f1, %h1;
    cvt.f32.f16 %f2, %h2;
    add.rn.f32 %f3, %f0, %f1;
    add.rn.f32 %f4, %f2, %f3;
    cvt.rn.f16.f32 %h3, %f4;
    st.global.b16 [%rd6], %h3;
DONE:
    ret;
}

.visible .entry seismic_reduce_add_bf16_2(
    .param .u64 p_res,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h0;
    .reg .u32 %r<11>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<5>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 2;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.u16 %r5, [%rd4];
    ld.global.u16 %r6, [%rd5];
    ld.global.u16 %r9, [%rd6];
    shl.b32 %r7, %r5, 16;
    shl.b32 %r8, %r6, 16;
    shl.b32 %r10, %r9, 16;
    mov.b32 %f0, %r7;
    mov.b32 %f1, %r8;
    mov.b32 %f2, %r10;
    add.rn.f32 %f3, %f0, %f1;
    add.rn.f32 %f4, %f2, %f3;
    cvt.rn.bf16.f32 %h0, %f4;
    st.global.b16 [%rd6], %h0;
DONE:
    ret;
}

.visible .entry seismic_reduce_add_f32_n(
    .param .u64 p_res,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r7, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    setp.eq.u32 %p2, %r6, %r7;
    @%p2 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    bra LOAD_ELEM;
USE_LOCAL:
    mov.u64 %rd5, %rd3;
LOAD_ELEM:
    add.u64 %rd6, %rd5, %rd2;
    ld.global.f32 %f1, [%rd6];
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    add.u64 %rd7, %rd0, %rd2;
    ld.global.f32 %f2, [%rd7];
    add.rn.f32 %f3, %f2, %f0;
    st.global.f32 [%rd7], %f3;
DONE:
    ret;
}

.visible .entry seismic_reduce_add_f16_n(
    .param .u64 p_res,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<3>;
    .reg .b16 %h<3>;
    .reg .u32 %r<8>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r7, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    setp.eq.u32 %p2, %r6, %r7;
    @%p2 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    bra LOAD_ELEM;
USE_LOCAL:
    mov.u64 %rd5, %rd3;
LOAD_ELEM:
    add.u64 %rd6, %rd5, %rd2;
    ld.global.b16 %h0, [%rd6];
    cvt.f32.f16 %f1, %h0;
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    add.u64 %rd7, %rd0, %rd2;
    ld.global.b16 %h1, [%rd7];
    cvt.f32.f16 %f2, %h1;
    add.rn.f32 %f3, %f2, %f0;
    cvt.rn.f16.f32 %h2, %f3;
    st.global.b16 [%rd7], %h2;
DONE:
    ret;
}

.visible .entry seismic_reduce_add_bf16_n(
    .param .u64 p_res,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<3>;
    .reg .b16 %h0;
    .reg .u32 %r<12>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r11, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    setp.eq.u32 %p2, %r6, %r11;
    @%p2 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    bra LOAD_ELEM;
USE_LOCAL:
    mov.u64 %rd5, %rd3;
LOAD_ELEM:
    add.u64 %rd6, %rd5, %rd2;
    ld.global.u16 %r7, [%rd6];
    shl.b32 %r8, %r7, 16;
    mov.b32 %f1, %r8;
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    add.u64 %rd7, %rd0, %rd2;
    ld.global.u16 %r9, [%rd7];
    shl.b32 %r10, %r9, 16;
    mov.b32 %f2, %r10;
    add.rn.f32 %f3, %f2, %f0;
    cvt.rn.bf16.f32 %h0, %f3;
    st.global.b16 [%rd7], %h0;
DONE:
    ret;
}

.visible .entry seismic_argmax_f32(
    .param .u64 p_out,
    .param .u64 p_logits,
    .param .u32 p_count
) {
    .shared .align 4 .f32 s_val[256];
    .shared .align 4 .u32 s_idx[256];
    .reg .pred %p<5>;
    .reg .u32 %r<10>;
    .reg .f32 %f<4>;
    .reg .u64 %rd<6>;

    mov.u32 %r0, %tid.x;
    ld.param.u64 %rd0, [p_out];
    ld.param.u64 %rd1, [p_logits];
    ld.param.u32 %r1, [p_count];

    // Each CTA owns one contiguous vocabulary row. Keep the reduction and
    // tie break local to that row. Grid.x == 1 preserves single-row offsets.
    mov.u32 %r3, %ctaid.x;
    mul.wide.u32 %rd2, %r3, 8;
    add.u64 %rd0, %rd0, %rd2;
    mul.wide.u32 %rd2, %r3, %r1;
    shl.b64 %rd2, %rd2, 2;
    add.u64 %rd1, %rd1, %rd2;

    mov.f32 %f0, 0fFF800000;
    mov.u32 %r2, 0xffffffff;
    mov.u32 %r9, 0xffffffff;

    mov.u32 %r3, %r0;
LOOP:
    setp.ge.u32 %p0, %r3, %r1;
    @%p0 bra LOOP_END;

    mul.wide.u32 %rd2, %r3, 4;
    add.u64 %rd3, %rd1, %rd2;
    ld.global.f32 %f1, [%rd3];

    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p2, %f1, %f0;
    setp.lt.u32 %p3, %r3, %r2;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r2, %r3, %r2, %p1;
    setp.nan.f32 %p4, %f1, %f1;
    selp.f32 %f0, %f1, %f0, %p4;
    selp.u32 %r2, %r9, %r2, %p4;

    add.u32 %r3, %r3, 256;
    bra LOOP;
LOOP_END:

    shl.b32 %r4, %r0, 2;
    cvt.u64.u32 %rd5, %r4;
    mov.u64 %rd4, s_val;
    add.u64 %rd4, %rd4, %rd5;
    st.shared.f32 [%rd4], %f0;

    mov.u64 %rd4, s_idx;
    add.u64 %rd4, %rd4, %rd5;
    st.shared.u32 [%rd4], %r2;

    bar.sync 0;

    mov.u32 %r5, 128;
RED_LOOP:
    setp.eq.u32 %p0, %r5, 0;
    @%p0 bra RED_END;

    setp.lt.u32 %p0, %r0, %r5;
    @!%p0 bra RED_SYNC;

    add.u32 %r6, %r0, %r5;
    shl.b32 %r7, %r6, 2;
    cvt.u64.u32 %rd5, %r7;
    mov.u64 %rd4, s_val;
    add.u64 %rd4, %rd4, %rd5;
    ld.shared.f32 %f1, [%rd4];

    mov.u64 %rd4, s_idx;
    add.u64 %rd4, %rd4, %rd5;
    ld.shared.u32 %r8, [%rd4];

    setp.gt.f32 %p1, %f1, %f0;
    setp.eq.f32 %p2, %f1, %f0;
    setp.lt.u32 %p3, %r8, %r2;
    and.pred %p2, %p2, %p3;
    or.pred %p1, %p1, %p2;
    selp.f32 %f0, %f1, %f0, %p1;
    selp.u32 %r2, %r8, %r2, %p1;
    setp.nan.f32 %p4, %f1, %f1;
    selp.f32 %f0, %f1, %f0, %p4;
    selp.u32 %r2, %r9, %r2, %p4;

    cvt.u64.u32 %rd5, %r4;
    mov.u64 %rd4, s_val;
    add.u64 %rd4, %rd4, %rd5;
    st.shared.f32 [%rd4], %f0;

    mov.u64 %rd4, s_idx;
    add.u64 %rd4, %rd4, %rd5;
    st.shared.u32 [%rd4], %r2;

RED_SYNC:
    bar.sync 0;
    shr.u32 %r5, %r5, 1;
    bra RED_LOOP;
RED_END:

    setp.ne.u32 %p0, %r0, 0;
    @%p0 bra DONE;
    st.global.f32 [%rd0], %f0;
    st.global.u32 [%rd0 + 4], %r2;
DONE:
    ret;
}

.visible .entry seismic_copy_f32_to_bf16_v4(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_count_v4
) {
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<4>;
    .reg .b16 %h<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count_v4];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    mul.wide.u32 %rd2, %r3, 16;
    mul.wide.u32 %rd3, %r3, 8;
    add.u64 %rd4, %rd1, %rd2;
    add.u64 %rd5, %rd0, %rd3;
    ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%rd4];
    cvt.rn.bf16.f32 %h0, %f0;
    cvt.rn.bf16.f32 %h1, %f1;
    cvt.rn.bf16.f32 %h2, %f2;
    cvt.rn.bf16.f32 %h3, %f3;
    mov.b32 %r5, {%h0, %h1};
    mov.b32 %r6, {%h2, %h3};
    st.global.v2.u32 [%rd5], {%r5, %r6};
DONE:
    ret;
}

.visible .entry seismic_copy_f32_to_bf16(
    .param .u64 p_dst,
    .param .u64 p_src,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<5>;
    .reg .u64 %rd<6>;
    .reg .f32 %f0;
    .reg .b16 %h0;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_src];
    mul.wide.u32 %rd2, %r3, 4;
    mul.wide.u32 %rd3, %r3, 2;
    add.u64 %rd4, %rd1, %rd2;
    add.u64 %rd5, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    cvt.rn.bf16.f32 %h0, %f0;
    st.global.b16 [%rd5], %h0;
DONE:
    ret;
}

.visible .entry seismic_reduce_add_bf16_v4_2(
    .param .u64 p_res,
    .param .u64 p_local_f32,
    .param .u64 p_peer_bf16,
    .param .u32 p_count_v4
) {
    .reg .pred %p<2>;
    .reg .u32 %r<15>;
    .reg .u64 %rd<8>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;
    .reg .b16 %h<5>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count_v4];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_local_f32];
    ld.param.u64 %rd2, [p_peer_bf16];
    mul.wide.u32 %rd3, %r3, 16;
    mul.wide.u32 %rd4, %r3, 8;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd0, %rd3;

    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    ld.global.v2.u32 {%r5, %r6}, [%rd6];
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd7];

    // Round local FP32 partial through BF16 in registers so both ranks compute
    // bit-for-bit identical residuals with zero extra PCIe traffic.
    mov.b16 %h4, 0;
    cvt.rn.bf16.f32 %h0, %fa0;
    cvt.rn.bf16.f32 %h1, %fa1;
    cvt.rn.bf16.f32 %h2, %fa2;
    cvt.rn.bf16.f32 %h3, %fa3;
    mov.b32 %r11, {%h4, %h0};
    mov.b32 %r12, {%h4, %h1};
    mov.b32 %r13, {%h4, %h2};
    mov.b32 %r14, {%h4, %h3};
    mov.b32 %fa0, %r11;
    mov.b32 %fa1, %r12;
    mov.b32 %fa2, %r13;
    mov.b32 %fa3, %r14;

    // Unpack peer 4xBF16 -> 4xFP32.
    shl.b32 %r7, %r5, 16;
    and.b32 %r8, %r5, 0xffff0000;
    shl.b32 %r9, %r6, 16;
    and.b32 %r10, %r6, 0xffff0000;
    mov.b32 %fb0, %r7;
    mov.b32 %fb1, %r8;
    mov.b32 %fb2, %r9;
    mov.b32 %fb3, %r10;

    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    add.rn.f32 %fc0, %fc0, %fa0;
    add.rn.f32 %fc1, %fc1, %fa1;
    add.rn.f32 %fc2, %fc2, %fa2;
    add.rn.f32 %fc3, %fc3, %fa3;
    st.global.v4.f32 [%rd7], {%fc0, %fc1, %fc2, %fc3};
DONE:
    ret;
}

.visible .entry seismic_reduce_add_f32_from_bf16_2(
    .param .u64 p_res,
    .param .u64 p_local_f32,
    .param .u64 p_peer_bf16,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<5>;
    .reg .b16 %h<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_local_f32];
    ld.param.u64 %rd2, [p_peer_bf16];
    mul.wide.u32 %rd3, %r3, 4;
    mul.wide.u32 %rd4, %r3, 2;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd0, %rd3;

    ld.global.f32 %f0, [%rd5];
    mov.b16 %h1, 0;
    cvt.rn.bf16.f32 %h0, %f0;
    mov.b32 %r5, {%h1, %h0};
    mov.b32 %f0, %r5;

    ld.global.u16 %r6, [%rd6];
    shl.b32 %r7, %r6, 16;
    mov.b32 %f1, %r7;

    ld.global.f32 %f2, [%rd7];
    add.rn.f32 %f3, %f0, %f1;
    add.rn.f32 %f4, %f2, %f3;
    st.global.f32 [%rd7], %f4;
DONE:
    ret;
}

.visible .entry seismic_reduce_add_f32_from_bf16_n(
    .param .u64 p_res,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<3>;
    .reg .b16 %h<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r9, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;
    mul.wide.u32 %rd8, %r3, 4;

    mov.b16 %h1, 0;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    setp.eq.u32 %p2, %r6, %r9;
    @%p2 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    add.u64 %rd6, %rd5, %rd2;
    ld.global.u16 %r7, [%rd6];
    shl.b32 %r8, %r7, 16;
    mov.b32 %f1, %r8;
    bra ACCUM;
USE_LOCAL:
    add.u64 %rd6, %rd3, %rd8;
    ld.global.f32 %f1, [%rd6];
    cvt.rn.bf16.f32 %h0, %f1;
    mov.b32 %r8, {%h1, %h0};
    mov.b32 %f1, %r8;
ACCUM:
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    add.u64 %rd7, %rd0, %rd8;
    ld.global.f32 %f2, [%rd7];
    add.rn.f32 %f3, %f2, %f0;
    st.global.f32 [%rd7], %f3;
DONE:
    ret;
}

.visible .entry seismic_reduce_store_bf16_v4_2(
    .param .u64 p_dst,
    .param .u64 p_local_f32,
    .param .u64 p_peer_bf16,
    .param .u32 p_count_v4
) {
    .reg .pred %p<2>;
    .reg .u32 %r<15>;
    .reg .u64 %rd<8>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .b16 %h<5>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count_v4];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_local_f32];
    ld.param.u64 %rd2, [p_peer_bf16];
    mul.wide.u32 %rd3, %r3, 16;
    mul.wide.u32 %rd4, %r3, 8;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd0, %rd3;

    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    ld.global.v2.u32 {%r5, %r6}, [%rd6];

    // Round local FP32 partial through BF16 in registers so both ranks compute
    // bit-for-bit identical outputs with zero extra PCIe traffic.
    mov.b16 %h4, 0;
    cvt.rn.bf16.f32 %h0, %fa0;
    cvt.rn.bf16.f32 %h1, %fa1;
    cvt.rn.bf16.f32 %h2, %fa2;
    cvt.rn.bf16.f32 %h3, %fa3;
    mov.b32 %r11, {%h4, %h0};
    mov.b32 %r12, {%h4, %h1};
    mov.b32 %r13, {%h4, %h2};
    mov.b32 %r14, {%h4, %h3};
    mov.b32 %fa0, %r11;
    mov.b32 %fa1, %r12;
    mov.b32 %fa2, %r13;
    mov.b32 %fa3, %r14;

    // Unpack peer 4xBF16 -> 4xFP32.
    shl.b32 %r7, %r5, 16;
    and.b32 %r8, %r5, 0xffff0000;
    shl.b32 %r9, %r6, 16;
    and.b32 %r10, %r6, 0xffff0000;
    mov.b32 %fb0, %r7;
    mov.b32 %fb1, %r8;
    mov.b32 %fb2, %r9;
    mov.b32 %fb3, %r10;

    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    st.global.v4.f32 [%rd7], {%fa0, %fa1, %fa2, %fa3};
DONE:
    ret;
}

.visible .entry seismic_reduce_store_f32_from_bf16_2(
    .param .u64 p_dst,
    .param .u64 p_local_f32,
    .param .u64 p_peer_bf16,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<9>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;
    .reg .b16 %h<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_local_f32];
    ld.param.u64 %rd2, [p_peer_bf16];
    mul.wide.u32 %rd3, %r3, 4;
    mul.wide.u32 %rd4, %r3, 2;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd0, %rd3;

    ld.global.f32 %f0, [%rd5];
    mov.b16 %h1, 0;
    cvt.rn.bf16.f32 %h0, %f0;
    mov.b32 %r5, {%h1, %h0};
    mov.b32 %f0, %r5;

    ld.global.u16 %r6, [%rd6];
    shl.b32 %r7, %r6, 16;
    mov.b32 %f1, %r7;

    add.rn.f32 %f2, %f0, %f1;
    st.global.f32 [%rd7], %f2;
DONE:
    ret;
}

.visible .entry seismic_reduce_store_f32_from_bf16_n(
    .param .u64 p_dst,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<3>;
    .reg .b16 %h<2>;
    .reg .u32 %r<10>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r9, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;
    mul.wide.u32 %rd8, %r3, 4;

    mov.b16 %h1, 0;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    setp.eq.u32 %p2, %r6, %r9;
    @%p2 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    add.u64 %rd6, %rd5, %rd2;
    ld.global.u16 %r7, [%rd6];
    shl.b32 %r8, %r7, 16;
    mov.b32 %f1, %r8;
    bra ACCUM;
USE_LOCAL:
    add.u64 %rd6, %rd3, %rd8;
    ld.global.f32 %f1, [%rd6];
    cvt.rn.bf16.f32 %h0, %f1;
    mov.b32 %r8, {%h1, %h0};
    mov.b32 %f1, %r8;
ACCUM:
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
STORE:
    add.u64 %rd7, %rd0, %rd8;
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

.visible .entry seismic_wait_u32_eq(
    .param .u64 p_addr,
    .param .u32 p_val
) {
    .reg .pred %p0;
    .reg .u32 %r<2>;
    .reg .u64 %rd0;

    ld.param.u64 %rd0, [p_addr];
    ld.param.u32 %r0, [p_val];
WAIT_LOOP:
    ld.acquire.sys.global.u32 %r1, [%rd0];
    setp.eq.u32 %p0, %r1, %r0;
    @%p0 bra WAIT_DONE;
    nanosleep.u32 64;
    bra WAIT_LOOP;
WAIT_DONE:
    ret;
}

.visible .entry seismic_all_reduce_add_fused_1cta_f32_2(
    .param .u64 p_res,
    .param .u64 p_partial,
    .param .u64 p_own_stage,
    .param .u64 p_peer_stage,
    .param .u64 p_own_flag,
    .param .u64 p_peer_flag,
    .param .u32 p_count_v4,
    .param .u32 p_mode
) {
    .reg .pred %p<12>;
    .reg .b16 %h<2>;
    .reg .b32 %rb;
    .reg .u32 %r<9>;
    .reg .u64 %rd<14>;
    .reg .f32 %fa<24>;
    .reg .f32 %fb<24>;
    .reg .f32 %fc<4>;

    mov.u32 %r0, %tid.x;
    ld.param.u32 %r1, [p_count_v4];
    ld.param.u32 %r5, [p_mode];
    and.b32 %r6, %r5, 1;
    setp.ne.u32 %p6, %r6, 0;
    shr.u32 %r7, %r5, 1;
    setp.eq.u32 %p10, %r7, 1;
    setp.eq.u32 %p11, %r7, 2;
    mov.b16 %h1, 0;
    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_partial];
    ld.param.u64 %rd2, [p_own_stage];
    ld.param.u64 %rd3, [p_peer_stage];

    // Fast path for D <= 6144 (count_v4 <= 1536, <= 6 vec4s/thread):
    // cache local partial in registers across the barrier (eliminating Phase 3
    // VRAM re-reads) and issue all peer PCIe loads back-to-back in flight.
    setp.le.u32 %p9, %r1, 1536;
    @!%p9 bra SLOW_COPY;

    mul.wide.u32 %rd4, %r0, 16;
    add.u64 %rd10, %rd1, %rd4;
    add.u64 %rd11, %rd2, %rd4;
    add.u64 %rd12, %rd3, %rd4;
    add.u64 %rd13, %rd0, %rd4;

    setp.lt.u32 %p0, %r0, %r1;
    add.u32 %r6, %r0, 256;
    setp.lt.u32 %p1, %r6, %r1;
    add.u32 %r6, %r0, 512;
    setp.lt.u32 %p2, %r6, %r1;
    add.u32 %r6, %r0, 768;
    setp.lt.u32 %p3, %r6, %r1;
    add.u32 %r6, %r0, 1024;
    setp.lt.u32 %p4, %r6, %r1;
    add.u32 %r6, %r0, 1280;
    setp.lt.u32 %p5, %r6, %r1;

    @%p0 ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd10 + 0];
    @%p1 ld.global.v4.f32 {%fa4, %fa5, %fa6, %fa7}, [%rd10 + 4096];
    @%p2 ld.global.v4.f32 {%fa8, %fa9, %fa10, %fa11}, [%rd10 + 8192];
    @%p3 ld.global.v4.f32 {%fa12, %fa13, %fa14, %fa15}, [%rd10 + 12288];
    @%p4 ld.global.v4.f32 {%fa16, %fa17, %fa18, %fa19}, [%rd10 + 16384];
    @%p5 ld.global.v4.f32 {%fa20, %fa21, %fa22, %fa23}, [%rd10 + 20480];

    @%p0 st.global.v4.f32 [%rd11 + 0], {%fa0, %fa1, %fa2, %fa3};
    @%p1 st.global.v4.f32 [%rd11 + 4096], {%fa4, %fa5, %fa6, %fa7};
    @%p2 st.global.v4.f32 [%rd11 + 8192], {%fa8, %fa9, %fa10, %fa11};
    @%p3 st.global.v4.f32 [%rd11 + 12288], {%fa12, %fa13, %fa14, %fa15};
    @%p4 st.global.v4.f32 [%rd11 + 16384], {%fa16, %fa17, %fa18, %fa19};
    @%p5 st.global.v4.f32 [%rd11 + 20480], {%fa20, %fa21, %fa22, %fa23};
    bar.sync 0;

    setp.ne.u32 %p7, %r0, 0;
    @%p7 bra FAST_BARRIER_DONE;
    ld.param.u64 %rd7, [p_own_flag];
    ld.param.u64 %rd8, [p_peer_flag];
    mov.u32 %r3, 1;
    fence.sc.sys;
    st.release.sys.global.u32 [%rd7], %r3;
FAST_SPIN_WAIT:
    ld.acquire.sys.global.u32 %r4, [%rd8];
    setp.eq.u32 %p8, %r4, %r3;
    @%p8 bra FAST_BARRIER_DONE;
    nanosleep.u32 64;
    bra FAST_SPIN_WAIT;
FAST_BARRIER_DONE:
    bar.sync 0;

    // Issue all peer PCIe reads back-to-back to maximize in-flight TLPs.
    @%p0 ld.global.cv.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd12 + 0];
    @%p1 ld.global.cv.v4.f32 {%fb4, %fb5, %fb6, %fb7}, [%rd12 + 4096];
    @%p2 ld.global.cv.v4.f32 {%fb8, %fb9, %fb10, %fb11}, [%rd12 + 8192];
    @%p3 ld.global.cv.v4.f32 {%fb12, %fb13, %fb14, %fb15}, [%rd12 + 12288];
    @%p4 ld.global.cv.v4.f32 {%fb16, %fb17, %fb18, %fb19}, [%rd12 + 16384];
    @%p5 ld.global.cv.v4.f32 {%fb20, %fb21, %fb22, %fb23}, [%rd12 + 20480];

    @!%p0 bra DONE;
    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    @%p10 cvt.rn.bf16.f32 %h0, %fa0;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa0, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa1;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa1, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa2;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa2, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa3;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa3, %rb;
    @%p11 cvt.rn.f16.f32 %h0, %fa0;
    @%p11 cvt.f32.f16 %fa0, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa1;
    @%p11 cvt.f32.f16 %fa1, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa2;
    @%p11 cvt.f32.f16 %fa2, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa3;
    @%p11 cvt.f32.f16 %fa3, %h0;
    @%p6 bra FAST_ST0;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd13 + 0];
    add.rn.f32 %fa0, %fc0, %fa0;
    add.rn.f32 %fa1, %fc1, %fa1;
    add.rn.f32 %fa2, %fc2, %fa2;
    add.rn.f32 %fa3, %fc3, %fa3;
FAST_ST0:
    st.global.v4.f32 [%rd13 + 0], {%fa0, %fa1, %fa2, %fa3};

    @!%p1 bra DONE;
    add.rn.f32 %fa4, %fa4, %fb4;
    add.rn.f32 %fa5, %fa5, %fb5;
    add.rn.f32 %fa6, %fa6, %fb6;
    add.rn.f32 %fa7, %fa7, %fb7;
    @%p10 cvt.rn.bf16.f32 %h0, %fa4;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa4, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa5;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa5, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa6;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa6, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa7;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa7, %rb;
    @%p11 cvt.rn.f16.f32 %h0, %fa4;
    @%p11 cvt.f32.f16 %fa4, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa5;
    @%p11 cvt.f32.f16 %fa5, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa6;
    @%p11 cvt.f32.f16 %fa6, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa7;
    @%p11 cvt.f32.f16 %fa7, %h0;
    @%p6 bra FAST_ST1;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd13 + 4096];
    add.rn.f32 %fa4, %fc0, %fa4;
    add.rn.f32 %fa5, %fc1, %fa5;
    add.rn.f32 %fa6, %fc2, %fa6;
    add.rn.f32 %fa7, %fc3, %fa7;
FAST_ST1:
    st.global.v4.f32 [%rd13 + 4096], {%fa4, %fa5, %fa6, %fa7};

    @!%p2 bra DONE;
    add.rn.f32 %fa8, %fa8, %fb8;
    add.rn.f32 %fa9, %fa9, %fb9;
    add.rn.f32 %fa10, %fa10, %fb10;
    add.rn.f32 %fa11, %fa11, %fb11;
    @%p10 cvt.rn.bf16.f32 %h0, %fa8;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa8, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa9;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa9, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa10;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa10, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa11;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa11, %rb;
    @%p11 cvt.rn.f16.f32 %h0, %fa8;
    @%p11 cvt.f32.f16 %fa8, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa9;
    @%p11 cvt.f32.f16 %fa9, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa10;
    @%p11 cvt.f32.f16 %fa10, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa11;
    @%p11 cvt.f32.f16 %fa11, %h0;
    @%p6 bra FAST_ST2;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd13 + 8192];
    add.rn.f32 %fa8, %fc0, %fa8;
    add.rn.f32 %fa9, %fc1, %fa9;
    add.rn.f32 %fa10, %fc2, %fa10;
    add.rn.f32 %fa11, %fc3, %fa11;
FAST_ST2:
    st.global.v4.f32 [%rd13 + 8192], {%fa8, %fa9, %fa10, %fa11};

    @!%p3 bra DONE;
    add.rn.f32 %fa12, %fa12, %fb12;
    add.rn.f32 %fa13, %fa13, %fb13;
    add.rn.f32 %fa14, %fa14, %fb14;
    add.rn.f32 %fa15, %fa15, %fb15;
    @%p10 cvt.rn.bf16.f32 %h0, %fa12;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa12, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa13;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa13, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa14;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa14, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa15;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa15, %rb;
    @%p11 cvt.rn.f16.f32 %h0, %fa12;
    @%p11 cvt.f32.f16 %fa12, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa13;
    @%p11 cvt.f32.f16 %fa13, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa14;
    @%p11 cvt.f32.f16 %fa14, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa15;
    @%p11 cvt.f32.f16 %fa15, %h0;
    @%p6 bra FAST_ST3;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd13 + 12288];
    add.rn.f32 %fa12, %fc0, %fa12;
    add.rn.f32 %fa13, %fc1, %fa13;
    add.rn.f32 %fa14, %fc2, %fa14;
    add.rn.f32 %fa15, %fc3, %fa15;
FAST_ST3:
    st.global.v4.f32 [%rd13 + 12288], {%fa12, %fa13, %fa14, %fa15};

    @!%p4 bra DONE;
    add.rn.f32 %fa16, %fa16, %fb16;
    add.rn.f32 %fa17, %fa17, %fb17;
    add.rn.f32 %fa18, %fa18, %fb18;
    add.rn.f32 %fa19, %fa19, %fb19;
    @%p10 cvt.rn.bf16.f32 %h0, %fa16;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa16, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa17;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa17, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa18;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa18, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa19;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa19, %rb;
    @%p11 cvt.rn.f16.f32 %h0, %fa16;
    @%p11 cvt.f32.f16 %fa16, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa17;
    @%p11 cvt.f32.f16 %fa17, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa18;
    @%p11 cvt.f32.f16 %fa18, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa19;
    @%p11 cvt.f32.f16 %fa19, %h0;
    @%p6 bra FAST_ST4;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd13 + 16384];
    add.rn.f32 %fa16, %fc0, %fa16;
    add.rn.f32 %fa17, %fc1, %fa17;
    add.rn.f32 %fa18, %fc2, %fa18;
    add.rn.f32 %fa19, %fc3, %fa19;
FAST_ST4:
    st.global.v4.f32 [%rd13 + 16384], {%fa16, %fa17, %fa18, %fa19};

    @!%p5 bra DONE;
    add.rn.f32 %fa20, %fa20, %fb20;
    add.rn.f32 %fa21, %fa21, %fb21;
    add.rn.f32 %fa22, %fa22, %fb22;
    add.rn.f32 %fa23, %fa23, %fb23;
    @%p10 cvt.rn.bf16.f32 %h0, %fa20;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa20, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa21;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa21, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa22;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa22, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa23;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa23, %rb;
    @%p11 cvt.rn.f16.f32 %h0, %fa20;
    @%p11 cvt.f32.f16 %fa20, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa21;
    @%p11 cvt.f32.f16 %fa21, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa22;
    @%p11 cvt.f32.f16 %fa22, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa23;
    @%p11 cvt.f32.f16 %fa23, %h0;
    @%p6 bra FAST_ST5;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd13 + 20480];
    add.rn.f32 %fa20, %fc0, %fa20;
    add.rn.f32 %fa21, %fc1, %fa21;
    add.rn.f32 %fa22, %fc2, %fa22;
    add.rn.f32 %fa23, %fc3, %fa23;
FAST_ST5:
    st.global.v4.f32 [%rd13 + 20480], {%fa20, %fa21, %fa22, %fa23};
    ret;

SLOW_COPY:
    // Phase 1: copy local partial -> own staging slice (16B vectorized).
    mov.u32 %r2, %r0;
COPY_LOOP:
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra COPY_DONE;
    mul.wide.u32 %rd4, %r2, 16;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    st.global.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};
    add.u32 %r2, %r2, 256;
    bra COPY_LOOP;
COPY_DONE:
    bar.sync 0;

    // Phase 2: thread 0 publishes own_flag and waits for peer_flag.
    setp.ne.u32 %p7, %r0, 0;
    @%p7 bra BARRIER_DONE;
    ld.param.u64 %rd7, [p_own_flag];
    ld.param.u64 %rd8, [p_peer_flag];
    mov.u32 %r3, 1;
    fence.sc.sys;
    st.release.sys.global.u32 [%rd7], %r3;
SPIN_WAIT:
    ld.acquire.sys.global.u32 %r4, [%rd8];
    setp.eq.u32 %p8, %r4, %r3;
    @%p8 bra BARRIER_DONE;
    nanosleep.u32 64;
    bra SPIN_WAIT;
BARRIER_DONE:
    bar.sync 0;

    // Phase 3: reduce local partial + peer stage (+ optional residual, IEEE-754 FP32).
    mov.u32 %r2, %r0;
RED_LOOP:
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra DONE;
    mul.wide.u32 %rd4, %r2, 16;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd3, %rd4;
    add.u64 %rd9, %rd0, %rd4;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    ld.global.cv.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd6];
    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    @%p10 cvt.rn.bf16.f32 %h0, %fa0;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa0, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa1;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa1, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa2;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa2, %rb;
    @%p10 cvt.rn.bf16.f32 %h0, %fa3;
    @%p10 mov.b32 %rb, {%h1, %h0};
    @%p10 mov.b32 %fa3, %rb;
    @%p11 cvt.rn.f16.f32 %h0, %fa0;
    @%p11 cvt.f32.f16 %fa0, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa1;
    @%p11 cvt.f32.f16 %fa1, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa2;
    @%p11 cvt.f32.f16 %fa2, %h0;
    @%p11 cvt.rn.f16.f32 %h0, %fa3;
    @%p11 cvt.f32.f16 %fa3, %h0;
    @%p6 bra STORE_ONLY;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd9];
    add.rn.f32 %fa0, %fc0, %fa0;
    add.rn.f32 %fa1, %fc1, %fa1;
    add.rn.f32 %fa2, %fc2, %fa2;
    add.rn.f32 %fa3, %fc3, %fa3;
STORE_ONLY:
    st.global.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};
    add.u32 %r2, %r2, 256;
    bra RED_LOOP;
DONE:
    ret;
}

.visible .entry seismic_all_reduce_add_fused_1cta_bf16_2(
    .param .u64 p_res,
    .param .u64 p_partial,
    .param .u64 p_own_stage,
    .param .u64 p_peer_stage,
    .param .u64 p_own_flag,
    .param .u64 p_peer_flag,
    .param .u32 p_count_v4,
    .param .u32 p_mode
) {
    .reg .pred %p<6>;
    .reg .b32 %rb;
    .reg .u32 %r<18>;
    .reg .u64 %rd<11>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;
    .reg .b16 %h<5>;

    mov.u32 %r0, %tid.x;
    ld.param.u32 %r1, [p_count_v4];
    ld.param.u32 %r15, [p_mode];
    and.b32 %r16, %r15, 1;
    setp.ne.u32 %p3, %r16, 0;
    shr.u32 %r17, %r15, 1;
    setp.eq.u32 %p4, %r17, 1;
    setp.eq.u32 %p5, %r17, 2;
    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_partial];
    ld.param.u64 %rd2, [p_own_stage];
    ld.param.u64 %rd3, [p_peer_stage];

    // Phase 1: pack local F32 partial -> BF16 in own staging slice.
    mov.u32 %r2, %r0;
COPY_LOOP:
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra COPY_DONE;
    mul.wide.u32 %rd4, %r2, 16;
    mul.wide.u32 %rd10, %r2, 8;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd10;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    cvt.rn.bf16.f32 %h0, %fa0;
    cvt.rn.bf16.f32 %h1, %fa1;
    cvt.rn.bf16.f32 %h2, %fa2;
    cvt.rn.bf16.f32 %h3, %fa3;
    mov.b32 %r5, {%h0, %h1};
    mov.b32 %r6, {%h2, %h3};
    st.global.v2.u32 [%rd6], {%r5, %r6};
    add.u32 %r2, %r2, 256;
    bra COPY_LOOP;
COPY_DONE:
    bar.sync 0;

    // Phase 2: thread 0 publishes own_flag and waits for peer_flag.
    setp.ne.u32 %p1, %r0, 0;
    @%p1 bra BARRIER_DONE;
    ld.param.u64 %rd7, [p_own_flag];
    ld.param.u64 %rd8, [p_peer_flag];
    mov.u32 %r3, 1;
    fence.sc.sys;
    st.release.sys.global.u32 [%rd7], %r3;
SPIN_WAIT:
    ld.acquire.sys.global.u32 %r4, [%rd8];
    setp.eq.u32 %p2, %r4, %r3;
    @%p2 bra BARRIER_DONE;
    nanosleep.u32 64;
    bra SPIN_WAIT;
BARRIER_DONE:
    bar.sync 0;

    // Phase 3: round local partial through BF16 + unpack peer BF16 (+ optional rounding & residual).
    mov.b16 %h4, 0;
    mov.u32 %r2, %r0;
RED_LOOP:
    setp.ge.u32 %p0, %r2, %r1;
    @%p0 bra DONE;
    mul.wide.u32 %rd4, %r2, 16;
    mul.wide.u32 %rd10, %r2, 8;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd3, %rd10;
    add.u64 %rd9, %rd0, %rd4;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    ld.global.cv.v2.u32 {%r5, %r6}, [%rd6];

    cvt.rn.bf16.f32 %h0, %fa0;
    cvt.rn.bf16.f32 %h1, %fa1;
    cvt.rn.bf16.f32 %h2, %fa2;
    cvt.rn.bf16.f32 %h3, %fa3;
    mov.b32 %r11, {%h4, %h0};
    mov.b32 %r12, {%h4, %h1};
    mov.b32 %r13, {%h4, %h2};
    mov.b32 %r14, {%h4, %h3};
    mov.b32 %fa0, %r11;
    mov.b32 %fa1, %r12;
    mov.b32 %fa2, %r13;
    mov.b32 %fa3, %r14;

    shl.b32 %r7, %r5, 16;
    and.b32 %r8, %r5, 0xffff0000;
    shl.b32 %r9, %r6, 16;
    and.b32 %r10, %r6, 0xffff0000;
    mov.b32 %fb0, %r7;
    mov.b32 %fb1, %r8;
    mov.b32 %fb2, %r9;
    mov.b32 %fb3, %r10;

    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    @%p4 cvt.rn.bf16.f32 %h0, %fa0;
    @%p4 mov.b32 %rb, {%h4, %h0};
    @%p4 mov.b32 %fa0, %rb;
    @%p4 cvt.rn.bf16.f32 %h0, %fa1;
    @%p4 mov.b32 %rb, {%h4, %h0};
    @%p4 mov.b32 %fa1, %rb;
    @%p4 cvt.rn.bf16.f32 %h0, %fa2;
    @%p4 mov.b32 %rb, {%h4, %h0};
    @%p4 mov.b32 %fa2, %rb;
    @%p4 cvt.rn.bf16.f32 %h0, %fa3;
    @%p4 mov.b32 %rb, {%h4, %h0};
    @%p4 mov.b32 %fa3, %rb;
    @%p5 cvt.rn.f16.f32 %h0, %fa0;
    @%p5 cvt.f32.f16 %fa0, %h0;
    @%p5 cvt.rn.f16.f32 %h0, %fa1;
    @%p5 cvt.f32.f16 %fa1, %h0;
    @%p5 cvt.rn.f16.f32 %h0, %fa2;
    @%p5 cvt.f32.f16 %fa2, %h0;
    @%p5 cvt.rn.f16.f32 %h0, %fa3;
    @%p5 cvt.f32.f16 %fa3, %h0;
    @%p3 bra STORE_ONLY_BF16;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd9];
    add.rn.f32 %fa0, %fc0, %fa0;
    add.rn.f32 %fa1, %fc1, %fa1;
    add.rn.f32 %fa2, %fc2, %fa2;
    add.rn.f32 %fa3, %fc3, %fa3;
STORE_ONLY_BF16:
    st.global.v4.f32 [%rd9], {%fa0, %fa1, %fa2, %fa3};
    add.u32 %r2, %r2, 256;
    bra RED_LOOP;
DONE:
    ret;
}

.visible .entry seismic_reduce_mode_v4_f32_2(
    .param .u64 p_dst,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count_v4,
    .param .u32 p_mode
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %rb;
    .reg .u32 %r<8>;
    .reg .u64 %rd<7>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count_v4];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u32 %r5, [p_mode];
    and.b32 %r6, %r5, 1;
    setp.ne.u32 %p1, %r6, 0;
    shr.u32 %r7, %r5, 1;
    setp.eq.u32 %p2, %r7, 1;
    setp.eq.u32 %p3, %r7, 2;
    mov.b16 %h1, 0;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 16;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd4];
    ld.global.v4.f32 {%fb0, %fb1, %fb2, %fb3}, [%rd5];
    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    @%p2 cvt.rn.bf16.f32 %h0, %fa0;
    @%p2 mov.b32 %rb, {%h1, %h0};
    @%p2 mov.b32 %fa0, %rb;
    @%p2 cvt.rn.bf16.f32 %h0, %fa1;
    @%p2 mov.b32 %rb, {%h1, %h0};
    @%p2 mov.b32 %fa1, %rb;
    @%p2 cvt.rn.bf16.f32 %h0, %fa2;
    @%p2 mov.b32 %rb, {%h1, %h0};
    @%p2 mov.b32 %fa2, %rb;
    @%p2 cvt.rn.bf16.f32 %h0, %fa3;
    @%p2 mov.b32 %rb, {%h1, %h0};
    @%p2 mov.b32 %fa3, %rb;
    @%p3 cvt.rn.f16.f32 %h0, %fa0;
    @%p3 cvt.f32.f16 %fa0, %h0;
    @%p3 cvt.rn.f16.f32 %h0, %fa1;
    @%p3 cvt.f32.f16 %fa1, %h0;
    @%p3 cvt.rn.f16.f32 %h0, %fa2;
    @%p3 cvt.f32.f16 %fa2, %h0;
    @%p3 cvt.rn.f16.f32 %h0, %fa3;
    @%p3 cvt.f32.f16 %fa3, %h0;
    @%p1 bra STORE;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd6];
    add.rn.f32 %fa0, %fc0, %fa0;
    add.rn.f32 %fa1, %fc1, %fa1;
    add.rn.f32 %fa2, %fc2, %fa2;
    add.rn.f32 %fa3, %fc3, %fa3;
STORE:
    st.global.v4.f32 [%rd6], {%fa0, %fa1, %fa2, %fa3};
DONE:
    ret;
}

.visible .entry seismic_reduce_mode_f32_2(
    .param .u64 p_dst,
    .param .u64 p_s0,
    .param .u64 p_s1,
    .param .u32 p_count,
    .param .u32 p_mode
) {
    .reg .pred %p<4>;
    .reg .b16 %h<2>;
    .reg .b32 %rb;
    .reg .u32 %r<8>;
    .reg .u64 %rd<7>;
    .reg .f32 %f<4>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u32 %r5, [p_mode];
    and.b32 %r6, %r5, 1;
    setp.ne.u32 %p1, %r6, 0;
    shr.u32 %r7, %r5, 1;
    setp.eq.u32 %p2, %r7, 1;
    setp.eq.u32 %p3, %r7, 2;
    mov.b16 %h1, 0;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_s0];
    ld.param.u64 %rd2, [p_s1];
    mul.wide.u32 %rd3, %r3, 4;
    add.u64 %rd4, %rd1, %rd3;
    add.u64 %rd5, %rd2, %rd3;
    add.u64 %rd6, %rd0, %rd3;
    ld.global.f32 %f0, [%rd4];
    ld.global.f32 %f1, [%rd5];
    add.rn.f32 %f2, %f0, %f1;
    @%p2 cvt.rn.bf16.f32 %h0, %f2;
    @%p2 mov.b32 %rb, {%h1, %h0};
    @%p2 mov.b32 %f2, %rb;
    @%p3 cvt.rn.f16.f32 %h0, %f2;
    @%p3 cvt.f32.f16 %f2, %h0;
    @%p1 bra STORE;
    ld.global.f32 %f3, [%rd6];
    add.rn.f32 %f2, %f3, %f2;
STORE:
    st.global.f32 [%rd6], %f2;
DONE:
    ret;
}

.visible .entry seismic_reduce_mode_f32_n(
    .param .u64 p_dst,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count,
    .param .u32 p_mode
) {
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .b32 %rb;
    .reg .u32 %r<11>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u32 %r7, [p_mode];
    and.b32 %r8, %r7, 1;
    setp.ne.u32 %p2, %r8, 0;
    shr.u32 %r9, %r7, 1;
    setp.eq.u32 %p3, %r9, 1;
    setp.eq.u32 %p4, %r9, 2;
    mov.b16 %h1, 0;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r10, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 4;
    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra AFTER_SUM;
    setp.eq.u32 %p5, %r6, %r10;
    @%p5 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    bra LOAD_ELEM;
USE_LOCAL:
    mov.u64 %rd5, %rd3;
LOAD_ELEM:
    add.u64 %rd6, %rd5, %rd2;
    ld.global.f32 %f1, [%rd6];
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
AFTER_SUM:
    @%p3 cvt.rn.bf16.f32 %h0, %f0;
    @%p3 mov.b32 %rb, {%h1, %h0};
    @%p3 mov.b32 %f0, %rb;
    @%p4 cvt.rn.f16.f32 %h0, %f0;
    @%p4 cvt.f32.f16 %f0, %h0;
    add.u64 %rd7, %rd0, %rd2;
    @%p2 bra STORE;
    ld.global.f32 %f2, [%rd7];
    add.rn.f32 %f0, %f2, %f0;
STORE:
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}

.visible .entry seismic_reduce_mode_bf16_v4_2(
    .param .u64 p_dst,
    .param .u64 p_local_f32,
    .param .u64 p_peer_bf16,
    .param .u32 p_count_v4,
    .param .u32 p_mode
) {
    .reg .pred %p<4>;
    .reg .b32 %rb;
    .reg .u32 %r<18>;
    .reg .u64 %rd<8>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;
    .reg .b16 %h<5>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count_v4];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u32 %r15, [p_mode];
    and.b32 %r16, %r15, 1;
    setp.ne.u32 %p1, %r16, 0;
    shr.u32 %r17, %r15, 1;
    setp.eq.u32 %p2, %r17, 1;
    setp.eq.u32 %p3, %r17, 2;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_local_f32];
    ld.param.u64 %rd2, [p_peer_bf16];
    mul.wide.u32 %rd3, %r3, 16;
    mul.wide.u32 %rd4, %r3, 8;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd0, %rd3;

    ld.global.v4.f32 {%fa0, %fa1, %fa2, %fa3}, [%rd5];
    ld.global.v2.u32 {%r5, %r6}, [%rd6];

    mov.b16 %h4, 0;
    cvt.rn.bf16.f32 %h0, %fa0;
    cvt.rn.bf16.f32 %h1, %fa1;
    cvt.rn.bf16.f32 %h2, %fa2;
    cvt.rn.bf16.f32 %h3, %fa3;
    mov.b32 %r11, {%h4, %h0};
    mov.b32 %r12, {%h4, %h1};
    mov.b32 %r13, {%h4, %h2};
    mov.b32 %r14, {%h4, %h3};
    mov.b32 %fa0, %r11;
    mov.b32 %fa1, %r12;
    mov.b32 %fa2, %r13;
    mov.b32 %fa3, %r14;

    shl.b32 %r7, %r5, 16;
    and.b32 %r8, %r5, 0xffff0000;
    shl.b32 %r9, %r6, 16;
    and.b32 %r10, %r6, 0xffff0000;
    mov.b32 %fb0, %r7;
    mov.b32 %fb1, %r8;
    mov.b32 %fb2, %r9;
    mov.b32 %fb3, %r10;

    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    @%p2 cvt.rn.bf16.f32 %h0, %fa0;
    @%p2 mov.b32 %rb, {%h4, %h0};
    @%p2 mov.b32 %fa0, %rb;
    @%p2 cvt.rn.bf16.f32 %h0, %fa1;
    @%p2 mov.b32 %rb, {%h4, %h0};
    @%p2 mov.b32 %fa1, %rb;
    @%p2 cvt.rn.bf16.f32 %h0, %fa2;
    @%p2 mov.b32 %rb, {%h4, %h0};
    @%p2 mov.b32 %fa2, %rb;
    @%p2 cvt.rn.bf16.f32 %h0, %fa3;
    @%p2 mov.b32 %rb, {%h4, %h0};
    @%p2 mov.b32 %fa3, %rb;
    @%p3 cvt.rn.f16.f32 %h0, %fa0;
    @%p3 cvt.f32.f16 %fa0, %h0;
    @%p3 cvt.rn.f16.f32 %h0, %fa1;
    @%p3 cvt.f32.f16 %fa1, %h0;
    @%p3 cvt.rn.f16.f32 %h0, %fa2;
    @%p3 cvt.f32.f16 %fa2, %h0;
    @%p3 cvt.rn.f16.f32 %h0, %fa3;
    @%p3 cvt.f32.f16 %fa3, %h0;
    @%p1 bra STORE;
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd7];
    add.rn.f32 %fa0, %fc0, %fa0;
    add.rn.f32 %fa1, %fc1, %fa1;
    add.rn.f32 %fa2, %fc2, %fa2;
    add.rn.f32 %fa3, %fc3, %fa3;
STORE:
    st.global.v4.f32 [%rd7], {%fa0, %fa1, %fa2, %fa3};
DONE:
    ret;
}

.visible .entry seismic_reduce_mode_f32_from_bf16_2(
    .param .u64 p_dst,
    .param .u64 p_local_f32,
    .param .u64 p_peer_bf16,
    .param .u32 p_count,
    .param .u32 p_mode
) {
    .reg .pred %p<4>;
    .reg .b32 %rb;
    .reg .u32 %r<11>;
    .reg .u64 %rd<8>;
    .reg .f32 %f<4>;
    .reg .b16 %h<2>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u32 %r8, [p_mode];
    and.b32 %r9, %r8, 1;
    setp.ne.u32 %p1, %r9, 0;
    shr.u32 %r10, %r8, 1;
    setp.eq.u32 %p2, %r10, 1;
    setp.eq.u32 %p3, %r10, 2;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd1, [p_local_f32];
    ld.param.u64 %rd2, [p_peer_bf16];
    mul.wide.u32 %rd3, %r3, 4;
    mul.wide.u32 %rd4, %r3, 2;
    add.u64 %rd5, %rd1, %rd3;
    add.u64 %rd6, %rd2, %rd4;
    add.u64 %rd7, %rd0, %rd3;

    ld.global.f32 %f0, [%rd5];
    mov.b16 %h1, 0;
    cvt.rn.bf16.f32 %h0, %f0;
    mov.b32 %r5, {%h1, %h0};
    mov.b32 %f0, %r5;

    ld.global.u16 %r6, [%rd6];
    shl.b32 %r7, %r6, 16;
    mov.b32 %f1, %r7;

    add.rn.f32 %f2, %f0, %f1;
    @%p2 cvt.rn.bf16.f32 %h0, %f2;
    @%p2 mov.b32 %rb, {%h1, %h0};
    @%p2 mov.b32 %f2, %rb;
    @%p3 cvt.rn.f16.f32 %h0, %f2;
    @%p3 cvt.f32.f16 %f2, %h0;
    @%p1 bra STORE;
    ld.global.f32 %f3, [%rd7];
    add.rn.f32 %f2, %f3, %f2;
STORE:
    st.global.f32 [%rd7], %f2;
DONE:
    ret;
}

.visible .entry seismic_reduce_mode_f32_from_bf16_n(
    .param .u64 p_dst,
    .param .u64 p_local_src,
    .param .u64 p_table,
    .param .u32 p_local_rank,
    .param .u32 p_ranks,
    .param .u32 p_count,
    .param .u32 p_mode
) {
    .reg .pred %p<6>;
    .reg .b16 %h<2>;
    .reg .b32 %rb;
    .reg .u32 %r<13>;
    .reg .u64 %rd<9>;
    .reg .f32 %f<3>;

    mov.u32 %r0, %ctaid.x;
    mov.u32 %r1, %ntid.x;
    mov.u32 %r2, %tid.x;
    mad.lo.u32 %r3, %r0, %r1, %r2;
    ld.param.u32 %r4, [p_count];
    setp.ge.u32 %p0, %r3, %r4;
    @%p0 bra DONE;

    ld.param.u32 %r9, [p_mode];
    and.b32 %r10, %r9, 1;
    setp.ne.u32 %p2, %r10, 0;
    shr.u32 %r11, %r9, 1;
    setp.eq.u32 %p3, %r11, 1;
    setp.eq.u32 %p4, %r11, 2;
    mov.b16 %h1, 0;

    ld.param.u64 %rd0, [p_dst];
    ld.param.u64 %rd3, [p_local_src];
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r12, [p_local_rank];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;
    mul.wide.u32 %rd8, %r3, 4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra AFTER_SUM;
    setp.eq.u32 %p5, %r6, %r12;
    @%p5 bra USE_LOCAL;
    ld.global.u64 %rd5, [%rd1];
    add.u64 %rd1, %rd1, 8;
    add.u64 %rd6, %rd5, %rd2;
    ld.global.u16 %r7, [%rd6];
    shl.b32 %r8, %r7, 16;
    mov.b32 %f1, %r8;
    bra ACCUM;
USE_LOCAL:
    add.u64 %rd6, %rd3, %rd8;
    ld.global.f32 %f1, [%rd6];
    cvt.rn.bf16.f32 %h0, %f1;
    mov.b32 %r8, {%h1, %h0};
    mov.b32 %f1, %r8;
ACCUM:
    add.rn.f32 %f0, %f0, %f1;
    add.u32 %r6, %r6, 1;
    bra LOOP;
AFTER_SUM:
    @%p3 cvt.rn.bf16.f32 %h0, %f0;
    @%p3 mov.b32 %rb, {%h1, %h0};
    @%p3 mov.b32 %f0, %rb;
    @%p4 cvt.rn.f16.f32 %h0, %f0;
    @%p4 cvt.f32.f16 %f0, %h0;
    add.u64 %rd7, %rd0, %rd8;
    @%p2 bra STORE;
    ld.global.f32 %f2, [%rd7];
    add.rn.f32 %f0, %f2, %f0;
STORE:
    st.global.f32 [%rd7], %f0;
DONE:
    ret;
}
"#;

#[cfg(test)]
mod tests {
    use super::COLLECTIVE_PTX;

    #[test]
    fn lossy_bf16_mode_kernels_accept_p_mode_and_rounding() {
        let entries = [
            "seismic_all_reduce_add_fused_1cta_bf16_2",
            "seismic_reduce_mode_bf16_v4_2",
            "seismic_reduce_mode_f32_from_bf16_2",
            "seismic_reduce_mode_f32_from_bf16_n",
        ];
        for entry in entries {
            let marker = format!(".visible .entry {entry}(");
            let start = COLLECTIVE_PTX
                .find(&marker)
                .unwrap_or_else(|| panic!("missing PTX entry {entry}"));
            let end = COLLECTIVE_PTX[start + marker.len()..]
                .find(".visible .entry ")
                .map_or(COLLECTIVE_PTX.len(), |rel| start + marker.len() + rel);
            let body = &COLLECTIVE_PTX[start..end];
            assert!(
                body.contains(".param .u32 p_mode"),
                "{entry} must accept .param .u32 p_mode"
            );
            assert!(
                !body.contains("p_overwrite"),
                "{entry} must not use legacy 1-bit p_overwrite"
            );
            assert!(
                body.contains("cvt.rn.bf16.f32") && body.contains("cvt.rn.f16.f32"),
                "{entry} must support both BF16 and F16 rounding"
            );
        }
    }

    #[test]
    fn reduce_n_kernels_accept_immutable_p_local_src_and_p_local_rank() {
        let entries = [
            ("seismic_reduce_f32_n", false, false),
            ("seismic_reduce_f16_n", false, false),
            ("seismic_reduce_bf16_n", false, false),
            ("seismic_reduce_add_f32_n", false, false),
            ("seismic_reduce_add_f16_n", false, false),
            ("seismic_reduce_add_bf16_n", false, false),
            ("seismic_reduce_mode_f32_n", true, false),
            ("seismic_reduce_add_f32_from_bf16_n", false, true),
            ("seismic_reduce_store_f32_from_bf16_n", false, true),
            ("seismic_reduce_mode_f32_from_bf16_n", true, true),
        ];
        for (entry, expect_mode, expect_local_f32_to_bf16) in entries {
            let marker = format!(".visible .entry {entry}(");
            let start = COLLECTIVE_PTX
                .find(&marker)
                .unwrap_or_else(|| panic!("missing PTX entry {entry}"));
            let end = COLLECTIVE_PTX[start + marker.len()..]
                .find(".visible .entry ")
                .map_or(COLLECTIVE_PTX.len(), |rel| start + marker.len() + rel);
            let body = &COLLECTIVE_PTX[start..end];
            assert!(
                body.contains(".param .u64 p_local_src"),
                "{entry} must accept .param .u64 p_local_src"
            );
            assert!(
                body.contains(".param .u64 p_table"),
                "{entry} must accept .param .u64 p_table"
            );
            assert!(
                body.contains(".param .u32 p_local_rank"),
                "{entry} must accept .param .u32 p_local_rank"
            );
            assert!(
                body.contains(".param .u32 p_ranks"),
                "{entry} must accept .param .u32 p_ranks"
            );
            assert!(
                body.contains(".param .u32 p_count"),
                "{entry} must accept .param .u32 p_count"
            );
            assert_eq!(
                body.contains(".param .u32 p_mode"),
                expect_mode,
                "{entry} p_mode presence mismatch"
            );
            assert!(
                body.contains("USE_LOCAL:"),
                "{entry} must branch to p_local_src at p_local_rank in 0..P-1 rank order"
            );
            assert!(
                !body.contains("mul.wide.u32 %rd3, %r6, 8"),
                "{entry} must advance sequentially through P-1 peer table instead of indexing P entries"
            );
            if expect_local_f32_to_bf16 {
                assert!(
                    body.contains("ld.global.f32 %f1, [%rd6]")
                        && body.contains("cvt.rn.bf16.f32 %h0, %f1"),
                    "{entry} must read local FP32 partial directly and round to BF16 in registers"
                );
            }
        }
    }
}
