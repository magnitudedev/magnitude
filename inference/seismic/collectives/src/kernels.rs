//! Minimal, self-contained PTX 7.5 (`sm_80` baseline) kernels for collective
//! staging copies and deterministic FP32 rank-order `0..P-1` reductions.
//!
//! **Invariant:** No kernel in this module ever spins on a host or DMA
//! completion flag. All cross-device synchronization happens strictly outside
//! kernels via `cuStreamBatchMemOp` / `cuGraphAddBatchMemOpNode` or `CUevent`.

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
    pub reduce_add_bf16_v4_2: PeerFunction,
    pub reduce_add_f32_from_bf16_2: PeerFunction,
    pub reduce_add_f32_from_bf16_n: PeerFunction,
    pub reduce_add_f16_2: PeerFunction,
    pub reduce_add_bf16_2: PeerFunction,
    pub reduce_add_f32_n: PeerFunction,
    pub reduce_add_f16_n: PeerFunction,
    pub reduce_add_bf16_n: PeerFunction,
    pub argmax_f32: PeerFunction,
    pub wait_u32_eq: PeerFunction,
    pub sys_barrier_2: PeerFunction,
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
            reduce_add_bf16_v4_2: module.function("seismic_reduce_add_bf16_v4_2")?,
            reduce_add_f32_from_bf16_2: module.function("seismic_reduce_add_f32_from_bf16_2")?,
            reduce_add_f32_from_bf16_n: module.function("seismic_reduce_add_f32_from_bf16_n")?,
            reduce_add_f16_2: module.function("seismic_reduce_add_f16_2")?,
            reduce_add_bf16_2: module.function("seismic_reduce_add_bf16_2")?,
            reduce_add_f32_n: module.function("seismic_reduce_add_f32_n")?,
            reduce_add_f16_n: module.function("seismic_reduce_add_f16_n")?,
            reduce_add_bf16_n: module.function("seismic_reduce_add_bf16_n")?,
            argmax_f32: module.function("seismic_argmax_f32")?,
            wait_u32_eq: module.function("seismic_wait_u32_eq")?,
            sys_barrier_2: module.function("seismic_sys_barrier_2")?,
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
    .param .u64 p_table,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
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
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    mul.wide.u32 %rd3, %r6, 8;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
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
    .param .u64 p_table,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h<2>;
    .reg .u32 %r<7>;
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
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    mul.wide.u32 %rd3, %r6, 8;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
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
    .param .u64 p_table,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h0;
    .reg .u32 %r<9>;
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
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    mul.wide.u32 %rd3, %r6, 8;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
    add.u64 %rd6, %rd5, %rd2;
    ld.global.u16 %r7, [%rd6];
    shl.b32 %r8, %r7, 16;
    mov.b32 %f1, %r8;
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
    .param .u64 p_table,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<7>;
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
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    mul.wide.u32 %rd3, %r6, 8;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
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
    .param .u64 p_table,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h<3>;
    .reg .u32 %r<7>;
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
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    mul.wide.u32 %rd3, %r6, 8;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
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
    .param .u64 p_table,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .b16 %h0;
    .reg .u32 %r<11>;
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
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    mul.wide.u32 %rd3, %r6, 8;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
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
    .param .u64 p_table,
    .param .u32 p_ranks,
    .param .u32 p_count
) {
    .reg .pred %p<2>;
    .reg .u32 %r<9>;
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
    ld.param.u64 %rd1, [p_table];
    ld.param.u32 %r5, [p_ranks];
    mul.wide.u32 %rd2, %r3, 2;
    mul.wide.u32 %rd8, %r3, 4;

    mov.f32 %f0, 0f00000000;
    mov.u32 %r6, 0;
LOOP:
    setp.ge.u32 %p1, %r6, %r5;
    @%p1 bra STORE;
    mul.wide.u32 %rd3, %r6, 8;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.u64 %rd5, [%rd4];
    add.u64 %rd6, %rd5, %rd2;
    ld.global.u16 %r7, [%rd6];
    shl.b32 %r8, %r7, 16;
    mov.b32 %f1, %r8;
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

.visible .entry seismic_sys_barrier_2(
    .param .u64 p_own_flag,
    .param .u64 p_peer_flag
) {
    .reg .pred %p0;
    .reg .u32 %r<2>;
    .reg .u64 %rd<2>;

    ld.param.u64 %rd0, [p_own_flag];
    ld.param.u64 %rd1, [p_peer_flag];
    mov.u32 %r0, 1;
    fence.sc.sys;
    st.release.sys.global.u32 [%rd0], %r0;
SPIN:
    ld.acquire.sys.global.u32 %r1, [%rd1];
    setp.eq.u32 %p0, %r1, %r0;
    @!%p0 bra SPIN;
    ret;
}

.visible .entry seismic_all_reduce_add_fused_1cta_f32_2(
    .param .u64 p_res,
    .param .u64 p_partial,
    .param .u64 p_own_stage,
    .param .u64 p_peer_stage,
    .param .u64 p_own_flag,
    .param .u64 p_peer_flag,
    .param .u32 p_count_v4
) {
    .reg .pred %p<3>;
    .reg .u32 %r<6>;
    .reg .u64 %rd<10>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;

    mov.u32 %r0, %tid.x;
    ld.param.u32 %r1, [p_count_v4];
    ld.param.u64 %rd0, [p_res];
    ld.param.u64 %rd1, [p_partial];
    ld.param.u64 %rd2, [p_own_stage];
    ld.param.u64 %rd3, [p_peer_stage];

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

    // Phase 3: reduce local partial + peer stage + residual (commutative IEEE-754 FP32).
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
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd9];
    add.rn.f32 %fa0, %fa0, %fb0;
    add.rn.f32 %fa1, %fa1, %fb1;
    add.rn.f32 %fa2, %fa2, %fb2;
    add.rn.f32 %fa3, %fa3, %fb3;
    add.rn.f32 %fc0, %fc0, %fa0;
    add.rn.f32 %fc1, %fc1, %fa1;
    add.rn.f32 %fc2, %fc2, %fa2;
    add.rn.f32 %fc3, %fc3, %fa3;
    st.global.v4.f32 [%rd9], {%fc0, %fc1, %fc2, %fc3};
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
    .param .u32 p_count_v4
) {
    .reg .pred %p<3>;
    .reg .u32 %r<15>;
    .reg .u64 %rd<11>;
    .reg .f32 %fa<4>;
    .reg .f32 %fb<4>;
    .reg .f32 %fc<4>;
    .reg .b16 %h<5>;

    mov.u32 %r0, %tid.x;
    ld.param.u32 %r1, [p_count_v4];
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

    // Phase 3: round local partial through BF16 + unpack peer BF16 + add residual.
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
    ld.global.v4.f32 {%fc0, %fc1, %fc2, %fc3}, [%rd9];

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
    add.rn.f32 %fc0, %fc0, %fa0;
    add.rn.f32 %fc1, %fc1, %fa1;
    add.rn.f32 %fc2, %fc2, %fa2;
    add.rn.f32 %fc3, %fc3, %fa3;
    st.global.v4.f32 [%rd9], {%fc0, %fc1, %fc2, %fc3};
    add.u32 %r2, %r2, 256;
    bra RED_LOOP;
DONE:
    ret;
}
"#;
