//! The two-rank path is one addition, with no synthetic +0. The table
//! path starts at +0 and folds in rank order, substituting the immutable
//! local buffer at its rank without advancing the peer cursor.

use super::{offset, storage, thread_index};
use crate::dtype::CollectiveDType;
use crate::group::{CollectiveWirePrecision, ReduceRounding, ReduceWriteMode};
use seismic_codegen::ptx::{PtxEmitter, PtxF32, PtxPred, PtxU32};
use seismic_codegen::{SimtBuilder, SimtCmp};

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Layout {
    Pair,
    Vector,
    Table,
}

#[derive(Clone, Copy, PartialEq)]
pub(super) enum Write {
    Store,
    Add,
    Mode,
}

#[derive(Clone, Copy)]
pub(super) enum Reduction {
    Float(Layout, CollectiveWirePrecision, Write),
    Native(Layout, CollectiveDType, Write),
}

impl Reduction {
    fn shape(self) -> (Layout, CollectiveDType, CollectiveDType, Write) {
        match self {
            Self::Native(layout, dtype, write) => (layout, dtype, dtype, write),
            Self::Float(layout, wire, write) => {
                let peer = match wire {
                    CollectiveWirePrecision::LossyBf16 => CollectiveDType::Bf16,
                    CollectiveWirePrecision::ExactF32 => CollectiveDType::F32,
                };
                (layout, CollectiveDType::F32, peer, write)
            }
        }
    }

    pub(super) const fn words(self) -> usize {
        let (layout, write) = match self {
            Self::Native(layout, _, write) | Self::Float(layout, _, write) => (layout, write),
        };
        let ranks = if matches!(layout, Layout::Table) {
            2
        } else {
            0
        };
        ranks + 1 + matches!(write, Write::Mode) as usize
    }

    pub(super) fn emit(self, b: &PtxEmitter<'_>) -> Result<(), String> {
        let (layout, dtype, peer_dtype, write) = self.shape();
        let count_word = if layout == Layout::Table { 2 } else { 0 };
        let i = thread_index(b, b.load_param_u32(count_word))?;
        let addr = |slot, bytes| offset(b, b.load_buf_base(slot), i, bytes);
        let local_round = |x| {
            if dtype == peer_dtype {
                x
            } else {
                b.cvt_bf16_to_f32(b.cvt_f32_to_bf16(x))
            }
        };
        if layout == Layout::Vector {
            let dst = addr(0, 16);
            let x = storage::load_f32x4(b, addr(1, 16)).map(local_round);
            let y = if dtype == peer_dtype {
                storage::load_f32x4(b, addr(2, 16))
            } else {
                storage::load_bf16x4(b, addr(2, 8))
            };
            let sums = std::array::from_fn(|j| b.add_f32(x[j], y[j]));
            let result = write.apply(b, count_word, sums, |b| storage::load_f32x4(b, dst))?;
            storage::store_f32x4(b, dst, result);
            return Ok(());
        }

        let local = b.load_buf_base(1);
        let peers = b.load_buf_base(2);
        let bytes = dtype.element_bytes() as u32;
        let dst = addr(0, bytes);
        let read_local =
            |b: &PtxEmitter<'_>| local_round(storage::load(b, offset(b, local, i, bytes), dtype));
        let read_peer = |b: &PtxEmitter<'_>, ptr| {
            storage::load(
                b,
                offset(b, ptr, i, peer_dtype.element_bytes() as u32),
                peer_dtype,
            )
        };
        let sum = if layout == Layout::Pair {
            b.add_f32(read_local(b), read_peer(b, peers))
        } else {
            let zero = b.const_u32(0);
            let local_rank = b.load_param_u32(0);
            let ranks = b.load_param_u32(1);
            let cursor = b.alloc_u64(peers);
            let acc = b.alloc_f32(b.const_f32(0.0));
            b.for_loop_u32(zero, ranks, b.const_u32(1), None, |b, rank| {
                let value = b.alloc_f32(b.const_f32(0.0));
                b.if_else(
                    b.cmp_u32(SimtCmp::Eq, rank, local_rank),
                    |b| {
                        b.assign_f32(value, read_local(b));
                        Ok(())
                    },
                    |b| {
                        let ptr = b.ld_global_u64(cursor, zero);
                        b.assign_u64(cursor, b.add_base_u64(cursor, b.const_u64(8)));
                        b.assign_f32(value, read_peer(b, ptr));
                        Ok(())
                    },
                )?;
                b.assign_f32(acc, b.add_f32(acc, value));
                Ok(())
            })?;
            acc
        };
        let [value] = write.apply(b, count_word, [sum], |b| [storage::load(b, dst, dtype)])?;
        storage::store(b, dst, dtype, value);
        Ok(())
    }
}

impl Write {
    fn apply<const N: usize>(
        self,
        b: &PtxEmitter<'_>,
        count_word: usize,
        sums: [PtxF32; N],
        residual: impl FnOnce(&PtxEmitter<'_>) -> [PtxF32; N],
    ) -> Result<[PtxF32; N], String> {
        match self {
            Self::Store => Ok(sums),
            Self::Add => {
                let old = residual(b);
                Ok(std::array::from_fn(|j| b.add_f32(old[j], sums[j])))
            }
            Self::Mode => {
                WriteMode::new(b, b.load_param_u32(count_word + 1)).apply(b, sums, residual)
            }
        }
    }
}

/// One dynamic epilogue for graph, staged and fused paths. Decode mode once
/// outside a packet loop. Round the completed sum before any residual add.
#[derive(Clone, Copy)]
pub(super) struct WriteMode {
    accumulate: PtxPred,
    bf16: PtxPred,
    f16: PtxPred,
}

impl WriteMode {
    pub(super) fn new(b: &PtxEmitter<'_>, mode: PtxU32) -> Self {
        let flag = ReduceWriteMode::OverwriteDst.ptx_code();
        let rounding = b.and_u32(mode, b.const_u32(!flag));
        let matches = |r| {
            let code = ReduceWriteMode::AddResidualRounded(r).ptx_code();
            b.cmp_u32(SimtCmp::Eq, rounding, b.const_u32(code))
        };
        Self {
            accumulate: b.cmp_u32(
                SimtCmp::Eq,
                b.and_u32(mode, b.const_u32(flag)),
                b.const_u32(0),
            ),
            bf16: matches(ReduceRounding::Bf16),
            f16: matches(ReduceRounding::F16),
        }
    }

    pub(super) fn apply<const N: usize>(
        self,
        b: &PtxEmitter<'_>,
        sums: [PtxF32; N],
        residual: impl FnOnce(&PtxEmitter<'_>) -> [PtxF32; N],
    ) -> Result<[PtxF32; N], String> {
        let result = sums.map(|sum| {
            let bf = b.cvt_bf16_to_f32(b.cvt_f32_to_bf16(sum));
            let half = b.cvt_f16_to_f32(b.cvt_f32_to_f16(sum));
            b.alloc_f32(b.selp_f32(bf, b.selp_f32(half, sum, self.f16), self.bf16))
        });
        // Overwrite may target uninitialized storage. The branch covers the
        // entire residual load, even when its result would be discarded.
        b.if_else(
            self.accumulate,
            |b| {
                for (old, dst) in residual(b).into_iter().zip(result) {
                    b.assign_f32(dst, b.add_f32(old, dst));
                }
                Ok(())
            },
            |_| Ok(()),
        )?;
        Ok(result)
    }
}

/// Launch each compiled data path directly on a single context. In particular,
/// three logical ranks exercise the compact peer table without requiring a
/// third physical device or changing peer transport to run this check.
#[cfg(test)]
#[test]
#[ignore = "requires one CUDA device"]
fn generated_collective_data_paths_match_rank_order() {
    use super::{BLOCK_THREADS, Body, CollectiveKernels, ENTRIES, grid_for};
    use crate::dtype::{CollectiveDType::*, f32_to_bf16_bits_rn, f32_to_f16_bits_rn};
    use crate::group::{ReduceRounding, ReduceWriteMode::*};
    use seismic_cuda::peer::PeerContext;
    use seismic_lang::registry::TestDevice;
    use seismic_topology::BackendName;

    seismic_lang::registry::test_device_reached("CUDA collective kernel differential");
    use seismic_memory::entry::Tally;
    use seismic_topology::{PhysicalIdentity, StoreIdentity};
    use std::sync::Arc;

    let physical = PhysicalIdentity::Uuid(seismic_cuda::describe(0).unwrap().uuid);
    let entries = seismic_cuda::peer::PeerEntries {
        device: Arc::new(Tally::unbounded(StoreIdentity::DeviceMemory(physical))),
        host: Arc::new(Tally::unbounded(StoreIdentity::HostRam)),
    };
    let ctx = PeerContext::retain(0, entries).unwrap();
    let record = TestDevice::opened(BackendName::Cuda);
    let kernels = CollectiveKernels::load(&ctx).unwrap();
    let stream = ctx.create_stream().unwrap();
    let upload = |bytes: &[u8]| {
        let mem = ctx.alloc_device(bytes.len()).unwrap();
        ctx.upload_sync(mem.device_ptr(), bytes).unwrap();
        mem
    };
    let encode = |dtype: CollectiveDType, value: f32, out: &mut Vec<u8>| match dtype {
        F32 => out.extend_from_slice(&value.to_le_bytes()),
        F16 => out.extend_from_slice(&f32_to_f16_bits_rn(value).to_le_bytes()),
        Bf16 => out.extend_from_slice(&f32_to_bf16_bits_rn(value).to_le_bytes()),
    };
    let round = |dtype: CollectiveDType, x| match dtype {
        F32 => x,
        F16 => ReduceRounding::F16.round_f32(x),
        Bf16 => ReduceRounding::Bf16.round_f32(x),
    };
    let count = BLOCK_THREADS + 1;
    for &(name, body) in ENTRIES {
        let Body::Reduce(reduction) = body else {
            continue;
        };
        let (layout, dtype, wire, write) = reduction.shape();
        let modes: &[_] = match write {
            Write::Store => &[OverwriteDst],
            Write::Add => &[AddResidual],
            Write::Mode => &[
                AddResidualRounded(ReduceRounding::Bf16),
                OverwriteDstRounded(ReduceRounding::F16),
            ],
        };
        let n = count as usize * if layout == Layout::Vector { 4 } else { 1 };
        let ranks = if layout == Layout::Table { 3 } else { 2 };
        let local = if ranks == 3 { 1 } else { 0 };
        let pattern = [
            [32768.0, -32768.0, 0.000244140625],
            [0.00390625, 1.0078125, 0.00048828125],
            [1.00390625, 0.001953125, -0.00390625],
            [-0.25, -0.125, 1.0],
        ];
        let mut inputs = [Vec::new(), Vec::new(), Vec::new()];
        let mut sums = Vec::new();
        for row in pattern.iter().cycle().take(n) {
            let mut sum = 0.0;
            for r in 0..ranks {
                encode(
                    if r == local { dtype } else { wire },
                    row[r],
                    &mut inputs[r],
                );
                sum += round(wire, row[r]);
            }
            sums.push(sum);
        }
        let buffers: Vec<_> = inputs[..ranks].iter().map(|data| upload(data)).collect();
        let table = (ranks == 3).then(|| {
            let ptrs = [buffers[0].device_ptr(), buffers[2].device_ptr()];
            upload(&ptrs.map(u64::to_le_bytes).concat())
        });
        let peers = table.as_ref().unwrap_or(&buffers[1]).device_ptr();
        let function = kernels.module().function(name).unwrap();
        for &mode in modes {
            let mut initial = Vec::new();
            let mut expected = Vec::new();
            for &sum in &sums {
                let residual = if mode.is_overwrite() { f32::NAN } else { 0.125 };
                encode(dtype, residual, &mut initial);
                let rounded = mode.rounding().map_or(sum, |r| r.round_f32(sum));
                let value = if mode.is_overwrite() {
                    rounded
                } else {
                    residual + rounded
                };
                encode(dtype, value, &mut expected);
            }
            initial.extend([0xa5; 16]);
            expected.extend([0xa5; 16]);
            let dst = upload(&initial);
            let mut ptrs = [dst.device_ptr(), buffers[local].device_ptr(), peers];
            let mut words = Vec::new();
            if ranks == 3 {
                words.extend([local as u32, ranks as u32]);
            }
            words.push(count);
            if write == Write::Mode {
                words.push(mode.ptx_code());
            }
            let mut args: Vec<_> = ptrs
                .iter_mut()
                .map(|p| std::ptr::from_mut(p).cast())
                .chain(words.iter_mut().map(|p| std::ptr::from_mut(p).cast()))
                .collect();
            // SAFETY: argument storage matches the typed entry, each allocation
            // and its module belong to this context and survive synchronization.
            unsafe {
                ctx.launch_kernel(
                    &function,
                    grid_for(count),
                    [BLOCK_THREADS, 1, 1],
                    0,
                    &stream,
                    &mut args,
                )
            }
            .unwrap();
            ctx.stream_synchronize(&stream).unwrap();
            if let Some(record) = &record {
                record.ran();
            }
            ctx.download_sync(dst.device_ptr(), &mut initial).unwrap();
            if let Some(pos) = expected.iter().zip(&initial).position(|(a, b)| a != b) {
                panic!(
                    "{name} {mode:?} byte {pos} expected {}, got {}",
                    expected[pos], initial[pos]
                );
            }
        }
    }
}
