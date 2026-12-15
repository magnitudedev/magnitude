//! Two-rank single-CTA exchange and the host-controlled start gate.
//! The launch checks alignment, whole vectors and a single BLOCK_THREADS CTA.

use super::{BLOCK_THREADS, offset, reduce::WriteMode};
use seismic_codegen::ptx::{PtxEmitter, PtxF32, PtxPred, PtxU32, PtxU64};
use seismic_codegen::{ExecScope, MemDomain, MemOrder, MemScope, SimtBuilder, SimtCmp, Window16B};

type Vector = [PtxF32; 4];
type Window = Window16B<PtxU64, PtxU32>;
const CACHED: usize = 6;

fn window(base: PtxU64, bytes: PtxU32) -> Window {
    Window16B::verified(
        base,
        bytes,
        "aligned fused launch and vec4 index < count_v4 via loop bound or matching predicate",
    )
}

fn wait_until(b: &PtxEmitter<'_>, flag: PtxU64, expected: PtxU32) -> Result<(), String> {
    let zero = b.const_u32(0);
    b.while_loop(
        |b| {
            let seen = b.load_acquire_u32(MemScope::System, flag, zero)?;
            Ok(b.cmp_u32(SimtCmp::Ne, seen, expected))
        },
        |b| {
            b.nanosleep(64);
            Ok(())
        },
    )
}

pub(super) fn wait(b: &PtxEmitter<'_>) -> Result<(), String> {
    wait_until(b, b.load_buf_base(0), b.load_param_u32(0))
}

struct Exchange {
    dst: PtxU64,
    partial: PtxU64,
    own: PtxU64,
    peer: PtxU64,
    own_flag: PtxU64,
    peer_flag: PtxU64,
    count: PtxU32,
    mode: WriteMode,
    tid: PtxU32,
}

pub(super) fn fused(b: &PtxEmitter<'_>, bf16: bool) -> Result<(), String> {
    let mode = b.load_param_u32(1);
    let exchange = Exchange {
        dst: b.load_buf_base(0),
        partial: b.load_buf_base(1),
        own: b.load_buf_base(2),
        peer: b.load_buf_base(3),
        own_flag: b.load_buf_base(4),
        peer_flag: b.load_buf_base(5),
        count: b.load_param_u32(0),
        mode: WriteMode::new(b, mode),
        tid: b.tid_x(),
    };
    if bf16 {
        return exchange.stream(b, true);
    }
    let capacity = b.const_u32(CACHED as u32 * BLOCK_THREADS);
    b.if_else(
        b.cmp_u32(SimtCmp::Le, exchange.count, capacity),
        |b| exchange.cached(b),
        |b| exchange.stream(b, false),
    )
}

impl Exchange {
    fn rendezvous(&self, b: &PtxEmitter<'_>) -> Result<(), String> {
        // All writes precede the leader's release. Its acquire must precede
        // every lane's peer loads, even for a partially populated final warp.
        let barrier = || {
            b.barrier_explicit(
                ExecScope::Workgroup,
                MemScope::Workgroup,
                MemOrder::AcqRel,
                MemDomain::Device,
            )
        };
        barrier();
        let zero = b.const_u32(0);
        b.if_else(
            b.cmp_u32(SimtCmp::Eq, self.tid, zero),
            |b| {
                let one = b.const_u32(1);
                b.fence_sc(MemScope::System);
                b.store_release_u32(MemScope::System, self.own_flag, zero, one)?;
                wait_until(b, self.peer_flag, one)
            },
            |_| Ok(()),
        )?;
        barrier();
        Ok(())
    }

    fn reduce(
        &self,
        b: &PtxEmitter<'_>,
        dst: Window,
        local: Vector,
        peer: Vector,
    ) -> Result<(), String> {
        // Apply write-mode rounding to the completed sum. Overwrite never reads dst.
        let sum: Vector = std::array::from_fn(|i| b.add_f32(local[i], peer[i]));
        let output = self
            .mode
            .apply(b, sum, |b| b.ld_global_v4_f32(dst, false, None))?;
        b.st_global_v4_f32(dst, output, None);
        Ok(())
    }

    fn cached(&self, b: &PtxEmitter<'_>) -> Result<(), String> {
        let start = b.mul_wide_u32(self.tid, b.const_u32(16));
        let [partial, own, peer, dst] =
            [self.partial, self.own, self.peer, self.dst].map(|base| b.add_base_u64(base, start));
        let slots: [_; CACHED] = std::array::from_fn(|slot| {
            let stride = slot as u32 * BLOCK_THREADS;
            let i = b.add_u32(self.tid, b.const_u32(stride));
            (
                b.const_u32(stride * 16),
                b.cmp_u32(SimtCmp::Lt, i, self.count),
            )
        });
        let local = slots
            .map(|(off, active)| b.ld_global_v4_f32(window(partial, off), false, Some(active)));
        for ((off, active), value) in slots.into_iter().zip(local) {
            b.st_global_v4_f32(window(own, off), value, Some(active));
        }
        self.rendezvous(b)?;
        // Keep all six peer reads in flight together and locals in registers.
        let remote =
            slots.map(|(off, active)| b.ld_global_v4_f32(window(peer, off), true, Some(active)));
        self.reduce_prefix(
            b,
            (0..CACHED).map(|i| {
                let (off, active) = slots[i];
                (window(dst, off), active, local[i], remote[i])
            }),
        )
    }

    // Indices increase by a whole CTA. End the unrolled path on the first
    // inactive packet without introducing lane exits in a collective kernel.
    fn reduce_prefix(
        &self,
        b: &PtxEmitter<'_>,
        mut packets: impl Iterator<Item = (Window, PtxPred, Vector, Vector)>,
    ) -> Result<(), String> {
        let Some((dst, active, local, peer)) = packets.next() else {
            return Ok(());
        };
        b.if_else(
            active,
            |b| {
                self.reduce(b, dst, local, peer)?;
                self.reduce_prefix(b, packets)
            },
            |_| Ok(()),
        )
    }

    fn stream(&self, b: &PtxEmitter<'_>, bf16: bool) -> Result<(), String> {
        let step = b.const_u32(BLOCK_THREADS);
        let zero = b.const_u32(0);
        let vector = |base, i| window(offset(b, base, i, 16), zero);
        b.for_loop_u32(self.tid, self.count, step, None, |b, i| {
            let local = b.ld_global_v4_f32(vector(self.partial, i), false, None);
            if bf16 {
                super::storage::store_bf16x4(b, offset(b, self.own, i, 8), local)
            } else {
                b.st_global_v4_f32(vector(self.own, i), local, None);
                Ok(())
            }
        })?;
        self.rendezvous(b)?;
        b.for_loop_u32(self.tid, self.count, step, None, |b, i| {
            let local = b.ld_global_v4_f32(vector(self.partial, i), false, None);
            let (local, peer) = if bf16 {
                let packed = b.ld_global_cv_v2_u32(offset(b, self.peer, i, 8), zero);
                // Both inputs undergo the same wire conversion, even though
                // the local copy is reloaded from its full-precision source.
                let local = local.map(|x| b.cvt_bf16_to_f32(b.cvt_f32_to_bf16(x)));
                (local, super::storage::unpack_bf16x4(b, packed))
            } else {
                (local, b.ld_global_v4_f32(vector(self.peer, i), true, None))
            };
            self.reduce(b, vector(self.dst, i), local, peer)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::generated_entry;

    fn after<'a>(text: &'a str, op: &str) -> &'a str {
        text.split_once(op)
            .unwrap_or_else(|| panic!("missing {op}"))
            .1
    }

    #[test]
    fn start_gate_reloads_system_flag_until_requested_value() {
        let entry = generated_entry("seismic_wait_u32_eq");
        let seen = after(&entry, "ld.acquire.sys.global.u32");
        let sleep = after(after(seen, "setp.ne.u32"), "nanosleep.u32 64");
        assert!(sleep.contains("bra "));
        assert!(!entry.contains("st.release"));
    }

    #[test]
    fn fused_staging_and_peer_loads_surround_leader_handshake() {
        for (name, copy, peer, paths) in [
            (
                "seismic_all_reduce_add_fused_1cta_f32_2",
                "st.global.v4.f32",
                "ld.global.cv.v4.f32",
                2,
            ),
            (
                "seismic_all_reduce_add_fused_1cta_bf16_2",
                "st.global.v2.u32",
                "ld.global.cv.v2.u32",
                1,
            ),
        ] {
            let entry = generated_entry(name);
            assert_eq!(entry.matches("bar.sync").count(), paths * 2);
            assert_eq!(entry.matches("st.release.sys.global.u32").count(), paths);
            assert_eq!(entry.matches("ld.acquire.sys.global.u32").count(), paths);
            let mut tail = entry.as_str();
            for path in 0..paths {
                let cached = paths == 2 && path == 0;
                let tiles = if cached { super::CACHED } else { 1 };
                let (staging, leader) = tail.split_once("bar.sync").unwrap();
                assert_eq!(staging.matches(copy).count(), tiles);
                assert_eq!(staging.matches("ld.global.v4.f32").count(), tiles);
                tail = leader;
                for op in [
                    "fence.sc.sys",
                    "st.release.sys.global.u32",
                    "ld.acquire.sys.global.u32",
                    "nanosleep.u32 64",
                    "bar.sync",
                ] {
                    tail = after(tail, op);
                }
                let (reads, sum) = tail.split_once("add.rn.f32").unwrap();
                assert_eq!(reads.matches(peer).count(), tiles);
                if cached {
                    let guards = |text: &str, op: &str| {
                        text.lines()
                            .filter_map(|line| {
                                let (guard, _) = line.split_once(op)?;
                                Some(guard.trim().to_owned())
                            })
                            .collect::<Vec<_>>()
                    };
                    let active = guards(staging, "ld.global.v4.f32");
                    assert!(active.iter().all(|g| g.starts_with('@')));
                    assert_eq!(active, guards(staging, copy));
                    assert_eq!(active, guards(reads, peer));
                }
                if paths == 1 {
                    assert_eq!(reads.matches("cvt.rn.bf16.f32").count(), 4);
                }
                tail = sum;
                for _ in 0..tiles {
                    let (rounding, residual) = tail.split_once("ld.global.v4.f32").unwrap();
                    assert!(rounding.contains("cvt.rn.bf16"));
                    assert!(rounding.contains("cvt.rn.f16"));
                    tail = after(after(residual, "add.rn.f32"), "st.global.v4.f32");
                }
            }
        }
    }
}
