//! Single-CTA logit reduction for the mapped (value, local index) result.
use super::{offset, BLOCK_THREADS};
use seismic_codegen::lower::combine_argmax_pair;
use seismic_codegen::ptx::{PtxEmitter, PtxF32, PtxU32};
use seismic_codegen::{SimtBuilder, SimtCmp};

const _: () = assert!(BLOCK_THREADS.is_power_of_two());

pub(super) fn argmax(b: &PtxEmitter<'_>) -> Result<(), String> {
    let out = b.load_buf_base(0);
    let logits = b.load_buf_base(1);
    let count = b.load_param_u32(0);
    let lane = b.tid_x();
    let zero = b.const_u32(0);
    let one = b.const_u32(1);
    let missing = b.const_u32(u32::MAX);
    let best = b.alloc_f32(b.const_f32(f32::NEG_INFINITY));
    let index = b.alloc_u32(missing);

    // The rightmost NaN in the original reduction tree wins, including
    // its payload. No later number can displace it. Empty lanes retain
    // (-infinity, MAX), so an actual -infinity wins by its smaller index.
    let merge = |b: &PtxEmitter<'_>, value: PtxF32, ordinal: PtxU32| {
        let (v, i) = combine_argmax_pair(b, best, index, value, ordinal);
        let nan = b
            .cmp_f32_ieee(SimtCmp::Ne, value, value)
            .expect("PTX supports unordered IEEE comparison");
        b.assign_f32(best, b.selp_f32(value, v, nan));
        b.assign_u32(index, b.selp_u32(missing, i, nan));
    };

    // Count rounds instead of incrementing a near-u32::MAX logit index.
    let shift = b.const_u32(BLOCK_THREADS.trailing_zeros());
    let tail = b.and_u32(count, b.const_u32(BLOCK_THREADS - 1));
    let extra = b.selp_u32(one, zero, b.cmp_u32(SimtCmp::Lt, lane, tail));
    let rounds = b.add_u32(b.shr_u32(count, shift), extra);
    b.for_loop_u32(zero, rounds, one, None, |b, round| {
        let i = b.add_u32(b.shl_u32(round, shift), lane);
        merge(b, b.ld_global_f32(offset(b, logits, i, 4), zero), i);
        Ok(())
    })?;

    let values = b.shared_alloc("argmax_values", 4, 4 * BLOCK_THREADS);
    let indices = b.shared_alloc("argmax_indices", 4, 4 * BLOCK_THREADS);
    let lane_bytes = b.mul_u32(lane, b.const_u32(4));
    let local_v = b.add_u32(values, lane_bytes);
    let local_i = b.add_u32(indices, lane_bytes);
    let publish = |b: &PtxEmitter<'_>| {
        b.st_shared_f32(local_v, best);
        b.st_shared_u32(local_i, index);
    };
    publish(b);
    b.barrier_shared();

    // Each level writes only the lower half, reading only the upper half.
    // Every lane participates in the barrier, including empty lanes.
    let stride = b.alloc_u32(b.const_u32(BLOCK_THREADS / 2));
    b.while_loop(
        |b| Ok(b.cmp_u32(SimtCmp::Ne, stride, zero)),
        |b| {
            b.if_else(
                b.cmp_u32(SimtCmp::Lt, lane, stride),
                |b| {
                    let delta = b.mul_u32(stride, b.const_u32(4));
                    let value = b.ld_shared_f32(b.add_u32(local_v, delta));
                    let ordinal = b.ld_shared_u32(b.add_u32(local_i, delta));
                    merge(b, value, ordinal);
                    publish(b);
                    Ok(())
                },
                |_| Ok(()),
            )?;
            b.barrier_shared();
            b.assign_u32(stride, b.shr_u32(stride, one));
            Ok(())
        },
    )?;
    b.if_else(
        b.cmp_u32(SimtCmp::Eq, lane, zero),
        |b| {
            b.st_global_f32(out, zero, best);
            b.st_global_u32(out, b.const_u32(4), index);
            Ok(())
        },
        |_| Ok(()),
    )
}

#[test]
fn argmax_emits_the_paired_ordered_fold_and_nan_override_in_both_stages() {
    let entry = super::generated_entry("seismic_argmax_f32");
    for predicate in ["setp.gt.f32", "setp.eq.f32", "setp.neu.f32"] {
        assert_eq!(entry.matches(predicate).count(), 2, "{predicate}");
    }
    assert_eq!(entry.matches("bar.sync").count(), 2);
    assert_eq!(entry.matches("st.global.f32").count(), 1);
    assert_eq!(entry.matches("st.global.u32").count(), 1);
    assert!(entry.contains("mul.wide.u32"));
    assert!(!entry.contains(".extern .shared"));
}
