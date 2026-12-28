// `logical_subgroup_ops`: verifies Seismic's 32-lane logical subgroup contract
// (`seismic_subgroup_add/min/max/all`, `seismic_shuffle`, `seismic_ballot`,
// xor-butterfly sum/max, `subgroupShuffleUp` exclusive scan, `subgroupShuffleDown`,
// ±Inf edge isolation across logical halves, divergent-half `subgroupAny`
// steering with butterfly reduction, and `subgroupBroadcastFirst`) on both
// 32-lane and 64-lane hardware subgroups (`SEISMIC_SUBGROUP_LANES == 32` or
// `64`), including cross-half isolation between lanes 0..31 and 32..63
// (#615, #717).
//
// Dispatched as 1 workgroup of 128 invocations (4 logical 32-lane subgroups).
// Buffer 0 (in, 128 * 7 u32):
//   [0..128):   in_u32
//   [128..256): in_i32 (bits)
//   [256..384): in_f32 (bits)
//   [384..512): flags (bit 0 = pred_all_a, bit 1 = pred_all_b, bit 2 = pred_ballot)
//   [512..640): shfl_lane_a (0..31)
//   [640..768): shfl_lane_b (0..31)
//   [768..896): edge_f32 (bits, containing per-half +/-Inf edge values)
// Buffer 1 (out, 128 * 25 u32): 25 words per `tid = SEISMIC_THREAD`.

#if SEISMIC_SUBGROUP_LANES == 32
#define SEISMIC_LANE gl_SubgroupInvocationID
#define SEISMIC_SUBGROUP gl_SubgroupID
#define SEISMIC_SUBGROUPS gl_NumSubgroups
#define SEISMIC_LANE_BASE 0u
#define seismic_subgroup_add(value) subgroupAdd(value)
#define seismic_subgroup_min(value) subgroupMin(value)
#define seismic_subgroup_max(value) subgroupMax(value)
#define seismic_subgroup_all(value) subgroupAll(value)
#define probe_hardware_first(value) (value)
#define probe_steer(live, predicate) (live = true, (predicate))
#elif SEISMIC_SUBGROUP_LANES == 64
#define SEISMIC_LANE (gl_SubgroupInvocationID & 31u)
#define SEISMIC_SUBGROUP (2u * gl_SubgroupID + (gl_SubgroupInvocationID >> 5))
#define SEISMIC_SUBGROUPS ((gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z + 31u) >> 5)
#define SEISMIC_LANE_BASE (gl_SubgroupInvocationID & 32u)
#define seismic_subgroup_add(value) subgroupClusteredAdd(value, 32u)
#define seismic_subgroup_min(value) subgroupClusteredMin(value, 32u)
#define seismic_subgroup_max(value) subgroupClusteredMax(value, 32u)
#define seismic_subgroup_all(value) (subgroupClusteredAnd(uint(value), 32u) != 0u)
#define probe_hardware_first(value) subgroupBroadcastFirst(value)
#define probe_steer(live, predicate) (live = (predicate), subgroupAny(live))
#else
#error "SEISMIC_SUBGROUP_LANES must be 32 or 64"
#endif

#define SEISMIC_THREAD (SEISMIC_SUBGROUP * 32u + SEISMIC_LANE)
#define seismic_shuffle(value, lane) subgroupShuffle(value, SEISMIC_LANE_BASE + (lane))

uint seismic_ballot(bool predicate) {
    const uvec4 lanes = subgroupBallot(predicate);
#if SEISMIC_SUBGROUP_LANES == 32
    return lanes.x;
#else
    return SEISMIC_LANE_BASE == 0u ? lanes.x : lanes.y;
#endif
}

float seismic_subgroup_sum_f32(float value) {
    [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1)
        value = value + subgroupShuffleXor(value, mask);
    return value;
}

float seismic_subgroup_max_f32(float value) {
    [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1)
        value = max(value, subgroupShuffleXor(value, mask));
    return value;
}

void main() {
    probe_u32 src = probe_u32(PROBE_ARGUMENT(0));
    probe_u32 dst = probe_u32(PROBE_ARGUMENT(1));

    const uint tid = SEISMIC_THREAD;
    const uint in_u32 = src.v[tid];
    const int in_i32 = int(src.v[128u + tid]);
    const float in_f32 = uintBitsToFloat(src.v[256u + tid]);
    const uint flags = src.v[384u + tid];
    const bool pred_all_a = (flags & 1u) != 0u;
    const bool pred_all_b = (flags & 2u) != 0u;
    const bool pred_ballot = (flags & 4u) != 0u;
    const uint shfl_lane_a = src.v[512u + tid];
    const uint shfl_lane_b = src.v[640u + tid];
    const float edge_f32 = uintBitsToFloat(src.v[768u + tid]);

    const uint add_u32 = seismic_subgroup_add(in_u32);
    const int add_i32 = seismic_subgroup_add(in_i32);
    const float add_f32 = seismic_subgroup_add(in_f32);

    const uint min_u32 = seismic_subgroup_min(in_u32);
    const int min_i32 = seismic_subgroup_min(in_i32);
    const float min_f32 = seismic_subgroup_min(in_f32);

    const uint max_u32 = seismic_subgroup_max(in_u32);
    const int max_i32 = seismic_subgroup_max(in_i32);
    const float max_f32 = seismic_subgroup_max(in_f32);

    const uint all_bits = uint(seismic_subgroup_all(pred_all_a))
        | (uint(seismic_subgroup_all(pred_all_b)) << 1u);

    const uint shfl_u32 = seismic_shuffle(in_u32, shfl_lane_a);
    const float shfl_f32 = seismic_shuffle(in_f32, shfl_lane_b);
    const uint ballot = seismic_ballot(pred_ballot);

    const float bfly_sum = seismic_subgroup_sum_f32(in_f32);
    const float bfly_max = seismic_subgroup_max_f32(in_f32);

    // Logical-subgroup exclusive prefix sum via `subgroupShuffleUp` (mirrors
    // `reduce_lanes_exclusive_add` and `shape_rows_select`).
    uint incl_up = in_u32;
    [[unroll]] for (uint delta = 1u; delta < 32u; delta <<= 1u) {
        const uint below = subgroupShuffleUp(incl_up, delta);
        if (SEISMIC_LANE >= delta)
            incl_up += below;
    }
    const uint excl_up = incl_up - in_u32;

    // Logical-subgroup `subgroupShuffleDown` with edge lanes masked off.
    // Use a plain 32-bit buffer-derived fallback (`in_u32 + 10000u`) with an
    // explicit `if` guard rather than `0xdead0000u | SEISMIC_LANE` inside a
    // ternary: Intel Arc Battlemage's Windows Vulkan compiler (`igvk64.dll`
    // 32.0.101.9261, Xe2) drops the upper 16 bits (`0xdead0000u`) when
    // bitwise-ORing a high-half constant with `gl_SubgroupInvocationID` (16-bit
    // `GenISA_simdLaneId`) in the ternary else-arm, returning `0x0000001b..1f`
    // even though `subgroupShuffleDown` itself is bit-exact across all
    // in-bounds lanes (#747).
    const uint down_raw = subgroupShuffleDown(in_u32, 5u);
    uint shfl_down = in_u32 + 10000u;
    if (SEISMIC_LANE + 5u < 32u)
        shfl_down = down_raw;

    // Cross-half +/-Inf isolation for `seismic_subgroup_min` / `max`.
    const float edge_min_f32 = seismic_subgroup_min(edge_f32);
    const float edge_max_f32 = seismic_subgroup_max(edge_f32);

    // Divergent-half `seismic_steer` (`subgroupAny`) + butterfly reduction
    // where only one logical subgroup of each 64-lane hardware wave is live.
    uint steer_odd_bits = 0u;
    bool live_odd;
    if (probe_steer(live_odd, (SEISMIC_SUBGROUP & 1u) == 1u)) {
        const float sum_odd = seismic_subgroup_sum_f32(live_odd ? in_f32 : 0.0);
        if (live_odd)
            steer_odd_bits = floatBitsToUint(sum_odd);
    }
    uint steer_even_bits = 0u;
    bool live_even;
    if (probe_steer(live_even, (SEISMIC_SUBGROUP & 1u) == 0u)) {
        const float sum_even = seismic_subgroup_sum_f32(live_even ? in_f32 : 0.0);
        if (live_even)
            steer_even_bits = floatBitsToUint(sum_even);
    }

    // `seismic_hardware_first` (`subgroupBroadcastFirst` on 64-lane hardware).
    const uint hw_first = probe_hardware_first(SEISMIC_SUBGROUP * 1000u + 7u);

    const uint base = tid * 25u;
    dst.v[base + 0u] = gl_SubgroupSize;
    dst.v[base + 1u] = SEISMIC_SUBGROUPS;
    dst.v[base + 2u] = add_u32;
    dst.v[base + 3u] = uint(add_i32);
    dst.v[base + 4u] = floatBitsToUint(add_f32);
    dst.v[base + 5u] = min_u32;
    dst.v[base + 6u] = uint(min_i32);
    dst.v[base + 7u] = floatBitsToUint(min_f32);
    dst.v[base + 8u] = max_u32;
    dst.v[base + 9u] = uint(max_i32);
    dst.v[base + 10u] = floatBitsToUint(max_f32);
    dst.v[base + 11u] = all_bits;
    dst.v[base + 12u] = shfl_u32;
    dst.v[base + 13u] = floatBitsToUint(shfl_f32);
    dst.v[base + 14u] = ballot;
    dst.v[base + 15u] = floatBitsToUint(bfly_sum);
    dst.v[base + 16u] = floatBitsToUint(bfly_max);
    dst.v[base + 17u] = (SEISMIC_SUBGROUP << 8u) | SEISMIC_LANE;
    dst.v[base + 18u] = excl_up;
    dst.v[base + 19u] = shfl_down;
    dst.v[base + 20u] = floatBitsToUint(edge_min_f32);
    dst.v[base + 21u] = floatBitsToUint(edge_max_f32);
    dst.v[base + 22u] = steer_odd_bits;
    dst.v[base + 23u] = steer_even_bits;
    dst.v[base + 24u] = hw_first;
}
