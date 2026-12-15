// `logical_subgroup_ops`: verifies Seismic's 32-lane logical subgroup contract
// (`seismic_subgroup_add/min/max/all`, `seismic_shuffle`, `seismic_ballot`,
// and xor-butterfly sum/max) on both 32-lane and 64-lane hardware subgroups
// (`SEISMIC_SUBGROUP_LANES == 32` or `64`), including cross-half isolation
// between lanes 0..31 and 32..63 (#615).
//
// Dispatched as 1 workgroup of 128 invocations (4 logical 32-lane subgroups).
// Buffer 0 (in, 128 * 6 u32):
//   [0..128):   in_u32
//   [128..256): in_i32 (bits)
//   [256..384): in_f32 (bits)
//   [384..512): flags (bit 0 = pred_all_a, bit 1 = pred_all_b, bit 2 = pred_ballot)
//   [512..640): shfl_lane_a (0..31)
//   [640..768): shfl_lane_b (0..31)
// Buffer 1 (out, 128 * 18 u32): 18 words per `tid = SEISMIC_THREAD`.

#if SEISMIC_SUBGROUP_LANES == 32
#define SEISMIC_LANE gl_SubgroupInvocationID
#define SEISMIC_SUBGROUP gl_SubgroupID
#define SEISMIC_SUBGROUPS gl_NumSubgroups
#define SEISMIC_LANE_BASE 0u
#define seismic_subgroup_add(value) subgroupAdd(value)
#define seismic_subgroup_min(value) subgroupMin(value)
#define seismic_subgroup_max(value) subgroupMax(value)
#define seismic_subgroup_all(value) subgroupAll(value)
#elif SEISMIC_SUBGROUP_LANES == 64
#define SEISMIC_LANE (gl_SubgroupInvocationID & 31u)
#define SEISMIC_SUBGROUP (2u * gl_SubgroupID + (gl_SubgroupInvocationID >> 5))
#define SEISMIC_SUBGROUPS ((gl_WorkGroupSize.x * gl_WorkGroupSize.y * gl_WorkGroupSize.z + 31u) >> 5)
#define SEISMIC_LANE_BASE (gl_SubgroupInvocationID & 32u)
#define seismic_subgroup_add(value) subgroupClusteredAdd(value, 32u)
#define seismic_subgroup_min(value) subgroupClusteredMin(value, 32u)
#define seismic_subgroup_max(value) subgroupClusteredMax(value, 32u)
#define seismic_subgroup_all(value) (subgroupClusteredAnd(uint(value), 32u) != 0u)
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

    const uint base = tid * 18u;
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
}
