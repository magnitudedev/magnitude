// `maximal_reconvergence`: verifies `VK_KHR_shader_maximal_reconvergence`
// (`OpExecutionMode MaximallyReconvergesKHR`) compiles and reconverges all
// lanes after lane-varying strided loops (uniform non-multiple-of-32 bound,
// per-logical-subgroup varying bounds within a 64-lane hardware wave, and a
// helper function with early return) immediately before subgroup reductions
// and ballots on both 32-lane and 64-lane hardware (#749).
//
// Dispatched as 1 workgroup of 128 invocations (4 logical 32-lane subgroups).
// Buffer 0 (in, 256 f32): 4 slices of 64 exact dyadic floats `a`.
// Buffer 1 (in, 256 f32): 4 slices of 64 exact dyadic floats `b`.
// Buffer 2 (in, 6 u32): [len_sg0, len_sg1, len_sg2, len_sg3, len_uniform, len_helper].
// Buffer 3 (out, 128 * 6 u32): 6 words per `tid = SEISMIC_THREAD`:
//   [0]: uniform-bound loop -> butterfly sum
//   [1]: uniform-bound loop -> logical subgroup max
//   [2]: per-sg-bound loop  -> logical subgroup add
//   [3]: per-sg-bound loop  -> logical subgroup max
//   [4]: per-sg-bound loop  -> logical ballot of lanes with sum_sg > 0
//   [5]: helper function with early return + lane-varying loop -> butterfly dot

#if SEISMIC_SUBGROUP_LANES == 32
#define SEISMIC_LANE gl_SubgroupInvocationID
#define SEISMIC_SUBGROUP gl_SubgroupID
#define SEISMIC_LANE_BASE 0u
#define seismic_subgroup_add(value) subgroupAdd(value)
#define seismic_subgroup_max(value) subgroupMax(value)
#elif SEISMIC_SUBGROUP_LANES == 64
#define SEISMIC_LANE (gl_SubgroupInvocationID & 31u)
#define SEISMIC_SUBGROUP (2u * gl_SubgroupID + (gl_SubgroupInvocationID >> 5))
#define SEISMIC_LANE_BASE (gl_SubgroupInvocationID & 32u)
#define seismic_subgroup_add(value) subgroupClusteredAdd(value, 32u)
#define seismic_subgroup_max(value) subgroupClusteredMax(value, 32u)
#else
#error "SEISMIC_SUBGROUP_LANES must be 32 or 64"
#endif

#define SEISMIC_THREAD (SEISMIC_SUBGROUP * 32u + SEISMIC_LANE)

uint probe_ballot(bool predicate) {
    const uvec4 lanes = subgroupBallot(predicate);
#if SEISMIC_SUBGROUP_LANES == 32
    return lanes.x;
#else
    return SEISMIC_LANE_BASE == 0u ? lanes.x : lanes.y;
#endif
}

float probe_bfly_sum(float value) {
    [[unroll]] for (uint mask = 16u; mask > 0u; mask >>= 1)
        value = value + subgroupShuffleXor(value, mask);
    return value;
}

float probe_strided_dot(probe_f32 a, probe_f32 b, uint base, uint len) {
    if (len == 0u)
        return 0.0;
    float acc = 0.0;
    for (uint i = SEISMIC_LANE; i < len; i += 32u)
        acc = fma(a.v[base + i], b.v[base + i], acc);
    return probe_bfly_sum(acc);
}

void main() {
    probe_f32 in_a = probe_f32(PROBE_ARGUMENT(0));
    probe_f32 in_b = probe_f32(PROBE_ARGUMENT(1));
    probe_u32 lens = probe_u32(PROBE_ARGUMENT(2));
    probe_u32 dst = probe_u32(PROBE_ARGUMENT(3));

    const uint sg = SEISMIC_SUBGROUP;
    const uint lane = SEISMIC_LANE;
    const uint tid = SEISMIC_THREAD;
    const uint slice_base = sg * 64u;

    // 1. Uniform non-multiple-of-32 bound: lanes exit on different iterations,
    //    then immediately reduce without a barrier.
    const uint len_u = lens.v[4];
    float sum_u = 0.0;
    float max_u = -1e30;
    for (uint i = lane; i < len_u; i += 32u) {
        const float v = in_a.v[slice_base + i];
        sum_u += v;
        max_u = max(max_u, v);
    }
    const float red_sum_u = probe_bfly_sum(sum_u);
    const float red_max_u = seismic_subgroup_max(max_u);

    // 2. Per-logical-subgroup varying bound: on 64-lane waves, the two logical
    //    subgroups exit on different iterations before reconverging for
    //    clustered add/max and ballot.
    const uint len_sg = lens.v[sg];
    float sum_sg = 0.0;
    float max_sg = -1e30;
    bool hit_sg = false;
    for (uint i = lane; i < len_sg; i += 32u) {
        const float v = in_a.v[slice_base + i];
        sum_sg += v;
        max_sg = max(max_sg, v);
        if (v > 0.0)
            hit_sg = true;
    }
    const float red_sum_sg = seismic_subgroup_add(sum_sg);
    const float red_max_sg = seismic_subgroup_max(max_sg);
    const uint red_ballot_sg = probe_ballot(hit_sg);

    // 3. Helper function with early return and lane-varying loop before
    //    butterfly reduction.
    const uint len_helper = lens.v[5];
    const float helper_dot = probe_strided_dot(in_a, in_b, slice_base, len_helper);

    const uint out_base = tid * 6u;
    dst.v[out_base + 0u] = floatBitsToUint(red_sum_u);
    dst.v[out_base + 1u] = floatBitsToUint(red_max_u);
    dst.v[out_base + 2u] = floatBitsToUint(red_sum_sg);
    dst.v[out_base + 3u] = floatBitsToUint(red_max_sg);
    dst.v[out_base + 4u] = red_ballot_sg;
    dst.v[out_base + 5u] = floatBitsToUint(helper_dot);
}
