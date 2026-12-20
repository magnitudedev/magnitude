---
"@magnitudedev/cli": patch
"@magnitudedev/desktop": patch
---

Fix Vulkan `AMD_PROPRIETARY` LLPC nonfinite/qualification hazards across MoE decode/sited, MTP draft, sampling, and norm kernels (#716) and harden Vulkan cross-queue/WC visibility and Wave64 logical-subgroup probing (#716, #717):

- Eliminate remaining Windows AMD LLPC miscompilation hazards (`inline_calls = false`) in `vulkan/routed_output.comp`, `vulkan/lib/routed/output.glsl`, `vulkan/lib/routed/down.glsl`, `vulkan/lib/routed/down_sum.glsl`, `vulkan/lib/routed/gate_up.glsl`, `vulkan/lib/routed/up.glsl`, `vulkan/lib/routed/sited.glsl`, `vulkan/routed_expand.comp`, `vulkan/draft_rows.comp`, `vulkan/sample_rows.comp`, and all remaining `reduce_group_sum` / `reduce_group_max` norm/residual shaders (eliminating non-inlined barrier/subgroup helpers, dynamic `Function`-array `totals[...]` `OpAccessChain` indexing, and multi-block `WorkgroupMemoryExplicitLayoutKHR` aliasing in `draft_rows` and `ROUTED_OUTPUT_ARRIVE_LAST`).
- Add `streaming_system_fence()` before `streaming_site_publish()` in `vulkan/routed_land.comp`, widen `DirectBatch::end_command` and `TransferQueue::copy_after` barriers for cross-queue D2H write-back visibility during synchronous expert-bank reclaim, and drain write-combining buffers after mapped block zeroing and direct upload writes (`Device::allocate_block_kinds`, `TensorInner::write_with`).
- Extend the Vulkan `logical_subgroup_ops` probe (bumping `probe::REVISION` to 7) to also verify `subgroupShuffleUp` exclusive scans, `subgroupShuffleDown`, cross-half `+/-Inf` min/max isolation, divergent-half `subgroupAny` steering with butterfly reductions, and `subgroupBroadcastFirst` on 32- and 64-lane subgroups (#717).
