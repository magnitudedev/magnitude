---
"@magnitudedev/cli": patch
---

Improve Vulkan MoE inference reliability and memory headroom: allocate secondary command buffers lazily per segment while skipping empty `vkCmdExecuteCommands` (#320), fix `routed_route_shared` workgroup sizing for batched selection (#300), place unified expert banks in the `Upload` contract with reserved shared-heap submit headroom (#322), and probe `cooperative_matrix_f16` correctness while zeroing prefill query slack.

author: @thrgreenwald
