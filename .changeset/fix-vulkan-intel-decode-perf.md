---
"@magnitudedev/cli": patch
---

Eliminate heavy GRF register spilling, local-array bloat, and cold-compile stalls across Vulkan decode kernels (`dense_expand`, `dense_output`, `gated_delta_project`, `routed_gate_up`, `routed_output`, `attention_decode`) and replace the `units = 1` fallback on Intel and other non-AMD/NVIDIA Vulkan GPUs (#314).

author: @thrgreenwald
