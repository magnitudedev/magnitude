---
"@magnitudedev/cli": patch
---

Fix Vulkan GLSL empty `struct packets_packet` syntax error (`packets.glsl:602`) that prevented vision-enabled (`vision_norm`) and banked MoE (`routed_output_sited`) models from compiling on Vulkan.

author: @thrgreenwald
