---
"@magnitudedev/cli": patch
---

Fix a deterministic Vulkan warm-up and decode deadlock on fused streamed MoE models (such as Qwen4-35B-A3B) when CPU sites are admitted and host RAM backs all routed experts (`POLICY_RESOLVED == 1 && POLICY_WHOLE == 0`):
- Add conditional `TimelineNode::Publish` (`publish_under`) to `seismic` with exact planned host-heap accounting so `Publish` nodes evaluate explicit launch conditions instead of inheriting an omitted `routed_land` launch.
- Emit mutually exclusive early (`WhileClear(POLICY_WHOLE) && WhileSet(POLICY_RESOLVED)` right after `routed_route_streamed`) and post-land (`WhileClear(POLICY_WHOLE) && WhileClear(POLICY_RESOLVED)`) site publications on Vulkan fused streamed MoE layers, unblocking `ParkKind::Site` and improving CPU/GPU overlap.

author: @thrgreenwald
