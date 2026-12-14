---
"@magnitudedev/cli": patch
---

Fix `routed_experts_up_rht` exceeding the `65535` grid Y workgroup limit when `B * T > 65535` (#574):

- Split the `routed_experts_up_rht` launch grid across axes Y (`B` / `ceil_div(B, CD)`) and Z (`T`) instead of multiplying `B * T` onto axis Y across Vulkan, CUDA (including chunk launches `routed_experts_up_rht1..3`), and Metal.
- Read `block` from axis Y and `tile_row` from axis Z directly in `vulkan/routed_experts_up.comp`, `cuda/routed_experts_up.cu`, and `metal/routed_experts_up.metal`, eliminating the per-workgroup integer division/modulo and keeping every grid axis well below `65535`.
- Add a regression test (`routed_experts_up_rht256_large_grid_exceeds_65535_blocks_x_tile`) exercising `B = 2050, T = 32` (`B * T = 65600 > 65535`) with full numerical parity past index `65535`.
