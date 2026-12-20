---
"@magnitudedev/cli": patch
---

Fix cross-threadgroup Metal device coherency in `routed_route_streamed` inline CPU siting and stage `simdgroup_matrix` device publishes across Metal prefill, vision, and recurrent chunk kernels:
- Add `put4` / `put8` to `element::CoherentOut<E>` (`<seismic/coherent.h>`), publish and read `normalized_cells` through `element::coherent_device` in `routed_route_streamed.metal`, use `streaming_device_barrier()` before reading `land_grid[0]` / `sources` in the inline CPU siting block, and qualify `arrivals` as `arrive::coherent_device<atomic_uint>` across all Metal `arrive::last` kernels.
- Stage `simdgroup_matrix` output fragments through existing threadgroup scratch via `simdgroup_store` + coalesced row-by-row publishes (zero extra `shared_bytes`) in Metal `prefill_fragments::store` (`lib/attention/attention.h`, both `prefill_windows` and `prefill_coissue::recompute`), `attention_rel_bias.metal` (`prefill_gqa` and `split_gqa`), `lib/vision/vision.h` (`vision::attend`), `delta_product_chunk.metal`, and `lib/recurrent/chunk.h` (both F32 and F16 scan paths), eliminating scattered direct `thread_elements()` device stores and upper-half-simdgroup `fn == 0` statistics stores on Metal 4.
