---
"@magnitudedev/cli": patch
---

Fix AMD Vulkan streamed-MoE `sampling distribution is nonfinite` and decode-reactor abort (`0xC0000409`) issues across unified and discrete GPUs (#355, #663, #612):
- Switch Vulkan streaming control (`streaming_word_t`, `streaming_pair_t`) and prefill (`prefill_coherent_i32`) physical storage buffers to member-level `devicecoherent` (removing `volatile` that caused `glslang` to downgrade coherent ops to `QueueFamily` scope), and extend `PolarisRadvVerifier` to verify `Device`-scope loads and stores across all Vulkan streaming and attention shaders.
- Add a boundary-parked `front_done` Vulkan timeline signal after `DecodeFront`'s trailing `SHADER_WRITE -> HOST_READ` barrier and gate `DecodeReactor` polling of `READY_RING_*` and `front_sources_host` on `front_done`, eliminating GPU L2/PCIe visibility races on discrete Vulkan without adding extra command submissions or non-Vulkan overhead.
- Drain x86 Write-Combining store buffers with `Ordering::SeqCst` on direct-land disk reads (`Fetched::Landed` and `io_uring` direct modes) into host-mapped upload slabs before signaling completion.
