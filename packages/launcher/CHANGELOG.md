# @magnitudedev/cli

## 0.3.61

### Patch Changes

- [#1053](https://github.com/magnitudedev/magnitude/pull/1053) [`812eb3f`](https://github.com/magnitudedev/magnitude/commit/812eb3f527be3e244504627eebbb5896e34d3b86) Thanks [@NenadSteric](https://github.com/NenadSteric)! - Speed up prompt processing on multiple GPUs by sizing sparse attention scores to visible blocks and reusing keys in the CUDA indexer.

- [#1030](https://github.com/magnitudedev/magnitude/pull/1030) [`612613d`](https://github.com/magnitudedev/magnitude/commit/612613d3016e3cc4a635b10e334085a8e6c6d535) Thanks [@salch-cred](https://github.com/salch-cred)! - Shorten chat folder paths with `~` when the home directory is a filesystem or drive root.

- [#993](https://github.com/magnitudedev/magnitude/pull/993) [`8403719`](https://github.com/magnitudedev/magnitude/commit/8403719fa438bc6341bed7e06dba4cb8f800a374) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Size the default CUDA attention kernels of quantized KV caches to the card: key partitions fill whole waves of its units, 512-column heads read keys through the matrix form, and mid-size cards keep warps that decode ahead.

- [`a97b070`](https://github.com/magnitudedev/magnitude/commit/a97b070358ae1be6f57151fb5a1816b9f1268e28) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Route all Vulkan timeline semaphore counter reads and waits through a single validator that immediately marks the logical device lost on `u64::MAX` or out-of-bound silent-TDR counter values, and defer/unwind `StepSubmitter` park registrations on mid-prefill command-buffer capacity refusals so retryable OOMs cannot leave phantom parks wedged.

- [`f904129`](https://github.com/magnitudedev/magnitude/commit/f904129a4d9c54067db26fce4889546be83369d2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a WSL2 CUDA warm-up `SIGABRT` regression ([#1034](https://github.com/magnitudedev/magnitude/issues/1034)) on elastic streamed-MoE models by separating WDDM VidSch scheduling (`WddmMode::Paravirtual` / `Executor::uses_wddm_scheduler()`) from native Windows DXGI / VidMm memory accounting (`WddmMode::Native` / `Executor::is_wddm()`), disabling `decode_dma` (`DecodeReactor`) on WSL2 `/dev/dxg` while preserving non-WDDM `Fixed` VRAM reserve accounting ([#986](https://github.com/magnitudedev/magnitude/issues/986)).

- [`cb94646`](https://github.com/magnitudedev/magnitude/commit/cb94646fcfb54b5c304a09f87e41eb9cb5077558) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix adaptive speculative drafting on unbanked/resident models getting permanently locked into plain decode after warm-up: enable bounded exponential verify/draft re-probing (`64 -> 128 -> 256 -> 512` rounds) on resident targets, prevent proven-slow wider MoE widths from suppressing unproven narrower widths such as `V(2)`, allow modest (>5%) re-probe speedups to confirm immediately, and expire pre-yield timings when restoring yielded non-fusing drafters ([#793](https://github.com/magnitudedev/magnitude/issues/793)).

- [`bb888c9`](https://github.com/magnitudedev/magnitude/commit/bb888c99093bed9fe9c8f8d2d9a2760a2c101bb9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Restore elastic KV startup fallback for dense models on discrete GPUs ([#1031](https://github.com/magnitudedev/magnitude/issues/1031), [#1054](https://github.com/magnitudedev/magnitude/issues/1054)) and right-size the live Windows WDDM dense resident VRAM reserve (`384–512 MiB` instead of `1 GiB`) so 6 GB Windows laptops and 16 GB Linux/Windows GPUs admit dense models without unnecessary out-of-VRAM refusals while preserving Shared GPU Memory protection and the full `1 GiB` reserve for streamed MoE banks.

- [#980](https://github.com/magnitudedev/magnitude/pull/980) [`b2cca7a`](https://github.com/magnitudedev/magnitude/commit/b2cca7a15f041eb2b12a03cc2d886988ae3b312b) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Keep Gemma 4 replies to the JSON schema or the required tool call when reasoning is disabled. The grammar admitted another thought after the one the prompt had closed, so some replies came back as free text in `reasoning_content`.

- [#1020](https://github.com/magnitudedev/magnitude/pull/1020) [`c04d721`](https://github.com/magnitudedev/magnitude/commit/c04d721cf44f059bc78430f46e05b9d0bf4eda9f) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Mixture-of-experts models with a drafter that nearly fill GPU memory keep the drafter loaded when a new prompt needs room, instead of answering at plain speed until the server is idle.

- [#1010](https://github.com/magnitudedev/magnitude/pull/1010) [`a76bbc9`](https://github.com/magnitudedev/magnitude/commit/a76bbc98fd9b870b36bbf7edd5cf95722909741b) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Refuse an expert copy posted while the copy issuer stops without draining deferred syncs under the residency lock, which aborted the engine process on shutdown.

- [#927](https://github.com/magnitudedev/magnitude/pull/927) [`9a65504`](https://github.com/magnitudedev/magnitude/commit/9a6550401596b6202abeb26ca20849dff901f3d1) Thanks [@RickyYii](https://github.com/RickyYii)! - Leave Enter and Escape to Chinese, Japanese and Korean input methods while they compose text in chat names, searches and the skill and file menus.

- [#1050](https://github.com/magnitudedev/magnitude/pull/1050) [`e171965`](https://github.com/magnitudedev/magnitude/commit/e1719657adf48c93ca2931306bb728ad2aad7f61) Thanks [@NenadSteric](https://github.com/NenadSteric)! - Speed up long prompt processing with multi-token prediction by keeping queued draft features in chunks until the draft head needs them.

- [#1051](https://github.com/magnitudedev/magnitude/pull/1051) [`e7d1340`](https://github.com/magnitudedev/magnitude/commit/e7d1340c4143165d7e690d63b5e454973faec11a) Thanks [@NenadSteric](https://github.com/NenadSteric)! - Keep MTP priming activations on the device instead of exporting unused rows to host memory.

- [#925](https://github.com/magnitudedev/magnitude/pull/925) [`9e4b7ee`](https://github.com/magnitudedev/magnitude/commit/9e4b7eefe39f850eaf3f6c2de0feb08b480d185c) Thanks [@RickyYii](https://github.com/RickyYii)! - Open the exact file a chat link names when its path has a Windows folder such as `.vscode` or parentheses, as in `Report (1).pdf`.

- [#1047](https://github.com/magnitudedev/magnitude/pull/1047) [`9f3cdd0`](https://github.com/magnitudedev/magnitude/commit/9f3cdd00167de48a07cbdc3d9b950b6324935c36) Thanks [@alvarovillalbaa](https://github.com/alvarovillalbaa)! - Report the available memory instead of zero when a multi-GPU allocation fails with a known byte count.

- [#1052](https://github.com/magnitudedev/magnitude/pull/1052) [`558b8bf`](https://github.com/magnitudedev/magnitude/commit/558b8bf70fdd9670613cadc3aa8886ea5778e19d) Thanks [@NenadSteric](https://github.com/NenadSteric)! - Use measured draft and verification costs to adapt speculative decoding depth on multi-GPU models.

- [#1044](https://github.com/magnitudedev/magnitude/pull/1044) [`6786ff1`](https://github.com/magnitudedev/magnitude/commit/6786ff1e89655f03aeef89a97b3f175275ea2ac8) Thanks [@AdzerKI](https://github.com/AdzerKI)! - The first start after an update takes several GB less RAM while the model catalog is assessed.

- [#1046](https://github.com/magnitudedev/magnitude/pull/1046) [`879b213`](https://github.com/magnitudedev/magnitude/commit/879b2135a7b0183e7c5c55a8e12ac10e5db77e36) Thanks [@AdzerKI](https://github.com/AdzerKI)! - The first start after an update takes about 1.5 GB less RAM while the model catalog is assessed.

- [#1028](https://github.com/magnitudedev/magnitude/pull/1028) [`0a3f2cd`](https://github.com/magnitudedev/magnitude/commit/0a3f2cda7678aab68462089551e7d382388585b5) Thanks [@AdzerKI](https://github.com/AdzerKI)! - A loaded model uses less RAM: the compute graphs kept ready for a request take less memory.

- [#929](https://github.com/magnitudedev/magnitude/pull/929) [`8f2053a`](https://github.com/magnitudedev/magnitude/commit/8f2053ae477c8dee42fe61c32e1b9da554994478) Thanks [@RickyYii](https://github.com/RickyYii)! - Fix tool calls being forced into another tool's argument shape when two tools define the same `$defs` name.

- [#923](https://github.com/magnitudedev/magnitude/pull/923) [`42a2d94`](https://github.com/magnitudedev/magnitude/commit/42a2d940d3c568394e7d3c9b7031351857753d4f) Thanks [@RickyYii](https://github.com/RickyYii)! - Wait for attached files to finish loading before a chat message can be sent, so a message no longer leaves without its file.

## 0.3.60

### Patch Changes

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Render inline and display LaTeX math equations in chat markdown.

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add per-model vision disable/enable across config, service, CLI (`magnitude models vision <id> <on|off>` and `magnitude models pull --no-vision`), Explore, Your Models, and Chat, including `fits_without_vision` opt-in recovery on tight-memory vision models.

- [`73bde0c`](https://github.com/magnitudedev/magnitude/commit/73bde0c340637a01f3400455df4a095363b2bded) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Linux discrete Vulkan VRAM headroom, decode DMA single-CB collapse, multi-group `last_resize` coordinate projection, and `dflash.logit_scale` metadata support ([#1006](https://github.com/magnitudedev/magnitude/issues/1006)).

- [`935e0b3`](https://github.com/magnitudedev/magnitude/commit/935e0b3897a416df44b6cce80ab2a3e846f55f13) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Cap Vulkan compute workgroups to 512 threads on all Qualcomm Adreno driver modes (including Wave32) to prevent 1024-thread stalls ([#688](https://github.com/magnitudedev/magnitude/issues/688)).

- [`2e8b49a`](https://github.com/magnitudedev/magnitude/commit/2e8b49a5c253bbe13861151f90b10bbff0d3741e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Bound in-flight Metal command buffers (`MAX_IN_FLIGHT_COMMAND_BUFFERS`), release `HoldQueue` state lock before `MTLCommandBuffer::commit()` so exit quiescence cannot deadlock, and autonomously poll `RetirementFailed` workers in `ModelResidency::run` so instances recover from stuck `"Stopping"` and reap zombies without waiting for incoming requests ([#807](https://github.com/magnitudedev/magnitude/issues/807)).

- [`1df88a5`](https://github.com/magnitudedev/magnitude/commit/1df88a5ce3c8955388cc835c4df772141f03e1ad) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Drop `shaderBufferInt64Atomics` from the Vulkan device admission floor and `vkCreateDevice`, replace the 64-bit buffer atomics in Vulkan streaming control (`streaming_load_u64_acquire` / `streaming_store_u64_release`) with `devicecoherent` 64-bit accesses and device-scope buffer fences, gate `GL_EXT_shader_atomic_int64` on `shared_int64_atomics`, and forbid `OpCapability Int64Atomics` in the Vulkan SPIR-V contract so Windows Intel Iris Xe (Gen12 / Xe-LP) GPUs pass Vulkan admission cleanly ([#891](https://github.com/magnitudedev/magnitude/issues/891)).

- [`9294cdf`](https://github.com/magnitudedev/magnitude/commit/9294cdfbf30f0c451b50c14b6b594f9e478178fb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Isolate `<main>` and stretched-link model rows and raise `.workspace-page-head` z-index so Hugging Face links and in-page overlays scroll behind the sticky Models header instead of floating above it ([#990](https://github.com/magnitudedev/magnitude/issues/990)).

- [`3f314ab`](https://github.com/magnitudedev/magnitude/commit/3f314ab9acb46e03729748dbd5efb839ef5ecb4d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Order live slab address-table repoints behind in-flight GPU work, use single 64-bit loads in Vulkan/CUDA `slab_region` ([#991](https://github.com/magnitudedev/magnitude/issues/991)), and defer releasing evicted `BankTier::Host` and `BankTier::Bank` slabs until in-flight steps reach the eviction frontier so concurrent CPU-site reads never hit freed holes.

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Keep dark-mode chat status text readable when `prefers-reduced-motion` is enabled ([#995](https://github.com/magnitudedev/magnitude/issues/995)).

- [`cec93a7`](https://github.com/magnitudedev/magnitude/commit/cec93a77d621c8618cb12c775ef1c7ea9bd5b208) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix grammar binding failures (50,000-item mask limit) and production `derivre` simplification aborts for tools with unconstrained nested JSON values or overlapping `anyOf` branches (e.g. `{"anyOf": [{}, {"type": "null"}]}` or `anyOf` mixing closed and open objects/arrays) on NemoChonk, Qwen3/Qwen4, and other templates ([#996](https://github.com/magnitudedev/magnitude/issues/996)).

- [#981](https://github.com/magnitudedev/magnitude/pull/981) [`bb953f0`](https://github.com/magnitudedev/magnitude/commit/bb953f0cfee66104eedd3dc26012221848826b1b) Thanks [@dante01yoon](https://github.com/dante01yoon)! - Keep the space or line break at the end of Custom instructions when autosave runs while you are still typing.

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Account for OpenZFS ARC floors and shrinker limits on Linux, use reclaim-safe sequential faulting when free RAM is low, run a startup reclaim PSI probe before growing host banks, and warn when OpenZFS < 2.3 ignores `O_DIRECT`.

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve speed estimator accuracy across discrete `TierCopy` standing measurement, quantized format fallbacks, `[4, 8, 16]` `DecodeLine` scaling, uncached SSD lookup-table reads, and calibrated Zipf-Mandelbrot / DFlash 2 priors.

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Bound in-flight Vulkan submissions, shard secondary command pools and avoid throwaway secondary command buffers on unmeasured graphs, reclaim executor output slots on error, and self-heal stale `VkInstance` handles.

- [`e864be6`](https://github.com/magnitudedev/magnitude/commit/e864be65209273dcb19a705fa21b88a8210e7229) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Cap Windows WDDM unified Vulkan heap capacity, live headroom, and block admission by `DXGI Dedicated + min(SharedSystemMemory, host_total / 2)` so Intel Core Ultra iGPUs (Arc 140V, 140T, B390) with 57% Shared GPU Memory Override never cross the WDDM 50% + dedicated `VK_ERROR_DEVICE_LOST` residency cliff while preserving full AMD Strix Halo / VGM BIOS carve-outs.

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Replace CPU-clock-dependent `HostCompute` spin limits with time-bounded `AdaptiveIdle` windows and bounded Windows `Events` waits to eliminate sub-millisecond decode wait stalls without idle CPU burn, and fix `cachedTokens` and 1-token `ServingUsageRecord` reporting in `@magnitudedev/agent`.

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows WDDM VRAM accounting (`--vram-max` DXGI `CurrentUsage`, unified live cache reserve, startup fallback admission, and dense WDDM over-ceiling cache reclaim) and preserve >=80% device capacity for weights and expert banks when selecting Auto context on partial-offload MoE models.

- [`729ee18`](https://github.com/magnitudedev/magnitude/commit/729ee186800b3c83b968664e4b86c092a07d1cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Deduplicate and accurately size IQ1/IQ2/IQ3 shared-memory decode table reserves in CUDA projection kernels, improving Blackwell SM 12.0 occupancy and throughput.

## 0.3.59

### Patch Changes

- [`62efd88`](https://github.com/magnitudedev/magnitude/commit/62efd889afc17a66330daf9b56f317e96c973ed1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Update `muse-glimmer-1.5-30b` in the release model catalog to ship the Magnitude Elastic (`EQ2`, `EQ3`, `EQ4`) quantization-aware distilled quants from `magnitudedev/Muse-Glimmer-1.5-30B-Magnitude`:

  - Replace `magnitudedev/Muse-Glimmer-1.5-30B-GGUF` (`IQ2_XXS`, `IQ3_XXS`) and `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`INT4-Q4_K`) target variants with `gguf:eq2` (`EQ2`), `gguf:eq3` (`EQ3`), and `gguf:eq4` (`EQ4`), sharing `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` and Meta's `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` DFlash2 speculative drafter.
  - Refresh `inference/catalog/models.lock.json` to pin `magnitudedev/Muse-Glimmer-1.5-30B-Magnitude` (`210099b7e775da3285f553360ec5b9f8058c2b86`) and remove the unreferenced `magnitudedev/Muse-Glimmer-1.5-30B-GGUF` pin.

- [`8fc428c`](https://github.com/magnitudedev/magnitude/commit/8fc428c2082c6a78ceb24e255775a67b934a1b31) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Stop pinning `agent.reasoning_overrides` for reasoning-capable models in Hermes so Hermes's global `agent.reasoning_effort` and user-authored per-model overrides apply cleanly, while keeping `"none"` overrides only for non-reasoning models.

- [`ede91b3`](https://github.com/magnitudedev/magnitude/commit/ede91b312b1ca987f03350fbacc6c5fe691dbb84) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Defer `GatheredTable` second-level scale port registration until a scaled reader requests it, preventing unbound absent-scale constant ports in `stored_rows` (`NGramInput` / PLE / Engram) and `draft_rows` (`native_head`) graphs on Metal when all projections carry real scales and packing bounds (fixes [#985](https://github.com/magnitudedev/magnitude/issues/985)).

- [`7bb1086`](https://github.com/magnitudedev/magnitude/commit/7bb1086f287a7651f2ec64a1ad727de8841d0b75) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a VRAM fit regression ([#986](https://github.com/magnitudedev/magnitude/issues/986)) where WSL2 CUDA GPUs were misclassified as Windows WDDM and a static `vram / 8` WDDM reserve haircut rejected 16 GB CUDA workloads that fit within physical VRAM and live DXGI headroom.

- [`78da831`](https://github.com/magnitudedev/magnitude/commit/78da8315e27a5fed5418871399554cb955a06a12) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix multi-GPU (`P>=2`) CUDA out-of-memory during long prompts with MTP drafters by gating multi-place prompt chains when a drafter is active, switching prefill collective receive staging to `ranks - 1` buffers with automatic zero-VRAM `HostMapped` fallback and quiescent reclamation, enriching CUDA peer allocation errors with exact requested/free VRAM bytes, and surfacing byte-measured OOM refusals as `InsufficientMemory` / `ContextExceedsMemory` instead of `Overloaded`.

- [`0609ff1`](https://github.com/magnitudedev/magnitude/commit/0609ff1568eacab4482dd95486a39c36b054ba45) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a cold-start deadlock on CPU hosts (including fresh Docker containers) where an immediate `models load` paused background catalog assessments while waiting on standing-figure measurements that were waiting for those paused assessments to settle.

- [`49f252d`](https://github.com/magnitudedev/magnitude/commit/49f252d5b78ebf2cea361ac915fb8005d2c7599e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Unify catalog assessment and foreground model-load lock ordering to eliminate `IdleDrip` load stalls, ensure `release_packages` waits for worker retirement before deleting model files, serialize same-repo downloads without starving unrelated repositories or blocking cancellation, drain in-flight expert copy batches cleanly on shutdown, and bound per-volume IO thread-pool admission.

- [`49f252d`](https://github.com/magnitudedev/magnitude/commit/49f252d5b78ebf2cea361ac915fb8005d2c7599e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix multi-GPU (`P>=2`) `--vram-max` enforcement by embedding sharded ranks in the process memory ledger and accounting for live untracked device footprint, and wire sharded admission pressure relief so out-of-memory requests return retryable `503` responses.

- [`49f252d`](https://github.com/magnitudedev/magnitude/commit/49f252d5b78ebf2cea361ac915fb8005d2c7599e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix cold-start readiness races so `/inference/*` returns `503 Retry-After: 1` until the inference router is live and `/api/*` never falls through to SPA HTML; reject truncated compaction summaries instead of leaking raw thinking tokens as completed; recover cleanly when staying on the same model after an oversized user message ([#964](https://github.com/magnitudedev/magnitude/issues/964)); and prevent Desktop from becoming un-quittable if stop cleanup fails without an active window.

- [`49f252d`](https://github.com/magnitudedev/magnitude/commit/49f252d5b78ebf2cea361ac915fb8005d2c7599e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a Vulkan long-context (`>=32K`) prefill slowdown on large streamed MoE models where host staging growth could evict pageable CPU overflow cache instead of pinned GPU-visible host bank slots, eliminating allocation-refusal storms and restoring full prefill throughput.

- [`49f252d`](https://github.com/magnitudedev/magnitude/commit/49f252d5b78ebf2cea361ac915fb8005d2c7599e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix per-token expert-bank growth-refusal warning storms on tight-VRAM Windows (WDDM CUDA) GPUs by tracking per-pool block headroom accurately and avoiding futile retry loops when idle cache yields no space.

## 0.3.58

### Patch Changes

- [#974](https://github.com/magnitudedev/magnitude/pull/974) [`89e3973`](https://github.com/magnitudedev/magnitude/commit/89e3973e611b25e6bee3cf21464229034c882240) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Fix a CUDA prefill stall when streamed experts convert while the driver's launch queue is full.

- [`27205a6`](https://github.com/magnitudedev/magnitude/commit/27205a60345e8d8602e3d15078817469930a1899) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add Desktop Interface Zoom (with application menu and keyboard shortcuts) and Chat Text Size settings in Display Settings.

- [#960](https://github.com/magnitudedev/magnitude/pull/960) [`8e00cb6`](https://github.com/magnitudedev/magnitude/commit/8e00cb67411f20273fef14e928ccee2545a523c8) Thanks [@pro01-dev](https://github.com/pro01-dev)! - Chat can now edit part of a line when the file has curly quotes, long dashes or no-break spaces that the model typed as plain ones.

- [#853](https://github.com/magnitudedev/magnitude/pull/853) [`3f2ab8b`](https://github.com/magnitudedev/magnitude/commit/3f2ab8b4fb98a0350b04e0a84ffa95bb4356da6c) Thanks [@TheDyXer](https://github.com/TheDyXer)! - Show a mixed-quant GGUF, such as a GSQ-RCO IQ3_S, under the type its header names when its weights average that size, instead of the type that holds the most bytes ([#609](https://github.com/magnitudedev/magnitude/issues/609))

- [#855](https://github.com/magnitudedev/magnitude/pull/855) [`4e837af`](https://github.com/magnitudedev/magnitude/commit/4e837af1d8266077be31896cd5152fbe78cb35e0) Thanks [@TheDyXer](https://github.com/TheDyXer)! - Keep an interrupted model download when the service starts without a network, so it resumes on a later start, and offer "Download" for an added model whose files aren't here instead of showing "Measuring…" forever ([#674](https://github.com/magnitudedev/magnitude/issues/674))

- [`e471f07`](https://github.com/magnitudedev/magnitude/commit/e471f0742cd190027c51d3f81cd2e6d2ca03c92c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Replace vector and dynamic-mask `subgroupShuffleXor` reductions in Vulkan projection GEMV kernels with scalar `float` `subgroupShuffleXor` using compile-time literal masks for Qualcomm Adreno QGLC compatibility ([#688](https://github.com/magnitudedev/magnitude/issues/688))

- [`2e2d1f0`](https://github.com/magnitudedev/magnitude/commit/2e2d1f0ab9957bd61167d8a6f645f2bac2cb7e75) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows WDDM and Linux unified-memory regressions causing premature `HostStaging` / `DeviceMemory` capacity exhaustion ([#961](https://github.com/magnitudedev/magnitude/issues/961), [#954](https://github.com/magnitudedev/magnitude/issues/954), [#355](https://github.com/magnitudedev/magnitude/issues/355)): decouple WDDM large-pool BDA packing (`WDDM_TARGET_POOL_OBJECTS`) from `least_object` and cap unified WDDM shared-heap submit reserves at 512 MiB; scope Linux/macOS `remaining_pinned_os_reserve` away from commit-backed Windows WDDM host samples; enforce `cache_reserve + unit` below `--ram-max` (`user_cap`) on `UnwiredUnified` stores; and track unfaulted own GPU allocations on `UnwiredUnified` ledgers so lazy Linux RADV GTT faulting on Request 1 never fabricates a false `RiseShort`.

- [`46dc226`](https://github.com/magnitudedev/magnitude/commit/46dc226b33a3bb858f6120913c2a6f3eeefc5b7d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix mid-submit transient capacity refusals (`has_issue_failure` after clean prefix drain and Vulkan `transient_refusals` after `Device::ended`) falsely marking GPU drain as failed and permanently aborting `StoredTable` instances, and normalize unified-memory capacity refusals away from `HostStaging` before formatting refusal or abort diagnostics ([#961](https://github.com/magnitudedev/magnitude/issues/961), [#954](https://github.com/magnitudedev/magnitude/issues/954), [#355](https://github.com/magnitudedev/magnitude/issues/355)).

- [`27205a6`](https://github.com/magnitudedev/magnitude/commit/27205a60345e8d8602e3d15078817469930a1899) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Use `timeoutSeconds` for the agent shell tool and surface the applied timeout limit in chat tool output ([#970](https://github.com/magnitudedev/magnitude/issues/970)).

- [`27205a6`](https://github.com/magnitudedev/magnitude/commit/27205a60345e8d8602e3d15078817469930a1899) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Recognize silent shared-fallback default reasoning efforts when discovering reasoning support from chat templates ([#971](https://github.com/magnitudedev/magnitude/issues/971)).

- [`5f7d724`](https://github.com/magnitudedev/magnitude/commit/5f7d7243024f1a168dd15f160c006fc0b09bb2d5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Floor `tier_copy_dma` `prefill_wait_progress` watchdog probes at `UNPRICED_PROGRESS` (60 s) so long-context prefill GPU compute does not false-positive against `Answers::longest` host I/O bounds ([#972](https://github.com/magnitudedev/magnitude/issues/972)), and log `device_free_bytes` and `device_evictable_bytes` separately in the `"loaded"` memory record to disambiguate unallocated room from evictable cache ([#865](https://github.com/magnitudedev/magnitude/issues/865)).

- [`27205a6`](https://github.com/magnitudedev/magnitude/commit/27205a60345e8d8602e3d15078817469930a1899) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Show memory limit provenance (`auto`, global, or per-device), add `magnitude memory reset --device`, and fix single-GPU global override shadowing ([#975](https://github.com/magnitudedev/magnitude/issues/975)).

- [`cf0ed24`](https://github.com/magnitudedev/magnitude/commit/cf0ed24b0d7563fc22f6c70a04d99105a9acdb8c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix `attention_prefill_picks` violating the Vulkan kernel contract on Wave64 GPUs when `KS > 0` by replacing early `return;` exits inside `PREFILL_PICKS_INLINE`'s `do { ... } while (false)` macro with structured `if` blocks, and fix `uniformity::Analysis::steering` to report the lane-varying loop branch when preceded by a subgroup-uniform branch ([#978](https://github.com/magnitudedev/magnitude/issues/978)).

- [`cfc7c63`](https://github.com/magnitudedev/magnitude/commit/cfc7c63525ba7bef6b80d7244e77f422cb3a74f6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Preserve Linux discrete CUDA's elastic VRAM cushion when `--vram-reserve` is configured so first-prefill driver spikes do not falsely unload the model, and immediately fail in-flight requests on memory-pressure unload so clients never hang waiting on a stopped worker ([#982](https://github.com/magnitudedev/magnitude/issues/982)).

- [#920](https://github.com/magnitudedev/magnitude/pull/920) [`df3b496`](https://github.com/magnitudedev/magnitude/commit/df3b496862c90c9bdfe600789c2b9663c0e3cc1f) Thanks [@rgoza1996](https://github.com/rgoza1996)! - Align ECMA-262 character class hyphen normalization and native grammar parsing adjacent to shorthand escapes (`\d`, `\D`, `\w`, `\W`, `\s`, `\S`) so valid tool schema patterns compile and enforce consistently ([#920](https://github.com/magnitudedev/magnitude/issues/920)).

- [#952](https://github.com/magnitudedev/magnitude/pull/952) [`0e4b090`](https://github.com/magnitudedev/magnitude/commit/0e4b09006fb32b108117d7be38fadc3ae71c37c9) Thanks [@pro01-dev](https://github.com/pro01-dev)! - List the newest matching files first in Chat's file search, even when more than 500 match.

- [#951](https://github.com/magnitudedev/magnitude/pull/951) [`a837b7a`](https://github.com/magnitudedev/magnitude/commit/a837b7a69f6630ae473378cd7710ff9cb1a083b3) Thanks [@pro01-dev](https://github.com/pro01-dev)! - Find files in Chat when the agent's glob starts with `./` or `../`.

- [#955](https://github.com/magnitudedev/magnitude/pull/955) [`50dd77d`](https://github.com/magnitudedev/magnitude/commit/50dd77df7a5a93da7c00e33a0331c09329a400ce) Thanks [@maximus5684](https://github.com/maximus5684)! - Support unary minus in Jinja operand positions (including after keywords such as `else` and `not`) so chat templates using expressions like `... if condition else -1` parse and render cleanly ([#955](https://github.com/magnitudedev/magnitude/issues/955)).

- [#404](https://github.com/magnitudedev/magnitude/pull/404) [`b36e571`](https://github.com/magnitudedev/magnitude/commit/b36e571d0b87a0d2ff689ba9f1cffe2fe4e0c6c0) Thanks [@adongwanai](https://github.com/adongwanai)! - Keep Magnitude running in the macOS menu bar when its windows are closed or it starts at login, and restore it to the Dock and app switcher when reopened.

- [`fbde92b`](https://github.com/magnitudedev/magnitude/commit/fbde92b0f24c1c49dd31137baee195feccf8b898) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Stop synthesizing a `[THINK][/THINK]` prefill for `enable_thinking: false` on Mistral v15 (NemoChonk) templates so reasoning discovery honestly reports their native `["low", "high", "max"]` efforts and returns `CannotDisable` when reasoning is disabled, while preserving older Ministral 3 behavior.

- [`27205a6`](https://github.com/magnitudedev/magnitude/commit/27205a60345e8d8602e3d15078817469930a1899) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Promote per-model sampling defaults to shared local-models configuration across the CLI, Desktop/Web model and chat settings, and OpenAI, Responses, and Anthropic serving endpoints ([#912](https://github.com/magnitudedev/magnitude/issues/912)).

- [`27205a6`](https://github.com/magnitudedev/magnitude/commit/27205a60345e8d8602e3d15078817469930a1899) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Speed up model preparation ("Preparing model") and program walks by caching logical/offered entries and rendering only reachable launches.

- [#964](https://github.com/magnitudedev/magnitude/pull/964) [`eddeb13`](https://github.com/magnitudedev/magnitude/commit/eddeb13107c6846fa055e8078d1bd2d70808db0f) Thanks [@devesh1011](https://github.com/devesh1011)! - Fix a chat failing turns in an endless loop when you send another message after one that was too long for the model

- [#930](https://github.com/magnitudedev/magnitude/pull/930) [`c31742c`](https://github.com/magnitudedev/magnitude/commit/c31742ca7d0c21664fba6116199d179bfc1753da) Thanks [@tripleWhammy](https://github.com/tripleWhammy)! - Keep an endpoint a user sets in Cline or Claude Code after connecting, instead of replacing it when the model list changes and losing it.

## 0.3.57

### Patch Changes

- [`69df72b`](https://github.com/magnitudedev/magnitude/commit/69df72bb8cf7ca2e156674b4f3640b3a98f0c182) Thanks [@anerli](https://github.com/anerli)! - Add Pure Elastic (`EQ1`–`EQ8`) native `token_embd` support with fused `RHT256` and per-row scales, strictly-nested Dual-Bank `EQ5`–`EQ8` with backward-compatible legacy `EQ6`/`EQ8` GGUF reading, and fix Metal threadgroup-memory sizing for high-plane Elastic projections on wide models.

- [`4910005`](https://github.com/magnitudedev/magnitude/commit/491000530c6b3ab61f75055dbcffaa454d847c1c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Accelerate Pure Elastic (`EQ1`–`EQ8`) decode across CUDA, Metal, Vulkan, and CPU via fused static `RHT256`/`WHT256`, CUDA/Metal Trellis `M=1` kernel optimizations, and fix tight-VRAM Windows WDDM static-assessment vs live-load budget mismatches and local drafter fit verdicts.

## 0.3.56

### Patch Changes

- [`b6d7601`](https://github.com/magnitudedev/magnitude/commit/b6d7601681350a04ef3e6b4b3210d20c0e658412) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add **Custom instructions** (`chatInstructions`) in **Settings → Chat** to append persistent user instructions to every chat message, and support an optional `chatSystemPrompt` base system prompt override in `config.json` ([#875](https://github.com/magnitudedev/magnitude/issues/875), [#890](https://github.com/magnitudedev/magnitude/issues/890)).

- [#938](https://github.com/magnitudedev/magnitude/pull/938) [`da1cca4`](https://github.com/magnitudedev/magnitude/commit/da1cca46c720d57b67a970deb431880eb68ac81a) Thanks [@kuldeeprajput-dev](https://github.com/kuldeeprajput-dev)! - Include the selected drafter in fixed-context memory checks when adding a Hugging Face model.

- [#953](https://github.com/magnitudedev/magnitude/pull/953) [`1167ad9`](https://github.com/magnitudedev/magnitude/commit/1167ad93d978e7e85fa8539018cce43e3d292945) Thanks [@pro01-dev](https://github.com/pro01-dev)! - Keep `config.json` and `auth.json` as symbolic links when Magnitude saves settings.

- [#936](https://github.com/magnitudedev/magnitude/pull/936) [`d1976b2`](https://github.com/magnitudedev/magnitude/commit/d1976b223d515b15bbe57e5846dc683897050e29) Thanks [@kuldeeprajput-dev](https://github.com/kuldeeprajput-dev)! - Keep the desktop updater available after a failed shutdown and preserve the original action when retrying.

- [`4a4a598`](https://github.com/magnitudedev/magnitude/commit/4a4a598731cfbf3563c36ed4f28aec149ae09916) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a 0.3.55 Vulkan regression that disqualified Qualcomm Adreno GPUs at startup by splitting `inline_calls` into `InlineOnly` for Qualcomm Adreno (preserving canonical non-SSA loops) vs `InlineAndOptimize` for Mesa RADV and Intel ANV, and bump the Vulkan probe revision to 12 so affected Adreno devices automatically re-probe ([#688](https://github.com/magnitudedev/magnitude/issues/688)).

- [`8ae65bc`](https://github.com/magnitudedev/magnitude/commit/8ae65bc4303fbab8c78dce8db0d85446c08a6c2a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Gate `stray_reasoning_close` strictly on `reasoning_closed_in_prefix` in the `lfm2`, `kimi-k2`, `qwen3-coder`, and generic autoparser native chat parsers so fixed-thinking templates that ignore `enable_thinking` (such as `LFM2.5-1.2B-Thinking` and `Kimi-K2-Thinking`) no longer produce a distinct parser on `enable_thinking: false` or falsely report a disabled `"none"` reasoning mode ([#918](https://github.com/magnitudedev/magnitude/issues/918)).

- [`93be62d`](https://github.com/magnitudedev/magnitude/commit/93be62d960d1336acad2b7679b198ee413cb8b3e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Filter Windows Indirect Display (IddCx) virtual displays and WDDM display-only (KMDOD) adapters via `D3DKMT_ADAPTERTYPE` and deduplicate by `AdapterLuid` when aggregating WDDM `NON_LOCAL` video memory usage, preventing virtual display drivers from double-counting pinned host RAM and halving the usable shared GPU memory aperture ([#956](https://github.com/magnitudedev/magnitude/issues/956)).

- [#917](https://github.com/magnitudedev/magnitude/pull/917) [`874c5ec`](https://github.com/magnitudedev/magnitude/commit/874c5ec5b65a09381038e9b9920c487635307921) Thanks [@rgoza1996](https://github.com/rgoza1996)! - Share viewable image media types across protocol, web, and agent, filter ineligible images before request budgeting, and validate image header bytes before forwarding `image_url` payloads ([#917](https://github.com/magnitudedev/magnitude/issues/917)).

- [#755](https://github.com/magnitudedev/magnitude/pull/755) [`0ece4b0`](https://github.com/magnitudedev/magnitude/commit/0ece4b06ffde6a8c1b3a214adf2e427fc0aa0f3f) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Keep a draft verification row the CPU site serves bit-identical to the row alone: its experts are summed in tier record order and the K split is fixed by the layer and the pool, whatever experts the other rows name.

- [#946](https://github.com/magnitudedev/magnitude/pull/946) [`771973e`](https://github.com/magnitudedev/magnitude/commit/771973eb256763716fa258dcbcd8794325163d4a) Thanks [@dante01yoon](https://github.com/dante01yoon)! - Save edits to a file opened through a symbolic link, such as a `CLAUDE.md` linked to `AGENTS.md`, instead of saying Magnitude doesn't have permission.

- [#916](https://github.com/magnitudedev/magnitude/pull/916) [`5a2496c`](https://github.com/magnitudedev/magnitude/commit/5a2496cd66b823819b4d6209848dfdc28fd149f4) Thanks [@rgoza1996](https://github.com/rgoza1996)! - Enforce path containment for session and blob identifiers across the protocol boundary, session store, and blob helpers ([#916](https://github.com/magnitudedev/magnitude/issues/916)).

- [#756](https://github.com/magnitudedev/magnitude/pull/756) [`8399fa0`](https://github.com/magnitudedev/magnitude/commit/8399fa098a46d7f484ff13c181bd757cb063e4be) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Refuse a static search, walk or validation of a native declaration whose `where` reads a device property as `Unbound`, instead of trying every static assignment: the tuning pin test and coverage search statics on the backend floor.

- [`c15ae37`](https://github.com/magnitudedev/magnitude/commit/c15ae3789fec0281b1db92b5ad5ba7eff3b6e0ac) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Remove `Passes::PrivateToLocal` from the shipped `InlineCalls::InlineAndOptimize` Vulkan SPIR-V pipeline so file-scope `Private` register-file arrays in `gemm.glsl` stay `Private` instead of turning into dynamically-indexed `Function`-scope arrays on Mesa RADV/ANV.

- [#928](https://github.com/magnitudedev/magnitude/pull/928) [`a000959`](https://github.com/magnitudedev/magnitude/commit/a000959dd48b57580f1fdcbcb87c1db819d4229a) Thanks [@RickyYii](https://github.com/RickyYii)! - Open single-file GGUFs merged with llama.cpp's `llama-gguf-split --merge` instead of refusing them with "inconsistent GGUF split metadata".

- [#932](https://github.com/magnitudedev/magnitude/pull/932) [`0bd71a8`](https://github.com/magnitudedev/magnitude/commit/0bd71a877d1391602105154bded271a25c5952c8) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Linux no longer reports I/O pressure and iowait while the engine's `io_uring` read thread sits idle

- [#911](https://github.com/magnitudedev/magnitude/pull/911) [`ec1398f`](https://github.com/magnitudedev/magnitude/commit/ec1398f0b8919494a97186bc7ba5a1a6a04ab116) Thanks [@devesh1011](https://github.com/devesh1011)! - Keep a command's output when it exits before Magnitude reads it, so file searches no longer come back empty on a busy machine. On Windows, cleaning up after a command that has already failed no longer ends an unrelated program that was given the same process ID.

- [#761](https://github.com/magnitudedev/magnitude/pull/761) [`843eb06`](https://github.com/magnitudedev/magnitude/commit/843eb06389427da4b73a4bc7f8aeb8ec7ec54e3e) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Keep a model from spelling out a tool-call or thinking marker with ordinary tokens where the response format requires the marker, which broke tool calls and left format tags in the text.

- [#913](https://github.com/magnitudedev/magnitude/pull/913) [`c49a796`](https://github.com/magnitudedev/magnitude/commit/c49a796442796911272cb864806edc4ad4faa648) Thanks [@devesh1011](https://github.com/devesh1011)! - Fix file search in chat hanging in folders with many subfolders you can't open

- [#921](https://github.com/magnitudedev/magnitude/pull/921) [`4c2e429`](https://github.com/magnitudedev/magnitude/commit/4c2e42907382ec0fc77941866822e70275cefddf) Thanks [@RickyYii](https://github.com/RickyYii)! - Fix the agent skipping the middle of long files: when a read was cut to fit the context, it was told to continue after lines it had never been shown

- [#949](https://github.com/magnitudedev/magnitude/pull/949) [`12c04c9`](https://github.com/magnitudedev/magnitude/commit/12c04c944342ba3145e4b4c2fdd3f369da85ed10) Thanks [@NenadSteric](https://github.com/NenadSteric)! - Read only each device's share of contiguous packed expert weights when loading a sharded GGUF model.

- [#922](https://github.com/magnitudedev/magnitude/pull/922) [`5b006b9`](https://github.com/magnitudedev/magnitude/commit/5b006b9f484e528d25fed988fa3be824cdb4ebaf) Thanks [@RickyYii](https://github.com/RickyYii)! - Keep a chat usable after a reply runs out of tokens inside a tool call, instead of failing every later request with "arguments must be a JSON object".

- [#942](https://github.com/magnitudedev/magnitude/pull/942) [`f504035`](https://github.com/magnitudedev/magnitude/commit/f50403519d01f85d009cb744ed964b81679f082a) Thanks [@kuldeeprajput-dev](https://github.com/kuldeeprajput-dev)! - Show Explore download errors as soon as a request fails so the download can be retried immediately.

- [#940](https://github.com/magnitudedev/magnitude/pull/940) [`61c8be1`](https://github.com/magnitudedev/magnitude/commit/61c8be1548f90a62d4ad45e30057f8bb599e44bf) Thanks [@kuldeeprajput-dev](https://github.com/kuldeeprajput-dev)! - Keep models in the list and show an error when deleting, hiding, or showing them fails.

- [#944](https://github.com/magnitudedev/magnitude/pull/944) [`deba14f`](https://github.com/magnitudedev/magnitude/commit/deba14f53b0bf496071d8af61e8d3b0cffc50e16) Thanks [@kuldeeprajput-dev](https://github.com/kuldeeprajput-dev)! - Restore the previous default provider when disconnecting Pi or Hermes if no default model was set.

- [#934](https://github.com/magnitudedev/magnitude/pull/934) [`9119694`](https://github.com/magnitudedev/magnitude/commit/9119694587debcf5802e3ced82a90501314132ae) Thanks [@kuldeeprajput-dev](https://github.com/kuldeeprajput-dev)! - Wait for the current memory-fit assessment after changing a model's drafter.

- [#926](https://github.com/magnitudedev/magnitude/pull/926) [`22605e6`](https://github.com/magnitudedev/magnitude/commit/22605e638daa70912290c066350a26dc27bfae0d) Thanks [@RickyYii](https://github.com/RickyYii)! - Installed agents are found again when your shell exports bash functions, instead of showing as "Not installed".

- [#924](https://github.com/magnitudedev/magnitude/pull/924) [`6fdeea1`](https://github.com/magnitudedev/magnitude/commit/6fdeea124f1822d3198dbc952ee0ef03ba1a3cff) Thanks [@RickyYii](https://github.com/RickyYii)! - Connecting or disconnecting Hermes and Oh My Pi leaves numbers in your YAML configuration as you wrote them, instead of rounding long IDs such as Discord channels.

## 0.3.55

### Patch Changes

- [#842](https://github.com/magnitudedev/magnitude/pull/842) [`91b5f68`](https://github.com/magnitudedev/magnitude/commit/91b5f68b1595003e3aacad8a18eba72cbe13119d) Thanks [@prajyotdev530](https://github.com/prajyotdev530)! - Restore a custom Claude Code `ANTHROPIC_BASE_URL` on disconnect instead of removing it.

- [#843](https://github.com/magnitudedev/magnitude/pull/843) [`443f25b`](https://github.com/magnitudedev/magnitude/commit/443f25b1e4022a700f51973f4103453556add212) Thanks [@prajyotdev530](https://github.com/prajyotdev530)! - Restore a user's own Cline OpenAI-compatible provider on disconnect instead of deleting it and its API key.

- [`0e6ca7a`](https://github.com/magnitudedev/magnitude/commit/0e6ca7ae213a86ac61c755535f28069c105efd2e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate the 27-second measurement bundle-decode stall on startup and show a live hardware benchmark and ranking overlay in Explore.

- [`0e6ca7a`](https://github.com/magnitudedev/magnitude/commit/0e6ca7ae213a86ac61c755535f28069c105efd2e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prioritize local models ahead of catalog ladders, persist assessment caches across restarts, and scope servable model invalidation for faster Chat startup.

- [`4956d61`](https://github.com/magnitudedev/magnitude/commit/4956d61abe4b8dd4a0b3e37ff1333a386815a7f9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate Vulkan `inline_calls` SPIR-V compilation blowup on Mesa ANV, RADV, and Adreno (cutting `vision_linear` and `dense_expand_gemm` word counts by ~78–80%), bound concurrent Vulkan shader-compile workers to prevent multi-GB compiler RAM spikes, and reconcile `UserStop` drain timeouts so slow GPU steps stop cleanly without triggering `SIGKILL` ([#724](https://github.com/magnitudedev/magnitude/issues/724)).

- [#839](https://github.com/magnitudedev/magnitude/pull/839) [`b53117a`](https://github.com/magnitudedev/magnitude/commit/b53117a542b20fa95d362c5aa6ddbf349ba1ff5e) Thanks [@devesh1011](https://github.com/devesh1011)! - Stop a Linux server that cannot be converted to the CLI-only install from retrying forever and filling the disk ([#777](https://github.com/magnitudedev/magnitude/issues/777))

- [`6347d7d`](https://github.com/magnitudedev/magnitude/commit/6347d7dd3bd620997b56369a69377852313c65ef) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix tool-grammar binding failures on large or deeply nested tool schemas (such as Muse-Glimmer-1.5 hitting the 2000-item Earley row limit) with loop-factored right-oriented Lark rendering and Repeat tail sharing ([#897](https://github.com/magnitudedev/magnitude/issues/897)).

- [`dc2541b`](https://github.com/magnitudedev/magnitude/commit/dc2541b4fcf7b2c167f7e6534760e282610e64a4) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Emit periodic protocol-level SSE keepalive frames every 30s during long prefills across OpenAI Chat Completions, Anthropic Messages, and OpenAI Responses endpoints so streaming clients do not drop idle connections before first token ([#898](https://github.com/magnitudedev/magnitude/issues/898), [#742](https://github.com/magnitudedev/magnitude/issues/742)).

- [`258f53c`](https://github.com/magnitudedev/magnitude/commit/258f53ca0ccf6aaed8075e71166f0d7ac7a79cee) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix duplicate and leaking Linux tray icons on COSMIC and other StatusNotifierWatcher Wayland desktops by waiting for the Linux tray host check before creating the initial tray icon ([#899](https://github.com/magnitudedev/magnitude/issues/899)).

- [`0fa55b9`](https://github.com/magnitudedev/magnitude/commit/0fa55b9a73bb54e052baf3d169601e7562e12085) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support NVML-free unified-memory CUDA devices such as NVIDIA Jetson Orin by handling missing NVML gracefully, accounting for unified-memory graph costs without full-system OOM, and probing HOST_NUMA allocation granularity ([#900](https://github.com/magnitudedev/magnitude/issues/900)).

- [`60aa474`](https://github.com/magnitudedev/magnitude/commit/60aa474f060e0366ff6c992a254bc952d18b6559) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Reduce Windows WDDM Vulkan `VkDeviceMemory` BDA object count on unified APUs and discrete GPUs, apply the WDDM shared-heap reserve to unified multi-heap APUs, and mark the device lost and invalidate the Vulkan instance on `VK_ERROR_DEVICE_LOST` during shader formation and allocation ([#901](https://github.com/magnitudedev/magnitude/issues/901)).

- [`a990fda`](https://github.com/magnitudedev/magnitude/commit/a990fda6c44ad41d3d259b7fac2a0c47cc1da7cc) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix asymmetric multi-GPU CUDA OOMs with speculative drafters by tie-breaking equal-score Rank-0 and shared-owner placements by minimum spare VRAM, preserving discrete CUDA safety reserves during Stage-2 rebalancing, sharing Rank-0's history pool between drafter and target, honoring device allocation granularity in sharded state planning, and counting drafter KV in static multi-GPU fit ([#903](https://github.com/magnitudedev/magnitude/issues/903)).

- [`53686ee`](https://github.com/magnitudedev/magnitude/commit/53686eec3b9a7e4fe2806c89706b1c7140ff00aa) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Report memory shortages on unified-host carve-out integrated GPUs (such as Windows Intel Arc, AMD APUs, and Adreno) as host RAM rather than discrete GPU VRAM ([#904](https://github.com/magnitudedev/magnitude/issues/904)).

- [#910](https://github.com/magnitudedev/magnitude/pull/910) [`68dfd95`](https://github.com/magnitudedev/magnitude/commit/68dfd9546240c9db3e7433262a44cae68167fe87) Thanks [@devesh1011](https://github.com/devesh1011)! - Let the chat agent read PDF, Word, PowerPoint, Excel and image attachments again

- [#848](https://github.com/magnitudedev/magnitude/pull/848) [`e33d8dc`](https://github.com/magnitudedev/magnitude/commit/e33d8dc43688cefbaf885db9d1cd79163c93b66e) Thanks [@devesh1011](https://github.com/devesh1011)! - Say why an app update check or download failed and what to do about it, and stop retrying a desktop update download whose TLS certificate is not trusted.

## 0.3.54

### Patch Changes

- [#880](https://github.com/magnitudedev/magnitude/pull/880) [`d53afac`](https://github.com/magnitudedev/magnitude/commit/d53afacc4f5524b947470070d9aef066bb648d96) Thanks [@hexwander](https://github.com/hexwander)! - Detect managed Pi installations in Connections when Pi is missing from PATH.

- [#845](https://github.com/magnitudedev/magnitude/pull/845) [`925eff1`](https://github.com/magnitudedev/magnitude/commit/925eff1aacc8fccba6ba483bba42bdb707b74b58) Thanks [@devesh1011](https://github.com/devesh1011)! - Keep ignored files and hidden folders out of the agent's glob and grep results when the pattern is a wildcard such as `**/*` ([#844](https://github.com/magnitudedev/magnitude/issues/844))

- [`9cba165`](https://github.com/magnitudedev/magnitude/commit/9cba1652cd8ab25dd9922fbf3600fb8710663d8e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Resolve shared-shard Hugging Face repositories (such as `magnitudedev/Qwen4-35B-A3B-Magnitude`) in Explore search and direct URL paste, keep `qwen4` search focused on Qwen4 instead of `4B` models, keep fitting catalog models visible in search when disk space is low, and surface disk-space shortfall notes below Magnitude Picks.

  - Fix Windows AMD RDNA1 Vulkan `sampling distribution is nonfinite` errors on short prefills (`M=2..16`) and concurrent requests by replacing `routed_output`'s in-launch arrival join with the vectorized combine dispatch ([#716](https://github.com/magnitudedev/magnitude/issues/716), [#863](https://github.com/magnitudedev/magnitude/issues/863), [#864](https://github.com/magnitudedev/magnitude/issues/864)).
  - Add Linux AMD APU DRM sysfs VRAM/GTT pool accounting and Linux 7.x `GPUReclaim` clean-cache credit to prevent memory refusals and `amdgpu_vm_validate` crashes ([#893](https://github.com/magnitudedev/magnitude/issues/893), [#865](https://github.com/magnitudedev/magnitude/issues/865)).
  - Load Windows system GPU libraries (`vulkan-1.dll`, `nvcuda.dll`, `nvml.dll`) strictly from `System32` and harden default DLL search directories to prevent `0xC0000005` crashes from foreign DLLs on `PATH` ([#862](https://github.com/magnitudedev/magnitude/issues/862)).
  - Rebalance multi-GPU VRAM headroom, asymmetric Rank-0 promotion, and host-tier reclaim across heterogeneous and asymmetric multi-GPU setups ([#854](https://github.com/magnitudedev/magnitude/issues/854), [#868](https://github.com/magnitudedev/magnitude/issues/868), [#877](https://github.com/magnitudedev/magnitude/issues/877)).
  - Bound tool-schema grammar scratch memory and JSON-schema intersection budgets to prevent runaway auxiliary-process OOM on tool-enabled requests ([#892](https://github.com/magnitudedev/magnitude/issues/892)).

- [#884](https://github.com/magnitudedev/magnitude/pull/884) [`5048a38`](https://github.com/magnitudedev/magnitude/commit/5048a3875414ae62fc23342bc6fa923921dd1bcd) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Tune the prefill kernels of the launch size a model actually loads with, so an expert-streaming model no longer runs them on defaults after every start.

## 0.3.53

### Patch Changes

- [`bb235d6`](https://github.com/magnitudedev/magnitude/commit/bb235d64f6709a332357ca4de3eadcca326de041) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Make `maxToolCallsPerTurn` configurable (default 100, presets up to 1,000, custom `config.json` values, or Unlimited) in **Settings → Chat**, display the actual pause limit in the chat notice, and send a desktop notification when an agent turn pauses at the tool-call limit ([#886](https://github.com/magnitudedev/magnitude/issues/886)).

- [`aed8a7c`](https://github.com/magnitudedev/magnitude/commit/aed8a7c847f7585d64ba8055fd0043f6def13db0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Update `qwen4-35b-a3b` in the release model catalog to ship the Magnitude Elastic (`EQ1`–`EQ4`) quantization-aware distilled quants and `EQ4` DFlash2 speculative drafter from `magnitudedev/Qwen4-35B-A3B-Magnitude` alongside `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q8_K_XL` (`gguf:q8`):

  - Replace `ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF` (`IQ2_S`, `IQ3_XXS`), `magnitudedev/Qwen4-35B-A3B-GGUF` (`NVFP4`), and Unsloth `UD-Q6_K_XL` (`gguf:q6`) with `gguf:eq1` (`EQ1`), `gguf:eq2` (`EQ2`), `gguf:eq3` (`EQ3`), and `gguf:eq4` (`EQ4`), sharing `ngram/Qwen4-35B-A3B-ngram-IQ4_NL.gguf` and `mmproj-BF16.gguf`.
  - Switch `qwen4-35b-a3b` DFlash2 speculative decoding draft to `magnitudedev/Qwen4-35B-A3B-Magnitude` / `Qwen4-35B-A3B-DFlash2-EQ4.gguf`.
  - Refresh `inference/catalog/models.lock.json` to pin `magnitudedev/Qwen4-35B-A3B-Magnitude` (`b4cfb3cf22711821c17ac72e336adafa63b1277a`) and remove the unreferenced Qwen4 repositories.

- [`95a5e69`](https://github.com/magnitudedev/magnitude/commit/95a5e69f4b42f09d401dad77d72958ff1fd00cfa) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Scale the native Jinja chat-template execution step budget with conversation input size (up to a 100M-step safety ceiling) and streamline loop execution so long agent tool-call transcripts (200–600+ tool calls on templates like Muse Glimmer 1.5, DeepSeek V3.2, Inkling 2, and Gemma 4) render cleanly and rapidly without hitting the flat 2,000,000-step limit ([#873](https://github.com/magnitudedev/magnitude/issues/873), [#878](https://github.com/magnitudedev/magnitude/issues/878)).

- [`d0a94b2`](https://github.com/magnitudedev/magnitude/commit/d0a94b25f95e6a4df085b07adf89b0e49097f816) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Claim optional component (`head` / `vision`) weights using their full `ClaimDemand` (`device` + `shared`) instead of flattening `device + shared` into a device-only claim, preventing a `Committed(Component)` `Claim::into_cache` panic on discrete GPUs for drafters with streamed embedding tables such as NVIDIA Nemotron-3.5-Lightning DFlash NVFP4 ([#879](https://github.com/magnitudedev/magnitude/issues/879)).

- [`654be6f`](https://github.com/magnitudedev/magnitude/commit/654be6f64a639b2dfbb5e2112fe4ef58ee220a40) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Propagate `manifest.memory_limits` through `Devices::discover_with_limits` across native/sharded load & search paths, `ShardedMeshExecutor::cached_catalog()`, and `prepared_key`; keep publishing mandatory canonical records (`Duration::ZERO` optional cutoff) when sharded tuning optional budget is exhausted so later ranks never stop `Unprepared` ([#883](https://github.com/magnitudedev/magnitude/issues/883)); and remove the redundant `sharded_mesh_unsupported_output_form` wrapper alias.

- [`035d4ba`](https://github.com/magnitudedev/magnitude/commit/035d4bacf8631b743040418c43bba2a1367d853f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Evict oldest images by estimated prepared pixel tensor bytes in `droppedImageIds` (with header dimension parsing across PNG, JPEG, WebP, GIF, and BMP) so long chats with full-size screenshots stay below the engine's 512 MiB `MAX_PREPARED_BYTES` limit ([#885](https://github.com/magnitudedev/magnitude/issues/885)).

- [`dcc833e`](https://github.com/magnitudedev/magnitude/commit/dcc833e938610eb7403deb66cd90947f616c5dc6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Size streamed MoE bank convert rounds (`round_records`) on `GraphCost::Chunked` backends via the closed-form memory cost minimizer `ceil(sqrt(2 * L * chunk * widest / ((1 + is_unified) * record_bytes)))` independently of `decode_rows`, eliminating >1 GiB of Vulkan Plain chunked recorded-graph overhead on small-expert MoEs without inflating `W_min` on wide-expert MoEs, and clamp all backends to `widest.div_ceil(u8::MAX)` so `BankPart::RoundList` u8 indexing never overflows.

- [`3fb0049`](https://github.com/magnitudedev/magnitude/commit/3fb00491f6ce588baba58b8426fe15a4bc12de40) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Hugging Face candidate projector/drafter/context threading and drafter/fit UX across ACN, CLI, and Desktop:

  - Thread resolved vision projectors, active/preselected drafters, and selected context windows into native candidate targets for both `listDrafterCandidates` and `listContextRungs` (and `NotInstalled` added models) so Explore and CLI previews match post-install assessment.
  - Propagate `withheldReason: "DoesNotFit"` on drafter candidates through ACN, block blind selection of unfitting drafters with a clear warning in Desktop/client-common, show honest `"Doesn't fit · <method>"` verdicts in CLI drafter listings, and explain withheld compatible drafters on `magnitude models drafter <id> auto`.
  - Surface `tightFitContextTokens` hints in `modelVersionNotRunnableMessage`, show drafter withheld/pending status honestly in Desktop Your Models and Explore cards (fixing false `attached: true` fallback), and offer inline recovery actions (`Use <context>` / `Turn off drafter`) when a model does not fit.

- [`a455998`](https://github.com/magnitudedev/magnitude/commit/a455998484b179b787a3bdeb689606d789672455) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Use the target KV codec (`AffineK8V4`) for causal MTP drafter attention across state layout, program planning, and assessment; retain the streamed embedding fallback for chained MTP; cap `max_drafting_slots` on streamed banks for all drafting methods; and reject infeasible mandatory bank floors directly in `settle_bank` / `settle_bank_at` before `budget.room` can saturate to zero.

- [`f1b5712`](https://github.com/magnitudedev/magnitude/commit/f1b5712fd9d9dbaa7c19fef11adeb91d79bf792e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Pre-import drafter head weights during Phase B1b before elastic bank growth, compute `device_overhead_bytes()` directly from per-phase `PhasePeaks` without disjoint head+vision double-charge underflow, and return a clean `DoesNotFit` shortfall from `fit_bank_slots_at_paths` when priced path records exceed `ceiling_slots`.

- [`6dafce8`](https://github.com/magnitudedev/magnitude/commit/6dafce85500bec5912476a90ddebd0583cc92888) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix spurious residency Replacement reloads and failed load worker cleanup:

  - Exclude resolved `context_length` from `stable_auto_key` when `context_choice` is `ContextChoice::Auto` so Auto context refinements reuse the ready instance instead of triggering a spurious `Replacement` reload.
  - Prove failed load workers retired via `EngineWorker::retire_failed` before sampling live memory or retrying after mid-load `InsufficientMemory`.
  - Apply `hidden_serving_target` consistently when assessments are unavailable or `Unassessed` so user-pinned `ContextChoice::Fixed` is honored uniformly.

- [`9e0a666`](https://github.com/magnitudedev/magnitude/commit/9e0a666e4f874cbb6b27de135458a1abe709f6a8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Keep speculative drafters active under runtime memory pressure on elastic MoE models across 12–32 GB VRAM by shrinking elastic `CacheKind::Bank` slots above `floor`, stepping down optional multi-place prefill classes, and using transient `ParkReason::Prefill` before considering `ParkReason::RuntimeYield`, and prevent one-way permanent idle restore lockout when the expert bank grows into a pressure-yielded drafter's freed VRAM (`Whole` or `Partial`).

- [`11db82b`](https://github.com/magnitudedev/magnitude/commit/11db82b1a03957ea24603ea4c036beec71405c6a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix service drafter discovery, ranking, fixed-context fit messaging, and dense fallback recovery:

  - Guard `record_local_fit_failed` on `reach == Reach::Local` so transient `Reach::Hub` enrichment errors never contaminate local drafter fit state.
  - Remove the catalog/exact-catalog early return in drafter listing so local sibling drafters and explicit `other` drafter paths work uniformly for catalog models.
  - Tiebreak cached drafters in `in_choice_order` by `size_bytes` so smaller cached drafters (e.g. `EQ4`) rank ahead of larger ones (`BF16`).
  - Compute `tight_fit` context suggestions below `ContextChoice::Fixed` and clarify fixed-context `DoesNotFit` shortfall messages.
  - Keep mid-load `InsufficientMemory` recovery monotonically anchored on `ladder_root` with `preview_streamed_only(...).ok()` for dense models and prevent measured auto-drafter refreshes from re-attaching a drafter already shed by live preview.

- [`5fae8bf`](https://github.com/magnitudedev/magnitude/commit/5fae8bfd9dd7ce20a6516ed88f0bd5b2fbcc4bdb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Consume optional stray leading reasoning-closing tags (such as `</think>`, `[/THINK]`, `<ctrl2>`, `</mm:think>`, `<channel|>`, or template-specific end-of-thought tags) when `enable_thinking` is disabled across the native PEG parsers (`chat-auto-parser-generator`, `qwen3-coder`, `ergo`, `ministral3`, `lfm2`, `minicpm5`, `deepseek`, `gemma4`, `minimax-m3`, `kimi-k2`) so stray closing tags no longer leak into `content` or break tool/JSON-schema parsing, while preserving streaming monotonicity, leading whitespace on normal replies, mid-content literal mentions, and `enable_thinking: true` behavior.

- [`db9188f`](https://github.com/magnitudedev/magnitude/commit/db9188f588eefe0d03c1c7961f5d50a8878bc3be) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix three real executor regressions and align five stale post-overhaul test fixtures across streamed MoE, expert residency, assessment, and dense kernels:
  - Eliminate duplicate `Publish` timeline emission on CUDA `direct_tier` `GeneralRouted` unified decode (`operators/routed/graph.rs`).
  - Preserve the completed group's actual last step sequence (rather than `Step::MAX`) in `Begun::after` (`experts/watcher/steps.rs`) so `is_future_read` protection and `refill_cache` invalidation remain intact across step retirement, and preserve `Ahead::Interest` target steps on `HostOverflow` restores (`experts/watcher/prefetch.rs`).
  - Update stale post-overhaul fixtures and assertions in `native_target_graph` (`sinkhorn_graph_tests`), `experts::watcher::tests::front`, `assessment::executor_costs`, and `magnitude-kernels --test dense_general`.

## 0.3.52

### Patch Changes

- [`68d9490`](https://github.com/magnitudedev/magnitude/commit/68d94909c392a203aaa59143a6975faf61985d66) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support quantized Elastic `DFlash2` drafters, zero-VRAM progressive coarse draft readout, accelerated Elastic Trellis kernels across CUDA/Metal/Vulkan/CPU, Elastic quant UI/recommendation labels, and automatic local discovery of sibling-directory shared shards (`ngram/`) and parent-root vision projectors (`mmproj`).

- [`981173d`](https://github.com/magnitudedev/magnitude/commit/981173dcd2a89fc7d6c4723b0640b2632fb02bd1) Thanks [@anerli](https://github.com/anerli)! - Add native Magnitude Elastic (`EQ1`–`EQ6`, `EQ8`) quantization and fused `RHT256` input-basis rotation across CUDA, Metal, Vulkan, and CPU.

- [`68d9490`](https://github.com/magnitudedev/magnitude/commit/68d94909c392a203aaa59143a6975faf61985d66) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Unify Linux Automatic host-tier 8 GiB OS memory reserve, swap-enabled `oom_floor`, and PSI memory-pressure retreat without double-counting `--ram-reserve` ([#822](https://github.com/magnitudedev/magnitude/issues/822)).

- [`68d9490`](https://github.com/magnitudedev/magnitude/commit/68d94909c392a203aaa59143a6975faf61985d66) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Flush Metal command buffers after `Fill(L)`, harden `Placer::Bank` compact leases, and fix `served_windows` diagnostics on Apple Silicon ([#807](https://github.com/magnitudedev/magnitude/issues/807), [#847](https://github.com/magnitudedev/magnitude/issues/847)).

- [`68d9490`](https://github.com/magnitudedev/magnitude/commit/68d94909c392a203aaa59143a6975faf61985d66) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent PLD switch-cost poisoning and draft-cost inflation, isolate CPU tuning/serving from background assessments, and fix CPU `GatedDeltaNet` native-graph planning for Qwen3.5/3.6 MoE models.

- [`68d9490`](https://github.com/magnitudedev/magnitude/commit/68d94909c392a203aaa59143a6975faf61985d66) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add Vulkan `denorm_preserve_32` and `wide_accumulators` driver probes, eliminate Adreno dynamic `vec4`/`ldexp` hazards, add Intel ANV watchdog/k2 staging, and shrink AMD RADV/ANV/Adreno routed projection SPIR-V modules by 50x to eliminate multi-minute cold shader compile stalls ([#757](https://github.com/magnitudedev/magnitude/issues/757), [#749](https://github.com/magnitudedev/magnitude/issues/749), [#717](https://github.com/magnitudedev/magnitude/issues/717), [#688](https://github.com/magnitudedev/magnitude/issues/688), [#693](https://github.com/magnitudedev/magnitude/issues/693), [#724](https://github.com/magnitudedev/magnitude/issues/724), [#356](https://github.com/magnitudedev/magnitude/issues/356)).

- [`68d9490`](https://github.com/magnitudedev/magnitude/commit/68d94909c392a203aaa59143a6975faf61985d66) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows 11 `?:\pagefile.sys` memory parsing, partition WDDM multi-rank shared host aperture across GPUs, and preserve custom GPU selection in Settings ([#568](https://github.com/magnitudedev/magnitude/issues/568), [#714](https://github.com/magnitudedev/magnitude/issues/714), [#854](https://github.com/magnitudedev/magnitude/issues/854)).

## 0.3.51

### Patch Changes

- [#829](https://github.com/magnitudedev/magnitude/pull/829) [`96a5250`](https://github.com/magnitudedev/magnitude/commit/96a52509b98c3a6e2581ef6dc8a3d062c9b06d4c) Thanks [@devesh1011](https://github.com/devesh1011)! - Restore a custom Codex `model_provider` on disconnect instead of switching it to `openai` ([#827](https://github.com/magnitudedev/magnitude/issues/827))

- [#744](https://github.com/magnitudedev/magnitude/pull/744) [`ca52e19`](https://github.com/magnitudedev/magnitude/commit/ca52e1946b6f4f599a1c63fd58f62185fcb45c63) Thanks [@Creeper5261](https://github.com/Creeper5261)! - Fix tool calls failing when tool or parameter names collide with each other or with internal grammar rules.

- [#712](https://github.com/magnitudedev/magnitude/pull/712) [`62a3095`](https://github.com/magnitudedev/magnitude/commit/62a3095b8a418158ca28b67deaad9356cf843c2d) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Serve network access over HTTPS: `network.tls` in config.json names PEM certificate and key files, and the address set in `network.bind` serves HTTPS with them while loopback stays plain HTTP for this computer.

- [#806](https://github.com/magnitudedev/magnitude/pull/806) [`0b5ff30`](https://github.com/magnitudedev/magnitude/commit/0b5ff30ffbb0a1977ae4a4c184beb7846220d0c8) Thanks [@dante01yoon](https://github.com/dante01yoon)! - Wait up to 5 minutes for another pacman transaction to finish before installing or updating the Arch Linux package, instead of failing at once ([#776](https://github.com/magnitudedev/magnitude/issues/776)).

- [#831](https://github.com/magnitudedev/magnitude/pull/831) [`cb26861`](https://github.com/magnitudedev/magnitude/commit/cb268618aed2df8b520d28a095b30e753616b85c) Thanks [@prajyotdev530](https://github.com/prajyotdev530)! - Fix the Linux desktop app never reopening after an update when another process takes over its process id ([#779](https://github.com/magnitudedev/magnitude/issues/779))

- [#830](https://github.com/magnitudedev/magnitude/pull/830) [`ddc9f8e`](https://github.com/magnitudedev/magnitude/commit/ddc9f8e9c4ef3d58ad53b17e79d8c111b46190c8) Thanks [@prajyotdev530](https://github.com/prajyotdev530)! - Make the Linux installer retry a failed package list refresh and name it as the cause when dependencies cannot be installed ([#785](https://github.com/magnitudedev/magnitude/issues/785))

- [`11d7f85`](https://github.com/magnitudedev/magnitude/commit/11d7f856131f2127059361ef00d20b9be91783bf) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent premature mid-request MTP drafter yields by requiring confirmed multi-probe plain dominance instead of a single warm verify probe, preventing single-trial post-staleness acceptance collapse, and resetting yield backoff after sustained winning drafting ([#793](https://github.com/magnitudedev/magnitude/issues/793))

- [#826](https://github.com/magnitudedev/magnitude/pull/826) [`9c26a9a`](https://github.com/magnitudedev/magnitude/commit/9c26a9a886ffd4551a51ab07523361be650ad859) Thanks [@prajyotdev530](https://github.com/prajyotdev530)! - Fix the remote web app crashing, and its file editor failing to save, when opened over plain HTTP on a LAN or Tailscale address ([#821](https://github.com/magnitudedev/magnitude/issues/821))

- [`94aa766`](https://github.com/magnitudedev/magnitude/commit/94aa766b5fd38fd8f5bfb70b467f71aa55a27c22) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Front-load oversized target weights (such as large vocabulary output heads) ahead of sequential weight import so transient device upload buffers no longer stack on top of resident weights, letting models like Glimmer 1.5 30B IQ3_XXS fit at 32K–96K on 12 GB GPUs ([#828](https://github.com/magnitudedev/magnitude/issues/828))

- [`8aa90d0`](https://github.com/magnitudedev/magnitude/commit/8aa90d09690cda5e8622f55d4864100b6473f899) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Shrink AMD Vulkan Wave64 MoE shaders by pruning dead branches/GEMV paths and unifying routed expand, eliminate M=5..16 AMD LLPC ABI-spill/LDS/dynamic-vector/MergeReturn hazards causing nonfinite errors on RDNA1, and add slow/stalled Vulkan shader compile watchdog logging ([#832](https://github.com/magnitudedev/magnitude/issues/832), [#716](https://github.com/magnitudedev/magnitude/issues/716))

- [#753](https://github.com/magnitudedev/magnitude/pull/753) [`bccec66`](https://github.com/magnitudedev/magnitude/commit/bccec6667893ea95c2ffaa638ce570df3918b03f) Thanks [@NenadSteric](https://github.com/NenadSteric)! - Fix GLM-5.3-Flash failing to load on 3, 5, 6 or 7 CUDA GPUs by giving every GPU whole groups of four recurrent value heads.

- [#792](https://github.com/magnitudedev/magnitude/pull/792) [`8549a40`](https://github.com/magnitudedev/magnitude/commit/8549a40c3e5a3c3dc1845b6d2da4c24ab3232a73) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Load Gemma 4 26B-A4B GGUFs with NVFP4 experts, whose gate and up are stored as two stacks and whose per-expert output scale is folded into the down stack's scale

- [#760](https://github.com/magnitudedev/magnitude/pull/760) [`4ea66f4`](https://github.com/magnitudedev/magnitude/commit/4ea66f4e4e19aa1b030406b4f39b6fc48ab8ff3c) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Enforce `format` (`date`, `time`, `date-time`, `uuid`) and `pattern` of string arguments in Gemma 4 tool calls, as JSON tool formats already do.

- [#740](https://github.com/magnitudedev/magnitude/pull/740) [`e8b2d87`](https://github.com/magnitudedev/magnitude/commit/e8b2d876c5f70ce9ecf95ea8e801342f838f75b8) Thanks [@tuncaycelikkanat](https://github.com/tuncaycelikkanat)! - Report malformed Hugging Face model links as invalid model references in the CLI.

- [#833](https://github.com/magnitudedev/magnitude/pull/833) [`40785d0`](https://github.com/magnitudedev/magnitude/commit/40785d0a9be7242e4438247155556d78fb9202a4) Thanks [@devesh1011](https://github.com/devesh1011)! - Update the locked JavaScript dependencies that have published security advisories, including Electron 43.8.1.

## 0.3.50

### Patch Changes

- [`01ed5c0`](https://github.com/magnitudedev/magnitude/commit/01ed5c060c80f796a588273cb411df070a27450b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve Windows detection for Cline Desktop and OpenCode Desktop, including case-insensitive Windows environment lookups, `PATH` and override checks, and Uninstall Registry fallback ([#668](https://github.com/magnitudedev/magnitude/issues/668))

- [`01ed5c0`](https://github.com/magnitudedev/magnitude/commit/01ed5c060c80f796a588273cb411df070a27450b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent silent KV prefix-cache eviction on tight-VRAM streamed MoE models during sustained multi-turn decoding by decoupling partial-bank valuation from cumulative lifetime decode steps, protecting matched prefixes from self-eviction on resume, and eliminating double-counting of already-resident prefix slabs ([#704](https://github.com/magnitudedev/magnitude/issues/704))

- [`01ed5c0`](https://github.com/magnitudedev/magnitude/commit/01ed5c060c80f796a588273cb411df070a27450b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows installer and daemon lock `code 5` failures by avoiding unconditional `WRITE_DAC` requests on private state directories, upgrading legacy ACLs safely via `OpenFileById`, and surfacing specific error diagnostics instead of misleading tray prompts ([#801](https://github.com/magnitudedev/magnitude/issues/801))

- [`01ed5c0`](https://github.com/magnitudedev/magnitude/commit/01ed5c060c80f796a588273cb411df070a27450b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Close the Metal prefill stall watchdog blind spot, size multi-place Metal command buffers cleanly, reduce idle worker poll CPU spin, and bound worker status timeouts and macOS exiting/zombie (`?E`) worker recovery so stalled Metal sessions fail fast and recover cleanly ([#807](https://github.com/magnitudedev/magnitude/issues/807))

- [`01ed5c0`](https://github.com/magnitudedev/magnitude/commit/01ed5c060c80f796a588273cb411df070a27450b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix `no certified layout` assessment crashes on DeepSeek-V4.1-Flash across sparse-indexer context boundaries, label unassessed model versions accurately as "Not assessed" instead of "Doesn't fit", and allow `models pull --force` to fall back cleanly when automatic drafter selection fails ([#808](https://github.com/magnitudedev/magnitude/issues/808), [#727](https://github.com/magnitudedev/magnitude/issues/727))

- [`01ed5c0`](https://github.com/magnitudedev/magnitude/commit/01ed5c060c80f796a588273cb411df070a27450b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Metal load failure (`native graph port 19 is unbound`) on `Q8_0` fused Lightning Indexer models (such as NemoChonk Nano MXFP4_MOE) by binding indexer query/key packing bounds in `attention_project` and respecting Metal's 31-buffer slot limit ([#811](https://github.com/magnitudedev/magnitude/issues/811))

- [`8092f8a`](https://github.com/magnitudedev/magnitude/commit/8092f8a1f5356971d62b88c652769d4c80fbf2c4) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Allow dragging and dropping selected text into the chat composer without swallowing the drop event, and fall back to `clipboardData.items` when pasting clipboard images

- [`7f98448`](https://github.com/magnitudedev/magnitude/commit/7f984480c106209c931dda3147b29d2a6db31754) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Remove the leading UTF-8 BOM from Authenticode-signed `install.ps1` so both documented Windows PowerShell one-liners (`irm https://magnitude.dev/install.ps1 | iex` and `& ([scriptblock]::Create((irm https://magnitude.dev/install.ps1))) -Desktop`) parse and execute cleanly in Windows PowerShell 5.1 and PowerShell 7, enforce pure-ASCII no-BOM invariants on render and sync, and automatically upgrade legacy BOM-prefixed landing scripts on release sync.

- [`16802e3`](https://github.com/magnitudedev/magnitude/commit/16802e3a1d70edf5b569d7be5f5489c2bdf283b4) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Keep background expert promotions moving on partially resident MoE models: the bank's pool now leaves room for the promote headroom its replenish keeps free

## 0.3.49

### Patch Changes

- [`c7486e9`](https://github.com/magnitudedev/magnitude/commit/c7486e90c2acba3d1572acffc4f436f44b354a02) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add resizable workspace layout, Appearance settings, and expandable prompt editor ([#798](https://github.com/magnitudedev/magnitude/issues/798)):

  - Make the left conversation sidebar draggable (`200px`–`480px`) with keyboard arrow resizing, double-click to reset, and automatic persistence across restarts.
  - Add a dedicated **Settings → Appearance** tab (moving **Theme** out of General) with **Chat width** (`Standard`, `Wide`, `Full`) and a **Reset layout** action.
  - Auto-grow the chat composer as you type or paste up to `38vh` (`192px`–`380px`) and show a contextual expand button (`Cmd/Ctrl+Shift+E`, `Esc` to collapse) for a full-pane prompt editor that preserves transcript scroll position and works alongside the Files panel.

- [`639889f`](https://github.com/magnitudedev/magnitude/commit/639889f3c8e08232892169a88f89575700a16b4b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Metal 3 `attention_prefill_k8v4` `COISSUE=1, DIRECT=1` nonfinite prefill bug (Issue [#606](https://github.com/magnitudedev/magnitude/issues/606)):

  - Guard `prefill_coissue::products` (`inference/engine/kernels/kernels/metal/lib/attention/attention.h`) on masked steps so out-of-range KV slab rows outside `[first, next)` and zero-probability gap rows are never loaded or multiplied (`0.0h * NaN/Inf = NaN`), leaving the unmasked pipelined fast path untouched.
  - Guard all remaining Metal `attention_prefill*` value-accumulation paths against unseen tail/gap KV slab rows: `prefill_coissue::recompute` (`prefill_fragments::accumulate_masked`), `prefill_direct::windows` (`seen_mask`), and staged `prefill_windows` / `prefill_tensors` (`prefill_tile_seen`), plus explicit `-INFINITY` score guards before `fast::exp2`.
  - Add threadgroup-scope release/acquire fences (`metal::atomic_thread_fence` with `mem_threadgroup`, `memory_order_seq_cst`, `thread_scope_threadgroup`) in `prefill_coissue::publish` and `prefill_coissue::await` for cross-simdgroup visibility between score and product simdgroups (and between 512-column window sibling score simdgroups).
  - Floor `CHARGED` in `attention.seismic` and `prefill_window` (`metal/attention_prefill_k8v4.metal`) for `DIRECT`-eligible shapes at small `M` so `SPARE >= 256 + STATE` (`WINDOW >= 256`, `ROUND >= 256`) holds by construction for every `M >= 1` with zero underflow or division by zero.

- [`6272d7f`](https://github.com/magnitudedev/magnitude/commit/6272d7f2973a12216bcfede52283d25edc72389d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix unified-memory (`Placer::Bank`) live-record overwrite during prompt-group host-record leasing ([#606](https://github.com/magnitudedev/magnitude/issues/606)):

  - Introduce `LeaseBarrier` in `HostRecords::lease_records` (`Resolution::BeforeStamp`) so lent `Host::Kept` records still mapped to any live GPU step (earlier steps `< serving.group.first()` or live steps in/around `serving.group` during mid-group `claim_scratch` lease extensions) are unmapped from `serving.group.first()` onward and transitioned into `Host::Pending { ready_at }` rather than immediately entering `Host::Claimed` (preventing conveyor `pread`s or scratch converts from overwriting live bank bytes), while suppressing CPU `memcpy` relocation whenever live readers remain or `!may_evict`, and draining `Host::Pending` cleanly to `Host::Ready` / `Host::Claimed` once `Steps::frontier()` reaches `ready_at`.
  - Preserve the `compute_lease_records` compact-lease fixed-point bound by checking `mapped_hit` for `serving.group.first()`, suppressing non-lent victim eviction on partial leases, preferring already-leased / `Host::Ready` slots in compact scratch assignment, and restricting prompt-end seeding to `SeedMode::FreeOnly` when unleased `Host::Kept` residents remain inside `0..seeded_from`.

- [`c7486e9`](https://github.com/magnitudedev/magnitude/commit/c7486e90c2acba3d1572acffc4f436f44b354a02) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix remaining Qualcomm Adreno X2-90 Vulkan miscompilation and 1,024-thread workgroup hang bugs (Issue [#688](https://github.com/magnitudedev/magnitude/issues/688)):

  - Replace `vec4(unpack8(int(word)))` (`OpConvertSToF` on `i8vec4`) in `packets_detail_signed_bytes` (`inference/seismic/native-library/vulkan/packets.glsl`) unconditionally with pure 32-bit IEEE-754 mantissa unpacking (`uintBitsToFloat(...) - 8388736.0`), eliminating the last 8-bit signed-to-float conversion site in Vulkan shaders (used by `Q8_0` and `Q6_K` embeddings, readouts, and GEMM/GEMV projections), forbid 8-bit `OpConvertSToF` in `seal::contract` alongside 8-bit `OpConvertUToF`, and bump `SEAL_VERSION` to 18.
  - Cap effective `max_group_threads` to 512 on `QUALCOMM_PROPRIETARY` devices with fixed Wave64 or `maxComputeWorkgroupSubgroups <= 16` while keeping the Vulkan floor check against raw `maxComputeWorkGroupInvocations`, and parameterize/bound all remaining 1,024-thread Vulkan launches (`shape_rows_select` via `SELECT_WIDTH in [1024, 512]` with strided bitonic sort and `SEISMIC_SUBGROUPS`-bounded scans, `rows_topk`, `routed_scratch_request`, `per_layer_inputs`, and the `register_file` probe) so no default or tuned Vulkan kernel launches > 512 threads on Adreno X2-90.

- [`c7486e9`](https://github.com/magnitudedev/magnitude/commit/c7486e90c2acba3d1572acffc4f436f44b354a02) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix pressure-yielded adaptive drafters never restoring on partial expert banks ([#789](https://github.com/magnitudedev/magnitude/issues/789)):

  - Track `yielded_bank_slots` and `restore_bank_reclaim_bytes` in `RuntimeDrafterYield` and credit elastic partial-bank growth above `yielded_bank_slots` (capped to live `CacheKind::Bank` and drafter footprint, and `0` when the bank unlocked `Whole` residency) inside `drafter_fits_without_pressure()` so idle re-probe windows reopen cleanly once non-bank pressure clears.
  - Reclaim up to `restore_bank_reclaim_bytes` from `Spare` / `Table` / `Bank` before `claim_growth` inside `try_bind_component(ReservationLane::Head)` (across both parked and unloaded runtime-yield restores) so restoring the drafter shrinks back elastic bank growth without evicting warm `IdleClass` (`GraphSlots`) or `Prefix` caches and without immediately re-tripping `reclaim_over_bank_ceiling`.

- [`24df779`](https://github.com/magnitudedev/magnitude/commit/24df77940e4da30485327dedf4b60f7e68ae9899) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix partial-bank `MTP-front` runtime drafter yield (`Trigger A`) prematurely killing speculative drafting mid-request (Issue [#793](https://github.com/magnitudedev/magnitude/issues/793)):

  - Add single-owner `Estimate::bank_growth_room_after_release` / `Estimate::hold_room_after_release` so `ExecutorDomain::bank_slots_after_drafter_yield()` accounts for bound committed drafter releases under real budget, cap, and `!admits_growth()` laws instead of hallucinating `freed_bytes.max(room_with_yield)` slots when the store is over ceiling or growth is gated.
  - Gate `Whole`-cliff `GraphSlots`/`Prefix` coalition room in `bank_slots_after_drafter_yield()` so non-yielding caches are never credited mid-request and caches that already unlock `Whole` without the drafter are never attributed to a small MoE MTP head.
  - Require at least one confirmed slow `TwoRowPricing` `plain_reprobe` (`plain_reprobe_interval > PLAIN_REPROBE_INTERVAL`) before mid-request Trigger A can irreversibly unload the drafter during an active stream, while preserving idle-boundary Trigger A yield at `plain_streak == 32`.

- [`c7486e9`](https://github.com/magnitudedev/magnitude/commit/c7486e90c2acba3d1572acffc4f436f44b354a02) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix remaining macOS Metal `?E` GPU wedge and shutdown race on Quit:

  - Ignore process-group `SIGTERM`/`SIGINT` in serving inference workers (`Duty::Serving`) so ACN's group `SIGTERM` reaches the parent service and triggers graceful IPC `Shutdown` instead of killing active Metal/GPU workers mid-execution.
  - Quiesce active Metal command queues before `libc::_exit` (`magnitude_executor::abort_for_process_exit` + `seismic::quiesce_for_process_exit` in `end_at_once`): stop live expert-streaming watchers and mark active/requested in-kernel exchange lanes `SLOT_FAILED` so already-committed streamed-MoE prefill command buffers skip remaining layers immediately, close every live `HoldQueue` (discarding uncommitted future command buffers behind host gates), and drain every live `MTLCommandQueue` under an exclusive queue lock so no Metal command buffer is still executing on AGX when the process terminates.
  - Align the graceful drain and shutdown timeout cascade (`DRAIN_TIMEOUT` 2s < `GRACEFUL_EXIT` 8s < `RUNTIME_SHUTDOWN_TIMEOUT` 12s < ACN `gracefulShutdownTimeout` 15s < ACN shutdown step 18s) so normal decode drains in <50 ms and heavy multi-second Metal prefill cuts cleanly at ~2.2 s without premature `SIGKILL` or AGX wedges.
  - Signal `measurement_shutdown_tx` before retiring resident workers in `StoreRuntime::shutdown_compute()` and bias `measurement::run()` selects toward shutdown so worker retirement never wakes a blocking `read_stored()` scan or spawns a new measurement worker during shutdown.
  - Abort in-flight management HTTP handlers (including `POST /api/v1/instances` during model load) with HTTP `503` (`server_shutting_down`) as soon as graceful shutdown fires so `axum::serve` exits immediately instead of deadlocking `runtime.shutdown()` mid-load.

- [`c7486e9`](https://github.com/magnitudedev/magnitude/commit/c7486e90c2acba3d1572acffc4f436f44b354a02) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix shutdown hang and GPU teardown on Quit, and polish chat UX:

  - Cancel active in-app agent turns before ACN shutdown drain so quitting during a model load or generation no longer hangs for 30 seconds.
  - Gracefully unload and reap inference workers on service shutdown instead of force-killing active Metal/GPU workers mid-execution.
  - Show "Stopping Magnitude…" instead of "Starting Magnitude…" while the desktop app is shutting down.
  - Collapse single-action activity groups (a lone thought or tool call) to one disclosure level in chat.
  - Add a native right-click context menu (Cut, Copy, Paste including images, Select All, spelling suggestions, Copy Link) in the desktop app.

- [`c7486e9`](https://github.com/magnitudedev/magnitude/commit/c7486e90c2acba3d1572acffc4f436f44b354a02) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Allow Windows update-directory recovery (`magnitude_recover_update_directory`) to retire legacy inherited `updates/` directories containing `outcome.json` or `unattended-hold.json` (and legacy elevated `BUILTIN\Administrators`-owned inherited caches with trusted `{user, SYSTEM, Administrators}` ACLs) while keeping strict user-owned protected-ACL validation intact for active private directories.

## 0.3.48

### Patch Changes

- [`1e80358`](https://github.com/magnitudedev/magnitude/commit/1e80358384344da162ed0f9f65faf1188a1e1f98) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan `compute_numerics` probe and single-view shader compilation failures (`VK_ERROR_UNKNOWN`) on Qualcomm Adreno X2-90 GPUs (Issue [#688](https://github.com/magnitudedev/magnitude/issues/688)):

  - Replace `GL_EXT_shared_memory_block` interface blocks in `compute_numerics_repack.glsl` and `compute_numerics_gemv.glsl` with plain spec-constant-sized `shared uint shared_u32[PROBE_SHARED_U32]` arrays (zero `WorkgroupMemoryExplicitLayoutKHR` / `Workgroup` `OpTypeStruct` blocks, which Adreno X2-90 QGLC rejects), remove unused subgroup built-ins (`GroupNonUniform` / `REQUIRE_FULL_SUBGROUPS`) and signed `int8_t` BDA loads from `compute_numerics_repack.glsl`, and bump `seismic_vulkan::probe::REVISION` to 10 so cached revision-9 probe failures re-run cleanly on upgrade.
  - In `seismic-vulkan` formation (`clean` / `shipped`), remove unused interface variables before dead-variable elimination, lower 0- and 1-block 32-bit `Workgroup` shaders (e.g. `repack_weight`, `gated_delta_step`, `dense_expand_stage`, `sample_rows`, `shape_rows`) to plain `Workgroup` arrays without `WorkgroupMemoryExplicitLayoutKHR` or `Aliased`, prune unreferenced dead SPIR-V types (including dead `OpTypeFunction` declarations left by `EliminateDeadFunctions`), forbid signed `int8_t` `PhysicalStorageBuffer` loads/stores in `seal::contract`, and bump `SEAL_VERSION` to 17.

- [`fc8ee15`](https://github.com/magnitudedev/magnitude/commit/fc8ee155e9e0d845ab51a07cd3af6b923d27ef41) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate remaining Windows AMDVLK / LLPC Vulkan compute shader compiler hazards across all 25 Qwen3.6/Qwen4 MoE, projection, routing, recurrent (DeltaNet), attention, speculative-drafting, and normalization kernel families ([#716](https://github.com/magnitudedev/magnitude/issues/716)):

  - Unify non-matrix Vulkan shared memory onto a single `Workgroup` block per entry point (eliminating all 59 multi-block `WorkgroupMemoryExplicitLayoutKHR` aliasing entries).
  - Replace dynamic `Function`-class array indexing under `inline_calls = false` with zero-array register structs across projection (`M > 1` verify/prefill), routed selection, DeltaNet chunk/step, attention, draft, and norm shaders (2,319 → 0 dynamic `OpAccessChain` hazards).
  - Inline barrier- and subgroup-bearing helpers into compute entry points (including `packets_stage_tables()` for `IQ4_XS`/`IQ2_XS`/`IQ4_NL` staged-table quantizations) while keeping pure arithmetic leaf functions out-of-line so SPIR-V word counts stay compact without `[#469](https://github.com/magnitudedev/magnitude/issues/469)`/`[#473](https://github.com/magnitudedev/magnitude/issues/473)` compile-time bloat (487 → 0 helper barriers, 397 → 0 helper subgroup ops), and unify codebook staging and non-matrix GEMM shared memory onto the single `seismic_shared_u32` `Workgroup` block.
  - Expand offline SPIR-V hazard verification (`vulkan_streaming_formation`) to audit all functions (entry and helper) with strict SPIR-V size guards across `AMD_RDNA1_LLPC`, `W32_RDNA3_LLPC`, `RADV_RENOIR_WAVE64`, and `FLOOR_NO_MR` for `Q4_K`, `NVFP4`, `IQ4_XS`, `IQ2_XS`, and `MXFP8` weights.
  - Suppress `Demand::FEATURES` and `publishes_behind()` on runtime-yielded DFlash PLD verification rounds so yielded DFlash requests do not run tapped target graphs or `draft_fusion` readout only to discard their features.

- [`c950afc`](https://github.com/magnitudedev/magnitude/commit/c950afc21dc6b6c9517a4d31cb8aca2337a9be12) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Disqualify Vulkan GPUs that fail mandatory floor probes (`compute_numerics`, `logical_subgroup_ops`) during discovery and live first-boot probing, reporting them as `Unavailable` with their exact diagnostic reason and automatically falling back to a healthy peer GPU or host CPU instead of leaving the broken GPU active and failing every model load with `device_unavailable` (`[#717](https://github.com/magnitudedev/magnitude/issues/717)`, `[#749](https://github.com/magnitudedev/magnitude/issues/749)`, `[#757](https://github.com/magnitudedev/magnitude/issues/757)`).

- [`b9deca0`](https://github.com/magnitudedev/magnitude/commit/b9deca050bf52662bb06bf9b9a33b1f4b4b8ea22) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Serialize guarded file writes, moves, and removals per canonical path in the ACN file system manager so simultaneous saves from the same base version cannot silently overwrite each other instead of returning `FileChangedOnDisk`.

- [`74856e7`](https://github.com/magnitudedev/magnitude/commit/74856e74aa70a955f9afcc7c9fb585039c9fd4dc) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Allow editing queued chat messages that survive a service restart while the conversation is idle, and only show the "Send now" steering button when a turn is running.

- [`be9d112`](https://github.com/magnitudedev/magnitude/commit/be9d1127e32ba1cc14f1977eb8fdf9f56d1f11d3) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Detect Oh My Pi standalone release binaries on `PATH` (such as `omp-windows-x64.exe`, `omp-windows-arm64.exe`, `omp-darwin-*`, and `omp-linux-*`) as well as official installer locations (`$PI_INSTALL_DIR`, `%LOCALAPPDATA%\omp\omp.exe`, and `~/.local/bin/omp`), and update the Oh My Pi installation link and docs ([#774](https://github.com/magnitudedev/magnitude/issues/774)).

- [#734](https://github.com/magnitudedev/magnitude/pull/734) [`cb0a48a`](https://github.com/magnitudedev/magnitude/commit/cb0a48a5e6de6104e59bbfeb61090ffb3e94c6c4) Thanks [@HEOJUNFO](https://github.com/HEOJUNFO)! - Fix chat templates that trim message text keeping Unicode whitespace at its edges: a message that opens with an ideographic space (U+3000) or ends with a no-break space (U+00A0) reached the model with it, where the model's own template removes it.

- [`126a6bc`](https://github.com/magnitudedev/magnitude/commit/126a6bcbcdb9e791d917b56202602d07d7006bd6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows installer and auto-updater failure modes across [#580](https://github.com/magnitudedev/magnitude/issues/580), [#662](https://github.com/magnitudedev/magnitude/issues/662), and [#775](https://github.com/magnitudedev/magnitude/issues/775):
  - **Prevent model storage inside the installation folder ([#580](https://github.com/magnitudedev/magnitude/issues/580)):** Reject selecting a `modelsDirectory` equal to or nested inside the Magnitude installation folder in `setModelStorage`, and surface an actionable warning in Settings if an existing `config.json` already points inside it.
  - **Recover cleanly from stale registrations and dangling shortcuts ([#662](https://github.com/magnitudedev/magnitude/issues/662)):** Add `ResolveRegisteredInstallLocation` and `RetireStaleRegistration` in `MagnitudeInstallGuard.dll` so an uninstall registry entry whose target folder is missing or empty (with no interrupted `stage\previous` awaiting recovery) cleanly falls back to a fresh install instead of trapping users in `ValidateOwnedInstallation` (code 2). Update `RequireUnusedRegistration` to clean up dangling `Magnitude.lnk` shortcuts whose target executable no longer exists while preserving live shortcuts and recording exact conflict details.
  - **Prevent directory CWD locks, fix uninstall code 32, clean up orphaned subprocesses, and report locking processes ([#775](https://github.com/magnitudedev/magnitude/issues/775)):** Move `process.cwd()` out of `$INSTDIR` on Windows startup in Desktop (`main.ts`), ACN (`binary.ts`), `openPath`, and `relaunchWindowsAfterUpdate` so detached child processes never inherit a non-deletable handle to `$INSTDIR`. Update `AcquireRemovalExecutable` to open `removalDirectory` without `DELETE` (deferring optional empty-root removal to verified-ID reopen in `RemoveRemovalExecutable`) and retry transient locks on `Uninstall Magnitude.exe` and `RemovePayload`. Terminate only verified dead-parent orphaned processes running from `$INSTDIR` after `HoldOwnership` succeeds, and surface exact installer failure details (including offending paths and locking process names/PIDs via `GetLastInstallDetail` and `update.log`) in NSIS dialogs and in-app update errors.

## 0.3.47

### Patch Changes

- [`7595c88`](https://github.com/magnitudedev/magnitude/commit/7595c883ffb5f60a04d3ad20862dc5470bf6fce0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Scope each chat session to a working folder:

  - Pick a working folder inline in the empty chat prompt (`What would you like to work on in <folder>?`) from recent folders, Home, or the native/in-app folder chooser; persist the immutable folder in session metadata (`meta.config.cwd`, defaulting legacy sessions to Home).
  - Ground relative paths and default searches for agent tools (`read`, `write`, `edit`, `glob`, `grep`, `shell`), `@` file mentions (including recent-mention scoping), and the right-hand Files panel in the session's working folder while keeping explicit `~/...` and absolute paths outside it accessible.
  - Group recent chats by folder in the left sidebar with collapsible folder headers and per-folder `+` triggers to start a new chat in that folder.

- [`6adfe88`](https://github.com/magnitudedev/magnitude/commit/6adfe88b8a984fc73502d7034eda122a0199900b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Detect Hermes Desktop v1.0.8 installations across macOS (`Hermes Agent.app` / `Hermes.app`), Windows (MSIX `WindowsApps` App Execution Aliases and unpacked installs), and Linux (unpacked AppImage payloads and `~/.local/bin`), including Windows MSIX reparse-point executable checks and legacy Windows `~/.hermes` config path fallback ([#762](https://github.com/magnitudedev/magnitude/issues/762)).

- [`6a50843`](https://github.com/magnitudedev/magnitude/commit/6a50843c61720b7484e6a017c6377a682a0ec446) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent unexpected macOS folder permission prompts when opening Chat or searching from the home folder:

  - Defer `@` file-mention searches until `@` is actually typed in the Chat composer instead of scanning the home folder on mount.
  - Keep empty `@` mentions at depth 1 and skip descending into `Desktop`, `Documents`, `Downloads`, and system/media folders (`Library`, `AppData`, `Applications`, `Movies`, `Music`, `Pictures`, `Public`) during implicit home-wide `@` and File Tree searches, while still matching their top-level folder names and rooting searches inside a folder when explicitly prefixed (e.g. `@Downloads/...`) or drilled into via `Tab`.
  - Prune top-level home system and media folders before opening them during home-wide agent `glob` and `grep` searches while preserving explicit searches inside those folders.

## 0.3.46

### Patch Changes

- [`f1e2e34`](https://github.com/magnitudedev/magnitude/commit/f1e2e34d6b787a987f70d9107f4035705c4cb301) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Introduce the built-in Magnitude Agent in Chat alongside a refreshed Desktop & Web workspace experience:

  - **Always-on Agent in Chat (`feat/agent-v1`):** Run multi-step local tasks directly inside Magnitude Chat with 7 built-in tools (`read`, `write`, `edit`, `glob`, `grep` via embedded `ripgrep`, `shell` with live streaming output and process-tree cancellation across macOS, Linux, and Windows, and `skill`), inline step activity, tucked command output, inline edit diffs, and clickable file/attachment chips.
  - **Native Document & Office Reading:** Read and inspect `.pdf`, `.docx`/`.docm`, `.pptx`/`.pptm`, `.xlsx`/`.xlsm`, CSV, Markdown, images, and code directly in agent turns and in the workspace previewer.
  - **Per-Chat Permissions & Defaults:** Switch any chat between **Full access** and **Read only** (blocking `write`, `edit`, and `shell` at dispatch while preserving KV cache and reasoning prefixes on mid-chat changes) and configure default permissions for new chats in Settings → Chat.
  - **Skills System (`$skill`):** Discover and manage skills from `~/.agents/skills`, `~/.claude/skills`, and custom user folders with per-skill `Automatic`, `Manual`, and `Off` modes, `$skill` composer autocomplete, and one-click editing in the Files panel.
  - **Per-Session SQLite Storage, Queued Steering & Logical Compaction:** Persist chats and blobs per session in SQLite (WAL mode with crash recovery), queue follow-up messages with **Send now** steering or **Edit/Withdraw**, stop active turns cleanly, remember each chat's model and thinking level, and automatically compact long conversations near the context limit.
  - **Sliding Right-Hand Files Panel:** Browse folders, open multiple files in a single tab strip, edit code inline with `@pierre/diffs` syntax highlighting and external-edit conflict detection, preview Markdown, CSV tables, PDFs, Office documents, and images, and refresh previews automatically after saves or external edits.
  - **Refreshed Sidebar, Onboarding, Settings & Desktop Polish:** Search recent chats in place, track working and unread replies in the sidebar, view rounded prefill and decode speeds and aligned timestamps on replies, route cleanly from onboarding into Chat (when a model is ready) or Explore, manage per-model defaults with clearer autosave and validation, refresh the Connections page and Thinking Machines logo, refine the macOS Dock icon and window chrome, and keep native folder pickers working after blocked navigations.

- [`7a528c3`](https://github.com/magnitudedev/magnitude/commit/7a528c38a6a1c0ac18e2b60faa97730ec6d2a823) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix discrete Vulkan expert-bank and host-tier cache-coherency races that caused intermittent `nonfinite sampling distribution` errors during streamed MoE inference under bank reclaims and slot recycling ([#716](https://github.com/magnitudedev/magnitude/issues/716)):

  - Extend the `boundary_parked()` cache-coherency guard to discrete Vulkan VRAM promotions (`Unresolved::from`, `BankRecords::map_strict`, `LandingMap::Bank::map_covering`) and `HostTier` landings (`LandingMap::Tier` bound to `Steps` with `SeqCst` write-combining drain and deferred publication until earlier in-flight compute batches end), ensuring already-submitted Vulkan batches never resolve freshly recycled expert slots before a submission-boundary cache-invalidation barrier while preserving live scratch prompt-group planned hits.
  - Acquire `hold_traffic()` and `wait_traffic_quiet()` before the first `return_freed_sync` during `SyncReclaim` so `Slots::adopt` never runs concurrently with active background traffic.
  - Run `SlabStore::point_many` before mutating pool granule holders, slabs, and generation in `permute_slots_with_stop` so any error leaves pool state untouched.
  - Add an explicit trailing `TRANSFER_WRITE -> ALL_COMMANDS | HOST` pipeline barrier in Vulkan `Inner::zero` before signaling its completion fence.

- [`0bb2ae4`](https://github.com/magnitudedev/magnitude/commit/0bb2ae47cfe2a59bd890aeafe820d7ee0ce0e06c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan `compute_numerics` probe false failures on AMD Polaris/Renoir Wave64 (`[#757](https://github.com/magnitudedev/magnitude/issues/757)`) by aligning both probe stages strictly with Seismic's hardened single-block shared-memory and explicit byte-address BDA kernel contract (bumping `probe::REVISION` to 9), persisting exact compile/mismatch diagnostics on floor-probe failures, and marking floor-disqualified GPUs `Unavailable` in stored measurements so multi-GPU tuning never deadlocks on a failed peer GPU.

- [`780b37c`](https://github.com/magnitudedev/magnitude/commit/780b37ccd4c828bc795fc141b1db90d615428d98) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows Desktop silent auto-update failure handling, transient-lock retries, and diagnostics ([#580](https://github.com/magnitudedev/magnitude/issues/580)):
  - Retry transient NTFS sharing/lock errors across `MagnitudeInstallGuard.dll` inventory validation (`read_inventory`, `inspect_inventory_directory`, `open_installation_directory`), parent/stage opens, and CLI launcher staging, and allow `FILE_SHARE_DELETE` on read-only inventory/entry opens so antivirus scanners and retiring Electron child processes do not abort updates during pre-flight verification.
  - Record exact installer and handoff diagnostics (timestamp, version, `$INSTDIR`, failing step, Win32 error code, and offending entry/detail) to `~/.magnitude/logs/update.log` via a new `LogInstallEvent` DLL export and structured handoff logging, and preserve distinct NSIS exit codes (`5`, `13`, `32`, `50`, `80`, `112`) mapped to actionable error messages.
  - Surface actionable `InstallationFailed` error messages and version numbers in Settings -> About instead of hiding them behind generic retry copy.
  - Automatically check for and download a newer channel release when retrying a previously failed channel update (`prepareInstall` in Desktop and foreground CLI maintenance) so users are not trapped retrying a stale broken installer after a fix ships.

## 0.3.45

### Patch Changes

- [`483b6c0`](https://github.com/magnitudedev/magnitude/commit/483b6c0b3376584e6170769fc6e77552ee16ef52) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate lock contention and multi-thread certification thundering herds across Seismic's scalar recipe, registry, and graph-planning caches (GitHub [#723](https://github.com/magnitudedev/magnitude/issues/723)):

  - Replace the global `Mutex<HashMap<RecipeKey, Arc<ReferenceRecipe>>>` in `seismic_lang::reference_math` with a thread-local L1 cache backed by a per-key `OnceLock` singleflight L2 returning `&'static ReferenceRecipe` (eliminating cross-core mutex contention and `Arc` refcount cache-line bouncing), replace heap-allocated `Vec<DType>` recipe keys with a zero-alloc fixed `[DType; 3]` key, eliminate duplicate `scalar_recipe` lookups during `ExprArena::scalar_integer` interning, and memoize visited DAG nodes in `xfer::transfer`.
  - Add per-key `OnceLock` singleflight to `Module::entry_contract` and `ModuleSlot::module_from_bundle` so concurrent certification threads share one bundle decode and one entry monomorphization instead of repeating cold work in lockstep while preserving exact `PlanningSession` weak-module reclamation.
  - Key `PlanningCaches::checked_entries` by `(BackendName, TypeId::of::<E>(), ...)` with per-`NativeGraphMetadata` L1 caches and generation-stamped lock-free module pinning, remove the shared `Mutex<HashMap<...>>` from `CompiledEntryShapes` (along with `RETAINED_ENTRY_SHAPES`), and convert `registry::decode_recipe`, `Element::integer_codes`, and `GridCodes::point_values` to lock-free `OnceLock<Vec<...>>` tables.

- [`40dd71b`](https://github.com/magnitudedev/magnitude/commit/40dd71bc97cf3db29bf28491e1d3fda629b5107b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan `logical_subgroup_ops` probe failure on Intel Arc Battlemage (B580, driver 32.0.101.9261) caused by an IGC codegen bug on `0xdead0000u | SEISMIC_LANE` in the out-of-bounds `subgroupShuffleDown` ternary fallback ([#747](https://github.com/magnitudedev/magnitude/issues/747)):

  - Replace the ternary `0xdead0000u | SEISMIC_LANE` fallback in `logical_subgroup_ops.glsl` with an explicit `if (SEISMIC_LANE + 5u < 32u)` guard over a plain 32-bit buffer-derived sentinel (`in_u32 + 10000u`), preserving full `subgroupShuffleDown` in-bounds verification and Wave32/Wave64 edge-lane isolation without triggering Intel IGC's 16-bit `gl_SubgroupInvocationID` bitwise-OR miscompile.
  - Bump `seismic_vulkan::probe::REVISION` from 7 to 8 so cached revision-7 probe failures from `0.3.44` are invalidated and re-probed automatically on upgrade.

- [`b76261e`](https://github.com/magnitudedev/magnitude/commit/b76261e98be3065b374c2971ce9bcee8b0d1697b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Harden Vulkan extension and floor-compute probing and fix Wave64 `!maximal_reconvergence` attention staging ([#749](https://github.com/magnitudedev/magnitude/issues/749)):

  - Fix `vulkan/lib/attention/prefill.glsl` (`prefill_stage_positions`): remove an illegal `continue;` inside `seismic_strided` and add `seismic_rejoin()` after the lane-varying span walk before fresh-key subgroup operations so `attention_decode` and `attention_decode_k8v4` (`MATRIX = 1`) form cleanly without `VK_KHR_shader_maximal_reconvergence`.
  - Gate `VK_KHR_shader_fma` (`fma_32` / `OpFmaKHR`) and `VK_KHR_shader_maximal_reconvergence` (`MaximallyReconvergesKHR`) behind runtime correctness probes (`shader_fma_32` and `maximal_reconvergence`) so drivers that advertise but miscompile either extension automatically degrade to GLSL `fma` and uniform-round `seismic_strided` + `barrier()` fallbacks.
  - Add a floor-gating end-to-end `compute_numerics` Vulkan probe (bumping `probe::REVISION` to 8) covering `#pragma use_vulkan_memory_model`, 8/16/128-bit BDA loads/stores, aliased `GL_EXT_shared_memory_block` views, software FP16/BF16, GGUF `Q4_0` block repack, RMSNorm, helper inlining, and Wave32/Wave64 subgroup GEMV reductions so GPUs/drivers that silently miscompute core floor shaders are refused cleanly during device probing instead of streaming gibberish output.

- [`cfa0008`](https://github.com/magnitudedev/magnitude/commit/cfa0008d71eb4792b6068a8293fbb862eab7ef46) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Metal coherency, staging overflow, prefill boundary, and bank-relocation bugs behind intermittent nonfinite sampling distributions ([#606](https://github.com/magnitudedev/magnitude/issues/606)):

  - Preserve `volatile coherent(system)` (`slab::space<true>`) across Metal streamed weight landing (`metal/lib/streaming/land.h`, `window.h`, `<seismic/repack.h>`, `element::system_out_over_scratch` in `<seismic/coherent.h>`) instead of stripping coherency before `LANDING_DONE`, execute per-thread `streaming_acquire_fence()` after `streaming_barrier()` in `streaming/land.hpp` whenever newly arrived entries become visible, and skip CPU-`memcpy` bank relocation in `Scratch::lease()` on all `Placer::Bank` backends (including Metal `Parking::InKernels`) while earlier steps remain live.
  - Stage `bf16_exact` weights (including MXFP4 with E8M0 scale >= 143, values > 65504) using `gemm_b_element` (`bfloat`) instead of hardcoded `half` in Metal `gemm_tall_*` (both Metal 3 and Metal 4 paths) and `gemm_row_run` (`metal/lib/projection/projection.h`).
  - Guard `prefill_direct::windows` (`metal/lib/attention/attention.h`) on Metal 4 (`PREFILL_DIRECT == 1`) so partial KV slab boundary tiles only accumulate valid `[valid_lo, valid_hi)` value rows (preventing unwritten/recycled KV slab tail rows from injecting `0.0 * NaN/Inf = NaN`), and restrict `statistics` stores to a single lane per row on window 0 (`(lane & 9u) == 0u && window == 0u`).
  - Qualify `bounds` with `coherent(device)` and replace relaxed `atomic_load_explicit` / `atomic_store_explicit` with coherent L2/SLC RMWs in `readout_top_rows.metal`, add `put4` / `put8` to `element::CoherentOut<E>`, publish and read `normalized_cells` through `element::coherent_device` in `routed_route_streamed.metal`, and qualify `arrivals` as `arrive::coherent_device<atomic_uint>` across all Metal `arrive::last` kernels.
  - Stage `simdgroup_matrix` output fragments through existing threadgroup scratch via `simdgroup_store` + coalesced row-by-row publishes (zero extra `shared_bytes`) in Metal `prefill_fragments::store`, `attention_rel_bias.metal`, `lib/vision/vision.h`, `delta_product_chunk.metal`, and `lib/recurrent/chunk.h`.

- [`b91af69`](https://github.com/magnitudedev/magnitude/commit/b91af6965339a40b790c2d950b25fc8f86336e10) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Yield runtime-yieldable optional drafters (such as auto-bound DFlash2 / adaptive MTP) under device memory pressure before detaching warm prompt-group `IdleClass` (`CacheKind::GraphSlots`) buffers or evicting retained KV prefix cache (`CacheKind::Prefix`), while preserving explicitly user-pinned fixed draft budgets (`DraftWidths::Fixed`) and gating idle re-probe on headroom so tight VRAM caps avoid oscillation.

## 0.3.44

### Patch Changes

- [`7a76e3f`](https://github.com/magnitudedev/magnitude/commit/7a76e3fd5454d8ea882c0813e479f2b4810f4546) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve cold-cache Explore, Search, and Magnitude Picks responsiveness:

  - Add a 4-tier priority `AssessmentScheduler` (`Interactive`, `CatalogFrontier`, `BackgroundCatalog`, `IdleDrip`) with a reserved interactive fast-lane slot and concurrency-1 idle drip that yields to higher-priority work.
  - Prioritize catalog assessment, drafter fitting, and incremental post-measurement refinish in descending intelligence (ECI) order with top global and top-3 US ladders in the frontier, unlocking Magnitude Picks as soon as the contiguous settled top-ECI frontier (`picksComplete`) settles and displaying real `measured / rungs` ranking progress in the benchmark status view.
  - Partition Hugging Face browse tabs (`Popular`, `Uncensored`, `Finetunes`) fit-first with oversized models under a quiet `Needs more memory` divider, defer ambient `Popular` loading until `picksComplete` settles so `CatalogFrontier` is never starved on cold caches while keeping explicit Search and tab switches immediate, gently idle-warm the top 5 Popular repositories with shared foreground/background cache entries, and stabilize the Popular header and sort/filter controls across tab switches with zero horizontal or vertical layout shift.

- [`d02aeed`](https://github.com/magnitudedev/magnitude/commit/d02aeed9d59f728c7ea10fe10ae6979c90498d27) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan `AMD_PROPRIETARY` LLPC nonfinite/qualification hazards across MoE decode/sited, MTP draft, sampling, and norm kernels ([#716](https://github.com/magnitudedev/magnitude/issues/716)) and harden Vulkan cross-queue/WC visibility and Wave64 logical-subgroup probing ([#716](https://github.com/magnitudedev/magnitude/issues/716), [#717](https://github.com/magnitudedev/magnitude/issues/717)):

  - Eliminate remaining Windows AMD LLPC miscompilation hazards (`inline_calls = false`) in `vulkan/routed_output.comp`, `vulkan/lib/routed/output.glsl`, `vulkan/lib/routed/down.glsl`, `vulkan/lib/routed/down_sum.glsl`, `vulkan/lib/routed/gate_up.glsl`, `vulkan/lib/routed/up.glsl`, `vulkan/lib/routed/sited.glsl`, `vulkan/routed_expand.comp`, `vulkan/draft_rows.comp`, `vulkan/sample_rows.comp`, and all remaining `reduce_group_sum` / `reduce_group_max` norm/residual shaders (eliminating non-inlined barrier/subgroup helpers, dynamic `Function`-array `totals[...]` `OpAccessChain` indexing, and multi-block `WorkgroupMemoryExplicitLayoutKHR` aliasing in `draft_rows` and `ROUTED_OUTPUT_ARRIVE_LAST`).
  - Add `streaming_system_fence()` before `streaming_site_publish()` in `vulkan/routed_land.comp`, widen `DirectBatch::end_command` and `TransferQueue::copy_after` barriers for cross-queue D2H write-back visibility during synchronous expert-bank reclaim, and drain write-combining buffers after mapped block zeroing and direct upload writes (`Device::allocate_block_kinds`, `TensorInner::write_with`).
  - Extend the Vulkan `logical_subgroup_ops` probe (bumping `probe::REVISION` to 7) to also verify `subgroupShuffleUp` exclusive scans, `subgroupShuffleDown`, cross-half `+/-Inf` min/max isolation, divergent-half `subgroupAny` steering with butterfly reductions, and `subgroupBroadcastFirst` on 32- and 64-lane subgroups ([#717](https://github.com/magnitudedev/magnitude/issues/717)).

- [`ed536b0`](https://github.com/magnitudedev/magnitude/commit/ed536b0da2d145db3a03c184e7c4c25a5f2a493c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix tight-VRAM prompt-group thrashing and prefill row over-crediting ([#704](https://github.com/magnitudedev/magnitude/issues/704) Parts 2 & 3): preserve warm `IdleClass` buffers in `open_group_capped` when multi-place upgrades do not fit reclaimable device/host room (or after a multi-place `provision_after_open` capacity step-down), and size `fitting_prefill_rows` from block-accurate `releasable_spare()` and `yielding_prefix()` rather than raw `CacheKind::Spare`.

- [`911ec06`](https://github.com/magnitudedev/magnitude/commit/911ec06c34eb6a8959b614ea4bac171a97d7f028) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a multi-GPU Windows/CUDA worker crash (`store.rs` panic on transient `cuMemGetInfo` memory-pressure observation failure) and reduce multi-GPU WDDM host-tier pinning overhead ([#714](https://github.com/magnitudedev/magnitude/issues/714)):

  - Make `Status::grant_left` (`combine_grant_left`) fall back symmetrically to healthy DXGI local budget when `cuMemGetInfo` transiently fails under WDDM memory pressure, and fall back to live NVML memory info in CUDA `Device::memory_info` on transient `DeviceRefused` (without masking fatal errors such as `DeviceLost`).
  - Replace the `ObservationError` panic in `DeviceLedgers` (`try_device_grant` / `try_read_after`) and `ExecutorDomain::observe_memory` with graceful degradation that preserves the previous truthful device estimate, still refreshes the shared `HostRam` ledger, defers device bank growth on stale readings, and schedules a prompt retry.
  - Register per-device CUDA `RegisteredBlock` host-tier blocks with context-local `CU_MEMHOSTREGISTER_DEVICEMAP` (omitting `CU_MEMHOSTREGISTER_PORTABLE`) and refresh `HostRam` after `ShardedMeshExecutor::settle_streamed_banks` before sizing multi-GPU host tiers.

- [`86d70da`](https://github.com/magnitudedev/magnitude/commit/86d70da164963c88e894c1eb3c7112e9f262c52b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Hugging Face HTTP 403 refusals for non-gated repositories (such as models blocked in your region) wrongly prompting "Sign in to Hugging Face" or "Accept terms" ([#719](https://github.com/magnitudedev/magnitude/issues/719)):

  - Classify Hugging Face HTTP 401/403 refusals through a single shared helper (`hugging_face::classify_hub_access_refusal`) across preview, header reads, search shape probes, catalog bundle builds, and downloads, prompting for sign-in or terms acceptance only for HTTP 401 or `X-Error-Code: GatedRepo` refusals.
  - Surface the Hub's refusal reason (`x-error-message`, e.g. `"This model is not available in your region."`) — or a non-gated HTTP 403 refusal message when the header is absent — across `InventoryError` (`hugging_face_access_refused`), `DownloadFailure::SourceAccessRefused`, ACN (`ModelSourceUnavailable` with `reason: "Refused"`), CLI, and web UI.

- [`abd0da1`](https://github.com/magnitudedev/magnitude/commit/abd0da14f95f05276c19c6d5b4bea2849a018cdb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix macOS 16 GB unified memory pressure handling, request-state admission under standing `Warn` pressure, bounded memory waits, and residual host RSS ([#698](https://github.com/magnitudedev/magnitude/issues/698), [#685](https://github.com/magnitudedev/magnitude/issues/685)):

  - **Decouple mandatory request-state admission from elastic `Boundary::cap`:** Allow `Ledger::reclaim_and_draw` to admit mandatory request KV state against live `estimate.budget()` headroom (`within_boundary: false`, matching `claim_at`, state `backing`, and `reserve_pool_alloc`) and clamp `Estimate::cap()` at `>= committed`, so a stale elastic cap pinned under standing macOS `Warn` pressure cannot spuriously refuse requests with `503 insufficient_memory` while optional elastic caches (`Bank`, `Table`, `Prefix`, `Grant`) remain strictly capped.
  - **Eliminate false macOS `file_floor` latching and `reclaim_band` double-subtraction:** Require genuine active anonymous reclamation (heavy active compression or active swapouts) before newly latching `file_floor` under `PressureLevel::Warn` (preventing idle 16 GB desktops with `reclaimed_out == 0` from falsely hiding up to `total / 6` = 2.67 GiB of evictable clean file cache), drain an existing `file_floor` on live `vm.pageout_freed_external` evictions under standing `Warn` when `reclaimed_out == 0`, keep `Critical` floor protection intact, and compute `phys_gpu_cap = total - non_gpu_wired` without pre-subtracting `reclaim_band` (owned once by downstream `Ceiling::execution_reserve` / `MemoryBudget`).
  - **Bound solo `WaitsOn::Memory` parking:** Cap `WaitsOn::Memory` waits without any progressing peer request (`admission_waits` or pending async reclaim) to 10 seconds with a bounded reread timer (`<= ACTIVE_MAX_REREAD`), recovering transparently across transient pressure blips while returning a retryable `503 insufficient_memory` instead of hanging silently forever on persistent shortages.
  - **Residual server RSS hardening ([#685](https://github.com/magnitudedev/magnitude/issues/685)):** Release idle `ModelAssessor` caches in `preview_load()` when no model is active and add `ResolvedConfigurations::release_idle()` to drop unheld idle `HostArtifacts` before `assessor.release_caches()` and `allocator::release_now()` on `driver.load()`.

- [`cf7aab2`](https://github.com/magnitudedev/magnitude/commit/cf7aab26abe84aab90c34d70a13e8b6d674d6fba) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate Apple Silicon Metal AGX `+260-330 ms` host-gate stalls, `Entry` `DeviceTable` micro command-buffer cuts, and uncovered `StoredTable` background warmup thrashing (Issues [#680](https://github.com/magnitudedev/magnitude/issues/680), [#532](https://github.com/magnitudedev/magnitude/issues/532)):

  - **Hold embeddings whole on resident Metal (`Layout::Rows32`) with streamed fallback for partial streamed banks:** Keep `WeightKind::Embedding` whole on resident Metal loads so pipelined `EntryTokens::Selected` decode steps never emit a zero-overlap `landed_read` (`selection_notice` -> signal -> wait) micro command-buffer cut and host timeline round trip inside `Entry`, while automatically reclaiming the streamed `DeviceTable` fallback on partial streamed-MoE banks (so large untied embeddings never steal resident expert slots) and tight-memory fits, and preserving streamed embeddings for tight-VRAM discrete CUDA/Vulkan plain loads.
  - **Host-held post-gate Metal command-buffer commit (`HoldQueue`), already-signaled gate elision, and early host-wakeup signal flush:** Skip redundant command-buffer cuts and `encodeWaitForEvent` in `DirectBatch::wait_event` when the host gate is already raised at encode time (preserving in-encoder buffer barriers), flush pre-gate host-wakeup `encodeSignalEvent`s promptly (`DirectBatch::flush`) so host fillers overlap pre-gate GPU blocks instead of waking after the block finishes, and hold any command buffer behind an unsignaled host gate (plus subsequent command buffers in strict FIFO commit order across `DirectBatch`, `Staging::blit`, and `MetalExecutor`) on the host until `SharedEvent::signal` raises the gate instead of committing parked unsignaled host `MTLSharedEvent` waits to AGX. Separate device-signaled cross-submission waits (`DirectBatch::wait_device_event`) so GPU-signaled transfer dependencies are never host-held.
  - **Gate `StoredTable::seed()` `Background::Warmup` on full slot coverage:** Only enqueue sequential `Background::Warmup` when `held >= rows`, preventing uncovered n-gram tables (such as `Qwen4-35B-A3B`'s 2.95M slots over 320M rows) from flooding `state.lock()`, filling slots with unaccessed rows `0..held`, and thrashing macOS file cache.

- [`4450a59`](https://github.com/magnitudedev/magnitude/commit/4450a595629ed4ee1f682327263cf286488dcce9) Thanks [@anerli](https://github.com/anerli)! - Reorder vision patch pixels through `spatial.patch_order()` before running the vision tower so windowed vision encoders (such as Muse Glimmer 1.5) match the tower ordering assumed by their spatial controls and inverse `merge_order`, fixing garbled multimodal image perception.

- [`0fcc935`](https://github.com/magnitudedev/magnitude/commit/0fcc9359fd444a7fb41bcb55c8914bd4e3e0a546) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a Vulkan streamed-MoE disk-spill capacity livelock (`Overloaded` / `"the engine's request capacity is exhausted"`, `lacks=99712` / `lacks=262144`, and repeated `"the expert bank's growth stopped before its first slot"` spin) on tight-budget and multi-heap unified Vulkan APUs ([#691](https://github.com/magnitudedev/magnitude/issues/691)):

  - Add a dedicated mandatory submission argument pool (`Charged::Arguments` / `DevicePools::arguments`) for Vulkan `Device::argument_chunk()` (`256 KiB`) that draws from the heap's pre-reserved `submit_reserve` (recording exact bytes via `Charge::took` when ledger `allocatable` is zero while `submit_reserve` has room) instead of being blocked by it, keep general user `pools.upload()` (`Charged::Kind`) subject to `submit_reserve`, and match `MIN_FREE_CHUNKS` 1:1 with `MIN_FREE_COMMANDS` (`64`).
  - Return `bank_hold_ceiling()` from `Estimate::admission_reserve_ceiling()` for live-budget unwired unified GPU stores (`StoreReserveKind::UnwiredUnified` with `HostGrant::Budget`) so `provision()` proactively reclaims backed `CacheKind::Bank`/`Table` to preserve submission headroom below the Vulkan grant while mandatory admissions remain bounded by full `budget()` once backed cache is exhausted.
  - Propagate `Grant::max_block_left` through `DeviceGrant::HostBudget`, `Reading`, and `Read`, clamping `Estimate::unwired_uma_grow_room()` (and `live_uma_bank_headroom()`'s fallback) so `derived::derive` agrees with `device_bank_guard` under multi-heap fragmentation instead of launching doomed growths.
  - Step down and release wide multi-place prompt groups (`places > 1`) on mid-submit byte capacity refusals (`ExecutorDomain::step_down_unchained_group` + `provision_capped` + `reserve_capped` with `max_group_places = Some(1)`) so retries never re-allocate a wide `GroupClass` and consume their own relief, and escalate both small and unsized (`is_unspecified()`) mid-submit byte refusals from `block_unit.max(64 MiB) << retry`.

- [`4b86875`](https://github.com/magnitudedev/magnitude/commit/4b8687524dadfefb57269f1011b599eaeba13692) Thanks [@anerli](https://github.com/anerli)! - Keep quantized vision projector linear weights packed in native backend memory layouts across CUDA (`Mma16`), Metal (`Rows32`), Vulkan (`Rows16`), and CPU (`Rows8`) instead of host-dequantizing them to dense BF16, cutting `mmproj-Muse-Glimmer-1.5-30B-INT4` VRAM placement from ~3.4–3.8 GiB to 1.55 GiB and fixing Metal dense-16 unaligned row loads in `projection::gemm_load_b`.

## 0.3.43

### Patch Changes

- [`de6aaad`](https://github.com/magnitudedev/magnitude/commit/de6aaadd9a6ff752df36bac5da15b951374c6735) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support upstream `llama.cpp` and community `ergo.cpp` Amazon Ergo GGUF tokenizers and tensor layouts with bit-exact tokenization parity, and show the Amazon logo for Ergo in Supported families, Explore search results, and Your models.

- [`a479d86`](https://github.com/magnitudedev/magnitude/commit/a479d862ae6c01961a20a9a9d4aa1d614746c32f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Keep recommended Explore models assessed and `Magnitude Picks` populated while downloading or after a failed/interrupted download instead of evicting their assessment and dropping `recommendations.complete` to `false`.

- [`3711a6e`](https://github.com/magnitudedev/magnitude/commit/3711a6e2ff07550f6713f58f35a70d365133b054) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix intermittent non-finite attention decode outputs on Apple Silicon Metal 4 (`attention_decode_k8v4` and `attention_decode_shared`, Issue [#718](https://github.com/magnitudedev/magnitude/issues/718)) and clamp BF16 decode query/fresh operands to F16 range:

  - Stage `simdgroup_matrix` output fragments through each simdgroup's share of existing threadgroup memory via `simdgroup_store` and publish coalesced rows to `partials` (and `statistics` via lanes `0..7`) in Metal `decode_matrix` (`DIRECT`) and `decode_shared`, eliminating direct `output[...].thread_elements()[0/1]` scattered device stores that intermittently dropped upper-half-simdgroup (`lanes 16..31`, matrix rows `fm = 4..7`) writes on Apple M5 Pro / Metal 4 when active partition counts are high (`active >= 43`, e.g. Nano sparse attention `top_k = 2048` at `SPAN = 32` or 4,096 keys at `SPAN = 64`), leaking stale scratch `partials`/`statistics` into merge.
  - Clamp BF16 queries and fresh K/V operands through `prefill_operand<KeyOperand>` (`[-65504.0f, 65504.0f]`) before converting to `half` in Metal `decode_matrix`, `decode_matrix_fresh`, and `decode_shared` so finite BF16 queries with `|q| > 65504` on unnormalized-query (`NQ = 0`) models do not overflow `half` to `±Inf`.

- [`61baf26`](https://github.com/magnitudedev/magnitude/commit/61baf266c2aa6fb652c0034a45cdc9a820d91adf) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix the Windows desktop installer failing with error 3 (`ERROR_PATH_NOT_FOUND`) when installing to a custom folder on a fresh Windows profile where `%LOCALAPPDATA%\Programs` does not exist yet:

  - Reuse the installer's reparse-safe `ensure_parent_directory` helper in `InstallCliLauncher` so missing parent directories of `%LOCALAPPDATA%\Programs\Magnitude CLI` are created with standard inherited ACLs (and junction/reparse parents are rejected) before creating and validating the private `Magnitude CLI` leaf directory.
  - Trigger the `Desktop native ownership` (`windows-job-containment`) and `Hosted update acceptance` CI workflows on changes to `packages/release/native/**`, `packages/release/resources/windows/**`, `packages/release/scripts/build/windows-installer.ps1`, and `packages/release/scripts/test-windows-installer.ps1`.

- [`b191dda`](https://github.com/magnitudedev/magnitude/commit/b191dda7974492d0e2e069cf32d7404d0f72d09d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Harden Windows silent `/S` desktop auto-updates against transient NTFS file/directory locks, premature handoff before OS process exit, and low-disk-space failures:
  - Retry transient Windows NTFS handle locks (`ERROR_ACCESS_DENIED`, `ERROR_SHARING_VIOLATION`, `ERROR_LOCK_VIOLATION`) with bounded backoff across `MagnitudeInstallGuard.dll` directory renames (`BeginReplacement`, `RollbackReplacement`, `RecoverReplacement`, `InstallCliLauncher`), `DELETE`-requested directory opens, and fresh-install stage publication (`CommitStage`).
  - Add a pre-flight `CheckDiskSpace` check in `MagnitudeInstallGuard.dll` and `desktop.nsi` (plus mid-extraction fallback) using NSIS `SectionGetSize`, preserving distinct Win32 exit codes (`112` for `ERROR_DISK_FULL`, `32` for `ERROR_SHARING_VIOLATION`) in `.onInstFailed` and mapping them to actionable failure messages in both silent and foreground Windows updaters (as well as `ENOSPC` during update-helper staging).
  - Pass the retiring desktop `ownerPid` through `WindowsUpdateHandoffRequest` and observe it via `WindowsProcessObserver` before acknowledging handoff readiness so the update helper waits for actual OS process termination after Electron closes its stdin pipe before invoking `magnitude-setup.exe /S`.

## 0.3.42

### Patch Changes

- [#700](https://github.com/magnitudedev/magnitude/pull/700) [`9f92059`](https://github.com/magnitudedev/magnitude/commit/9f92059478dcaee07a7ebb4e249ff7365008f3d3) Thanks [@AdzerKI](https://github.com/AdzerKI)! - Render DeepSeek V4.1 chat references with the engine's kept reasoning, and accept `enable_thinking` on Ministral 3 templates.

- [#684](https://github.com/magnitudedev/magnitude/pull/684) [`1cc3789`](https://github.com/magnitudedev/magnitude/commit/1cc3789f36aa4c525c926549902bedfd5da31d26) Thanks [@dante01yoon](https://github.com/dante01yoon)! - Fix config.json writes from different services overwriting each other, which could drop a model added during onboarding so its download was forgotten after a restart.

- [`c1f013b`](https://github.com/magnitudedev/magnitude/commit/c1f013b6d42d0503ef32afc498cce18603f77cd9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Move idle elastic expert-bank home rehoming and SSD fill off the inference scheduler thread onto the bank storage thread with per-batch preemption and live UMA supply guards so incoming chat prompts no longer stall behind multi-second background disk imports, fix `all_whole_published` whole-residency accounting below `max_slots`, stop runtime drafter yield from force-restoring and oscillating when the bank reaches whole residency, and report `Queued` progress before awaiting worker admission.

- [`ba5c8e9`](https://github.com/magnitudedev/magnitude/commit/ba5c8e927dae0c393e7d016fc698ca1f15f0af8d) Thanks [@anerli](https://github.com/anerli)! - Fix four adaptive draft controller accounting defects in speculative decode: price unmeasured resident verify widths by physical row-padding class, account for stateful neural drafter catch-up cost on short prompt-lookup detours, prevent overlapping look probes while an earlier look block is unscored, and preserve proven 3-sample latency medians across single transient stalls.

- [`870ecb4`](https://github.com/magnitudedev/magnitude/commit/870ecb468be430121c5ff6b153dcbfebc290c9b4) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix six stability, tuning, and tail-latency defects caught during overnight verification: keep full Wave-1 tuning budget alongside an additive bounded Wave-2 recount grace slice, make expert bank rehome slot permutation and host fills preemptible in <=16 MiB waves, preempt background measurement room sizing immediately while eliminating redundant ProgramSet builds and spurious IdleClass evictions, eliminate mid-swap HTTP 500s during SwappableRuntime device/root transitions, handle resident/in-flight experts on EP restriction without panicking, and align fused indexer query weights for gated selected-read attention.

- [`87d87ac`](https://github.com/magnitudedev/magnitude/commit/87d87acb1f70f619f23f8114738398ab6aff9981) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix startup CPU saturation, Linux glibc sys-time storm, RSS growth, and slow repeat Explore loading ([#694](https://github.com/magnitudedev/magnitude/issues/694)):

  - **Engine assessment & bounded planning caches:** Keep `finish_model_assessment_at_tiers`, `assess_context_rungs`, and `assess_tight_fit_context` inside an active `seismic::PlanningSession` with a per-`StructuralCharge` scoped transient `target_cache` (`ContextBoundsCacheScope`), remove the spurious `group_largest_allocation > 0` context-sensitivity trigger for Dense-KV routed MoEs, and bound `PlanningCaches` + `CompiledEntryShapes` maps so overlapping assessment waves cannot balloon RSS.
  - **True background CPU cap, OS priority lowering & Linux allocator fix:** Cap `Duty::Background` to `(quota / 3).clamp(1, 4)` and split `magnitude-inference serve` via `MachineBudget::service_split()` so `assessment_concurrency + (seismic_pool - 1)` never exceeds the background budget; cap `RAYON_NUM_THREADS` for `serve` (cleared for `inference-worker`); gate `finish_model_assessment_at_tiers` and `assess_context_rungs` under `preparation_permits`; lower `serve` OS priority (`nice +10` + `SCHED_BATCH` on Linux, `QOS_CLASS_UTILITY` on macOS, `BELOW_NORMAL_PRIORITY_CLASS` on Windows, clamping inherited negative nice like `ananicy-cpp`'s `-8`) while spawning `Duty::Serving` `inference-worker` subprocesses at normal priority (`nice 0` / `SCHED_OTHER` even for unprivileged Linux users via a pre-captured normal-priority spawner thread); tune Linux glibc `M_ARENA_MAX=4`, `M_MMAP_THRESHOLD=2 MiB`, and replace per-preparation `malloc_trim(0)` with 3-second throttled trimming (`allocator::release_throttled()`).
  - **Disk-cached HF recommendations, smart early-exit & cooperative timeout cancellation:** Persist terminal `SearchRecommendation` verdicts on disk keyed by `(environment, repository, commit)` for near-instant repeat launches with zero redundant GGUF header downloads; prune non-resident quants once a fast `Streamed` fit settles on discrete GPUs, probe the smallest quant immediately on all-`DoesNotFit` or slow-streamed giant MoEs, add an 18s soft budget before the 30s hard timeout, and cooperatively cancel queued blocking permits on drop.
  - **Zero-`.work` virtual HF header assessment & SSD write-amplification fix:** Serve Hugging Face target/drafter assessment headers directly from the deduplicated `HeaderCache` via `prepare_preview_headers_from_repository_snapshot` and virtual `StoredHeaders` paths (`known_sizes`), and serve curated catalog drafters paired with Hub or local targets directly from in-memory `ReleaseBundleHeaders::into_draft_only` — completely eliminating ephemeral `.magnitude/cache/.work` 30–40 GB sparse file writes, `%TEMP%` materialization, and permanent orphaned `indexes/inspections/gguf` JSON leaks during Explore and candidate inspection.
  - **Balanced Explore preloading:** Skip startup background Explore preloading completely when the user already has any downloaded, external, hidden, or downloading model on this computer; for first-time users with 0 local models, wait for discovery/measurement/catalog assessment and warm only the default `Popular` tab (1 initial batch, concurrency `2`, no multi-page crawling), loading `Uncensored` / `Finetunes` on demand when selected.

- [#697](https://github.com/magnitudedev/magnitude/pull/697) [`912c179`](https://github.com/magnitudedev/magnitude/commit/912c1793df77dc6e6750d058cf81803bc3b20528) Thanks [@HEOJUNFO](https://github.com/HEOJUNFO)! - Fix Gemma 4 requests failing with `map: filter-mapping not implemented` when a tool has an array parameter whose items list several types (`"items": {"type": ["string", "null"]}`): chat templates can now use `map` with a filter name.

- [`4293921`](https://github.com/magnitudedev/magnitude/commit/4293921586205c4fb13543c249f63bd6bb03b175) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Apple Silicon Metal cross-threadgroup L1 cache coherency in streamed MoE landing launches (`routed_round` and `routed_land`), progressive readout threshold reduction, and FP16 prefill K/V operand clamping (Issue [#606](https://github.com/magnitudedev/magnitude/issues/606)):

  - Qualify `STREAMING_ATOMIC_WORDS`, `counters`, and `entries` as `coherent(device) device atomic_int *` on Metal and implement `streaming_atomic_load` / `streaming_atomic_store` via coherent L2/SLC RMWs (`atomic_fetch_add_explicit(..., 0)` / `atomic_exchange_explicit`) so non-poller threadgroups never observe stale per-core L1 cache lines for `counters` or cached `(from, to, leads)` `entries` during incremental streamed expert landing, preventing bank seed poisoning and intermittent post-prefill `sampling distribution is nonfinite` errors.
  - Qualify `bounds` in `readout_refine_rows` / `progressive::publish` and `counter` in `arrive::last` as `coherent(device) device atomic_uint *` and use coherent L2/SLC RMWs for cross-threadgroup `bounds` read/reset.
  - Clamp fresh prefill `keys` and `values` to `[-65504.0f, 65504.0f]` when converting non-F16 activations to `half` operands in Metal `attention.h` (matching `queries`).

- [`aa95f5b`](https://github.com/magnitudedev/magnitude/commit/aa95f5b269ffb89643241a63a25ec57de394852d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Restrict `prior.decode_steps()` eviction-defense valuation in `ExecutorDomain::value_cache` strictly to whole-resident (`RunStage::Resident`) expert banks so partial streamed MoE banks with a warm host RAM tier price `Prefix` eviction on per-turn `prefix_bank_uses` and stop wiping deep active prefix caches.

- [`2c5c795`](https://github.com/magnitudedev/magnitude/commit/2c5c7953beebfcb471c0bac8cdcf4f5aad52fb73) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix streamed MoE `Placer::Tier` prefill lease write-back deadlock and zombie `"loaded"` worker state after abrupt worker death (Issue [#696](https://github.com/magnitudedev/magnitude/issues/696)):

  - Propagate `Scratch::lease()` state transitions (queued write-backs, vacated slots, cancelled promotions, reclaimed staging) through `Scratch::convey`, `Scratch::serve_async_dma`, and `Scratch::claim_scratch`, and have `Requests::pass` invoke `LinkMover::settle`, `LinkMover::cancel_unbegun_lent`, and `LinkMover::post_backs` both while `directory.moving()` and whenever `awaiting_lease && !backs_queued().is_empty()`, eliminating lost write-back wakeups at `layer=0, win=0`.
  - Include `!self.draining_demand.is_empty()` in `BankRecords::moving()`, classify deferred demand landings via `drain_demand_landings_with_status` so quarantined slots cannot wedge `moving()`, post queued write-backs in `LinkMover::advance` even when `line(core, shared)` is `None`, and arm a race-free one-shot unpin wakeup on `HitRecordLease` / `ConsumerLease` / DMA completion release.
  - Emit `ResidencyNotification::WorkerFailed` immediately from `MemorySupervisor::ended` via non-blocking `ResidencyWorker::loss_now` instead of blocking up to 1 s on `EXIT_OBSERVATION`, close `EngineClient` `ConnectionState` immediately on write-pipe `BrokenPipe` send failures, evict dead `Ready` workers via `EngineClient::check()` at entry to `acquire`, `lease_exact`, `reconcile_waiters`, `release_packages`, `snapshot`, and `active_model`, self-heal `RetirementFailed` once `verify_worker_retirement` succeeds, and skip the `Shutdown` + 500 ms `INTERRUPTED_ANSWER` wait in `release_worker_process` when a worker has already exited or closed its IPC connection.

- [`ce60b87`](https://github.com/magnitudedev/magnitude/commit/ce60b87fba653867128d23d9408396a74da74c57) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan compute pipeline creation internal assertion errors (`VK_ERROR_UNKNOWN`) on Qualcomm Adreno GPUs (Issue [#688](https://github.com/magnitudedev/magnitude/issues/688)):

  - Enable both `inline_calls` and `merge_maximal_reconvergence_returns` (when `VK_KHR_shader_maximal_reconvergence` is supported) for `vk::DriverId::QUALCOMM_PROPRIETARY` in `seismic-vulkan` so shipped SPIR-V eliminates un-inlined array-passing `OpFunctionCall` chains and unmerged early returns under `MaximallyReconvergesKHR`.
  - Keep the `seismic_div_rn` SiLU loop in `recurrent.glsl` (`gated_delta_step`) and the output-gating loop (`gated_delta_step_gate`) rolled (`[[dont_unroll]]`) while keeping `inputs[]`/`weights[]` statically indexed in registers, avoiding 8x duplication of `seismic_div_rn` while `state` is live and avoiding wasted SiLU evaluations on single-token decode.
  - Replace the duplicated `!out_.unrounded`/`out_.unrounded` `[[unroll]]` epilogue loops in `projection.glsl` (`projection_gemv`) with a single uniform rolled `[[dont_unroll]]` loop over the lane's assigned `(r, m)` outputs, factoring `projection_put_pair` out of `unrounded` duplication and avoiding `2 * r_rows * maxm` unrolled copies of `functions_activate` / `seismic_div_rn` in `dense_expand_gemv4/8` while keeping accumulator reads statically indexed in registers.

- [`92e642d`](https://github.com/magnitudedev/magnitude/commit/92e642d83f278ca5c5bae0dc0835df12cd7af0d8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a worker crash (`Unloaded(Internal)`) when background elastic expert-bank rehoming (`execute_rehome`) encounters a transient `Upload` or `DeviceOnly` capacity refusal at zero allocatable headroom:

  - Make `DeviceLedgers::with_transient_charges` use non-yielding unclaimed ledger charges (`Ledger::growing_unclaimed`) and add `Estimate::unclaimed_transient_room` so background rehome never silently yields live `Bank`/`Prefix`/`Drafter` cache and releases transient reservations immediately between batches.
  - Pre-check `unclaimed_transient_room()` before `from_disk` batches, poll `stop` between regions, and classify typed capacity refusals across all three `execute_rehome` phases (`plan.moved`, `plan.from_host`, `plan.from_disk`) into a structured `RehomeHeadroomBlock` pause instead of poisoning `TierResize::Broken` (while preserving genuine fatal errors such as `DeviceLost` or corrupt artifacts).
  - Gate retries in `ExpertBank::can_begin_rehome` on fresh ledger readings and sufficient `unclaimed_transient_room()` so paused rehome neither crashes the worker nor hot-spins.

- [`6481d30`](https://github.com/magnitudedev/magnitude/commit/6481d30b1000088909c8647afcc0285b4ec40baa) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix RTX 5090 (SM120) decode regressions and macOS Metal UMA bank-shrink / conveyor lease avalanche regressions:

  - Gate the 4x `q`-unroll inside CUDA `KBlockPipe` (`projection.cuh`) off SM120 (`FP4_MMA`) and dense weights, eliminating the +24–44 register spike on paired narrow/wide GEMVs while preserving SM86/89 local block-scale folding.
  - Restore `K / P <= 2048` for `KSPLIT == 4` in `dense.seismic` and lower the `GATHER_KSPLIT == 1` occupancy threshold from `4 * device.units` to `2 * device.units` in `routed.seismic` so 170-SM GPUs do not default into 2–4x slower split-K forms.
  - Reserve a bounded Wave-2 `recount()` budget slice (`min(budget / 10, 6 s)`) in `Tuner` when provisional `follows` dependants exist so stale dependants still qualify instead of starving into unqualified `CanonicalFallback`.
  - Relax `DriftDetector` `cold_to_warm_cliff` from `0.4` to `0.65` while a timing bucket is unproven (`count < COST_SAMPLES`) so a warm second sample evicts a cold first-ever capture before a transient blip can seal an inflated median.
  - Exclude synchronous bank-shrink time from `IdleClass` `open_started` rebuild cost and track speculative multi-row `decode_rows` in `Served` for `value_cache` bank valuation.
  - Reconcile own live `MTLDevice.currentAllocatedSize` out of `AGXAccelerator` `wire_count` before attributing `others_wired` in `HostGrant::Wired` so own Metal allocations are not double-counted against `execution_reserve()`.
  - Remap cold experts into compact scratch slots `0..max_missing` under partial `Placer::Bank` UMA leases in `Scratch::compute_lease_records` / `claim_scratch` so small misses evict `O(missing)` records instead of avalanching across `0..lent`.

- [`b6084e7`](https://github.com/magnitudedev/magnitude/commit/b6084e7ad05f1e76897a043916336d2aa8ef391a) Thanks [@anerli](https://github.com/anerli)! - Speed up IQ2/IQ3 grid-quantized decode and multi-row speculative verification across CUDA and Metal:
  - **CUDA (`projection.cuh`, `operator.cuh`, `packets.cuh`, `dense.seismic`)**:
    - Pre-convert 4-lane unsigned-magnitude grid tables (`IQ3_XXS`, `IQ3_S`) in shared memory (`OpBlockPoints`) and remove the obsolete `GEMV_ENTRIES` staging specialization on mixed INT8/grid projections.
    - Unify segmented `GemvResidency` (`gemv_segmented_residency_of`, capping segmented `GemvRecords` at 2 CTAs/SM) so `__launch_bounds__` and every segment's `GroupBarrier` (`FORCED_RES`) share one coherent residency without 64-register local spilling.
    - Gate segmented `gemv16` `__launch_bounds__(256, 2)` on `KSPLIT >= 2` and multi-wave grids (`grid > SMs`), prefetch superblock coefficients ahead of the 4-block inner loop in `gemv_entries_group`, admit 3-CTA/SM wave-3 residency (`ENTRIES_WAVE3`) for single unpaired `GemvEntries`, and raise the non-paired large-K `KSPLIT` default target for `K >= 4096`.
  - **Metal (`projection.h`, `operator.h`, `forms.h`, `packets.h`, `dense.seismic`, `metal.decl`, `seismic-lang`)**:
    - Add paired `gemv_matrix_runs_body`, carried local-scale reconstruction (`CARRIED_BIT`), and single-owner FP16 `metal::select` sign decode (`Grid::signed_halves`) for unsigned-magnitude grids (`IQ2_XXS`, `IQ3_XXS`, `IQ3_S`).
    - Add Metal 4 tensor-op `TM=16` exact-scale verification GEMM (`gemm_accumulate_exact` with `SMALL_VERIFY` exactness gate and `SuperblockPacket` 256-column superblock accumulation, 8x fewer F32 flushes without FP16 overflow on large scales).

## 0.3.41

### Patch Changes

- [`caa9e6f`](https://github.com/magnitudedev/magnitude/commit/caa9e6f6188d242207060802c714d5569d63c467) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add support for Meta Muse Glimmer 1.5 30B (`muse-glimmer-1.5-30b:gguf:q4-qat`) including split-frame `muse-glimmer-1.5` vision encoding, `to=commentary` and closed `reasoning_effort` chat template/parser handling, DFlash2 speculative decoding, and catalog registration.

- [`f4ccbc9`](https://github.com/magnitudedev/magnitude/commit/f4ccbc91e11a5dc0fae95ade931f97af095c8fc5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add the Mistral AI logo to the model catalog, strip trailing GGML unit dimensions when reading 4-D-padded `llama.cpp` GGUF headers (along with `bicubic_opencv` Pixtral `mmproj` and standalone MTP draft support), and add full `mistral5` GGUF dialect support (wide-residual logit transforms and head-major GDP row permutation) so community Mistral 5 / NemoChonk GGUFs run directly in Magnitude.

- [`b31c819`](https://github.com/magnitudedev/magnitude/commit/b31c819ac6badebb31f8b0e72783608957624b05) Thanks [@anerli](https://github.com/anerli)! - Fix detached drafter priming latency leaking onto Round 1 verification (`host_turn` now opens only when a flight returns bindings) and add budgeted singleton verification confirmation probing in the adaptive draft controller so a single transient latency spike on a resident target can no longer permanently clamp draft verification width.

- [`219ad60`](https://github.com/magnitudedev/magnitude/commit/219ad607896d89972fa6e89f3e1ceb7dc0ceecd8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add the Mistral AI provider logo to the model catalog and update the DeepSeek V4.1 Flash 1214 catalog pin to the rebalanced `IQ2_XXS` and `IQ3_XXS` quants.

## 0.3.40

### Patch Changes

- [`3f80cb4`](https://github.com/magnitudedev/magnitude/commit/3f80cb4fc47d98b47bfa78c11188bec4e168cd3f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix macOS auto-eject regression on tight-RAM Apple Silicon Macs ([#685](https://github.com/magnitudedev/magnitude/issues/685)):

  - Fix `live_wired_upper` in macOS host discovery (`seismic-discovery`) so it no longer double-subtracts `vm.page_purgeable_count` (already included in `vm.page_pageable_internal_count` on XNU), uses physical `hw.memsize` before `user_reserve`, and relies strictly on live sysctls, preventing `wire_count` from being crushed by 1–2 GiB at load time and dropping `wired_grant` when XNU purges volatile pages.
  - Reconcile pending Metal `WiredRelease`s (already age-gated by `IOGPU_WIRE_RELEASE_LAG`) even on `settled = true` reads (`settle_startup_memory` / `settle_bank_after_startup`) and in `Estimate::live_wired_bank_headroom`, preventing startup temporary Metal buffer releases from being wiped into `others_wired` or stalling post-startup bank settlement.
  - Require `FloorShort` persistence to span past two OS counter refresh windows (`2 * MACOS_STATISTICS_WINDOW` = 2 s on wired unified Metal, or `2 * counted_lag` on paged host stores) with no own Metal wired releases still reconciling in `AGXAccelerator`, and clear `Persistence` across `settled` startup/idle boundaries so transient 50 ms counter dips cannot auto-unload a loaded model.
  - Prevent `paired()` in macOS discovery from newly latching `standing_pressure_floor` (or raising an already-decayed `file_floor`) on identical stale `vm_statistics64` snapshots past `STATISTICS_WINDOW`, while still advancing calm `Normal` decay and live kernel file-eviction draining.

- [`30d0495`](https://github.com/magnitudedev/magnitude/commit/30d04955019dd69f6ea1cf124f08ef049fceb13a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix RTX 5090 / discrete GPU resident-bank eviction regression and shared-block VRAM stranding:
  - Cap per-owner CUDA/Vulkan shared blocks (`SHARED_BLOCK_CAP_BYTES = 128 MiB`) in `seismic-compiler::blocks` (`block_bytes`) so small (`<= 32 MiB`) weights whose ledger entry also holds large dedicated (`> 32 MiB`) tensors can no longer open oversized `512 MiB` / `1 GiB` shared blocks and permanently strand hundreds of MiB of dead VRAM on `CommittedKind::Device` (`compute_bytes`), and align `Packing::stranded_bytes()` with `Packing::free_bytes()` so planner and runtime match across all per-owner blocks.
  - Protect 100%-resident elastic expert banks (`all_whole_published()`, `RunStage::Resident`) in `ExecutorDomain::fitting_prefill_rows`, `smaller_prefill_rows`, and `claim_group_class`: exclude `CacheKind::Bank` and bound against `Estimate::admission_reserve_ceiling()` (`bank_hold_ceiling()` on discrete GPUs, `budget()` on unified/host stores) via `Ledger::claim_within_reserve_excluding_bank` (`AdmitBudget::Reserve`) so shrinkable prefill row overshoots trigger `ShrinkPrefill` / `Split` cleanly instead of evicting the whole bank into SSD streaming.
  - Release undersized warm `IdleClass` in `ExecutorDomain::open_group_capped` before claiming whenever upgrading `places` (`held_places < chunks`) or `prefill_arena` (`held_arena < needed_chunks_arena`), preventing `old + new` double-counting and spurious bank eviction on `1 -> N` place upgrades.

## 0.3.39

### Patch Changes

- [`fec4024`](https://github.com/magnitudedev/magnitude/commit/fec4024a5d158c6f66be1c96cf9d698fe7568926) Thanks [@anerli](https://github.com/anerli)! - Add native support and catalog entries for Mistral 5 (Nano 95B-A7B and Flash 422B-A24B), including Gated DeltaProduct (`P = 3`) linear recurrence kernels across Metal, CUDA, Vulkan, and CPU, DeepSeek Sparse Attention (`L = 2048`), static multi-stream residual routing, Pixtral 30L vision encoding, Tekken v15 tokenization and chat/tool/reasoning/structured-output handling, embedded and standalone MoE MTP speculative decoding, multi-GPU (`P >= 2`) execution, and lossless MXFP4 GGUF conversion.

- [`3c0e732`](https://github.com/magnitudedev/magnitude/commit/3c0e73220cb5cd9bdc97cb1790a93c602f133267) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Submit `PassLaunches::FLOOR` streamed MoE prefills directly (`direct_prefill_once = true`) on CUDA (`!graphs_update_in_flight()`), matching `pass > 1` so stepping down to the floor pass never increases mandatory `recorded_graph_bytes` VRAM or triggers prefill graph instantiation stalls.

- [`5250420`](https://github.com/magnitudedev/magnitude/commit/5250420f3c1f9b3291663d61bd3bb6552f89d742) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a worker crash (`head was bound before submission`) during prompt-end drafter seeding on multi-chunk prompts after a runtime drafter yield re-probe window opened at idle: stop chaining/pipelining planned chunks or continuations that require the optional drafter head while the head is unbound, refuse unbound-head claims in `claim_slots`, activate idle optional components before provisioning claims, and preserve an open prompt group class when restoring a parked drafter head.

- [`7664be5`](https://github.com/magnitudedev/magnitude/commit/7664be57a2ea2d9b5e862cb1fc55249ed7f7acef) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent idle prefix KV caches and oversized prefill arenas from evicting live `RunStage::Resident` expert-bank slots to SSD: re-value caches after memory readings before following cache targets, publish genuine marginal eviction defense values instead of `Some(Value::NONE)` at ceiling, reclaim yielding `Prefix` (and unified-store `Table`) before shrinking `Bank` in `admit_units` and `reclaim_over_bank_ceiling`, price resident bank eviction defense over full serving-workload decode plus prefill SSD streaming and refill costs, trim unspared checkpoints when retaining them breaches bank headroom, and prefer wholly `Resident` context rungs (>= 64K) over larger elastic streamed rungs in `Auto` context selection.

- [#673](https://github.com/magnitudedev/magnitude/pull/673) [`1e1cbfe`](https://github.com/magnitudedev/magnitude/commit/1e1cbfe30ce93135a75cfc446c561b2bc58fa12a) Thanks [@HEOJUNFO](https://github.com/HEOJUNFO)! - Fix floats losing digits when a chat template renders them: a tool call's arguments or a tool definition holding `126.9779692` or `1234567.89` reached the model as `126.978` or `1.23457e+06`.

- [`6f2a2da`](https://github.com/magnitudedev/magnitude/commit/6f2a2da1d87d7ef47c20e435616ea18a288268b3) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent multi-GB model downloads, copies, and integrity checks from flooding the OS file cache (macOS `F_NOCACHE` + `F_RDAHEAD=0` with 1 MiB buffered writes; Linux `POSIX_FADV_DONTNEED` after synced checkpoints and streamed reads), and fix macOS `file_floor()` so steady background file I/O cannot permanently latch gigabytes of clean file cache into `others`.

- [`2433cb8`](https://github.com/magnitudedev/magnitude/commit/2433cb804e8acdd2c01a23723b2a9bd9b994bab9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate macOS 26/27 XZone `malloc` weight-import footprint retention and prevent tight streamable MoE loads from locking into inelastic `WholeForm::Resident` without an operating cushion:

  - Add `seismic_memory::TransientBuffer` (backing temporary allocations above 256 KiB with direct anonymous `mmap`/`munmap` on Unix and `VirtualAlloc`/`VirtualFree` on Windows) and route large transient weight-import, dequantization, repack, transform, slice, progressive-plane, and shortlist scratch buffers through it so physical pages return to the OS immediately on drop instead of being retained in macOS XZone `malloc` magazines (dropping live `inkling-2-mini:gguf:nvfp4` post-import `rest - da` delta from +1.9–7.0 GB down to -1.7 MiB on macOS 26.7.3).
  - Add `streamable_resident_cushion` (`(capacity / 24).clamp(512 MiB, 2 GiB)` floored at `2 * reclaim_band`, capped at `capacity / 16`) via `MemoryBudget::for_streamable_resident()`, applied in both `ExecutionPlanDraft::try_place_whole_streamable` and `assess_execution_fit_with_priced_bank` with startup-only fallback removed for streamable MoE resident fallback so tight loads select elastic `PlanForm::Streamed` instead of crashing with `FloorShort` on Request 1.

- [`835d701`](https://github.com/magnitudedev/magnitude/commit/835d701c5601d81aca3c0a5783303e2452b45da7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix three Apple Silicon Metal regressions:

  - Route whole-bank expert stack staging in `ResidencyStore::open_expert_bank_with_placement` through the active `CommittedKind::Upload` window (falling back to bounded chunked import when a stack exceeds the upload window) and preserve typed `WeightImportError::Refused` capacity refusals instead of flattening them into `Invalid`/`Internal`, fixing the deterministic `-53.6 MiB` whole-bank import OOM on 32 GB M2 Pro (`inkling-2-mini:gguf:nvfp4`).
  - Restrict Metal's scalar `stream_mix_up_collapsed*` launches to `M <= 2` (`collapsed` / `collapsed_pair`) and route `M >= 3` through `gemv_rows` / `simdgroup_matrix` `batch` + `stream_mix_up_collapse`, restoring `stream_mix_up` `m8` speed by 12× (`176.0 µs -> 14.7 µs`) and lifting M4 Pro `qwen4-35b-a3b:gguf:nvfp4` `code:4k` decode throughput from `86.8` to `110.3 tok/s`.
  - Reconcile Apple Silicon `AGXAccelerator` `"In use system memory"` deferred-release lag in the memory ledger (`Journal` wired-release tracking + early-flush acknowledgment) and enforce physical RAM conservation (`wire_count <= live_wired_upper` in macOS discovery, `others_wired <= others` in `State::read`, `effective_wired <= host_used` in `MemoryBudget::live_status`), eliminating the `226 -> 89` self-shrink death spiral, M4 Pro echo-shrinks, and stale dead-process `budget_available = Some(0)` at startup.

- [`571c648`](https://github.com/magnitudedev/magnitude/commit/571c6489dff42472db9b43f8e1b06729a0e7bcbf) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix `MTP-front` speculative drafting on partial-bank MoE hosts being prematurely killed by runtime drafter yield (`serving_heap` Trigger A):

  - Guard `TwoRowPricing`-derived Trigger A yield in `ExecutorDomain::evaluate_drafter_yield()` so waiting for `Shadows` (`regime == None`) advances `reprobe_opened_at_steps` and never yields, and require an active `Form::Front(0)` decision, proven verify samples (`>= MIN_VERIFY_SAMPLES`), and no in-flight verify re-probe or `FrontEntry::Verify` re-anchor turn before yielding (preserving `[#649](https://github.com/magnitudedev/magnitude/issues/649)` cold-SSD Trigger A yield at `plain_streak == 32`).
  - Step `Shadows` progressively by available foresight (`depth 0` ready after 2 decode steps, `depth d` after `d` complete decode steps ahead) and pre-enable `shadows_needed` when opening a fronting or drafted partial-bank domain, eliminating the 17-step startup blind spot.
  - Exclude untimed/resize-spanning steps and the first decode step immediately after `LaunchWork::Prompt` from poisoning `Passes::sums` and `Shadows::verify_delta`, gate `verify_stall` by `verify_samples >= MIN_VERIFY_SAMPLES`, clear only the re-probed verify depth on `plain_reprobe` improvement (preserving proven deeper depths), and synchronously invalidate stale `Shadows::verify_delta` via a monotonic epoch.
  - Decouple unproven vs proven verify re-probe cadence (`UNPROVEN_PLAIN_REPROBE_INTERVAL = 4` with no backoff while `verify_samples < MIN_VERIFY_SAMPLES`, switching to `PLAIN_REPROBE_INTERVAL = 64 > RUNTIME_YIELD_PLAIN_STREAK = 32` once proven, backing off `64 -> 128 -> 256`).

- [`beb263b`](https://github.com/magnitudedev/magnitude/commit/beb263ba2975d1b81011a01024deee694ca1eb77) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve decode throughput on whole-bank resident MoE and quantized `BlockAttnRes` models (e.g., `Inkling-2-Mini` on macOS Apple Silicon UMA):

  - Propagate live whole-bank residency (`!is_partial_expert_bank()`) into `DraftController` so whole-resident banked MoE models use `LaunchPrices` `.resident` verify priors (and live-anchored ratios once measurements arrive) to see the physical `M`-width unique-expert DRAM cliff immediately instead of blindly probing `K = 7` (`M = 8`), while partially-streamed banks continue to rely on `StreamedVerifyPrior`.
  - Extend `BlockAttnRes` `SplitQkv` cross-pass controller batching (`dense_unscaled_group_compat`) and kernel preparation/attestation to homogeneous tile-aligned quantized weights (`Q8_0`, `Q6_K`, `Q4_K`, etc. with `OperandRecipe::Rounded` and `!is_planar()`), reducing each quantized `SplitQkv` visit from 12–15 serial launches down to 4 batched `Q=3`/`G=3` launches across Metal, CUDA, Vulkan, and CPU.

- [`c18935d`](https://github.com/magnitudedev/magnitude/commit/c18935d9f23d58152700e955b2a19ef70414e193) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix two RTX 5090 (SM120) NVFP4 + DFlash2 decode regressions:

  - Exclude one-time `HeadPhase::Priming` launches from `DraftController` round timing in the scheduler and isolate non-switching `TimedLaunch::Entry` launches (Round 1 priming and post-PLD catch-up) from steady-state `draft_costs[generated]` so multi-millisecond prompt-KV priming never poisons DFlash2's `draft_costs[7]` and clamps decoding to `generated=3`.
  - Gate Ampere/Ada software-FP4 `KBlockPipe` (`NARROW_KBLOCK` unpaired branch, `NVFP4_KBLOCK`) and NVFP4 `SPLIT_KBLOCKS` in `projection.cuh` with `!FP4_MMA` so SM120 Blackwell hardware FP4 MMA (`FP4_MMA == 1`) keeps its spill-free `DoubleSuper` path without regressing SM 86/89.

- [`688310f`](https://github.com/magnitudedev/magnitude/commit/688310f8d5cec8836de32c0ab623be7bd8a2dada) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a planner panic (`invariant violated: a pass of PassLaunches(...) certifies to other bytes than it is priced at`) when loading streamed MoE models on 8 GB discrete CUDA GPUs at long contexts (e.g. `Qwen3.8 Flash Next Q2_0` at 64K–96K context on an RTX 5060):

  - Key `StructuralCharge`'s cached load terms on the full `PreparedLoadKey` (including bank `ceiling`, `prefill_stage`, `sites`, `paths`, `places`, `window_slots`, `conveyor_records`, and shortlist) rather than `(slots, host_slots)` alone so tightening `effective_ceiling` across the 32-slot `vram_stage` threshold never returns stale `vram_stage_bytes()`.
  - Route `StructuralCharge::at_pass` and `StructuralCharge::reusing_non_target` through the single-owner `StructuralCharge::with_graph` constructor (preserving `budget` and re-certifying drafter bounds when `pass_chunk_div` changes), eliminating field drift between pass-ladder pricing and `settle_bank_at` certification by construction.
  - Include `may_hold_homes`, `places`, `mapped_bank`, `vram_stage_bytes`, and `sites` in `BankChargeKey` so `HeldCharges` never collides across structural bank transitions.

- [`bfd9408`](https://github.com/magnitudedev/magnitude/commit/bfd9408c07dba38ccd55353125f15beb84d5aea2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix cold-cache tuning discovery starvation across large models and the SM120/SM121 `nvfp4g16@mma16` routed experts canonical default:

  - Calibrate `Stage::Discovery` pricing in `inference/engine/executor/src/native/tuning/allocation.rs` against actual observed discovery time (separating wholly unpriced Point-0 discovery from zero-residual tail points and scaling under-priced priced discovery), account for active search-piece cost (`search_floor`) when ranking discovery against `Stage::Form`/`Stage::Measure` so high-share units complete and promote instead of starving in breadth-first discovery, and reset parallel-contended mandatory `census` compile observations (plus exclude `FormationClass::Kept` cache lookups from `Work::forming.unpriced`) so compile-cost outliers cannot strand unused tuning budget.
  - Default stacked `nvfp4g16@mma16` `routed_experts` to `INT8 = 0` (`OPERAND = 0`) on `FP4_MMA` CUDA devices (SM120/SM121) while keeping `INT8 = 1` in the tuning search space and preserving SM86/SM89 defaults, cutting canonical `routed_experts [nvfp4g16@mma16]` latency on GB10 SM121 by 1.52× (`16,937.8 µs -> 11,142.7 µs`) and bumping `SEARCH_VERSION` to `49`.

- [`0f091cc`](https://github.com/magnitudedev/magnitude/commit/0f091cce495d86f723dafed3ff6fb3f22b3687f7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan memory-type and heap selection on Qualcomm Adreno X2-90 and other GPUs exposing protected, lazily allocated, or buffer-incompatible memory types: exclude `PROTECTED`, `LAZILY_ALLOCATED`, and unenabled `DEVICE_COHERENT_AMD`/`DEVICE_UNCACHED_AMD` types and their heaps from topology, discovery capacity/budget reporting, and allocator pools, and intersect multi-heap pool candidates and device heaps with `VkMemoryRequirements::memoryTypeBits`.

- [`7132818`](https://github.com/magnitudedev/magnitude/commit/7132818c0645d32422e8725c2b9d71d71d10bbe3) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan streamed MoE scratch prefill deadlock on longer prompts (Issue [#676](https://github.com/magnitudedev/magnitude/issues/676)): isolate exchange table lanes (`ScratchTable`, `FileTable`, `SiteTable`) to 128-byte cache lines (`SLOT_CACHE_LINE_WORDS = 32`), raise Vulkan block suballocation alignment to 256 bytes so adjacent host-shared buffers (`RoundList`, control tables) never false-share CPU/GPU cache lines, skip redundant GPU `SLOT_REQUEST` writes in `routed_round` on boundary-parked Vulkan when already stamped by the host, and lease a full round of conveyor records when extending partial unified-memory leases in `Scratch::claim_scratch`.

- [`b3deb4e`](https://github.com/magnitudedev/magnitude/commit/b3deb4ebebafa4083770568e6f3d73bbe3775c95) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix macOS wired-memory physical conservation bound (`immediate_used - (wired_own - unwired) - stored` instead of `others`, and reconcile `deferred_own` against raw `others_wired` before clamping) and fix asymmetric BIOS-split UMA `fit_assessment_demands` reporting the full UMA domain when OS RAM fits.

## 0.3.38

### Patch Changes

- [`8b200ac`](https://github.com/magnitudedev/magnitude/commit/8b200ac27549fedef49dc91edd4eb2662b988ed2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix AMD Vulkan streamed-MoE `sampling distribution is nonfinite` and decode-reactor abort (`0xC0000409`) issues across unified and discrete GPUs ([#355](https://github.com/magnitudedev/magnitude/issues/355), [#663](https://github.com/magnitudedev/magnitude/issues/663), [#612](https://github.com/magnitudedev/magnitude/issues/612)):

  - Switch Vulkan streaming control (`streaming_word_t`, `streaming_pair_t`) and prefill (`prefill_coherent_i32`) physical storage buffers to member-level `devicecoherent` (removing `volatile` that caused `glslang` to downgrade coherent ops to `QueueFamily` scope), and extend `PolarisRadvVerifier` to verify `Device`-scope loads and stores across all Vulkan streaming and attention shaders.
  - Add a boundary-parked `front_done` Vulkan timeline signal after `DecodeFront`'s trailing `SHADER_WRITE -> HOST_READ` barrier and gate `DecodeReactor` polling of `READY_RING_*` and `front_sources_host` on `front_done`, eliminating GPU L2/PCIe visibility races on discrete Vulkan without adding extra command submissions or non-Vulkan overhead.
  - Drain x86 Write-Combining store buffers with `Ordering::SeqCst` on direct-land disk reads (`Fetched::Landed` and `io_uring` direct modes) into host-mapped upload slabs before signaling completion.

- [`9e53461`](https://github.com/magnitudedev/magnitude/commit/9e534615ce7520844e160a96953b370f5167cc34) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Enable elastic multi-place prompt-group `Chain` passes and pipelined Copy-Engine AllReduce in `ShardedMeshExecutor` for streamed MoE banks, so long prompts on multi-GPU setups sweep unresident experts across PCIe once per prompt group instead of once per 512-token chunk without stealing decode VRAM slots ([#453](https://github.com/magnitudedev/magnitude/issues/453)).

- [`163c660`](https://github.com/magnitudedev/magnitude/commit/163c660c7f5e80b21cdcddff919d6b092161b616) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix host OOM and misleading Vulkan heap refusals on Windows unified-memory APUs with asymmetric BIOS VRAM/RAM splits (e.g., Strix Halo 96 GB BIOS VRAM + 32 GB Windows OS RAM) by bounding combined dedicated+host supply by Windows virtual commit headroom, enforcing a separate OS-managed host-RAM budget (`unified_os_ram`) without double-counting shared `heap[0]`, stopping optional bank growth when physical OS RAM nears exhaustion even with large pagefiles, sizing parallel Vulkan/CUDA shader compiler workers to live OS RAM, and short-circuiting same-store and host-exhaustion Vulkan block refusals instead of falling through to `heap[0]` ([#568](https://github.com/magnitudedev/magnitude/issues/568)).

- [`57c354b`](https://github.com/magnitudedev/magnitude/commit/57c354bd8bc241ef9ee1d6476bd96a4658724b63) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix non-finite prefill outputs on Metal and across `AffineK8V4` attention: fence host-repointed `ExpertBank` slab growth at `next_unbegun` on Metal (`!plain_loads_read_host_writes`) and load Metal host-written slab address-table entries through `volatile coherent(system)` (`slab::address`/`slab::region`, `routed_land`/`routed_round`), enforce finite F16 decode range in `AffineK8V4` `affine_encode`/`quantize` across all backends (plus Metal BF16->F16 query clamping) so unnormalized BF16 values cannot overflow F16 decode to `±Inf` and trigger `0 * Inf = NaN`, and fix Metal 4 (`SEISMIC_HAS_TENSOR_OPS`) `gemm_tall_run` unsigned underflow when `m_rows < 16` ([#606](https://github.com/magnitudedev/magnitude/issues/606)).

- [`43daf7b`](https://github.com/magnitudedev/magnitude/commit/43daf7b191671e81452a180749fd3170ea0dd831) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix SSD-streamed MoE adaptive drafting, runtime drafter yielding, and finite-window prefill feature skipping ([#649](https://github.com/magnitudedev/magnitude/issues/649)):

  - Let `DraftController` read fresh mixed `F > 0` verify timings alongside pure `F == 0`, carry proven same-regime timings across power-of-2 context-class crossings, tighten unmeasured `V(1)` calibration on slow/marginal streamed verify, preserve proven streamed timings across transient post-resize `streamed_verify_prior()` gaps on partial expert banks, and check all reachable verify widths `1..=limit` in `has_proven_reachable_wider`.
  - Allow Trigger A sustained-plain runtime drafter yield to fire cleanly at idle boundaries on partial expert banks (including banked drafters such as DSpark whose non-banked footprint is smaller than one target bank slot), preserving the last adaptive yield signal across request retirement and evaluating idle-boundary yield even when routine memory probes are deferred.
  - Skip out-of-window `Demand::FEATURES` and drafter priming on non-closing prefill chunks strictly outside a finite-window drafter's receptive field (respecting planned prefix cache stops), restoring `windowed_tail` early-exit layers on long prompts with exact contiguous `skipped` accounting.

- [`0b0f61c`](https://github.com/magnitudedev/magnitude/commit/0b0f61c30dc869d8d1987f95ecb9185bea9c345f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Gate host reads of the expert-watcher front ring (`BankPart::Front`) on boundary-parked completion visibility and pause resolution while `learn_told` is deferred, fixing `prefetch.rs:1930` invariant panics on Vulkan/RADV GPUs ([#657](https://github.com/magnitudedev/magnitude/issues/657)).

- [`818cae2`](https://github.com/magnitudedev/magnitude/commit/818cae2afbbbabd52a082107cb57b369486ff8ff) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Evaluate the full descending windowed-bank ladder during execution fit assessment instead of stopping at the smallest window, fixing false `model_does_not_fit` refusals on CUDA and Vulkan GPUs where intermediate window sizes fit within VRAM even when both endpoints exceed it ([#658](https://github.com/magnitudedev/magnitude/issues/658)).

- [`3350024`](https://github.com/magnitudedev/magnitude/commit/33500242c7339a42042e2d7a377b58995ddbb0ba) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Remove trailing periods after model IDs and references in CLI console output so they can be copy-pasted cleanly.

- [`81f726d`](https://github.com/magnitudedev/magnitude/commit/81f726d0cfb5dc8813c145f56e34f1ed618a5e7c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix scheduler memory-reread deadlocks where `InFlight -> Idle` transitions inside the 250 ms reread window could park arriving requests permanently on `admission_waits`, and add pass-aligned periodic prefix checkpoints for hybrid recurrent, sliding-window, and drafter-coupled paths so long single-message prompts reuse cached prefixes across turns without splitting streamed MoE prompt-group passes ([#660](https://github.com/magnitudedev/magnitude/issues/660), [#532](https://github.com/magnitudedev/magnitude/issues/532)).

- [`c20f712`](https://github.com/magnitudedev/magnitude/commit/c20f712e179b4c11dde0da5845b52e8a6355a9b6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Include Windows trusted OS principals (`NT AUTHORITY\SYSTEM` and `BUILTIN\Administrators`) in Magnitude's protected private directory and file ACLs (and automatically upgrade legacy user-only directories in place), preventing antivirus minifilter drivers such as Kaspersky from blocking renames with `EPERM` / access denied while keeping non-privileged local users excluded.

- [`fb6e44c`](https://github.com/magnitudedev/magnitude/commit/fb6e44cc1f3feb6dcaea0366986fb492abfa951e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows installer release verification when pinning a specific version (`-Version` / `MAGNITUDE_VERSION`) by enabling Commander positional options on the root CLI program so `_verify-windows-installation --version <semver>` is not consumed by root `-v, --version`, and updating `install.ps1` to pass `--version=<semver>` as a single argument for compatibility with already-published 0.3.20–0.3.37 binaries.

- [`a0edd4d`](https://github.com/magnitudedev/magnitude/commit/a0edd4d3165d1d6342692b5e1f2c52fc7cda7a5c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Detect Cline Desktop (Tauri v2) and updated OpenCode Desktop (Electron and Rune v2) installations across Windows, macOS, and Linux when `cline` or `opencode` is not on `PATH` ([#668](https://github.com/magnitudedev/magnitude/issues/668), [#312](https://github.com/magnitudedev/magnitude/issues/312)).

- [`3dcca06`](https://github.com/magnitudedev/magnitude/commit/3dcca06e8aca36543a08bd472da5e1f76ea9219a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix two decode performance bottlenecks affecting streamed-MoE and tool-enabled coding agents:

  - Freeze load-time `baseline_resident` and `baseline_contended_dma` alongside `baseline_dma` in `GpuLines::bus_baseline()` and scale `DecodeDmaMode::BankOnly` in-place `contended_link` proportionally, preventing runtime block-OLS variance from flipping a suppressed CPU-site gate into a self-reinforcing positive-feedback spiral.
  - Speed up tool-calling grammar decoding across all chat/XML model families with tag-aware `llguidance` slices (`[^<\x00-\x08\x0B\x0C\x0E-\x1F\x7F]+` and `[^<\[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]+`), zero-clone `O(1)` `Matcher::rollback` speculative mask preview with `Masked` reuse and unconstrained `None` fast path, cached `forced_tokens` / deduplicated per-round `proposal_selects`, and zero-allocation selection mask upload.

- [#655](https://github.com/magnitudedev/magnitude/pull/655) [`6c6994b`](https://github.com/magnitudedev/magnitude/commit/6c6994b0263efd3bdb25e76df2d37849a053b016) Thanks [@kuldeeprajput-dev](https://github.com/kuldeeprajput-dev)! - Keep CLI model search filters, sort order, and page size when continuing to the next page.

- [`aebb747`](https://github.com/magnitudedev/magnitude/commit/aebb747a068fa6cabcd749065a623d0dd6aebd0b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate remaining `llguidance` full-trie mask fallbacks and whitespace `bias_cache` thrashing during tool-enabled generation:
  - Absorb redundant adjacent nullable subsets (such as trailing `space` after greedy wildcard scanners) in `magnitude-grammar`'s `Terms::seq` and left-factor shared prefixes in `Terms::alt` so `derivre`'s `SlicedBiasComputer` hits on post-`</think>` free text and code instead of falling back to full-vocabulary trie walks.
  - Remove redundant trailing/surrounding `space` around greedy `until`/`until_one_of` scanners across `qwen3-coder.cpp`, `deepseek.cpp`, `gigachat-v3.cpp`, and `minicpm5.cpp`, and drop subsumed superstring delimiters in `gbnf_excluding_grammar` (`peg-parser.cpp`, recorded as provenance patch `0046`).

## 0.3.37

### Patch Changes

- [`8802ae7`](https://github.com/magnitudedev/magnitude/commit/8802ae7a71a955b49f7d20674785a36c921da4e6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Enforce discrete VRAM reserve ceilings (including Windows WDDM VidMm local reserve and Linux CUDA/Vulkan headroom) during committed admission and elastic bank sizing by proactively reclaiming backed elastic bank slots and returning free pool blocks before device memory enters OS paging or OOM ([#413](https://github.com/magnitudedev/magnitude/issues/413)).

- [`d175840`](https://github.com/magnitudedev/magnitude/commit/d1758406312e4db33251fcd7ee1f8bf4804dc54c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Admit CUDA CE DMA H2D VRAM raw staging for partial elastic expert banks and tighten unreachable `bank.ceiling` bounds to physically reachable device memory so streamed MoE models do not silently disable CE DMA or over-reserve unreachable home-slot ceilings ([#413](https://github.com/magnitudedev/magnitude/issues/413)).

- [`fb4559e`](https://github.com/magnitudedev/magnitude/commit/fb4559e1ac764dc231f31204d20858ace4e1431d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Align partial-offload streamed MoE decode speed estimates (`performance_held_slots_at_depth`) with the fit's placed served-context bank slots instead of projecting extra VRAM residency from a shallower comparison depth, while keeping short-context whole-resident depth projection and multi-sequence feasibility checks intact ([#413](https://github.com/magnitudedev/magnitude/issues/413)).

- [`80d6def`](https://github.com/magnitudedev/magnitude/commit/80d6def44752425e2f00924b90612303fcf02d2c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a process-aborting `Changes::begin` ledger-owner panic on multi-GPU (`P >= 2`) models whose weights fit whole-resident without a streamed expert bank (such as Qwen 3.8 Flash Next 180B Q2_0 on 2× RTX 3090 with MTP enabled): retain `DeviceLedgers` unconditionally in `ResidencyStore` and `ResidentTarget` so `ShardedMeshExecutor` always registers execution-thread ledger `Owner` guards across every rank (and verifies lazy rank-0 drafter/vision component loaders share that owned ledger scope).

- [`eefb42a`](https://github.com/magnitudedev/magnitude/commit/eefb42a3ebd948cfc5a450ae3c32920399e70a1a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a deterministic `HTTP 500: internal engine failure: residency: prefix hit is no longer cached` error when synchronous `CacheKind::Prefix` admission reclaim fires while opening a request that matched a cached prefix (such as multi-turn sessions under Windows WDDM VRAM reserve enforcement):

  - Return borrowed `PrefixHit<'_, S>` views directly from `PrefixCache::lookup` and remove `PrefixCache::entry(hit)`, eliminating the `"prefix hit is no longer cached"` TOCTOU path by construction across both `Service::make_resident` and `admit_sharded_prefix`.
  - Protect the prefix entry actively being opened (`PinnedPrefixes::opening` via `PrefixCache::evict_one_excluding` and an RAII guard) while its `Rc<ResumeState>` is pinned on the stack during `open_state_at`, preventing futile zero-byte eviction of the matched hit while allowing post-open relief to evict it cleanly if `open_state_at` fails with a capacity shortfall.
  - Handle synchronous prefix eviction during `provision` before `StateCeiling` re-checks without asserting on empty unspared entries.

- [`20d0514`](https://github.com/magnitudedev/magnitude/commit/20d05144044702b535f4528afbf113a5d35c6740) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix two Linux/CUDA streamed-MoE issues affecting tight-memory hosts and swapless containers:
  - Credit clean `active_file` page cache uniformly across swapless Linux cgroups (v1 and v2) while keeping the swapless `oom_floor` reserve and non-LRU `file_mapped` invariance, recovering multi-GiB of unmapped GGUF/file cache that was previously trapped in `active_file`.
  - Publish `READY_RING_STAGE_COUNT` directly from `routed_stage_host` (CUDA and Vulkan) instead of re-deriving SM-staged counts on CPU in `DecodeReactor`, fixing a `DECODE_STAGE_SLOTS_MAX (64)` panic on multi-row `direct_tier` speculative verify steps (such as Qwen 3.8 Flash Next) and eliminating a slot-reuse race and `self_gated_experts` telemetry miscount.

## 0.3.36

### Patch Changes

- [`56dc530`](https://github.com/magnitudedev/magnitude/commit/56dc530f80e86634dc57ce7e8a05e9df48729550) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Sort local models by default order, estimated speed (`est. tok/s`), disk size, or name, and sort and filter Explore / Hugging Face results by hardware fit, minimum estimated speed (`≥ 10 / 30 / 60 tok/s`), or size (also available via `magnitude models list --sort` and `magnitude models search --sort --fits --min-speed`).

- [`63a3e42`](https://github.com/magnitudedev/magnitude/commit/63a3e4236c155d1e39169969410921aa122700bd) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Allow hiding any downloaded model from model selection without deleting its files ([#641](https://github.com/magnitudedev/magnitude/issues/641)):

  - Allow `magnitude models hide <model-id>` and `HideModel` RPC to hide Magnitude-downloaded models (as well as externally found models) while keeping their files, drafters, and settings intact; clean up `models.hidden` when a hidden downloaded model is later removed.
  - Add `--hidden` flag to `magnitude models list` alongside `--all` to show hidden models, and resolve explicit loads/inference requests for hidden models immediately in ICN without waiting on skipped background assessments (respecting pinned fixed context choices).
  - Add `Hide model` to the row `⋯` menu for all downloaded models in the Desktop/Web UI, enrich the expandable `Hidden` disclosure below the model list with a `Hidden` badge, quant/size details, one-click `Show`, and optional deletion, and offer one-click `Show in Your models` in Explore for already-downloaded hidden models.

- [`ee92098`](https://github.com/magnitudedev/magnitude/commit/ee920980434c729ecaa0f823b12b5dd6beb60590) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix multi-GPU streamed MoE VRAM budget parity between assessment and load planning so 2× 8 GB setups preserve exact per-rank banked overhead, match KV/head-state sizing, and report pooled multi-GPU shortages instead of falling back to single-card searches ([#453](https://github.com/magnitudedev/magnitude/issues/453)).

- [`60d84a6`](https://github.com/magnitudedev/magnitude/commit/60d84a612c6c15efdb30cdfc0c6eb4b2828814f2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan RADV unified APU coherency and Linux TTM memory overcommit follow-ups on issue [#612](https://github.com/magnitudedev/magnitude/issues/612):

  - Emit Device-scope `devicecoherent` (`MakePointerAvailable`/`MakePointerVisible` + `NonPrivatePointer`) on `routed_output_coherent_u16` and `routed_output_arrival_u32` in `vulkan/routed_output.comp` (matching `ROUTED_OUTPUT_ARRIVE_LAST`'s `gl_ScopeDevice` barriers and `lib/streaming/control.glsl`), and add per-core `SeqCst` write-combining buffer drains after `seismic-io` bounced reads into `vkMapMemory` sinks (`file.rs`, `uring.rs`) and `experts/site.rs` host writes.
  - Enforce the Linux `amdgpu` DRM aggregate pool ceiling (`mem_info_vram_total + mem_info_gtt_total`) inside opened Vulkan `Memory` headroom and block admission so overlapping RADV APU heaps cannot double-count free TTM room or spill past `ttm.pages_limit`, reserve proportional GTT submission headroom on multi-heap unified APUs instead of collapsing to 34 MiB on 512 MiB carve-out APUs, and disable whole-model `startup_fallback` above live headroom on `UnwiredUnified` APUs.

- [`c6c6c25`](https://github.com/magnitudedev/magnitude/commit/c6c6c25edaf5e42f3dadfacf10080a1bad9b78f7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate leftover macOS/Metal `magnitude_memory_reading` ERROR log spam (`the ledger holds bytes in RAM that the store's use does not`) under unified RAM ([#614](https://github.com/magnitudedev/magnitude/issues/614)):

  - Unify per-process residency reconciliation into a single owner (`reconcile_own_residency`) shared by `State::read` and `Estimate::reconciled_cold_supply`, crediting exact per-process macOS compression (`task_vm_info.compressed`, `own_reclaimed.exact == true`) against advisory `HostGrant::Wired` (`MTLResidencySet`) allocations even when other apps' IOGPU memory (`others_iogpu`) masks a residency lapse behind `ceiling.wired >= wired_own` (`unwired == 0`).
  - Enforce the physical RAM conservation bound (`cold_reclaimable <= immediate_used - (resident + stored)`) unconditionally in `reconcile_unobserved_cold_supply` and `State::cold_supply` (including when `pageable_resident == 0`), preventing 1 s `host_statistics64` snapshot skew and masked-lapse inactive pages from pushing `used < resident` while preserving genuine `accounting_violations` detection whenever `resident > immediate_used`.

- [`b51d1fc`](https://github.com/magnitudedev/magnitude/commit/b51d1fccf5c659d911de58b7f3977a424e78b485) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix two follow-up regressions surfaced on issue [#620](https://github.com/magnitudedev/magnitude/issues/620):

  - Distinguish transiently pinned/in-flight expert bank slots (`ShrinkOutcome::Unavailable`) from permanently quarantined slots (`ShrinkOutcome::AtFloor`) during synchronous bank reclaim (`SyncReclaim`), adding bounded event-driven retries and reporting `ReclaimOutcome::Pending` (with timed scheduler reread wakeups when idle) instead of falsely returning `AtFloor` and permanently excluding the elastic expert bank from capacity relief.
  - Wait for pending hardware measurement / model assessment before refusing a fixed context size in `magnitude models context <id> <size>` (and `addHuggingFaceModel` / `sync`), preventing false `"That context size needs more memory than this computer can provide."` errors under conservative unmeasured bounds.

- [`276eab8`](https://github.com/magnitudedev/magnitude/commit/276eab8dbfe28b4d7d765bd01e035fdb47b9e8d8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support combining `tools` with `response_format` (`json_schema` and `json_object`) on `/inference/v1/chat/completions` and `/v1/responses` across all chat template handlers and the generic autoparser, composing `tool_calls | response_format` under `tool_choice: auto`, enforcing tool calls under `required`, and guarding output schema conformance on tool-call turns ([#644](https://github.com/magnitudedev/magnitude/issues/644)).

- [`1d448a9`](https://github.com/magnitudedev/magnitude/commit/1d448a9576a972540a035bb53da3dde73c4c94f7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Bound unscored (`B = 0`) selected-read `attention_prefill` tuning contexts to `(top + 1) * block - 1` tokens and partition prefill workload demand between unscored and scored (`B > 0` WorkList) units, preventing Vulkan RADV GPU hangs from tuning unselected `attention_prefill` at impossible 65K/1M contexts on selected-attention models like GLM-5.3-Flash ([#648](https://github.com/magnitudedev/magnitude/issues/648)).

- [`575f284`](https://github.com/magnitudedev/magnitude/commit/575f28463f768076b72297e19df64eebe7363d3f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Relax the Vulkan device admission floor so `workgroupMemoryExplicitLayout8BitAccess` is no longer required (only base, 16-bit, and scalar explicit workgroup layout are required, and 8-bit access is enabled in `vkCreateDevice` only when reported supported), remove the unused `seismic_shared_u8` (`uint8_t`) Vulkan group-memory view, and forbid `OpCapability WorkgroupMemoryExplicitLayout8BitAccessKHR` in the Vulkan SPIR-V contract so Qualcomm Adreno X2-90 and other GPUs lacking 8-bit explicit workgroup layout can pass Vulkan admission and pipeline creation safely ([#653](https://github.com/magnitudedev/magnitude/issues/653)).

- [`3285f37`](https://github.com/magnitudedev/magnitude/commit/3285f3705ed7c24882feea99b44b3fc85097ab2e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Accept ECMA-262 regex patterns (such as `\0` escapes in Claude Code's `Artifact` tool) in JSON schemas and ignore non-custom Anthropic server/built-in tool declarations (such as `web_search_*`) on local Anthropic Messages endpoints ([#639](https://github.com/magnitudedev/magnitude/issues/639)).

- [`fb688ff`](https://github.com/magnitudedev/magnitude/commit/fb688ff526740758f858948ad32f510fd111775a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Allow streamed MoE prompt passes to scale beyond the 16-32 launch tile floor on high-memory hosts (such as 128-512 GB Apple Silicon systems) whenever the prompt working set stays within 30% of serving room, retains at least 70% of settled bank slots, and satisfies `2 * evicted_bytes <= unresident_bytes` ([#645](https://github.com/magnitudedev/magnitude/issues/645)).

## 0.3.35

### Patch Changes

- [`60f1ffe`](https://github.com/magnitudedev/magnitude/commit/60f1ffe3ef4535039a346dae6ed754c601c3d484) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix discrete-GPU streamed MoE VRAM sizing, prefill deadlocks/stalls, drafter placement & adaptive yield thrashing, and `enable_thinking` API compatibility ([#413](https://github.com/magnitudedev/magnitude/issues/413)):

  - Wake the sleeping residency watcher immediately after posting `Ask::BeginRehome` / `Ask::Place` between flights (`watcher/resize.rs`), prevent `reclaim_victims_for_scratch_dma` from evicting kept experts out of complete/settled (`POLICY_RESOLVED == 1`) host tiers mid-flight (`host_records.rs`, `directory/mod.rs`), settle completed `LinkMover` batches in `Requests::pass` when awaiting a prompt-group lease (`requests.rs`, `scratch.rs`), and preempt background `telemetry.feed_while` on `traffic_held()` so synchronous admission bank reclaim completes in ~1.5 ms instead of stalling 8–12 s behind queued telemetry (`watcher/residency.rs`).
  - Unify `max_drafting_slots` and `max_prefill_rows` step-down in `execution_plan.rs:place()` for streamable MoE models and cap block-drafter drafting slots on streamed banks (`planning/execution_plan.rs`), plus capacity-aware `block_bytes_for_capacity` pool block sizing (`seismic/memory/src/pool.rs`, `planning/bank/mod.rs`) so 16 GB GPUs with DFlash2 fit `WholeForm::Resident` (`0 B` SSD reads) while streamed banks recover ~450 MiB VRAM across heterogeneous quant pools.
  - Credit reclaimable non-bank `StatePool` `CacheKind::Spare` and `prefix_unlocked_spare` in the ledger (`memory/ledger/state.rs`, `memory/ledger/estimate.rs`), avoid charging one-time cold CUDA graph capture to `IdleClass` rebuild cost (`domain/state.rs`), and price partial-bank marginal eviction and `Streamed -> Resident` cliff coalitions cleanly (`domain/serving_heap.rs`).
  - Keep DFlash2 feature taps active on plain decode rounds while live (`generation/src/mtp.rs`, `domain/queue.rs`) to prevent skipped-token KV blindness on re-probe, defer multi-row neural verify and skip cold-SSD timing pollution during `cover_reading` (`generation/src/draft_control.rs`), reset per-request `plain_streak` / `neural_streak` in `DraftController::new`, and gate Trigger A so resident models never take mid-request park stalls and streamed banks only park when freeing meaningful bank slots or unlocking `Whole` (`domain/serving_heap.rs`).
  - Move CUDA whole-sequence `BatchMemOp` generation values into `word_bound` for Tier-2 `ReplayUpdate::WordsOnly` updates (`seismic/backends/cuda/src/direct.rs`, `seismic/runtime/src/native/cuda.rs`).
  - Accept matching top-level `enable_thinking` and `chat_template_kwargs.enable_thinking` in `/v1/chat/completions` while still rejecting conflicting values (`serving/src/chat.rs`, `chat/src/templates.rs`).

- [`a6bc094`](https://github.com/magnitudedev/magnitude/commit/a6bc0943a95bfa846feea0c4d56b5dc9b468dc1f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix clean service shutdown crashes on Linux/macOS: treat signal-terminated ICN exits during expected shutdown as clean retirement rather than unexpected crashes, give ICN a 3s graceful shutdown window before escalating to SIGKILL, and attach a baseline error listener to the Unix owned-control Duplex channel so tearing it down does not throw Bun's unhandled `AbortError` ([#421](https://github.com/magnitudedev/magnitude/issues/421)).

- [#627](https://github.com/magnitudedev/magnitude/pull/627) [`4bae800`](https://github.com/magnitudedev/magnitude/commit/4bae800a9ad1d91bc87f391f58f94dbbc6e090a4) Thanks [@MSedgeMC](https://github.com/MSedgeMC)! - Ask a growing GGUF header prefix only for the bytes it still needs: a read ending inside a fixed-width field counted the whole field again, so `Prefix::minimum` could exceed the bytes left in a valid file and a remote header read could refuse it as truncated ([#437](https://github.com/magnitudedev/magnitude/issues/437)).

- [`16674d8`](https://github.com/magnitudedev/magnitude/commit/16674d8215e6613047b24db68ffa7f16d996067d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix host-to-device memory visibility races on boundary-parked Vulkan unified-memory MoE expert banks (`Placer::Bank`, `Contract::Upload`): clamp CPU-written `LandingMap::Bank` publications (`map_reached`, `map_from`) to `unbegun`, guard in-flight lent-record relocations, fence host-repointed `SlabTensor` growth at `next_unbegun` on `!parks_in_kernels` backends, and drain x86 write-combining store buffers (`SeqCst`) after mapped `Contract::Upload` writes ([#612](https://github.com/magnitudedev/magnitude/issues/612)).

- [`fec370e`](https://github.com/magnitudedev/magnitude/commit/fec370e0a23b9d6597a97adacd0b04157f08480e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Place bundled Windows MSVC runtime DLLs in `bin/` beside `magnitude-inference.exe` so the Windows loader binds them ahead of older copies in `C:\Windows\System32`, and define `_DISABLE_CONSTEXPR_MUTEX_CONSTRUCTOR` for Windows MSVC C++ builds to prevent `0xC0000005` startup crashes on machines with `MSVCP140.dll < 14.40` ([#613](https://github.com/magnitudedev/magnitude/issues/613)).

- [`fade74e`](https://github.com/magnitudedev/magnitude/commit/fade74e33ede7f23d341ccaaa22cc5d22f309a6f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix live memory adaptation during model preview/load and request-state admission under memory pressure ([#620](https://github.com/magnitudedev/magnitude/issues/620)): preserve baseline OS working-set headroom in macOS Metal static budgets, adapt `Auto` context rungs (preserving `Auto` speculative drafters down to 32K before shedding to standalone) when live RAM is below static capacity, stop transient OS memory jitter or elastic boundary caps from blocking mandatory request-state reservations, wait when backed reclaimers are busy between flights, and classify transient live OS shortages as retryable `503 insufficient_memory` instead of permanent `400 context_exceeds_memory`.

- [`56b0ae2`](https://github.com/magnitudedev/magnitude/commit/56b0ae285b10c710cef72d773b55c0ee74932c3e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Return HTTP 413 (`request_too_large` on Anthropic endpoints) for over-limit JSON request bodies instead of 400 ([#436](https://github.com/magnitudedev/magnitude/issues/436), [#625](https://github.com/magnitudedev/magnitude/issues/625)).

- [`b4794a6`](https://github.com/magnitudedev/magnitude/commit/b4794a6eeaa138fff2d3878c19d4987d10c55725) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix CUDA NVRTC compilation failure in `stream_mix_down` when `down_weight` or `inject_weight` is quantized (e.g. `q8g32s@mma16` on Qwen 3.8 / Qwen 4 models with CUDA 13 NVRTC on Blackwell `sm_121` / RTX N1X Spark) by making the `ConcatDense16` branch in `mix_gemm` template-dependent so it is not instantiated for non-matching or quantized weight types ([#629](https://github.com/magnitudedev/magnitude/issues/629)).

- [`d6b8c99`](https://github.com/magnitudedev/magnitude/commit/d6b8c992bbf2750ea567f9236ccda4a7ad5674c5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix split-unified memory handling on Windows ARM64 RTX Spark N1X systems (and other split-carveout unified CUDA GPUs) so expert banks allocate from the dedicated GPU pool instead of exhausting host RAM, track live carve-out and WDDM commit headroom, and clamp `EFFECTIVE` unified memory by `--ram-max`.

- [`a7bcad4`](https://github.com/magnitudedev/magnitude/commit/a7bcad4c408d213f38bdc4f6d02cc504719405bb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix deep-context prefix cache thrash where short leaf checkpoints, optimistic resident prefill priors, and unchecked idle bank reclaim loops could evict active conversation KV caches right after turn end ([#632](https://github.com/magnitudedev/magnitude/issues/632)).

- [`baa17e6`](https://github.com/magnitudedev/magnitude/commit/baa17e60a70f1799c8ea77a14f495794be0a0d69) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Classify CUDA stream, copy, and transfer `CUDA_ERROR_OUT_OF_MEMORY` failures as capacity refusals (`DeviceRefused`) instead of submission errors, and drain partial copy-only ordered moves on failure so pool block vacation defers cleanly under memory pressure instead of panicking cache reclaim ([#634](https://github.com/magnitudedev/magnitude/issues/634)).

- [`fc4032e`](https://github.com/magnitudedev/magnitude/commit/fc4032ecba81c3a48bae3c3277d37747e986ba14) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix five stability and memory issues surfaced in `v0.3.35` pre-release verification:

  - Fix Linux Bun 40-second shutdown hang by switching the Unix owned-control `fd 3` channel to `Bun.file(3)` stream/writer and explicit Effect teardown exit.
  - Disable whole-model `startup_fallback` above live VRAM on discrete GPUs so external GPU allocations cleanly step down to elastic streaming instead of hitting `CUDA_ERROR_OUT_OF_MEMORY` on prefill.
  - Scope `seismic-lang` thread-local polynomial and prover caches (`NORMAL`, `EXACT`, `WORLDS`) to `ExprArena` lifetime to eliminate the monotonic `+62 MiB/cycle` `magnitude-inference serve` parent RSS leak.
  - Cap concurrent symbolic-planner model preparations process-wide across RPCs with a cancellation-safe permit semaphore and heap trim so opening `Models` / `Explore` on 8 GB systems no longer OOMs or livelocks.
  - Poll CUDA `Front(L)` completion during streamed prefill sync waits and harden Windows WDDM streamed-MoE pool frees, host-gated batch events, and VidMm local cache headroom (`1024 MiB` on 6–8 GB GPUs) to prevent prefill deadlocks, GPU wedges, and VidMm paging stalls.

- [#622](https://github.com/magnitudedev/magnitude/pull/622) [`0bbbf54`](https://github.com/magnitudedev/magnitude/commit/0bbbf5483803ab6397af9cf3709e10eb61e0e0fc) Thanks [@maddavo](https://github.com/maddavo)! - Let Windows users choose where to install Magnitude and keep that location for updates and uninstall.

## 0.3.34

### Patch Changes

- [`37f29d7`](https://github.com/magnitudedev/magnitude/commit/37f29d776e535d741a9c83b373305e47c1652ba0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Switch DeepSeek V4.1 Flash 1214 catalog variants (`IQ2_XXS`, `IQ3_XXS`, `MXFP4`), multimodal projector, and `DSpark` drafter to official Magnitude GGUF quants (`magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF`).

- [`e4a32a3`](https://github.com/magnitudedev/magnitude/commit/e4a32a3606df0c810a27e24704331a4ff252f86a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent inference workers from running blocking Vulkan/GPU userspace teardown or disk cache flushes after answering `Unloaded`, and separate the residency controller's pre-answer shutdown timeout from its post-answer OS process exit bound so large model unloads do not trip false `worker_unresponsive` force-kills ([#421](https://github.com/magnitudedev/magnitude/issues/421)).

- [`497d40e`](https://github.com/magnitudedev/magnitude/commit/497d40e233ab0317a8fe2d7fb0ceecd4a908bbbe) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Enable multi-GPU sharding for multi-stream HyperConnections models with sublayer-tapping separate drafters (such as Qwen4 + DFlash2) by exporting rank 0's mixed sublayer inputs into draft taps, and fix double-counted pooled-VRAM multi-GPU streamed speed estimates and floor-speed scaling in assessment.

- [`dbbb5c1`](https://github.com/magnitudedev/magnitude/commit/dbbb5c1c518a291bf73125db779bcb5e400cb6b5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix macOS/Metal memory reconciliation errors (`magnitude_memory_reading` / `"Allocation and resident usage could not be reconciled."`), ~40–49% expert bank capping, and N-gram table collapse under desktop memory load ([#614](https://github.com/magnitudedev/magnitude/issues/614)):

  - Resolve `HostGrant::Wired` unwired shortfalls (`unwired = wired_own - ceiling.wired`) before computing `pageable`, `nonresident`, and `cold_supply` in `memory::ledger::State::read`, so compressed unwired Metal pages (`task_vm_info.compressed`) credit `nonresident` accurately instead of clamping to `0`.
  - Default `others_wired` to `0` (not `ceiling.wired`) when `ceiling.wired < wired_own` before any prior `wired_others` reading, preventing our own GPU-wired allocations from halving `wired_grant`.
  - Bound `cold_reclaimable` by physical RAM conservation (`immediate_used - resident`) whenever the process holds unwired/pageable resident pages and the OS cannot isolate `own_cold` (macOS), sharing that single-owner reconciliation across `State::cold_supply`, `live_wired_bank_headroom`, and `magnitude hardware` (`merge_resident`).
  - Separate disk swap (`HostSample::swap_used`, macOS `vm.swapusage.xsu_used`) from in-RAM compression (`evicted_anon`) so normal macOS in-RAM compression of idle desktop apps under `Normal` pressure does not false-fire `step_compression_harm`, admit reconciled swap-free in-RAM `cold_reclaimable` for elastic Metal caches under `Normal` pressure (while preserving `Warn`/`Critical` vetoes, swap-growth guards, active-decompression thrash protection, and Linux/Windows swap exclusion), trim only the unbacked overshoot on multi-GB growth bursts without double-subtracting (`!step.harmed`), and exclude returning `bank_spare` from `held_non_yielding` so `Experts` shrinks never cascade-crush `CacheKind::Table`.

- [`b1d24e4`](https://github.com/magnitudedev/magnitude/commit/b1d24e404803410231a68f9afcb9cac169e2e550) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add runtime Vulkan `float16_arithmetic` and `logical_subgroup_ops` capability probes (automatically falling back to software FP16 when hardware FP16 arithmetic fails bit-exact IEEE-754 verification, and re-running probes automatically when upgrading to a new probe revision on already-measured hosts) and reserve bounded submission/driver headroom on `DEVICE_LOCAL` heaps of multi-heap integrated APUs to prevent `amdgpu_cs_ioctl` OOM (`VK_ERROR_DEVICE_LOST`, [#615](https://github.com/magnitudedev/magnitude/issues/615)).

- [#611](https://github.com/magnitudedev/magnitude/pull/611) [`118d6a9`](https://github.com/magnitudedev/magnitude/commit/118d6a93c1e1d311fdfba02331ad3ab3315e7489) Thanks [@yezhengli-Mr9](https://github.com/yezhengli-Mr9)! - Deduplicate equivalent automatic model location paths with trailing directory separators during model discovery.

## 0.3.33

### Patch Changes

- Fold integrated GPU BIOS carve-out memory domains (`device-memory:uuid:...`) into the canonical `system` domain across hardware, allocations, streamed expert bank tiers, and assessments so streamed MoE models on Linux/Windows APUs (e.g., AMD Radeon 780M, Strix Halo) load and display status cleanly ([#612](https://github.com/magnitudedev/magnitude/issues/612)).

- [#594](https://github.com/magnitudedev/magnitude/pull/594) [`3711504`](https://github.com/magnitudedev/magnitude/commit/37115040760cab34c5e02a0ec7468d60248d17e9) Thanks [@MSedgeMC](https://github.com/MSedgeMC)! - Add `magnitude completion <bash|zsh|fish|powershell>` to generate shell completion scripts from the command tree.

- [#250](https://github.com/magnitudedev/magnitude/pull/250) [`ebea931`](https://github.com/magnitudedev/magnitude/commit/ebea931a08d302d6d80a568c9abb410763e13a77) Thanks [@Abhishek-B-R](https://github.com/Abhishek-B-R)! - Connecting Codex no longer writes its settings into a multi-line value (such as developer_instructions) when a line inside it starts with a bracket.

- [`c5f55ba`](https://github.com/magnitudedev/magnitude/commit/c5f55babc1d09dbc75b668de55e9b79fa1b10f17) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Allow `SEISMIC_NVRTC_DIRECTORY` on Linux and Windows x64 to load CUDA 13 NVRTC (`libnvrtc.so.13` / `nvrtc64_130_0.dll` and matching builtins) in addition to CUDA 12 while preserving the strict bundled NVRTC contract for official installations ([#605](https://github.com/magnitudedev/magnitude/issues/605)).

- [#567](https://github.com/magnitudedev/magnitude/pull/567) [`02f23d0`](https://github.com/magnitudedev/magnitude/commit/02f23d02cf63f2086f1d1c91bcdf087b382ce16d) Thanks [@quentinwolf](https://github.com/quentinwolf)! - The chat model picker and Settings → Chat share a model search; Settings → Chat lists models loaded first and A–Z in a wider picker marking custom settings, and each model's ⋯ menu on the Models page opens its chat settings.

- [#526](https://github.com/magnitudedev/magnitude/pull/526) [`56f1d31`](https://github.com/magnitudedev/magnitude/commit/56f1d316cb333f7121e78ce8ad20ac34168c35a2) Thanks [@zozo123](https://github.com/zozo123)! - Bound concurrent inference protocol requests to 16 across the Chat Completions, Responses, and Anthropic routes, shedding excess load before its body is read with retryable overload refusals (`503 overloaded` for OpenAI routes, `529 overloaded_error` for Anthropic routes, with `Retry-After: 1`) instead of buffering up to 32 MiB per unbounded request ([#434](https://github.com/magnitudedev/magnitude/issues/434)).

- [`ef82ddc`](https://github.com/magnitudedev/magnitude/commit/ef82ddc831a2e0992412403c42b1fe80e53c65cf) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix `expert-requests` panic (`AdoptFence::wait called inside a no-blocking-allocation scope`) on streamed MoE models right after host-tier memory release (`holding=Host`) ([#527](https://github.com/magnitudedev/magnitude/issues/527)):

  - Replace blocking `HostOverflow::copy_from_tier` and `HostOverflow::copy_to_tier` (which called `Records::hold` -> `Tensor::wait_adopted` inside `residency::lock` / `NoBlockingAllocationGuard`) with non-blocking `try_copy_from_tier` and `try_copy_to_tier` backed by `Records::try_hold`.
  - Update `Residency::capture_to_overflow` to skip unsettled slabs cleanly, `Prefetch::read_ahead` to release unsettled claims without removing the overflow entry, and `Decode::resume` to fall through to the asynchronous landing path whose worker thread safely awaits `AdoptFence` outside `NoBlockingAllocationGuard`.
  - Eliminate remaining `Records::hold` calls inside `NoBlockingAllocationGuard` in `Prefetch::demand` (`t.staging.tensor(...)`) and `ExpertSource::request` / `request_per_tensor` (`try_hold` returning `Err` if unsettled).

- [`4c76fd8`](https://github.com/magnitudedev/magnitude/commit/4c76fd835e85db5ecdd9d7c87bf9c431bafe70c8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix non-finite outputs on Metal 4 NAX (M5) for quantized `INT8` projections (`mxfp4g32`, K-quants, etc.) when activations overflow FP16 scales (such as Ergo `ReluSquared` routed experts) by enabling the exact F32 exceptional-group fallback across all INT8-admitted weight formats and guarding biased `block_sums` overflow, and fix multi-window streamed `routed_expert_norm` dimensioning and active-window gating across all backends ([#606](https://github.com/magnitudedev/magnitude/issues/606)).

- [`1ef4ab1`](https://github.com/magnitudedev/magnitude/commit/1ef4ab12942ee7bcbb8ed1e8cc27d97ee317472f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Include sparse-indexer row-tiling chunk tags in `HeadGroupKey` so built-in MTP heads with selected reads (e.g., Qwen3.8-Flash-Next at 262K context) certify cleanly across the 128 MiB row-tile boundary.

- [#550](https://github.com/magnitudedev/magnitude/pull/550) [`d17ee20`](https://github.com/magnitudedev/magnitude/commit/d17ee20a29c59adc6d4433c5010ab8717d1c4b32) Thanks [@RafaelK-F](https://github.com/RafaelK-F)! - Fix model downloads into a folder on an exFAT or FAT32 drive, which cannot link a snapshot entry to its blob: the verified blob is moved into the entry, inside the snapshot's stage so the snapshot is published whole, and recorded in `blobs/<key>.relocated`, a file of the model store, so a download is stored once and a failed or interrupted publication never discards a downloaded blob. Snapshot resolution, package presence, retries and removals honour the record, and deleting a snapshot frees its entries' bytes even while another snapshot keeps the same content. Only a second snapshot keeping the same content copies it, locally, through the same space, cancellation and integrity checks as a download. On FAT32 a model with a file over 4 GiB is refused before it downloads, saying why.

- [#537](https://github.com/magnitudedev/magnitude/pull/537) [`2fa4678`](https://github.com/magnitudedev/magnitude/commit/2fa46789207c6a34c6d7e92cc748fa4a0e0dc29c) Thanks [@RafaelK-F](https://github.com/RafaelK-F)! - Fix the model folder failing with `inventory I/O failed: Could not open model storage … failed to initialize model inventory` on Windows exFAT/FAT32 drives and SMB network shares: the shared on-disk store (`seismic_io::Store`) no longer requires NTFS POSIX rename/delete semantics. The volume's own `FILE_SUPPORTS_POSIX_UNLINK_RENAME` flag decides how a file readers hold open is replaced: atomically (NTFS, POSIX, unchanged) or by setting the old version aside first, which lockless readers read while the new one moves into place, and which a crash between the two renames leaves to be put back instead of lost: every writer, listing, hold and sweep of a record finds or restores that version first, and nothing a reader may hold open is deleted under its own name.

- [`bf06f8e`](https://github.com/magnitudedev/magnitude/commit/bf06f8e37dc516b333047be1ac39088441fc4f33) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows `magnitude update` and `install.ps1` `EPERM` failures when renaming `.staging-<version>` by waiting for the staged `--version` check process to exit cleanly, retrying transient Windows file-lock errors (`EPERM`/`EBUSY`/`EACCES`/`ENOTEMPTY`) with bounded backoff across staging/target/current swaps, and reporting an actionable error if a running Magnitude process or antivirus scanner keeps locking the folder.

- [#249](https://github.com/magnitudedev/magnitude/pull/249) [`226db9d`](https://github.com/magnitudedev/magnitude/commit/226db9d343b32756e0ac1ba933494cac4e876bb8) Thanks [@Abhishek-B-R](https://github.com/Abhishek-B-R)! - Keep a symlinked harness configuration file (from a dotfiles checkout, for example) linked when Magnitude connects or disconnects that harness, instead of replacing the link with a standalone copy.

- [#597](https://github.com/magnitudedev/magnitude/pull/597) [`f33b9e4`](https://github.com/magnitudedev/magnitude/commit/f33b9e411fdf045861f66615945db3a3934cc07c) Thanks [@MSedgeMC](https://github.com/MSedgeMC)! - Omit build identity fields from unauthenticated /health responses when authorization is enabled.

- [#577](https://github.com/magnitudedev/magnitude/pull/577) [`7a8d497`](https://github.com/magnitudedev/magnitude/commit/7a8d497aa0f88c7cb132e622e9145e6cb3261481) Thanks [@zihaomu](https://github.com/zihaomu)! - Reuse host conversion ranges so streamed experts can start uploading sooner after a file read.

## 0.3.32

### Patch Changes

- [#595](https://github.com/magnitudedev/magnitude/pull/595) [`1d03f4e`](https://github.com/magnitudedev/magnitude/commit/1d03f4e365d6778beeba8be99eacea9ee42300c3) Thanks [@PohpeDJH](https://github.com/PohpeDJH)! - Document `magnitude memory`, `magnitude models context`, and configurable service/engine ports in `magnitude docs`.

- [`6b19314`](https://github.com/magnitudedev/magnitude/commit/6b193145bbade5cc153b0827a0c29135e634639b) Thanks [@anerli](https://github.com/anerli)! - Add native vision projector (`deepseek41v`) support for DeepSeek V4.1 Flash across Metal, CUDA, Vulkan, and CPU, including `FramedTokenBudget` image preprocessing (`ImageOps.pad` centered on gray 127 with patch-raster BF16 normalization), zero-padded 3×3 `F.unfold` cell interleave in `vision_norm`, on-device learned feature framing (`vision_frame` for `img_start`, per-row `image_newline`, and `img_end`), and single-placeholder `<｜deepseek_image｜>` multimodal input preparation.

- [`6de68b3`](https://github.com/magnitudedev/magnitude/commit/6de68b3825aa880bd3a6b002c224b5f7d8f19670) Thanks [@anerli](https://github.com/anerli)! - Fix Linux unwired-UMA (e.g. NVIDIA DGX Spark / GB10) streamed expert-bank growth prematurely stopping or losing clean file-cache headroom by:
  - separating sustained zero-allocation-in-flight quiet-interval PSI stall confirmation (`HostSample::psi_stall_us`, `GrowthMode::{Startup, Serving}`) from admissible capacity (with live `evicted_anon` swap deduction) and fixing `PsiTracker` so sub-10ms polls preserve the prior valid window instead of falling back to 10-second `avg10`;
  - removing the broken `Mapped - Shmem` / `file_mapped - shmem` subtraction from Linux `clean_cache` (since `NR_FILE_MAPPED` includes non-LRU driver mappings like `cuMemAllocManaged` that wiped clean file LRU cache to 0) while excluding `active_file` on swapless hard cgroups alongside `oom_floor`.

## 0.3.31

### Patch Changes

- [`3affa64`](https://github.com/magnitudedev/magnitude/commit/3affa6421e4c7340da44356c653a0e3dfbd425bb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Update DeepSeek V4.1 Flash catalog entries to the 2026-12-14 release (AtomicChat GSQ-RCO IQ2_XXS, AD-Q3_K, AD-MXFP4, BF16 vision projector, and DSpark drafter) and generalize tier-0 GSQ-RCO recommendation matching.

- [`1c94f53`](https://github.com/magnitudedev/magnitude/commit/1c94f532e4b2ab9b115f77ddd864c66c0fddefc5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix Windows 11 unified-memory Vulkan (e.g. AMD Strix Halo with VGM enabled) miscalculating free dedicated VRAM as unused supply once dedicated `DEVICE_LOCAL` memory is filled, preventing phantom elastic expert-bank growth into `Vulkan allocation refused` / HTTP 503 `overloaded` failures ([#568](https://github.com/magnitudedev/magnitude/issues/568)).

  - Report per-heap Vulkan overcommit and largest single-heap admissible room through `reconcile_driver_memory` and poll live unified Vulkan heap headroom per block during elastic bank growth so mid-growth WDDM budget drops or cross-heap fragmentation stop cleanly before refusing allocations ([#568](https://github.com/magnitudedev/magnitude/issues/568)).
  - Normalize unified-memory Vulkan `HeapReserve` submit/import refusals to `DeviceMemory` instead of `HostStaging` and escalate repeated mid-submit capacity relief (`1x`–`16x`) so multi-GiB WDDM budget shortfalls recover cleanly ([#568](https://github.com/magnitudedev/magnitude/issues/568)).

- [`2729fd9`](https://github.com/magnitudedev/magnitude/commit/2729fd9528f70605373f6b3498da71a412b410f4) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Distinguish Windows `WSAEACCES` (10013) reserved port range failures (Hyper-V / WinNAT `excludedportrange`) from port-in-use conflicts when nothing is accepting connections on the service port, surfacing the OS error code, `netsh int ipv4 show excludedportrange protocol=tcp` hint, and port configuration options instead of falsely reporting the port as already in use ([#572](https://github.com/magnitudedev/magnitude/issues/572)).

  - Allow configuring the main Magnitude HTTP server port via `network.port` in `config.json` or the `MAGNITUDE_PORT` environment variable (defaults to `10100`), shared consistently across Desktop, CLI, and the ACN service ([#572](https://github.com/magnitudedev/magnitude/issues/572)).

- [`ad72ad8`](https://github.com/magnitudedev/magnitude/commit/ad72ad8762077a0b93931b89492fe130fef24f87) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix multi-GPU memory limits with a shared `vram` cap in `config.json` so setting one GPU to **Auto** and clicking **Apply** clears the shared `vram.maxBytes` fallback while preserving per-GPU caps on the remaining GPUs ([#584](https://github.com/magnitudedev/magnitude/issues/584)).

  - Preserve image, text, and PDF attachments (including image-only messages) when clicking **New chat** under a `context_length_exceeded` error, carrying over in-memory uploads or reloading stored attachments into the new chat composer draft ([#582](https://github.com/magnitudedev/magnitude/issues/582)).

- [`fcb3240`](https://github.com/magnitudedev/magnitude/commit/fcb3240c35546c55f1a8cdb95c052846f07ed212) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix ~14× prompt-processing slowdown when resuming from a post-generation prefix cache checkpoint (such as multi-turn agent loops replaying unchanged assistant `reasoning_content`) with DFlash / DFlash2 or MTP speculative drafters ([#586](https://github.com/magnitudedev/magnitude/issues/586)).

  - Flush any trailing host drafter rows (`pending` / `OpenFeature::Host`) before resumed prompt prefill begins and preserve on-device priming across skipped drafter rounds (`skipped > 0`) for DFlash, MTP, and fronting MTP across all backends ([#586](https://github.com/magnitudedev/magnitude/issues/586)).

- [`3a23632`](https://github.com/magnitudedev/magnitude/commit/3a236325362fbe94a1669ab4272632bc6947b2a8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan intra-batch transfer read-after-write hazard (`SYNC-HAZARD-READ-AFTER-WRITE` when seeding expert bank slots from scratch ring in `TransferQueue::copy_after` and `DirectBatch::transfer`) that could copy stale/corrupted expert weights into resident VRAM slots and trigger `sampling distribution is nonfinite` on Linux RADV/RDNA4 ([#587](https://github.com/magnitudedev/magnitude/issues/587)), and guard boundary-parked Vulkan `DeviceLanding::converted` against releasing staging before submission completion.

- [`d110290`](https://github.com/magnitudedev/magnitude/commit/d110290b38e7e5563d952d67ff4ea0d848482ad2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Resolve `magnitude memory set --device N`, `magnitude memory show`, `magnitude hardware`, and UI GPU memory views through the same canonical active-first GPU ordering as `magnitude devices list` and `magnitude devices set`, preventing VRAM limits from being written to the wrong GPU when the active GPU is not at raw index 0 ([#588](https://github.com/magnitudedev/magnitude/issues/588)).
  - Format copy-pasteable CLI context arguments with binary `k`/`m` suffixes only for exact binary multiples and exact token counts otherwise (e.g. `131000` instead of `131k`), and list the exact copy-pasteable context sizes in `invalid_context_rung` errors so suggested context values always round-trip and pass validation ([#589](https://github.com/magnitudedev/magnitude/issues/589)).

## 0.3.30

### Patch Changes

- [`e103c75`](https://github.com/magnitudedev/magnitude/commit/e103c75c2939b588d16ec24ca5a20c1e536c03e9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add configurable RAM and VRAM memory limits across the inference engine, HTTP API, CLI (`magnitude memory show/set/reset`), config (`memoryLimits` and `MAGNITUDE_{RAM,VRAM}_{MAX,RESERVE}`), and Settings UI (`Memory limits` / `GPUs & memory` progressive disclosure with hatched memory bar limit indicators).

- [#475](https://github.com/magnitudedev/magnitude/pull/475) [`3a6ab5a`](https://github.com/magnitudedev/magnitude/commit/3a6ab5a1cf2bfcd6969b85db2eeb7dbd5a44434c) Thanks [@spinsirr](https://github.com/spinsirr)! - Add `modelIdleTimeoutMinutes` to `config.json`. It sets how long a loaded model stays loaded without requests. The default stays one hour.

- [#561](https://github.com/magnitudedev/magnitude/pull/561) [`c047006`](https://github.com/magnitudedev/magnitude/commit/c0470067a9e6e1588ce1629a2a4f7bb462fb3a7e) Thanks [@quentinwolf](https://github.com/quentinwolf)! - List the chat model picker's loaded model first with a subtle "Loaded" badge, sorted by name, instead of in the service's arbitrary order.

- [#560](https://github.com/magnitudedev/magnitude/pull/560) [`7bb341f`](https://github.com/magnitudedev/magnitude/commit/7bb341fdccb3084a6e2459bd54734eb99d814fb8) Thanks [@quentinwolf](https://github.com/quentinwolf)! - Keep a chat code block's header, with its language and Copy button, pinned to the top of the transcript while the rest of a long block scrolls past.

- [`c7f460e`](https://github.com/magnitudedev/magnitude/commit/c7f460e7d521f4b03697f32202cb071707981bd1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix pageable `HostOverflow` activation, reclaim priority, and residency reporting on discrete GPUs with driver-capped host apertures (Linux Vulkan GTT and Windows WDDM `SharedSystemMemory`) ([#421](https://github.com/magnitudedev/magnitude/issues/421)):

  - Size pageable `HostOverflow` capacity in `ExpertBank::begin_host_backing_shared` via `overflow_host_slots_for_share` against `plan.host_ceiling()` instead of `plan.host_slots` (which `MemoryBudget::live_ledger` already bounded to the 50% GTT / WDDM aperture), and run `begin_host_backing_shared` even when pinned `plan.host_slots == 0` so remaining free pageable `HostRam` caches cold experts instead of leaving them on SSD.
  - Reclaim pageable `HostOverflow` (`CacheKind::Table`) synchronously on discrete `HostRam` ledgers during `Ledger::backing_pinned` (when pinned `HostTier` expands into newly freed GTT/WDDM aperture) and `reclaim_over_bank_ceiling` (under external `HostRam` pressure, before pinned `HostTier` shrinks).
  - Account for `HostOverflow` resident bytes and per-stack counts in `ExpertBank::residency()` so `magnitude hardware` reports overflow-cached experts in System RAM rather than on disk, and wake the watcher residency loop immediately upon enabling `HostOverflow`.

- [#523](https://github.com/magnitudedev/magnitude/pull/523) [`397e5cd`](https://github.com/magnitudedev/magnitude/commit/397e5cd59ed2e9e71e87fdc09a2867e1aff6f780) Thanks [@mehmetnadir](https://github.com/mehmetnadir)! - Apply the OpenAI `logit_bias` field of chat completions so a token mapped to `-100` is never selected, and reject any other bias value, a non-numeric token id, or a token id outside the model's vocabulary with a 400 instead of silently ignoring the field ([#450](https://github.com/magnitudedev/magnitude/issues/450)).

- [#542](https://github.com/magnitudedev/magnitude/pull/542) [`8c3f9b6`](https://github.com/magnitudedev/magnitude/commit/8c3f9b6ee5c7ff92193a55ade648bc731a95e39b) Thanks [@MSedgeMC](https://github.com/MSedgeMC)! - Report a pinned inference engine port that is already in use as a clear error naming the port, instead of a bare early exit ([#540](https://github.com/magnitudedev/magnitude/issues/540)).

- [`3c33d46`](https://github.com/magnitudedev/magnitude/commit/3c33d46be9eb5536a5aaa3dc579f1a692838f8dd) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Use `MUI_ICON`/`MUI_UNICON`, `ManifestDPIAware true`, and `DisplayIcon` registry registration in the Windows NSIS desktop installer so Setup, Uninstall, and Windows Installed Apps show the Magnitude icon cleanly instead of NSIS defaults ([#546](https://github.com/magnitudedev/magnitude/issues/546)).

- [`3b6490c`](https://github.com/magnitudedev/magnitude/commit/3b6490cdc3aaad355ae07fd597ce590293566e94) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix persistent `claim_group_class` device memory refusals, un-reclaimed `dev_spare_cache` / prefix state pools, and wide-class eviction livelocks during sustained long-context sessions under tight VRAM ([#556](https://github.com/magnitudedev/magnitude/issues/556)):

  - Register already-allocated state-pool spare granules via `Ledger::cache_up_to_in_pool` (shrinking both `prefix` and `spare` before growing either) so retained prefixes never strand in `Holding::Pool` as un-reclaimable `dev_spare_cache` when `bank_free() == 0`.
  - Admit mandatory 1-place `claim_group_class` through `Ledger::claim_at` (reclaiming all caches including `Prefix` and idle `Drafter` and spending guarantee room once cache is exhausted), return freed blocks from both `HistoryState` and `RecurrentState` pools in hybrid-model state reclaimers, and evict unregistered prefixes hidden inside `RequestSlot` during `grant_state_growth`.
  - Step down oversized wide `GroupClass` (`places > 1`) to 1 place inside `ExecutorDomain::provision` on capacity shortfalls, release undersized warm `IdleClass` arenas before upgrading to a larger arena, and step down prefill chunk rows (proactively in `Service::select` / `plan_prompt` and reactively via `Provisioned::ShrinkPrefill`, down to the zero-arena `VERIFY_ROWS` decode floor) so long-context requests succeed instead of returning HTTP 503 when committed KV cache leaves less room than the full prefill arena.

- [`c18457b`](https://github.com/magnitudedev/magnitude/commit/c18457bd2cdeeb224b80e57734e6d7ac7629c4d2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Restore `StateSlabsInner::protected_steps` preservation during synchronous state-pool reclaim (`shrink_and_return_state_pools` and `grant_state_growth` fallback prefix eviction) while matching `StateSlabs::settle`'s committed room (`unwritten_rows()`) so synchronous `Spare`/`Prefix` reclaim never unbacks live requests' reserved state slabs and never strands uncommitted spare blocks ([#556](https://github.com/magnitudedev/magnitude/issues/556)).

- [`de0bb03`](https://github.com/magnitudedev/magnitude/commit/de0bb030c18e0f00904c524e8d9a6107529629ed) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Isolate binary worker IPC onto a dedicated inherited pipe handle/fd instead of `stdout` across Windows, Linux, and macOS, and redirect child `stdout` to the diagnostic `stderr` stream at spawn time so injected overlay/hook DLLs, implicit Vulkan layers, or GPU drivers writing to `stdout` (such as `b"Hook"` / `0x6b6f6f48` causing `frame of 1802465096 bytes exceeds 1073741824` and `409 device_unavailable`) are captured in worker diagnostics and can never corrupt IPC framing ([#565](https://github.com/magnitudedev/magnitude/issues/565)).

- [`19bfb58`](https://github.com/magnitudedev/magnitude/commit/19bfb5892cf49cbbbd3ac52a310f489985b967df) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix `routed_experts_up_rht` exceeding the `65535` grid Y workgroup limit when `B * T > 65535` ([#574](https://github.com/magnitudedev/magnitude/issues/574)):

  - Split the `routed_experts_up_rht` launch grid across axes Y (`B` / `ceil_div(B, CD)`) and Z (`T`) instead of multiplying `B * T` onto axis Y across Vulkan, CUDA (including chunk launches `routed_experts_up_rht1..3`), and Metal.
  - Read `block` from axis Y and `tile_row` from axis Z directly in `vulkan/routed_experts_up.comp`, `cuda/routed_experts_up.cu`, and `metal/routed_experts_up.metal`, eliminating the per-workgroup integer division/modulo and keeping every grid axis well below `65535`.
  - Add a regression test (`routed_experts_up_rht256_large_grid_exceeds_65535_blocks_x_tile`) exercising `B = 2050, T = 32` (`B * T = 65600 > 65535`) with full numerical parity past index `65535`.

- [#563](https://github.com/magnitudedev/magnitude/pull/563) [`856d2cf`](https://github.com/magnitudedev/magnitude/commit/856d2cfbb42ee30fdf2276626ce02544edecc1ee) Thanks [@mschoi0411](https://github.com/mschoi0411)! - Wait for attachments to finish preparing before sending a chat message.

- [#559](https://github.com/magnitudedev/magnitude/pull/559) [`11f5aa5`](https://github.com/magnitudedev/magnitude/commit/11f5aa568a61d0e7091db47887383af93961b6c6) Thanks [@quentinwolf](https://github.com/quentinwolf)! - Grow the chat composer with its text (`field-sizing: content`) up to 40% of the window height, so long messages can be read and edited instead of being confined to about two lines.

- [#558](https://github.com/magnitudedev/magnitude/pull/558) [`ac11e07`](https://github.com/magnitudedev/magnitude/commit/ac11e07865dc4c86bdb26b3a7e24a2f04b79ab06) Thanks [@quentinwolf](https://github.com/quentinwolf)! - Make the chat transcript's scroller (`.chat-scroll`) the containing block for its content, so a code block's `sr-only` copy status no longer escapes it and stretches the page into a long blank scroll that can carry the transcript and composer out of view.

- [`05278ab`](https://github.com/magnitudedev/magnitude/commit/05278abe5cca004f36a0504554d14251e814dbe0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix CUDA `unspecified launch failure (719)` when built-in MTP heads run on models with dense 16-bit (`BF16`/`F16`) `nextn.eh_proj.weight` and `M * S > 16` ([#569](https://github.com/magnitudedev/magnitude/issues/569)):

  - Declare exact `GemmActiveShape::LAYOUT_BYTES` shared memory in `draft.seismic` for `draft_rows_gemm_small` (73,728 B for BF16/F16 `STAGE_DENSE`, 60,416 B for packed quants, 27,648 B for F32) and `draft_rows_gemm` (65,536 B for BF16/F16 `STAGE_DENSE`, 59,392 B for packed quants, 36,864 B for F32).
  - Gate `draft_rows_gemm_small` on `device.shared_bytes_per_group >= 73728` when `CW` is 16-bit dense so 64 KiB-SMEM GPUs (such as Turing `sm_75`) fall through cleanly to `draft_rows_gemm` (65,536 B).

- [`54cb130`](https://github.com/magnitudedev/magnitude/commit/54cb130517e9824058c59ec0389359935d0b5af7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Share colored row-class output arenas across sharded multi-GPU layers instead of allocating per-layer output slots (cutting M=512 prefill VRAM by ~44× on deep HyperConnections models), preserve prefill growth reserve across cached row classes, and map unrecovered sharded VRAM refusals to retryable HTTP 503 capacity errors.

- [`9b0fad8`](https://github.com/magnitudedev/magnitude/commit/9b0fad8977c7388588c5116c6eaa9b0848e8bdb1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix `DeepSeek-V4.1-Flash` (and all long-context sparse-indexer models) failing on devices with a `2 GiB` single-allocation ceiling such as Windows 11 Strix Halo AMD Vulkan ([#568](https://github.com/magnitudedev/magnitude/issues/568)):

  - Add zero-copy leading-axis `store_slice` and graph-local workspace ports in Seismic (`NativeGraph`, `NativeGraphMetadata`, `SizingDraft`) with alignment, bounds, disjointness, and liveness-interval enforcement across all backends (Vulkan, CUDA, Metal, CPU).
  - Row-tile sparse-indexer selection (`indexer_score` -> `rows_topk` -> `candidate_blocks` / `candidate_rows` / `select_unit_segments` / `unit_reads`) in `operators::attention::{selection, pooled, graph}` from problem geometry alone (`128 MiB` score-tile budget, aligned to `BUFFER_ALIGNMENT`), dropping `DeepSeek-V4.1-Flash` `1M`-context `prefill_arena` from ~`2,337 MiB` to ~`146 MiB` while keeping decode and short-context graphs unchanged and bit-exact.
  - Replace `prefill_arena_by_context` / `idle_class_demand_with_prefill_arena` with a single-owner `StructuralCharge::context_bounds` (`ContextBounds`) required unconditionally by `compose_charge`, eliminating stale `prepared_context` single-allocation ceilings on smaller served context rungs (`24K`, `32K`, `512K`).
  - Govern `max_allocation_bytes` consistently across planning (`ExecutionPlanDraft::with_prefill_rows_cap` step-down on `single_allocation_shortfall`), admission (`ResourcePlan::largest_single_allocation` including `target_prefill_arena_bytes`), and runtime (`ExecutorDomain::fitting_prefill_rows_for_room`).

- [`b98b278`](https://github.com/magnitudedev/magnitude/commit/b98b2786592ab9a66be76f37db2c35bec5be54e5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix two discrete-GPU streamed MoE executor bugs caught during release QA:

  - Delegate `BankPaths::Unpriced -> Priced` ceiling promotion in `ExecutionPlanDraft::with_paths` to `bank_ceiling(..., Some(prices))` so priced read-ahead staging cleanly steps down `window_slots` under tight `WeightBound::Cap` / memory limits instead of failing with `PlanError::WeightBound`.
  - Initialize `Placer::Tier` `BankRecords` from physically backed `bank.present(index)` instead of `plan.committed_records(index)` in `ExpertBank::watch()`, preventing `SIGABRT` invariant violations during startup settle or elastic growth on discrete CUDA and Vulkan streamed MoE loads.

- [`49f7cea`](https://github.com/magnitudedev/magnitude/commit/49f7ceac218d95012957f341cf8b89f6b0e82c54) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate unnecessary cross-workgroup atomics, device-scope memory barriers, workgroup barriers, shared memory, 64-bit atomics, `gl_WorkGroupID.y/z`, and duplicate `SpecId 0` `OpSpecConstantOp` division from Vulkan boundary-parked `routed_land` and `routed_round` shaders so they match `repack_weight.comp`'s barrier-free, atomic-free, LDS-free execution model, and harden Vulkan bounded timeline waits against post-TDR counter regression and out-of-range (`u64::MAX`) garbage ([#355](https://github.com/magnitudedev/magnitude/issues/355)).

- [`b2bd63d`](https://github.com/magnitudedev/magnitude/commit/b2bd63d313b9ca5462d9e79bcef42af1aee3d650) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan post-completion timestamp query hangs on GPU ring resets, propagate `DeviceLost` from `VulkanSubmission::observe`, and add a `DeviceLost` circuit breaker in `ModelResidency` ([#571](https://github.com/magnitudedev/magnitude/issues/571)):

  - Replace unbounded `VK_QUERY_RESULT_WAIT_BIT` in `DirectSubmission::timestamps` and `Stamps::seconds` with a single-owner `Inner::query_timestamps_after_completion` helper using non-blocking `VK_QUERY_RESULT_64_BIT` plus a 50 ms grace poll, tripping `ExecutionError::DeviceLost` immediately instead of stalling 120 seconds inside RADV after a GPU ring reset.
  - Propagate `ExecutionError` out of `VulkanSubmission::observe()` into `finish()` and `completed()` instead of swallowing errors with `.ok()`, so the hung submission fails directly instead of misattributing `DeviceLost` to the next kernel or transfer.
  - Add a single-owner consecutive `device_lost` circuit breaker in `ModelResidency` (allowing 1 transient recovery, tripping after 2 consecutive `device_lost` failures without a 30 s healthy run so automatic inference requests fail immediately with `retryable: false` and 0 worker spawns, and resetting on explicit manual reload or hardware/environment swap), and align `ModelUnavailable::Operation { code: "device_lost", .. }` to HTTP 500 while preserving `retryable`.

- [`43517fb`](https://github.com/magnitudedev/magnitude/commit/43517fb2730b407125dae9fd1bc41298009ae4c6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Collapse case-insensitive duplicate Windows environment variable names (such as `Path` and `PATH`) with last-entry-wins semantics in `windows_process` and preserve existing `Path` key casing when prepending the native runtime directory on Windows, preventing worker and measurement spawn failures.

- [`f57707e`](https://github.com/magnitudedev/magnitude/commit/f57707e43e139db2a110df3604d91ff056025281) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix ~10x streamed-MoE decode slowdown on Windows by blocking `Parks::look` directly on `Timeline::wait` (`vkWaitSemaphores`) instead of sub-millisecond `Condvar::wait_timeout` (which quantized to Windows' 15.625 ms 64 Hz clock tick per layer), and request 1 ms timer resolution via `timeBeginPeriod(1)` in `seismic_io::waited_on()` on Windows.

- [`d1f21a2`](https://github.com/magnitudedev/magnitude/commit/d1f21a2bfd5f56a1d29e941e768085645b4ebc81) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Enforce the Windows NSIS native-architecture guard (`CheckNativeArchitecture`) unconditionally in `desktop.nsi` before acquiring installation ownership so the Windows x64 installer rejects ARM64 hosts (directing users to the Windows ARM64 installer) rather than silently installing or overwriting native ARM64 installs under x64 emulation.

- [`41525d7`](https://github.com/magnitudedev/magnitude/commit/41525d7d87969558e0d2a226dcde722e2191616e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Surface typed CUDA admission rejection diagnostics across server logs, `--devices-config`, `PUT /api/v1/hardware/devices`, and `magnitude hardware`, accept backend names (such as `"cuda"`) in custom device configuration, preserve PTX JIT error logs in the CUDA graph support probe, and update the probe kernel PTX target from legacy `sm_50` to the `sm_80` baseline ([#549](https://github.com/magnitudedev/magnitude/issues/549)).

- [`70f5924`](https://github.com/magnitudedev/magnitude/commit/70f5924a1f166adb22196dcef66a7cd560ff5433) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Allow opting in to the remote browser web interface on native installations (`network.remoteApp` and Settings → Network → Remote web interface), reusing `network.apiKey` for remote sign-in while keeping host-level controls loopback-only.

- [`960acc8`](https://github.com/magnitudedev/magnitude/commit/960acc8de621b60965b99f1cb06e956bcaef9e17) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add **Unload idle models** to **Settings → General** (15 minutes to 4 hours, or **Never**), with live updates that apply immediately without restarting the inference service or unloading the active model. Also supports `"modelIdleTimeoutMinutes": null` in `config.json` and `--model-idle-timeout-minutes 0` / `never` on the inference service CLI.

- [#522](https://github.com/magnitudedev/magnitude/pull/522) [`c8b862e`](https://github.com/magnitudedev/magnitude/commit/c8b862eea7ecff85fdf43ed53a73c316347e87f3) Thanks [@TheFirstIstari](https://github.com/TheFirstIstari)! - Report the HTTP status on rejected update checks and hint at clock and proxy causes for rejections.

- [#387](https://github.com/magnitudedev/magnitude/pull/387) [`12e44fd`](https://github.com/magnitudedev/magnitude/commit/12e44fdd026eb76f2ebefddf672177040213daa3) Thanks [@apdurden](https://github.com/apdurden)! - Optimize Vulkan attention_rel_bias with shared-KV decode, shared-KV flash verify, and tiled cooperative-matrix/FMA flash prefill

## 0.3.29

### Patch Changes

- [`144f05c`](https://github.com/magnitudedev/magnitude/commit/144f05c4b4e12f25ed69d837b88b992a8e6e526c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support image, plain text/code, and PDF attachments in desktop and web chat:

  - Add composer attachment controls (`+` popover menu for images and PDF/text files, drag-and-drop highlight, clipboard image paste with Office text+image heuristic, and removable staged chips with image thumbnails and inline validation/vision-model warnings).
  - Render sent attachments above user message bubbles as rounded image thumbnails (clicking opens an Image Lightbox dialog) and compact document chips (clicking opens a read-only Text Preview dialog with copy), keeping extracted document text hidden from the visible user bubble while inlining it into model requests.
  - Extract text and filled AcroForm fields from PDFs via `pdfjs-dist` (rejecting scanned/password-protected/corrupt PDFs cleanly), validate PNG/JPEG/WebP dimensions and aspect ratios against engine limits, enforce a 20 MiB raw image request budget alongside 16-image batch dropping, and store attachment payloads in SQLite `chat_attachments` (automatic v1→v2 upgrade with cascade cleanup on chat deletion).

- [#538](https://github.com/magnitudedev/magnitude/pull/538) [`bafb24f`](https://github.com/magnitudedev/magnitude/commit/bafb24f82a68ed811643924df0007d357d6c6930) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add native Windows ARM64 (`windows-arm64-msvc` / `aarch64-pc-windows-msvc`) support for Desktop, CLI, and inference engine—including bundled CUDA 13.5 NVRTC (`nvrtc64_130_0.dll` + `nvrtc-builtins64_135.dll`) targeting unified-memory Blackwell (`sm_121`, e.g. NVIDIA RTX Spark N1X), Vulkan 1.3, native ARM64 NEON/`i8mm` + Cranelift JIT CPU inference (`FlushInstructionCache` + Windows registry CPU brand discovery), native ARM64 `desktop-host.node` and `magnitude-launcher.exe`, NSIS installer native OS architecture guard (`IsWow64Process2`), auto-updater and `install.ps1` native OS architecture detection (immune to PowerShell 5.1 WOW64/Prism emulation), and parallel x64→arm64 cross-compilation with native `windows-11-arm` CI verification ([#471](https://github.com/magnitudedev/magnitude/issues/471)).

- [`7c3d3c8`](https://github.com/magnitudedev/magnitude/commit/7c3d3c8b30d647218e115730af539e90ad0668fb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Allow pinning the inference engine loopback bind port via `MAGNITUDE_ENGINE_PORT` or `inference.enginePort` in `config.json` (defaults to `0` for an ephemeral port, [#540](https://github.com/magnitudedev/magnitude/issues/540)).

- [`c23ce02`](https://github.com/magnitudedev/magnitude/commit/c23ce0290a147d49bd204488275a7e802dff3eb2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows AMD Vulkan RDNA1/RDNA2 hangs, LLPC crashes, and BSODs during streamed MoE qualification and assessment measurement ([#355](https://github.com/magnitudedev/magnitude/issues/355)):

  - Make `VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR` opt-in (`MAGNITUDE_PIPELINE_STATISTICS`) in Vulkan `DirectModule` (keeping explicit capture for register-file device probes) so normal loads and assessments never hit the AMDVLK/LLPC `0xC0000005` crash inside `vkCreateComputePipelines`.
  - Gate `routed_round` bank qualification on single-owner `ExpertBankPlan::launches_routed_round()` so discrete Vulkan `tier_copy_dma` plans (which never launch `routed_round` at runtime) populate the qualification fixture from the host instead of dispatching a dead kernel, while CUDA `tier_copy_dma` keeps full qualification.
  - Macro-inline `streaming_tier_wait` on boundary-parked Vulkan (`routed_land`) and inline `REPACK_TILE` stores in Vulkan `repack.glsl`, eliminating non-inlined helper `OpControlBarrier`s, by-value `words[C_WORDS]` array copies, and dynamic Function-array `OpAccessChain` indexing on `AMD_PROPRIETARY` LLPC.

- [`0b4cfeb`](https://github.com/magnitudedev/magnitude/commit/0b4cfebd6820a74e20c3d3121ffe8bd1c17159f6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix severe streamed MoE decode throughput degradation and GPU idle/spin stalls on 12 GB discrete GPUs (such as Ada `sm_89` RTX 4070 SUPER + 32 GB RAM running `Qwen4-35B-A3B NVFP4`, [#382](https://github.com/magnitudedev/magnitude/issues/382)):

  - Eliminate ~17 ms/step of host CPU stall in `ExecutorDomain::value_cache()` and `StreamedLayers::step_seconds()`: add a closed-form `PeriodKind::NoFile` fast path in `magnitude-cost-model` for zero-file-miss holdings and short-circuit `value_cache()` marginal pricing when no evictable device or host victim cache exists.
  - Eliminate per-layer CPU-GPU serialization stalls and `500 µs` sleep bubbles in `DecodeReactor::prepare_flight()`: track per-flight `needs_pace` (`!direct_tier || !layer_resolved`) atomically in `FlightSlotRing` (backed by lock-free per-layer `POLICY_RESOLVED` flags in `Telemetry`) so guaranteed self-gated `direct_tier && layer_resolved` flights pipeline freely across layers without waiting on prior `land_gate`, replace `Duration::from_micros(500)` condvar waits with `poll_quantum()`, and check LRU ordering before `instance.graph.idle()?` in `graph_replays`.
  - Enable disjoint VRAM + host-RAM background covering on `Placer::Tier` (`Directory::cover_order` / `cover_pending` / `claim_cover`): when host RAM alone holds fewer than all experts (`!host.covers()`) but currently held VRAM experts plus usable host RAM cover all experts disjointly (e.g. 12 GB VRAM + 32 GB RAM), cover all non-VRAM experts into RAM without evicting `Kept::Alone` residents so steady-state decode eliminates demand disk reads and `routed_land` GPU spin-waits.
  - Prevent `Form::Front(k >= 1)` single-step `n = 1` noise from permanently trapping decode out of `Plain(0)` / `Verify(k)`: calibrate all front depths with a shared live regime-scoped `front_delta` in `Shadows` / `Telemetry::measured()` (mirroring `verify_delta`) and extend `verify_reprobe` to sustained multi-row `Front(k >= 1)` streaks (refreshing stale `Plain(0)` baselines on either compute or miss-count improvement).

- [`6e51686`](https://github.com/magnitudedev/magnitude/commit/6e51686adb68a0a49558eb319a632ada9b15bf44) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix multi-GPU streamed MoE placement, VRAM accounting, drafter weight sharing, host-tier RAM partitioning, single-device fallback, and slow load-planning probes ([#412](https://github.com/magnitudedev/magnitude/issues/412), [#453](https://github.com/magnitudedev/magnitude/issues/453)): derive exact streamed `ExpertBank` floor (`ExpertBankPlan::floor_allocation_bytes`) and paired banked overhead across the `window_slots` ladder via single-owner `BankForm::minimum_floor_and_overhead` across static assessment, `load-plan` preview, and `plan_mesh_execution` (eliminating slow unsliced `plan_banked` probes and matching load-time `settle_bank`), include per-tensor scale resident bytes (e.g., MXFP8 `.scale`) in `model_geometry_from_load`, let streamed EP place the shared expert on any rank via `PlacementPlan::streamed_shared_owner` instead of pinning it to drafter-heavy rank 0, charge rank 0 for its full unsharded `Target::Output` (`lm_head`) and unsharded drafter `head_state` across assessment and live planning, forbid `settle_bank` from choosing `parks_drafter` prefill pass sizes on sharded mesh ranks, share rank 0's populated target `ResidencyStore` with `ShardedDrafterRuntime` so multi-GPU drafters reuse resident `Target::Embedding` / `Target::Output` tensors without duplicating VRAM, partition live `begin_host_backing` pinned host-tier room across concurrent sharded ranks so multi-GPU host-tier warming never triggers Linux cgroup OOM kills, and include `min_streamed_bank_bytes` + `streamed_overhead_delta_bytes` in `single_device_placement_for` so streamed MoEs collapsing to `P = 1` on `devices set auto` (such as `Qwen4-35B-A3B` with `PerLayerEmbedding` on 2× 8 GB GPUs) never fail with `no feasible placement found`.

- [`1db4499`](https://github.com/magnitudedev/magnitude/commit/1db449941e2ec3728c2d51e4098da3ecf9b28e54) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve streamed MoE host-RAM utilization, SSD bandwidth efficiency, and speculative drafter stability on discrete CUDA/Vulkan GPUs ([#460](https://github.com/magnitudedev/magnitude/issues/460), [#413](https://github.com/magnitudedev/magnitude/issues/413), [#377](https://github.com/magnitudedev/magnitude/issues/377)):

  - Add a ledger-accounted pageable RAM overflow cache (`HostOverflow`, `CacheKind::Table` reclaiming synchronously before pinned `HostTier`) for host RAM headroom beyond the driver's pinned aperture (Windows WDDM 50% `SharedSystemMemory` and Vulkan 50% GTT caps): captures evicted `HostTier` experts before unmapping, idle-warms remaining lacked experts round-robin across layers without clogging `HostTier`'s empty prefill-seeding slots, skips NVMe demand reads when overflow-resident, and restores converted expert payloads directly into `HostTier` (~35 µs, 0 SSD bytes) while maintaining strict `VRAM ⊥ HostTier ⊥ HostOverflow` disjointness.
  - Charge speculative replacement risk `(1 - p_eff)` on full-tier carryover prefetch evictions (`carryover_path_cost`) even when `!drive_contended` and require carryover admissions against `Kept::Banked` victims to clear `path_cost`, cutting wasted carryover SSD reads and host CPU conversion contention by ~58% while speeding up steady-state streamed decode.
  - Distribute full-tier background cover (`cover_order`) round-robin across layers (`lacking_round_robin`) and record cover landings via `landed_prompt` (`count_move = false`) so zero-token cover landings never distort decode turnover `τ_1`.
  - Fix `evaluate_drafter_yield` Trigger B (`counterfactual_predicted_plain_tps`) so memory-rent counterfactual trials never extrapolate from an uncalibrated `t_model_with < t_draft_tok` prior for negligible `+1 slot` bank growth and persist reverted rejections across `structural_regime_epoch` (instead of `bank_regime_epoch`, which bumped on every park/restore and immediately re-triggered the rejected park).

- [`9ae3cbf`](https://github.com/magnitudedev/magnitude/commit/9ae3cbfe1c0738d76ef91415404cf2ef376208a7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix DFlash2 `"draft sampling distribution is nonfinite"` failures on Windows AMD Vulkan (`AMD_PROPRIETARY` LLPC) by eliminating the remaining non-inlined barrier/subgroup helper calls, `inout` fixed-array calls, dynamic Function-array indexing, multi-block `WorkgroupMemoryExplicitLayoutKHR` aliasing, and `MaximallyReconvergesKHR` reliance across `vulkan/draft_top_k.comp`, `vulkan/draft_select_chain.comp`, `vulkan/draft_path_step.comp`, `vulkan/draft_convolve_residual_norm.comp`, `vulkan/draft_confidence.comp`, `vulkan/readout_features_rows.comp`, and `vulkan/select_compact_rows.comp` ([#500](https://github.com/magnitudedev/magnitude/issues/500)).

- [`1d2d7ce`](https://github.com/magnitudedev/magnitude/commit/1d2d7ceafc6e97689be8be7702d67170e47e1b01) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix concurrent `"0 bytes are required but 0 are available"` request failures under GPU memory pressure ([#516](https://github.com/magnitudedev/magnitude/issues/516)):

  - Enforce a positive relief shortfall (`lacks() >= 1`) by construction on `CapacityError`, introducing `CapacityError::unspecified` so unsized GPU driver memory refusals (such as Vulkan `vkQueueSubmit2` OOM / `VK_ERROR_OUT_OF_DEVICE_MEMORY` and Metal command-buffer OOM) trigger actual cache reclamation instead of planning a vacuous 0-byte relief no-op.
  - Upgrade mid-submit capacity recovery in `Owner::advance` to match pre-submit provisioning: relieve cache first, split multi-request batches instead of failing all concurrent peers together, preempt lower-value requests when needed, and park behind progressing peers before refusing an isolated request.
  - Classify unsized capacity refusals as retryable `RequestError::Overloaded` (HTTP 503 `overloaded`) and forbid formatting `"0 bytes are required but 0 are available"` across Seismic, executor, scheduler, and engine error surfaces.

- [`fef3b48`](https://github.com/magnitudedev/magnitude/commit/fef3b4875425212cf9b3f310e296c956887ea009) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix early-decode `FILE_ANSWER` stalls (`worker_exited` / `land_decode_misses Phase B stalled >5s`) on streamed MoE models when an expert-bank or host-tier shrink compacts blocks beside a parked host-gated decode step ([#527](https://github.com/magnitudedev/magnitude/issues/527)):

  - Prevent `Slots::adopt` (`Pool::vacate_emptiest`) from enqueueing `MoveStep::Copy` slab compaction behind a parked host-gated compute submission on Vulkan (`Device::submit_with_if_unheld` / `DirectBatch::commit_if_unheld`) or blocking inside `device.native.order` on CUDA (`Device::try_drain_host_gated_flights`), deferring non-blocking compaction (`Pool::return_freed`) to the next idle flight boundary (`drain_owed`) so gate-answering consumers (`LandedRecord::convert` / `Records::hold` / `SiteRecords::weights` / `TransferInner::copy`) can never deadlock in `Tensor::wait_adopted()` behind the host gate they must open.
  - Wake `vulkan::Inner::handover` whenever `release_queue` clears `queue.waiting` (even with an empty `queue.held`), skip `wait_held_room` on `Slots::adopt` Phase 4 table repoints, and wait on `DeviceInner::wait_host_gates_open()` outside `device.native.order` in `Pool::return_freed_sync`.

- [`bad8770`](https://github.com/magnitudedev/magnitude/commit/bad877091385783fc6ddde67a21ac5bb2b1b95c5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix `expert-bank-resize` panic during pool cleanup under Vulkan memory pressure ([#529](https://github.com/magnitudedev/magnitude/issues/529)):

  - Add batched `SlabStore::free_slabs` / `SlabTensor::free_slabs` and defer absent-slab address-table repoints onto `Slots::pending_absent` + `DeviceInner::pending_slab_repairs` when a device repoint (`moves::submit` / `vkQueueSubmit2`) fails under memory pressure or device loss, immediately releasing the freed slabs and granules so empty pool blocks can return to the OS/driver instead of trapping granules or panicking rollback/shrink paths.
  - Flush any deferred absent-slab table repoints before subsequent compute submissions (`submit_after_transfers_inner`, `CompiledWholeStep::launch_with_timelines`), direct table reads (`SlabStore::table`), or piggybacked onto the next `point_many` / `add_slabs` / `adopt` so no GPU kernel can ever read a stale freed table entry.
  - Batch `Stores::unclaim`, `Stores::free`, and `StoredTable` rollback/eviction onto `free_slabs`, return freshly emptied pool blocks infallibly (`Pool::return_empty_blocks`) on multi-group growth rollback, and defer pool block vacation cleanly in `Pool::return_freed` after returning empty blocks when compaction hits a capacity refusal.

- [`576d814`](https://github.com/magnitudedev/magnitude/commit/576d814dbb1f4995cf924f6b81022966d4bad23d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Apple Silicon Metal elastic expert-bank and auxiliary-table shrink/regrow thrashing ([#532](https://github.com/magnitudedev/magnitude/issues/532), [#383](https://github.com/magnitudedev/magnitude/issues/383)):

  - Enforce `Estimate::admits_growth()` per holding inside `experts::bank::derived::derive_with_device_reserve` so `BankHolding::Experts` can no longer steal `CacheKind::Table` bytes from `gate_growth` to ratchet forward every ~28 ms while `Boundary::step`'s 1 s macOS `host_statistics64` harm/compression window is open.
  - Introduce single-owner `Estimate::startup_bank_room` shared by `ExecutorDomain::settle_bank_after_startup` and `ExpertBank::settle_device_bank_sync`: grows in one pass instead of 50–100 small chunked resizes, deducts already-claimed `CacheKind::Table` records, and reserves `prefill_idle_class_bytes` on unified Metal hosts so startup never overshoots into Request 1's prefill arena only to evict slots and lose `RunStage::Resident` on the first prompt.
  - Add a `unit`-wide Schmitt-trigger `elastic_bank_hold_ceiling` (`Estimate::bank_hold_ceiling`) on wired unified Metal stores (`StoreReserveKind::WiredUnified`) for `external_over` shrink derivation and `reclaim_over_bank_ceiling`, reclaim yielding caches before shrinking the bank, defer synchronous `BankHolding::Table` growth until idle (`!serving`), and require partial table growth (`to < sat`) to gain at least `max(block_bytes, block_unit)` so ±18 MB macOS `others_wired` jitter no longer thrashes small embedding tables.
  - Scale `Boundary::observe`'s `step_compression_harm` threshold to `step_growth / 2` (floored at `unit / 2`) so 1-slot XNU compressor-refill ratchets under scarcity cap immediately at `step.from`.

- [`d486c80`](https://github.com/magnitudedev/magnitude/commit/d486c80afbac0194e7209d632bf05fb61880c1eb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix service crash-loops when `network.bind` in `config.json` points to an IP address that no longer exists on any local interface ([#535](https://github.com/magnitudedev/magnitude/issues/535)):

  - Classify HTTP socket bind failures via OS socket probes (`EADDRNOTAVAIL`, `EADDRINUSE`, `EACCES`) instead of surfacing Bun's generic `"Failed to start server. Is port 10100 in use?"` message for every failure.
  - Fall back to loopback (`127.0.0.1`) with a clear warning when the configured `network.bind` address is unavailable (`EADDRNOTAVAIL`) so the desktop app and CLI still start and Settings → Network access remains reachable to select a valid interface.
  - Surface the startup fallback warning cleanly in Settings → Network access and CLI server reach output while reporting zero external reachable addresses.

- [`901ef1c`](https://github.com/magnitudedev/magnitude/commit/901ef1c6fe15d5a6271c354c90d64009cc2b3a91) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix startup `SIGABRT` and model-load `sched_setaffinity` (`EINVAL`) failures on Linux containers (such as Proxmox/Debian LXC with `lxcfs` and non-contiguous or dynamically rebalanced `cpuset`s): detect virtualized `/proc/meminfo` mounts (e.g. `fuse.lxcfs`) so unvirtualized host-wide `KReclaimable`/CMA/zoneinfo counters never inflate container memory supply past `MemTotal`, enforce `supply <= total` by construction across Linux memory sampling, preserve non-contiguous `sched_getaffinity` CPU IDs when `lxcfs` virtualizes `/sys/devices/system/cpu/online`, refresh live allowed CPUs before opening expert/storage workers, and degrade gracefully if a dynamic `cpuset` rebalance rejects `sched_setaffinity` ([#536](https://github.com/magnitudedev/magnitude/issues/536)).

- [`1d29c1c`](https://github.com/magnitudedev/magnitude/commit/1d29c1c9a683a1709cac1a877eebc41b9bce8395) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix integrated Radeon APUs with small BIOS `DEVICE_LOCAL` carve-outs (e.g. 256 MiB on Windows 11 Ryzen 5 7530U) getting stuck in `"Measuring..."` forever due to refused 1 GiB measurement allocations ([#539](https://github.com/magnitudedev/magnitude/issues/539)):

  - Route unified multi-heap `Storage::Device` assessment measurements (`executor_costs::routes_of`) to the largest backing heap among kinds sharing the same access paths (preserving `DEVICE_LOCAL` on large-carve-out APUs while measuring on the shared heap instead of a 256 MiB carve-out).
  - Sum additive `host_class_paths` grants in `rotation_room` (capped by each route's own heap) instead of taking `.min()`, bound rotated weight-rate sets by `route.capacity / 4`, and split rotated operand backings into exact `<= 256 MiB` chunks (`Backings::lay_out`).
  - Exclude secondary 256 MiB BAR window heaps via single-owner `seismic_topology::is_secondary_window_heap` in both topology capacity accounting and Vulkan `Allocation::of` even when the primary carve-out heap is `<= 256 MiB`.
  - Bound `measure.rs`'s transient-refusal check (`point_physical_capacity`) by the confined route's heap size, static path grant, and `max_allocation` so structurally oversized refusals settle after `ENDED_JOBS = 2` instead of looping indefinitely as `MeasureFailure::Busy`.

- [`f82c979`](https://github.com/magnitudedev/magnitude/commit/f82c9792401adbdfa17651b6a7b0d1802fc70ef7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a CUDA AB-BA lock-order deadlock between `device.native.order` and `StackGrowth::memory_gate` during streamed MoE decode and concurrent expert-bank resize/compaction:

  - Enforce strict lock order `device.native.order < StackGrowth::memory_gate`: remove `HostGatedDrainGuard` (`Context::changing_memory()`) from `moves::prepare`, `moves::try_prepare`, and `moves::submit_multi_domain` so slab table repoints (`Slots::point_many` / `SlabStore::add_slabs`) and slab compaction (`Slots::adopt`) never hold `memory_gate` while locking `device.native.order` against a compute submission entering `Context::begin_host_gated_flight()`.
  - Unify `MoveSubmitMode` (`Normal`, `IfUnheld`, `NoHeldWait`) across CUDA and Vulkan: on CUDA, `Slots::adopt` Phase 2 (`IfUnheld`) performs its non-blocking `try_drain_host_gated_flights()` check atomically inside `device.native.order` and defers immediately if a host-gated flight is active, while ordinary table repoints (`Normal`, `NoHeldWait`) enqueue asynchronously without acquiring `memory_gate`.
  - Prevent `begin_host_gated_flight()` from blocking behind `changing_memory_waiting` while another host-gated flight is already active (`active_host_gated > 0`), and enforce writer priority for pending `changing_memory()` operations cleanly outside allocation permits and `device.native.order` (`Device::wait_for_changing_memory`) so `NativeQueue::Fill` answerers can never stall behind a compute submitter.

- [`69585a2`](https://github.com/magnitudedev/magnitude/commit/69585a2d679370afd3164190df339a56ea3115a8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix synchronous state-slab reclaim wiping live request reservations during tight-VRAM prefill admission (preventing spurious HTTP 503 `Overloaded` / `StateRows` refusals on RTX 4090 Q4_K_M + DFlash2) and eliminate ~8.8 ms/round streamed-decode CPU stalls in `observe_memory` (`StreamedLayers::step_seconds` zero-map live fast path and unified memoized `DecodePriceCache`).

- [`c2a310b`](https://github.com/magnitudedev/magnitude/commit/c2a310bde2f31d07847ab639c739e2c748782840) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent one-time optional-component restore, import, park, and capacity-relief latency from being charged into speculative drafter or target launch timing (`draft_ms` / `verify_ms` / `plain_ms` / `VerifyTurns`):

  - Track a monotonic `lifecycle_epoch` on `OptionalSlotInner` across every heavy optional-component transition (host-RAM park/restore, fresh bind, or unload) and guard both `HostTurn::service_start` and `VerifyTurns::launched` on it, while interrupting any open host/verify turn at entry to `ExecutorDomain::bind_component` and excluding `MemoryStep::relieve_capacity_step` wall time via `owner_worked`.
  - Fixes a regression where restoring a runtime-yielded parked DFlash2 drafter head from host RAM (~386 ms PCIe copy) leaked into the first re-probe round's `draft_ms`, causing `DraftController` to immediately abandon neural drafting and re-yield the drafter for the remainder of the request.

- [`e4b50c2`](https://github.com/magnitudedev/magnitude/commit/e4b50c20519285d577b5ab57b64e204aca06500d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix growth-failure rollback paths leaving rolled-back pool blocks asynchronously charged on the ledger and device until a background drop thread runs:

  - Switch `StateStore` growth rollback paths (`rollback_history_growth`, `rollback_provision`, `add_history_slabs`, `add_bank_slabs`) and `StoredTable::resize` partial-growth rollback from asynchronous `Pool::return_freed` to `Pool::return_freed_sync`, ensuring freshly allocated blocks are physically dropped and uncharged before returning `AllocationCapacity` to callers that immediately retry or fall back (such as `GrowthChoice::Preferred -> Minimum` or `retry_with_vram_reclaim`).
  - Make `Pool::return_empty_blocks()` drop already-ended empty blocks synchronously (`return_empty(false)`) and schedule `await_owed()` for any empty block still behind an active flight, preserving its infallible zero-GPU-work contract while preventing rolled-back expert-bank blocks from staying pinned under pressure.
  - Update `magnitude-state` shrink/return unit tests that assert immediate `tally.held()` reduction to call `Pool::return_freed_sync` (matching the post-`939bc795f` async `Pool::return_freed` contract).

- [`2d0558a`](https://github.com/magnitudedev/magnitude/commit/2d0558af8ad9d449d41186144c6deb20ce8ca0ba) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix `TierStack::finish_step` half-life lock-in on working-set shifts (`experts::reuse::history`): gate simulated heap eviction/admission on `HistoryRank` so `h = ∞` no longer falsely records zero misses for lower-ranked entering experts and stalls VRAM expert promotions after topic/request shifts.

## 0.3.28

### Patch Changes

- [`205aa94`](https://github.com/magnitudedev/magnitude/commit/205aa94d9384f15fe250ef57f5199f186e28aef9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows WDDM `ullAvailPageFile` virtual-commit collapse after large `cuMemAlloc` VRAM allocations by accounting for active auto-expandable pagefile capacity in `HostSample` supply and pressure (outside job-object commit limits), eliminating double subtraction of `windows_floor` when `free_zero < floor`, and bounding WDDM discrete elastic VRAM bank growth by live host commit headroom so fixed/disabled pagefile systems never trip post-load `FloorShort` unloads or commit-limit OOM ([#460](https://github.com/magnitudedev/magnitude/issues/460)).

- [`28df076`](https://github.com/magnitudedev/magnitude/commit/28df0763ca775feeecde850d3df8617c5f8d5713) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Accelerate x86 CPU IQ quantization dot paths (`iq4xs`, `iq2s`, `iq3xxs`, `iq3s`, `iq4g32s`) in `seismic-native-cpu` with bit-exact AVX2 and AVX-512 VNNI tile kernels, add per-quant CPU relative element timing and CPU library cache versioning to streaming site cost estimation, and calibrate the generic expert-bank miss model (`MissModel`) with scale-invariant Zipf-Mandelbrot locality so 8 GB streamed throughput estimates match real hardware without regressing high-VRAM estimates.

- [`5c66064`](https://github.com/magnitudedev/magnitude/commit/5c66064b2258142dbd57352aca4aaf0a9e2dfb2e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix found-folder split GGUF quantization labeling, `Variant of` catalog family display, and custom `qwen4exp` MTP drafter binding ([#499](https://github.com/magnitudedev/magnitude/issues/499)): weigh only decoder body matrices (`blk.<n>.*`) across all weight shards when validating `general.file_type` (excluding top-level lookup tables such as `per_layer_token_embd.weight`), display the catalog family name and base group ID in `Variant of` instead of an arbitrary quant rung's `hf:` ID, and allow standalone `qwen4exp` MTP drafters that share target token tables without Unsloth's non-standard `qwen4exp.nextn_shared_target_tensors` metadata flag or that retain target `ple.*` / `vocab_size` metadata.

- [`ce0ea6b`](https://github.com/magnitudedev/magnitude/commit/ce0ea6b5d84fc69a25f1dc80799859bd587851f0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix DFlash2 `"head returned an out-of-vocabulary proposal"` errors on AMD Vulkan by replacing back-to-back non-inlined reduction helper calls and qNaN float-LDS token encoding (`0x7fffffffu - tok`) in `vulkan/draft_top_k.comp` with an inlined workgroup `(float score, uint token)` argmax over disjoint `seismic_shared_f32` and `seismic_shared_u32` slots without early returns, moving `reduce_group_max_u32` onto `seismic_shared_u32`, and guarding out-of-vocabulary candidate sentinels in `draft_select_chain` across Vulkan, CUDA, Metal, and CPU to emit `Selected::NonFinite` (`status = 2`) ([#500](https://github.com/magnitudedev/magnitude/issues/500)).

- [`9cc8138`](https://github.com/magnitudedev/magnitude/commit/9cc813894a9164ba0c3bb0b7f1d3ef42d054b206) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix misleading resource-shortage and capacity-exhaustion error messages ([#504](https://github.com/magnitudedev/magnitude/issues/504), [#516](https://github.com/magnitudedev/magnitude/issues/516)):

  - Separate byte-measured memory resources (`DeviceMemory`, `HostStaging`, `RequestState`) from count-measured execution resources (`Output`, `Workspace`, `StateRows`, `RecurrentBanks`, `Feature`) via `ResourceKind::measure()`, classifying non-byte execution slot exhaustions as `RequestError::Overloaded` (503 `overloaded`) instead of `InsufficientMemory` (`"2 bytes are required but 1 are available"`).
  - Report cumulative load demand vs. store available memory (rather than an incremental chunk against `0 MB` remaining) when a startup allocation is refused mid-load.
  - Carry the failing memory domain (`gpu_memory`, `system_memory`, `storage`) in `MemoryShortage::Blocked` across ICN/ACN/CLI/Desktop and format human-readable required/available sizes with actionable GPU VRAM guidance when another app or service is holding GPU memory.

- [`dc3dbd8`](https://github.com/magnitudedev/magnitude/commit/dc3dbd887587bc5e8940204215381cdbf849b9d7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix idle ~950% CPU model re-assessment storm during background hardware measurement refinement, bound Vulkan integrated GPU matrix probes to prevent Intel i915/WDDM `VK_ERROR_DEVICE_LOST` GPU hangs, abort measurement walks immediately on `ExecutionError::DeviceLost`, and cap shared background assessment concurrency ([#507](https://github.com/magnitudedev/magnitude/issues/507)).

- [`1ce72f1`](https://github.com/magnitudedev/magnitude/commit/1ce72f1d1121a8944631d0c2fb2ef8a6976597de) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Drain in-flight inference requests before tearing down the local gateway on Headless <-> Desktop handoffs and cooperative stops, close HTTP listeners before stopping the inference engine so active requests do not fail with HTTP 502, and preserve resident local models across both Headless -> Desktop and Desktop -> Headless handoffs.

- [`34c7038`](https://github.com/magnitudedev/magnitude/commit/34c7038830ee2e0cc80ec4d86536e84035fdb8d8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Speed up non-matrix Vulkan prompt prefill and eliminate unnecessary DFlash prefill overhead on dense models: enable `K = 64` wide-K staging (100% B-load thread utilization, halved barriers), bank-conflict-free pair-striped 128-bit LDS loads with half-B register reuse and hazard-free split `.x`/`.y` FMA phases, and software-pipelined global loads in non-matrix Vulkan `gemm.glsl` (speeding up 4K Q6_K prompt prefill by ~1.33x on non-matrix AMD RADV with zero decode regression and bit-identical tokens); raise non-matrix Vulkan `attention_prefill` / `attention_prefill_k8v4` `ROUND_BUDGET` 4x to cut redundant round dispatches and recorded graph upload memory; extend Trigger A runtime drafter yield (`plain_streak >= 32`) to dense and whole-bank models so unprofitable drafters park/unload and skip prefill feature fusion and head KV injection until idle re-probe; and skip prefill drafter feature fusion and priming on non-reusable single-token (`max_tokens <= 1`) requests ([#517](https://github.com/magnitudedev/magnitude/issues/517)).

- [`e0cf574`](https://github.com/magnitudedev/magnitude/commit/e0cf574ff451e90b679e3597a5f67e725d2035d5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Track attached image placements out-of-band via collision-free template sentinels and `TokenPlan::media_slots` across all multimodal adapters (`QwenInputAdapter`, `SequentialImageInput`, and MiniCPM-V `CanvasInput`) and preserve typed `media_marker` parts in Inkling 2's native template parser, so literal vision-token spellings (such as `<|vision_start|><|image_pad|><|vision_end|>`, `<img>`/`<image>`/`</img>`, or `<|content_image|><|unused_200054|><|end_message|>`) in text-only or mixed-image chats are never rejected with HTTP 400 `InputAlignment` or hijacked into image attachments ([#520](https://github.com/magnitudedev/magnitude/issues/520)).

- [#470](https://github.com/magnitudedev/magnitude/pull/470) [`508eb7e`](https://github.com/magnitudedev/magnitude/commit/508eb7ea8afd6d1dce94429bffc2421d19220000) Thanks [@dante01yoon](https://github.com/dante01yoon)! - Log a warning when the desktop app ignores an RPC request from a non-main frame or with an invalid envelope ([#445](https://github.com/magnitudedev/magnitude/issues/445)).

- [#454](https://github.com/magnitudedev/magnitude/pull/454) [`3ea09de`](https://github.com/magnitudedev/magnitude/commit/3ea09de7f10d7eaf4c94134036c8e5582458e608) Thanks [@dante01yoon](https://github.com/dante01yoon)! - Log a warning with the link's origin when the desktop app cannot open a link in the system browser ([#442](https://github.com/magnitudedev/magnitude/issues/442)).

- [#463](https://github.com/magnitudedev/magnitude/pull/463) [`f6443d1`](https://github.com/magnitudedev/magnitude/commit/f6443d1adfbee4a8a33466c0bd8d921d5cc91244) Thanks [@rgoza1996](https://github.com/rgoza1996)! - Propagate server shutdown to inference serving streams (Chat Completions, Responses HTTP/WebSocket, and Anthropic Messages) and bound `runtime.shutdown()` with a 10-second deadline ([#433](https://github.com/magnitudedev/magnitude/issues/433)).

- [#457](https://github.com/magnitudedev/magnitude/pull/457) [`2f3e813`](https://github.com/magnitudedev/magnitude/commit/2f3e81350792c83e20c79a56238a6c302b862a3b) Thanks [@rgoza1996](https://github.com/rgoza1996)! - Enforce single-segment path containment in `@magnitudedev/storage` global and project path helpers so dynamic identifiers cannot traverse outside their storage roots ([#438](https://github.com/magnitudedev/magnitude/issues/438)).

- [#493](https://github.com/magnitudedev/magnitude/pull/493) [`69e1f55`](https://github.com/magnitudedev/magnitude/commit/69e1f55fc3ebc643d18dbc37dd3d8b73c5b955aa) Thanks [@TheFirstIstari](https://github.com/TheFirstIstari)! - Answer denied inference API requests with a Bearer challenge header.

- [#518](https://github.com/magnitudedev/magnitude/pull/518) [`c052e4c`](https://github.com/magnitudedev/magnitude/commit/c052e4c4e7a07f5829f3555e682a12056ed21380) Thanks [@RickyYii](https://github.com/RickyYii)! - Log each inference worker line at the level the worker wrote it at instead of always as a warning, so `RUST_LOG` filters worker output ([#415](https://github.com/magnitudedev/magnitude/issues/415)).

- [#468](https://github.com/magnitudedev/magnitude/pull/468) [`d6db883`](https://github.com/magnitudedev/magnitude/commit/d6db883d803b9b5a92ae8f79b7e57696593ccadc) Thanks [@HEOJUNFO](https://github.com/HEOJUNFO)! - Count the tokens an Anthropic Messages request reads from the prompt cache in the Usage page's input totals, and record cache hits for streamed Messages requests such as Claude Code's, so input, total tokens and the cached share match the same requests made over the OpenAI APIs.

## 0.3.27

### Patch Changes

- [`b51824f`](https://github.com/magnitudedev/magnitude/commit/b51824f33e0c196bf4bd8b2e761dfff007479efa) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Replace the 2-second `notify::PollWatcher` on Windows with a native IOCP `ReadDirectoryChangesW` watcher that opens watched directories in O(1) without directory traversal, passes `lpBytesReturned = NULL` for async calls, and drains all pending overlapped I/O via `CancelIoEx` before teardown; share a single ignored-directory predicate across model discovery and filesystem watching to skip OS volume/system directories (`$RECYCLE.BIN`, `System Volume Information`, `$WinREAgent`, `Config.Msi`, `Recovery`, `lost+found`) and hidden dot-directories; cap total visited entries during recursive model scans; offload async `rewatch()` setup via `spawn_blocking`; and stop `openLogFile` from appending past `maxBytes` when both rename and in-place truncate fail under an external file lock ([#502](https://github.com/magnitudedev/magnitude/issues/502)).

- [`aa440ce`](https://github.com/magnitudedev/magnitude/commit/aa440ce9c1bf4c45e8c35a43bb03b587408ac9ac) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Linux discrete Vulkan model load refusal under default `RLIMIT_MEMLOCK` (8 MiB under `systemd --user` and non-root containers) by removing POSIX `RLIMIT_MEMLOCK` clamping from `Device::host_tier_headroom()` and removing the dead `RLIMIT_MEMLOCK` probe/diagnostic, since neither Vulkan (`vkAllocateMemory` on `HOST_VISIBLE`/GTT heaps) nor CUDA (`cuMemHostRegister_v2`) uses POSIX `mlock(2)` ([#511](https://github.com/magnitudedev/magnitude/issues/511)).

- [`0c9c5b9`](https://github.com/magnitudedev/magnitude/commit/0c9c5b97bde1026b02dab5a884f28ab105675e8e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate reasoning/content grammar ambiguities across the differential autoparser (`GLM-5.3-Flash`, `Laguna-S-2.1`, `Qwen3`, delimiter-only templates) and the `Ministral 3`, `MiniMax-M3`, and `DeepSeek` specialized parsers so recursive tool schemas (such as `"arguments": {"type": "object"}`) certify with zero character-level lexemes instead of degrading to character-level Earley rules and overflowing llguidance's 50,000-item mask limit ([#512](https://github.com/magnitudedev/magnitude/issues/512)).

- [#513](https://github.com/magnitudedev/magnitude/pull/513) [`4e3e04b`](https://github.com/magnitudedev/magnitude/commit/4e3e04bfeafc065a2ed735df699c3e82cd05fbd9) Thanks [@same-pxt](https://github.com/same-pxt)! - Size Metal grouped routed-expert `tables` scratch by `min(max(E, X), B)` rather than `min(E, B)` so bounded-window streamed prefill (`window_slots < widest`) with `PACK` or `INT8` forms does not overflow `tables` into adjacent `NativeGraph` workspace buffers and corrupt activations into non-finite logits.

## 0.3.26

### Patch Changes

- [#498](https://github.com/magnitudedev/magnitude/pull/498) [`6b84928`](https://github.com/magnitudedev/magnitude/commit/6b849282bbcb2d6061fdbc434d8a1b2ac9a3d34b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Run elastic streamed MoE expert banks at full resident speed whenever all experts fit in memory, and allow Auto context selection to choose higher context windows when short prompts run at resident speed:

  - Rehome displaced experts back into their home slots at idle boundaries using zero-copy slab pointer swaps (with hazard-free wave copies for lent slots) and range-sliced bounded expert reloads, switching execution to the resident fast path without streaming overhead or mid-decode disk stalls.
  - Align assessment and runtime elastic reserve budgets, gate prefill row promotion under tight VRAM, and calibrate streamed-vs-resident cache valuation so models stay at full resident speed on short prompts and recover cleanly after long prompts or external GPU/RAM pressure spikes.

- [`e78a15f`](https://github.com/magnitudedev/magnitude/commit/e78a15f94189dd8b2b092d03c3859a7ec7ac93c2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows AMD Vulkan (`amdvlk64.dll` / LLPC on RDNA1/RDNA2) GPU hangs (`Kernel_141` TDR) and post-TDR 100% CPU hangs in streamed MoE expert landing (`routed_land` / `routed_round`): convert packed staged tiles directly via `NAME_place` (eliminating the 20 KiB LDS workgroup window, inner-loop barriers, per-item atomics, and `#pragma seismic_inline_calls` / `InlineExhaustive` SPIR-V bloat), read indirect dispatch grid dimensions from `SEISMIC_BUFFER_GRID` instead of `gl_NumWorkGroups`, and bound Vulkan timeline semaphore and fence waits to detect silent driver TDR stalls as `DeviceLost` ([#355](https://github.com/magnitudedev/magnitude/issues/355)).

- [`917aabf`](https://github.com/magnitudedev/magnitude/commit/917aabfaaaf9af5b44f199da7732b7e68d9430ec) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Probe required CUDA graph lifecycle operations during CUDA device admission so incomplete CUDA translation shims (such as ZLUDA returning `CUDA_ERROR_NOT_SUPPORTED` 801 on `cuGraphAddKernelNode_v2`) are rejected at discovery time and `devices = auto` cleanly falls back to Vulkan; share `seismic::Charges` directly via `Charges::share()` in `BoundBlockAttnRes` and `BoundRnnDraft` instead of reconstructing from `Contract::ALL` (fixing the `HostRam` missing-entry panic on Windows unified-memory Vulkan iGPUs); and honor `GATHER_LANES` in Vulkan `readout_project_rows_gather_choice` (fixing shortlist-refine qualification failures on Vulkan) ([#458](https://github.com/magnitudedev/magnitude/issues/458)).

- [`60c16a2`](https://github.com/magnitudedev/magnitude/commit/60c16a25e553683366f2ae22f9e2ce628d7bc220) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support newer CUDA architectures outside bundled NVRTC 12.9's native target set (such as NVIDIA Jetson AGX Thor `sm_110` and future architectures) by compiling CUDA C++ kernels to forward-compatible baseline PTX (`compute_100`) and linking to native cached CUBIN via the CUDA driver JIT, and validate NVRTC availability, architecture support, and PTX driver floor at CUDA discovery time so unformable CUDA devices cleanly fall back to Vulkan ([#466](https://github.com/magnitudedev/magnitude/issues/466)).

- [`25795f6`](https://github.com/magnitudedev/magnitude/commit/25795f6890aca9d129268c14b3f5a81ce90ca76a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Catch Objective-C exceptions across Metal FFI boundaries (`objc2` `exception` feature) and guard newer macOS Metal classes/selectors (`MTLResidencySetDescriptor`, `newResidencySetWithDescriptor:error:`, `setMathMode:`, `setMathFloatingPointFunctions:`, `architecture`, `supportsCounterSampling:`, `counterSets`, `setShouldMaximizeConcurrentCompilation:`) during Metal discovery, probing, device opening, compilation, and status sampling so legacy or OpenCore Legacy Patcher macOS systems cleanly reject unsupported Metal devices and fall back to Host CPU instead of aborting at startup with `SIGABRT` ([#476](https://github.com/magnitudedev/magnitude/issues/476)).

- [`799adc4`](https://github.com/magnitudedev/magnitude/commit/799adc45b9d1b0a196c0189a67dac5d2601f366d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Resolve omitted, generic (`local-model`, `local`, `default`, `auto`), and third-party harness model names (`claude-*`, `gpt-*`, etc.) on OpenAI (`/inference/v1/chat/completions`, `/inference/v1/responses`), Anthropic (`/inference/anthropic/v1/messages`, `/inference/anthropic/v1/messages/count_tokens`), and standalone engine endpoints to the currently active (loaded/loading/incoming) model — or to the sole servable installed model when none is loaded — while keeping explicit `hf:` / `local:` and catalog legacy model IDs strict, echoing the resolved canonical model ID in responses, and fixing HTTP 404 `model_not_found` error messages that previously echoed only the raw model name instead of explaining the failure and listing loaded/available models ([#481](https://github.com/magnitudedev/magnitude/issues/481)).

- [`1a8304a`](https://github.com/magnitudedev/magnitude/commit/1a8304a8505de729f790068112898f068461e010) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Harden the native Jinja chat-template parser, runtime, and value operations against denial-of-service crashes (`SIGFPE`, `SIGSEGV`, `SIGABRT`, and unbounded memory/CPU exhaustion) from crafted `tokenizer.chat_template` metadata in GGUF files at model-inspection and render time ([#482](https://github.com/magnitudedev/magnitude/issues/482)).

- [`cc2c875`](https://github.com/magnitudedev/magnitude/commit/cc2c875f987d724d8328b7d54cb95803438d7496) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Treat Linux `prctl(PR_SET_TIMERSLACK, 1)` refusals (`EINVAL`, `EPERM`, `EACCES`, `ENOSYS`, `EOPNOTSUPP`) in `seismic-io` as non-fatal — logging once and keeping the default thread timer slack — so model loading no longer aborts on gVisor and restricted container sandboxes, and apply the same sandbox-resilient fallback to best-effort `POSIX_FADV_RANDOM`, worker `RLIMIT_CORE`, sysfs volume UUID probing, and `getpwuid_r` `EACCES` ([#484](https://github.com/magnitudedev/magnitude/issues/484)).

- [`fec2110`](https://github.com/magnitudedev/magnitude/commit/fec2110af2510432f8e31acb2e83cead43e6e086) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix concurrent launch grouping and single-request head transaction bounds ([#488](https://github.com/magnitudedev/magnitude/issues/488), [#497](https://github.com/magnitudedev/magnitude/issues/497)):

  - Extract single-owner launch-fit predicates (`draft_admits_launch`, `head_admits_launch`, `shared_head_admits_launch`) shared between graph-class preparation, kernel served-row bounds, and `ExecutorDomain::shares_launch`, preventing banked DSpark/MTP and wide-block DFlash concurrent launches from coalescing into unprepared graph classes ([#488](https://github.com/magnitudedev/magnitude/issues/488)).
  - Enforce launch-wide row, slot, selection, and exported-logits limits in `ExecutorDomain::shares_launch`, respect remaining row budget for pre-composed parked/pending work in `Service::reserve`, and cap every emitted `Operation::Head` to `max_launch_rows` across `FrontState` and `DrafterState` ([#497](https://github.com/magnitudedev/magnitude/issues/497)).

- [`744e6e6`](https://github.com/magnitudedev/magnitude/commit/744e6e6f5c9488b2b240ff814720f4ce04c84225) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix APU / shared-RAM memory planning, kernel aperture discovery, and hardware display ([#492](https://github.com/magnitudedev/magnitude/issues/492)):

  - Reserve OS working-set headroom and driver/compaction `cache_reserve` in static catalog assessment (`MemoryBudget::stable`) on unwired unified-memory APUs, and keep `StoreReserveKind::UnwiredUnified` structural even when `reclaim_band == 0` or `/proc/zoneinfo` is unavailable.
  - Exclude swap-backed `cold_reclaimable` pages from unwired-UMA runtime mandatory admission (`budget()`, `free()`, `room()`, `State::covers()`) to prevent Linux TTM / WDDM swap-out hangs.
  - Read Linux `amdgpu` DRM sysfs `mem_info_vram_total` and `mem_info_gtt_total` during discovery so BIOS-carved VRAM is preserved alongside OS RAM and host-backed apertures are bounded by the kernel GTT ceiling; determine unified-host topology structurally from `DeviceMemory::Host` to prevent Windows `dedicated >= raw_total` split-brain.
  - Fold integrated GPU BIOS carve-outs into the single `UnifiedMemory` domain in hardware projection (eliminating double-listing in `memoryDomains`) and project/display the active integrated GPU's `stable_capacity_bytes` aperture beside total unified RAM.

- [`cc597b7`](https://github.com/magnitudedev/magnitude/commit/cc597b746bacf51ebad2beb756a40a1663da7005) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix fatal macOS startup crash (`MacUpdateAdmissionFailed: The application installation could not be locked safely.`) for standard (non-admin) users launching `/Applications/Magnitude.app` (both Desktop and `magnitude serve`) when the bundle is owned by the user in a non-writable parent directory without an existing lock file, in a world-writable folder, or on filesystems rejecting directory `fsync`: shared startup admission now cleanly degrades to read-only (`NotOwner` / `NotWritable` / `UnsafeLocation` / `AdmissionUnavailable`) with in-place updates disabled while retaining shared `flock` protection when a valid lock file exists and keeping exclusive installer admission, active-updater busy refusal, and disk-image launch detection strict ([#496](https://github.com/magnitudedev/magnitude/issues/496)).

- [`4b0576d`](https://github.com/magnitudedev/magnitude/commit/4b0576d95cb73db331d17888dae32cd3ff96a6d3) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Admit speculative drafters (MTP / DFlash2) in Auto mode whenever they physically fit in memory rather than rejecting them statically pre-load, and overhaul runtime adaptive draft control and memory management so unprofitable drafting never slows down generation:

  - Calibrate live plain decode speed (`V(1)`) on streamed MoEs with exponential backoff and prevent unmeasured or thrashing wider verification rounds from inflating assumed plain decode cost, plus add 2-pass `Switch::Leave` probing and unblock pipelined plain continuations (`plain_continuation_blocked`) for non-fronting drafters like DFlash2 so plain decode runs at full resident speed.
  - Add physics-based runtime drafter memory yield (`ParkReason::RuntimeYield`) on partial expert banks: when drafting is unprofitable or its memory footprint costs more expert-bank slots than drafting gains, yield the drafter with zero VRAM/UMA reserve (parking to host RAM on discrete GPUs or unloading on Apple Silicon unified memory) so the expert bank expands immediately into the freed memory.
  - Fix stale `held_step_seconds` valuation in `value_cache()`, persist learned `IdleClass` rebuild cost across evictions, track CUDA `record_nanos` in `GraphReplays`, and promote warm `IdleClass` before restoring a parked drafter head to eliminate multi-second TTFT sawtooth regressions ([#418](https://github.com/magnitudedev/magnitude/issues/418), [#499](https://github.com/magnitudedev/magnitude/issues/499)).

- [`6ed3d06`](https://github.com/magnitudedev/magnitude/commit/6ed3d060f0c019b7afabf280b3e9922a85fb5b34) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Ensure concurrent multi-request batches crossing the decode workspace threshold always size and commit the elastic prefill workspace arena before launch, and guard runtime drafter memory-rent telemetry against untimed verify rounds and below-resident plain predictions.

- [`e2a4a73`](https://github.com/magnitudedev/magnitude/commit/e2a4a733af01471968ec2025f85c08dc0bac65b0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix multi-GPU live serving decode throughput regression (`temperature: 0.0` greedy chat requests now use device-side sharded GPU argmax instead of full-vocab host readout, and sampled multi-GPU readout/selection eliminates per-token `O(V log V)` sorts and redundant full-vocab `exp()` passes, lifting 180B `Qwen3.8-Flash-Next` live `2× RTX 3090` decode from ~22 tok/s to 83.9 tok/s greedy / 63.4 tok/s sampled), and fix multi-GPU streamed expert-bank VRAM contention OOMs by reserving deferred runtime headroom during bank growth and synchronously reclaiming evictable bank slots via `DeviceLedgers::reclaim` under allocation refusal.

- [`52f3cc4`](https://github.com/magnitudedev/magnitude/commit/52f3cc4d6e1c96ae0a7c4e1364abffe51b908f98) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix three multi-GPU (`P >= 2`) speculative MTP execution bugs in `ShardedMeshExecutor`: protect unbound rank-0 optional drafter/vision VRAM (and reclaim streamed expert bank slots on rank 0 before lazy binding) so streamed multi-GPU models no longer OOM on first drafter import; advance chained MTP drafter recurrent/KV state with `OwnedStateAdvance::begin_rows` using `operation.row_count()` / `committed_rows()` / `acceptable_rows()` / `front_rows()` so multi-row chained drafting no longer panics on tape slot bounds or over-advances `head_seq.position()`; and bind static zero `[rows, 2]` `StepInputs.guesses` tensors in sharded streamed FFN graphs when rank 0 builds MTP front-row target graphs.

- [`a4df5c7`](https://github.com/magnitudedev/magnitude/commit/a4df5c76e9dc644a51e32bdec08e6cfdc79bb2ea) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix multi-GPU (`P >= 2`) VRAM allocation refusals during prefix-cached multi-turn speculative decoding (`allocate output slot`, `provision sharded drafter head state`, and sibling runtime device allocations) on streamed MoE expert banks:

  - Route all runtime sharded device allocations (`relocate_mesh_blocked_tails`, `mesh_state.provision`, `admit_row_class`, `ensure_verify_readout`, `extract_rank0_features`, `ensure_drafter_bound`, `step_drafter`, `ensure_vision_bound`, `encode_vision`, and pipelined bank setup) through a single-owner progressive VRAM reclaim loop that evicts idle caches/pools and synchronously reclaims streamed expert bank VRAM in escalating chunks until the allocation succeeds or evictable VRAM reaches floor.
  - Release partially imported weights and avoid poisoning `ComponentLoader::load`'s cache on transient allocation, capacity, or submit refusals (`WeightImportError::Refused` / `Allocation` / `Submit`) so lazy drafter and vision imports succeed on retry after VRAM reclaim.
  - Replace the 1-shot `reclaim_under_pressure()` retry in `ShardedExecutionOwner` with a shared bounded progressive pressure-relief loop covering target steps, verify steps, drafter head operations (rank-0-scoped), and vision encoding (rank-0-scoped).
  - Preserve prefill row-class headroom in `rank_device_growth_reserve` whenever no non-decode graph is cached, keep a modest transient step cushion when one is cached, and include rank-0 drafter head-state slab headroom so background elastic bank growth does not drain free VRAM to single-digit MiB between turns.

- [`fe28d3b`](https://github.com/magnitudedev/magnitude/commit/fe28d3b1dddb0f75328d5bc25076b6efcf7012a7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix four streamed multi-GPU (`P >= 2`) inference performance regressions on large MoE models:

  - **Step-scoped exchange pulsing & settled bank polling:** Scope `Pulse` beats (both synchronous submission activation and the background `expert-exchange-pulse` thread) to active in-flight step slots (`seq % table.slots()`, skipping multi-lane scratch tables during non-grouped decode), eliminating ~120 ms/tok of pinned-memory thrashing and lock contention at 262K context on both `P = 1` and `P >= 2`, and align `ShardedExecutionOwner::maybe_poll_streamed_banks` with single-GPU `Owner` cadence so settled banks are not re-polled on every token.
  - **Full per-rank streamed bank pricing:** Run `measure_tier_copy`, `adopt_volumes`, `finalize_sites`, `BankPricing` / `LoadPricing`, and `WorkerCommand::Reprice` for every sharded rank (and wrap `measure_tier_copy` ledger allocations in `ledgers.changes().back(...)` so fresh GPUs without cached `TierCopy` records do not panic), enabling calibrated PCIe/DMA pricing and `LinkMover` async staging on all ranks.
  - **EP expert ownership filtering:** Propagate static per-rank EP `owned_experts` ranges into `HostRecords`, `Directory`, `Telemetry`, `StepKeys`/`Rows`, `Prefetch`, and `LinkMover` so ranks never track, prefetch, or pollute calibration/history with experts owned by peer ranks.
  - **Direct HostTier execution & MTP draft hints:** Enable `direct_tier` zero-copy HostTier fallback on `GeneralRouted` (`mode=0` on `front_reads`) and wire `notify_draft_window` / `notify_draft_tokens` across sharded ranks during MTP speculative decoding, eliminating Rank 1 Phase-A DMA stalls and VRAM overflows.

- [`5eb2499`](https://github.com/magnitudedev/magnitude/commit/5eb2499e78f41d03e0593fbe90370a219c892b6f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix multi-turn prefix-cache tail relocation failing under tight VRAM with `internal engine failure: only a blocked last page is relocated`: re-read `blocked_tails()` after `grant_state_growth` (whose synchronous `CacheKind::Prefix` reclaim can evict the retained checkpoint that was blocking the partial last page), and re-evaluate state-pool block growth across synchronous spare/prefix slab reclaim in `grant_state_growth` so freed in-block slabs are reused and shrunk spare slabs are accurately re-reserved.

- [`348d0dd`](https://github.com/magnitudedev/magnitude/commit/348d0ddc0b3a2cf59d1442f2478a69bfa3c44c8c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Gate multi-stream (`HyperConnections`) decoders paired with drafts that require sublayer feature taps (`TapPoint::Sublayer`) in `sharded_mesh_unsupported_feature` so multi-GPU assessment, planning, preview, search, and execution cleanly collapse to single-device (`P = 1`) instead of failing chat completions at runtime on `ShardedMeshExecutor`.

- [`cf8f62f`](https://github.com/magnitudedev/magnitude/commit/cf8f62fde54588ae1a02a70ebfb9b579d7a0fe72) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Hugging Face search rejecting valid multi-shard split GGUF repositories (such as `oracomputing/Qwen4-35B-A3B-Ora-GGUF`) as unreadable when the first shard's shape metadata appears after `tokenizer.ggml.tokens` or fits inside the initial prefix read: avoid running `HeaderExtent::Whole` tensor-directory validation on a single split shard before full multi-shard inspection, and bump the search shape cache version (`model-file.v9`) to drop stale cached `Unreadable` results.

- [`22330ca`](https://github.com/magnitudedev/magnitude/commit/22330caa1e77b232b590020294110555f9d6d52e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix streamed multi-GPU loading and generation on HyperConnections MoE models such as Qwen3.8 Flash Next across smaller-VRAM multi-GPU setups (e.g., 2× RTX 3060 12GB and RTX 3090 + RTX 3060) by permitting `S = 0` in `route_shared`, `routed_route_shared`, and `routed_route_streamed` for non-shared-owner ranks ([#453](https://github.com/magnitudedev/magnitude/issues/453), [#483](https://github.com/magnitudedev/magnitude/issues/483)) and omitting unused HyperConnections stream-carry ports from sharded grouped prefill split graphs; and fix `run_priced` to settle pending standing/load measurements when a worker reports `PricesPending` after an un-pending preview instead of aborting with `409 prices_pending` ([#412](https://github.com/magnitudedev/magnitude/issues/412)).

- [`c9ff5eb`](https://github.com/magnitudedev/magnitude/commit/c9ff5eb004f0e9324f35acaf9a3d0671e1110535) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix idle `VisionGraphPool` slots leaking as unreclaimable component memory across image resolution classes and on vision unload/reclaim, and price max-class vision graph execution workspace/output in `Phase B2-Vision` assessment and startup vision headroom ([#416](https://github.com/magnitudedev/magnitude/issues/416)).

- [`9d7ae17`](https://github.com/magnitudedev/magnitude/commit/9d7ae17e9826317834dc527dffc0cf10caa70c0f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a Vulkan `Inner::recording` re-entrant mutex deadlock and `Opened`/`TimelineSemaphore` reference cycle during cross-queue submission retirement: `TimelineSemaphore` now retains `Arc<Inner>` instead of `Device` (`Arc<Opened>`), and `Inner::retire_up_to` defers dropping retired wait owners and `Arc<Opened>` references until after `self.recording` is unlocked.

- [`dbd60b2`](https://github.com/magnitudedev/magnitude/commit/dbd60b2417a2544194e2c5f58a62912eeb4300a4) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Account for Windows WDDM non-local (Shared GPU Memory) and Vulkan discrete non-device-local host-aperture ceilings and reserves in topology discovery, memory budgeting, execution planning, and model assessment so host-tier capacity, disk spill, and decode-speed estimates accurately reflect real usable host-tier memory.

- [`175004b`](https://github.com/magnitudedev/magnitude/commit/175004b8e96853e8bdd5267b2e98759a1d134b4e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support Windows enterprise proxies (WinINET/WinHTTP static, per-scheme, PAC, and WPAD) and OS-trusted corporate root CAs across Magnitude's service, CLI, and inference engine, and surface startup TLS/proxy retry diagnostics clearly in the UI and desktop log.

- [`e6d5505`](https://github.com/magnitudedev/magnitude/commit/e6d5505bc25ec35022c6b6826428d86e0fde8ff5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Use Device-scope `devicecoherent` loads and a workgroup-wide acquire fence when Vulkan streamed decode combine kernels (`routed_output_sited`, `routed_down_sited`) read recycled host-shared `site_output` buffers, use `streaming_load` for `SEISMIC_BUFFER_STEP` in `routed_copy`, and add offline Polaris RADV (Wave64, `!float16`, `!matrix`, `inline_calls`) SPIR-V formation regression coverage.

## 0.3.25

### Patch Changes

- [`0748e9d`](https://github.com/magnitudedev/magnitude/commit/0748e9db8e3caa0dd51f52c9229fda96798ddb6a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Bump `SEARCH_VERSION` from 47 to 48 to invalidate poisoned on-disk `ReferenceFallback` tuning cache records written by `0.3.20..0.3.23` prior to [#417](https://github.com/magnitudedev/magnitude/issues/417) (`412b2d975`), so affected users recover automatically on upgrade without manually clearing their kernel cache ([#417](https://github.com/magnitudedev/magnitude/issues/417)).

- [`1cdb8a4`](https://github.com/magnitudedev/magnitude/commit/1cdb8a4d800df58429ded05e43f631fde55ed0f1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix streamed `HostTier` starvation during active requests, stop clamping Linux CUDA `HostTier` to POSIX `RLIMIT_MEMLOCK`, restore dynamic staging and `vram_stage` allocation after banks grow from `floor=6`, and harden Windows `inference.log` rotation/reopen so transient file locks no longer mute logging ([#413](https://github.com/magnitudedev/magnitude/issues/413), [#418](https://github.com/magnitudedev/magnitude/issues/418)).

- [`97a2c15`](https://github.com/magnitudedev/magnitude/commit/97a2c15d75c9557cd07bcf1e18636213431ff372) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix discrete CUDA `Records` pool leak (`Copies`/`ExpertTransport` and `DecodeReactor` reference cycles that could abort sequential streamed model reloads), allow unaligned row slicing for non-GEMM `ExpertOutputNorm` and recurrent weights on multi-GPU `ExpertOwned` loads, and enable streamed multi-GPU `GeneralRouted` execution over `LowRankGated` `HyperConnections` layers.

- [`60f0351`](https://github.com/magnitudedev/magnitude/commit/60f03512e247bb87114b8b52f3a75b095449ac3a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate per-request streamed expert-bank sawtooth, speculative block-slack capacity refusals, and multi-turn KV prefix cache wipes under tight VRAM by charging speculative shared-block slack strictly from unclaimed memory, pricing bank reuse against observed decode steps and per-prompt prefix horizons, and decaying unhit cold prefixes via Bayesian expected tokens.

- [`a64482b`](https://github.com/magnitudedev/magnitude/commit/a64482be34528240235005d8cde2821d68c11007) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix streamed discrete-GPU decode throughput and estimator accuracy on tight-VRAM GPUs (e.g. RTX 3070 8 GB): route small/direct-tier experts via cost-driven `direct_tier_for_group` + `DecodeDmaMode::BankOnly`, fix `predecessor_selected` GPU completion timestamp and `Compute::wake_noticer` condvar wakeup, and unify streamed decode pricing with a CPU compute Roofline lower bound ([#460](https://github.com/magnitudedev/magnitude/issues/460)).

- [`7b13ce3`](https://github.com/magnitudedev/magnitude/commit/7b13ce3d008d7d99d630000461d7385dacec66f0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan OOM on 3-heap non-ReBAR iGPUs (e.g. Windows 11 Radeon 780M) where `granule_block` pinned to the 256 MiB BAR window (`heap[2]`) by excluding secondary BAR windows when a large `device_local` heap is present and routing unmapped unified `bank_stores` to `Contract::DeviceOnly` ([#458](https://github.com/magnitudedev/magnitude/issues/458)).

- [`c162524`](https://github.com/magnitudedev/magnitude/commit/c162524dca6a32aa3e2c1e13ad81dccfe4d18f18) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows AMD Adrenalin (`amdvlk64.dll`) `0xC0000005` crash during Vulkan pipeline compilation by reverting global `inline_calls = true` on `AMD_PROPRIETARY` (keeping `merge_maximal_reconvergence_returns = true`) and scoping call inlining strictly to streaming landing shaders via `#pragma seismic_inline_calls`, while macro-inlining `routed_output_arrive_last` ([#469](https://github.com/magnitudedev/magnitude/issues/469), [#473](https://github.com/magnitudedev/magnitude/issues/473)).

- [`beae93a`](https://github.com/magnitudedev/magnitude/commit/beae93a32f1dd18a37b2281dfb62477066279b65) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Unify engine memory sensing, headroom, cache reclamation, and elastic bank management across macOS, Linux, and Windows (CUDA, Vulkan, and Metal):

  - **Memory sensing & headroom:** Keep physical VRAM capacity with live DXGI/Vulkan budget tracking ([#382](https://github.com/magnitudedev/magnitude/issues/382)), bound Windows WDDM CUDA free VRAM by live NVML with stale-reading refresh on idle admit, exclude macOS swap/compressed pages from elastic caches while eliminating 1s telemetry skew ([#383](https://github.com/magnitudedev/magnitude/issues/383)), handle Linux PSI `EINVAL` / `RLIMIT_MEMLOCK` / shared-cgroup clean cache ([#418](https://github.com/magnitudedev/magnitude/issues/418)), and consolidate all reserve/headroom formulas into a single-owner policy.
  - **Pools, reclaim & resize reliability:** Split `PoolClass::State` into `HistoryState` and `RecurrentState` ([#378](https://github.com/magnitudedev/magnitude/issues/378)), chunk oversized group buffers and pool slabs by `max_allocation` ([#385](https://github.com/magnitudedev/magnitude/issues/385)), unify synchronous cache reclamation and the expert-bank resize state machine with a hard load-phase barrier, fix WDDM growth-refusal sawtooth and post-contention regrowth stalls, reconcile idle `PoolClass::Records` releasing bytes, and honor multi-granule state-pool block floors in `releasable_prefix`.
  - **Multi-GPU & CUDA execution:** Share a process-wide `HostRam` ledger across mesh ranks with `PoolClass::Records(rank)`, add live per-rank streamed MoE bank shrink and regrowth for multi-GPU (`P>=2`) serving under VRAM contention, and retain waited CUDA `PooledEvent` handles across streams until waiting streams complete.

- [`05b7bb5`](https://github.com/magnitudedev/magnitude/commit/05b7bb572d9993e56cc1e2160edb0387fa304890) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add multi-GPU (`ShardedMesh`, `P >= 2`) support for HyperConnections / Qwen3.8 Flash Next / GLM-5-Next architectures, accelerate whole-step decode with host-backed NGram tables, and fix multi-GPU compatibility gaps across model families ([#453](https://github.com/magnitudedev/magnitude/issues/453)):

  - **Multi-GPU HyperConnections, GatedDelta & QSA:** Enable `ShardedMesh` execution for `LowRankGated` and `Sinkhorn` `HyperConnections`, `HyperConnections` + `GatedDelta`, and source-0 Query-Selected Attention (QSA) with pre-collapse rank-0 MTP feature capture, while keeping `PickedPooledAttention` cleanly gated.
  - **Whole-step CUDA graph timelines & decode performance:** Support dynamic `Wait`/`Signal` timeline updates inside `CompiledWholeStep` (`launch_with_timelines`) and enable parallel rank dispatch for `HyperConnections`, keeping `NGramInput` decode inside a single compiled graph (~31x lower host enqueue latency; up to 92 tok/s decode and 3,080 tok/s prefill on 2x RTX 3090 for `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0`).
  - **Accurate multi-GPU cost modeling & architecture compatibility:** Exclude streamed `NGramInput` SSD tables from resident `non_routed_bpe`, account for `HyperConnections` weights and exact `GatedDelta` tensor sizes in `ModelGeometry`, unlock resident `ExpertOwned` sharding for `Ergo`, add per-layer `DenseFfn` sharding for heterogeneous MLP widths (e.g., Gemma 4 double-wide layers), pin `LiLiCorr` corrector weights to rank 0, fix `PlainRoute` + streamed `GeneralRouted` bias materialization, and expose image modality on multi-GPU VL models when `ShardedVisionRuntime` is active.

- [`da124b1`](https://github.com/magnitudedev/magnitude/commit/da124b1ac3d2e3119d40f48d3a05b672d722c6a9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Speed up NVFP4 CUDA decode on Ampere/Ada (SM 86/89) via `KBlockPipe` staging, unrolled `q=0..4` loops, k-block splitting, and `KSPLIT=8` for underfilled `stream_mix_down`.

- [`8d9fc3e`](https://github.com/magnitudedev/magnitude/commit/8d9fc3ec94a7b6e79ebf945339dda21959397c85) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Unify `Auto` context selection across engine assessment, model loading, and the context picker to prefer the largest fully resident context window down to 64K before falling back to larger streamed context rungs (while continuing to admit tight-fit models down to 32K when no 64K+ rung fits).

## 0.3.24

### Patch Changes

- [`431af21`](https://github.com/magnitudedev/magnitude/commit/431af21e8acdb2d8f822898b7583e265acdc315f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Linux discrete CUDA double-subtracting competing GPU memory (`others`) in `bank_budget` by removing the stale global `CudaCtxTrack` reserve tracker and using the pure capacity-derived elastic headroom `(capacity / 32).clamp(256 MiB, 512 MiB).min(capacity / 4)`, restoring full VRAM utilization and dynamic bank growth when external GPU memory frees ([#431](https://github.com/magnitudedev/magnitude/issues/431)).

- [`36b007e`](https://github.com/magnitudedev/magnitude/commit/36b007e48f20cf727062936c3f1683022c051c40) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate Desktop Chat cold-start flash and model-selector jitter by holding the startup loading skeleton until installed models finish initial assessment and servable models catch up, without ever blanking an already-settled chat view.

- [`f5c7054`](https://github.com/magnitudedev/magnitude/commit/f5c705429855bdd952125744ca8c7215f86603f9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Linux Desktop crashes under GNOME Wayland (such as Ubuntu 26.04 LTS) by passing `--ozone-platform-hint=auto` and `--disable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan` in the Linux launcher unless overridden by the caller ([#451](https://github.com/magnitudedev/magnitude/issues/451)).

- [`412b2d9`](https://github.com/magnitudedev/magnitude/commit/412b2d975b9985e6aab9315668b820668f1ac19c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Metal kernel tuner reference specialization mismatch on mixed-quant MoE models such as Inkling 2 Mini at 32K context by preserving distinct reference values on dependent launch parameters in `OnDevice::with_defaults_at` ([#417](https://github.com/magnitudedev/magnitude/issues/417)).

- [`5ab073d`](https://github.com/magnitudedev/magnitude/commit/5ab073d0e3ba9e56d438290e7c2e6855e0a18714) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix transient VRAM contention during standing kernel measurement permanently caching `Record::Unobtainable` across restarts by preserving structured capacity-refusal provenance, releasing attempt markers and emitting `MeasureFailure::Busy` when `required <= physical_capacity`, and waking backed-off measurement retries immediately when `models load` is requested ([#448](https://github.com/magnitudedev/magnitude/issues/448)).

- [`dec0977`](https://github.com/magnitudedev/magnitude/commit/dec0977fe0e029cfcdcb3bede543712d2f12c032) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix vision requests hanging for minutes with 0% GPU utilization and wedging follow-up text requests on quantized multimodal projectors (such as `LFM3-VL-2B-Q8_0`, `Muse-Glimmer-30B`, and `Qwen4-35B-A3B`) by replacing the single-threaded scalar reference interpreter in host dequantization with multi-threaded SIMD `decode_f32_host` across all registered GGUF formats ([#416](https://github.com/magnitudedev/magnitude/issues/416)).

- [`2f68ef3`](https://github.com/magnitudedev/magnitude/commit/2f68ef3cbcb7bd2eb9e5b6c0e82be5a1e82eb06b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows AMD Vulkan (`amdvlk64.dll`) routed-expert corruption and stalls by enabling call inlining on `AMD_PROPRIETARY`, replacing the Vulkan two-phase `LANDED` state machine with a uniform scalar grid-stride loop, unifying `routed_land`/`routed_round` onto a single `Workgroup` block with standard `barrier()`, and emitting member-level `devicecoherent` loads ([#355](https://github.com/magnitudedev/magnitude/issues/355)).

- [`ed132bb`](https://github.com/magnitudedev/magnitude/commit/ed132bbcc2db0f5a6385f5c7d11d386be115e8eb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows Vulkan immediate `opening the Vulkan device failed: device lost: vkQueueSubmit2` retry failures after a driver reset/TDR by invalidating poisoned `VkInstance` handles on `VK_ERROR_DEVICE_LOST`, retrying `Device::open` on a fresh `VkInstance` across the WDDM reset window, preserving `LoadError::DeviceLost` across open/tuning/qualification, and stopping `prepare()` from absorbing `DeviceLost` into `Preparation::Incomplete` ([#393](https://github.com/magnitudedev/magnitude/issues/393)).

- [`1849c5a`](https://github.com/magnitudedev/magnitude/commit/1849c5ab69bf8fb22334a34ab4d362937fd1cd7f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Speed up Metal decode and prefill across Apple Silicon (up to +70% faster on M1 Ultra, beating `llama.cpp` by 1.26x on `Qwen4-35B-A3B`) by keeping one concurrent compute encoder open across `DirectBatch::group()` boundaries with in-encoder buffer barriers instead of tearing down/reopening an encoder per launch group, and by fusing Metal `stream_mix_up_collapsed` ([#373](https://github.com/magnitudedev/magnitude/issues/373)).

## 0.3.23

### Patch Changes

- [`600deb5`](https://github.com/magnitudedev/magnitude/commit/600deb5eaaa839f1a5b11d77019ef1da590a8c03) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Desktop in-app updater downloads failing with `"Could not download Magnitude ..."` across macOS, Windows, and Linux by executing `redirect: "manual"` requests through Electron's `net.request` (returning the real `3xx` `Response` and `Location` header instead of `net.fetch` throwing `Error: Redirect was cancelled`), while preserving Electron's proxy and Keychain authentication stack and logging underlying update transfer failures.

## 0.3.22

### Patch Changes

- [`d55e0b3`](https://github.com/magnitudedev/magnitude/commit/d55e0b301857fac8f44dfac7db367a4d32c02b81) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a Windows WDDM CUDA load-time panic ("a graph is recorded only with no device work queued") by retiring stream-level state with `cuStreamSynchronize` in `Device::drain`, after `cuGraphUpload` in `DirectGraphBuilder::instantiate`, and during graph cost calibration ([#427](https://github.com/magnitudedev/magnitude/issues/427)).

- [`859bdab`](https://github.com/magnitudedev/magnitude/commit/859bdab1061695d79a3c95aaf70e1ad5d663537f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support multi-GPU execution for `PostNorm`, `ScaledPostNorm`, and `GatedPostNorm` models (including Ergo) and enable pooled multi-GPU streamed-MoE admission backed by host RAM with accurate mixed-quantization and rank-0 auxiliary/shared-expert pricing ([#412](https://github.com/magnitudedev/magnitude/issues/412)).

- [`903d132`](https://github.com/magnitudedev/magnitude/commit/903d1329df880d6a98e52efd6f391b26bd8a8712) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent permanent cross-upgrade measurement cache poisoning and `walk.probe` hangs on streamed (>VRAM) models: scope `Record::Unobtainable` and attempt markers to the engine build while preserving valid `Measured` records, capture worker diagnostics and active `PointKey` on hung/failed jobs, bound clock-stabilization descent loops and form `walk.probe` uncontended before background kernel compiles, surface unavailable measurements as `device_unavailable` instead of `load_preview_failed`, and add connect/request timeouts plus capped exponential retry backoff for Hub metadata checks ([#424](https://github.com/magnitudedev/magnitude/issues/424)).

- [`937d8d9`](https://github.com/magnitudedev/magnitude/commit/937d8d9e49dfa5524aa370253c10c41396de2214) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan streamed-MoE (`routed_round` / `routed_land`) qualification byte corruption on Windows AMD `AMD_PROPRIETARY` (`amdvlk64.dll` LLPC) GPUs: add `HOST | HOST_WRITE` synchronization to Vulkan batch/transfer leading barriers, read host-shared `conveyor` buffers via coherent `PhysicalStorageBuffer` loads (`MakePointerVisible | NonPrivatePointer`), eliminate cross-block `WorkgroupMemoryExplicitLayoutKHR` shared-memory type-punning by unifying window writes and `GlslShared` reads on `seismic_shared_u32`, and inline streaming barrier macros ([#355](https://github.com/magnitudedev/magnitude/issues/355)).

- [`88dadd6`](https://github.com/magnitudedev/magnitude/commit/88dadd653fb2f4fb86fd691715b28c8a5cf0cc02) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Scale Vulkan vector `attention_prefill` (`MATRIX = 0`) partition scratch by `M * SLICES` (`VECTOR_PARTS`) so `deepseek41` and `glm5-next` no longer allocate 8.00 GiB of temporary partials and hit Linux RADV 4 GiB / Windows AMD 2 GiB single-allocation `DoesNotFit` limits, and detect body-matrix quantization for split-shard GGUFs ([#425](https://github.com/magnitudedev/magnitude/issues/425)).

- [`859bdab`](https://github.com/magnitudedev/magnitude/commit/859bdab1061695d79a3c95aaf70e1ad5d663537f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support Ergo models on Vulkan by implementing dynamic activation operand recipes `nvfp4g16a4f` (FourOverSix MAE) and `mxfp8g32a8` across Vulkan projection and routed-MoE kernels, and include bound element representations in `KernelDomain` diagnostics ([#400](https://github.com/magnitudedev/magnitude/issues/400)).

- [`9d7f5ba`](https://github.com/magnitudedev/magnitude/commit/9d7f5ba5c4f98a2884dffdcd3f933753bef45c24) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix load-time SIGABRT (`an opened executor places every contract` at `seismic/runtime/src/memory.rs:187`) on Intel Arrow Lake / Meteor Lake iGPUs (and other Vulkan devices without a combined `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` memory type) by falling back to coherent uncached `HOST_VISIBLE | HOST_COHERENT` memory for `Shared`/`Words` when no cached coherent type exists, and enforce complete contract placement before marking any executor `Available` ([#423](https://github.com/magnitudedev/magnitude/issues/423)).

- [`859bdab`](https://github.com/magnitudedev/magnitude/commit/859bdab1061695d79a3c95aaf70e1ad5d663537f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Reclaim expert-bank VRAM headroom on Windows WDDM CUDA and Vulkan GPUs by replacing the Linux TTM 75% double-reserve with a bounded `WddmLocal` reserve policy, adding a live per-slot DXGI headroom guard during bank growth, aligning planner/assessment elastic-bank sizing with runtime reserves, and bucketing `prefill_arena` workspaces by prompt length ([#413](https://github.com/magnitudedev/magnitude/issues/413)).

- [`5685ec5`](https://github.com/magnitudedev/magnitude/commit/5685ec53aab05de2656a59cdc0e6a17d2f92a1d5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows service startup failure (`ERROR_INVALID_PARAMETER` / "Could not create the owned Windows process") when proxy or case-duplicate environment variables (such as `NO_PROXY` + `no_proxy` or `HTTP_PROXY` + `http_proxy`) are present ([#419](https://github.com/magnitudedev/magnitude/issues/419)).

## 0.3.21

### Patch Changes

- [#397](https://github.com/magnitudedev/magnitude/pull/397) [`a004a3b`](https://github.com/magnitudedev/magnitude/commit/a004a3bbd5b05d64cda78ee023817353a36b1b7e) Thanks [@HEOJUNFO](https://github.com/HEOJUNFO)! - Stop each streamed Anthropic Messages content block before the next one starts, as the Anthropic API does, so Anthropic SDK clients report each thinking, text and tool-use block when it ends instead of the last block repeated.

- [`ae19a83`](https://github.com/magnitudedev/magnitude/commit/ae19a8300bdf623625c3d8c61d621796cf5c80e1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Support system and authenticated HTTP/HTTPS proxies across Desktop, CLI, and auto-updates by resolving macOS System Settings/Keychain and shell proxy configuration and failing fast with a typed `ProxyAuthenticationRequired` error on HTTP 407 ([#392](https://github.com/magnitudedev/magnitude/issues/392)).

- [`2cd26f8`](https://github.com/magnitudedev/magnitude/commit/2cd26f847196c1bbe9efa67274850d60e3ed04f8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix startup invariant panic (`Claim::into_cache`) on RNN DSpark drafters (e.g. `inkling-2-small:gguf:iq2`) by stripping intentional unallocated runtime-scratch reserves (`reserved_floor`) when an optional component idles into cache and restoring them via `Claim::restore_reserve` when re-activated.

- [#386](https://github.com/magnitudedev/magnitude/pull/386) [`104b75b`](https://github.com/magnitudedev/magnitude/commit/104b75b21a20fe0136d94338efbb4b2f84410d95) Thanks [@apdurden](https://github.com/apdurden)! - Fix MTP head priming projection elements for mixed-quant selected-read models

- [`ae19a83`](https://github.com/magnitudedev/magnitude/commit/ae19a8300bdf623625c3d8c61d621796cf5c80e1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix streamed-MoE decode throughput regression on Windows WDDM CUDA and reserve-bounded GPUs by eliminating continuous expert-bank grow/shrink thrashing: enforce `bank_budget` on expert-bank backing, continuously value `PrefixCache` and `GraphSlots` across hold and growth counterfactuals, and evict yielding caches cleanly before growth ([#409](https://github.com/magnitudedev/magnitude/issues/409)).

- [`ae19a83`](https://github.com/magnitudedev/magnitude/commit/ae19a8300bdf623625c3d8c61d621796cf5c80e1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan stability, AMD RDNA2/Polaris performance and load timeouts, low-VRAM long-prompt 503s, and GPU discovery hangs:

  - Eliminate AMD RDNA2/Polaris Vulkan GPU hangs and driver timeouts during model load tuning and long-context prefill (e.g. RX 6800 XT, RX 580) by keeping a 65K tuning witness instead of interpolating onto 256K+ contexts, keeping `device.matrix` and `SEISMIC_HAS_MATRIX` in sync on RDNA2, isolating single- vs multi-round launch cost keys, and scaling prefill watchdog rounds ([#385](https://github.com/magnitudedev/magnitude/issues/385), [#393](https://github.com/magnitudedev/magnitude/issues/393), [#395](https://github.com/magnitudedev/magnitude/issues/395)).
  - Accelerate non-matrix Vulkan GEMM and flash attention (up to 6.8x faster long-context prefill on RDNA2) via 2D outer-product blocking, Wave32 256-col windows, unrolled GEMM blocks, `unpackHalf2x16`, branchless RTE f16, and bounded attention VGPRs, and fix vision attention tail out-of-bounds reads ([#385](https://github.com/magnitudedev/magnitude/issues/385), [#395](https://github.com/magnitudedev/magnitude/issues/395)).
  - Break the Vulkan streamed-MoE decode-reactor/adopt deadlock, classify `vkQueueSubmit2` OOM as a recoverable capacity refusal instead of poisoning the queue, extend the worker watchdog to resize/reactor stalls with bounded shutdown drain, and invalidate retained prefix-cache entries after failed requests ([#395](https://github.com/magnitudedev/magnitude/issues/395), [#396](https://github.com/magnitudedev/magnitude/issues/396)).
  - Fix 503 capacity failures on prompts over ~1K tokens on low-VRAM Vulkan GPUs (e.g. GTX 1650 4 GB) by attributing non-device-local heap refusals to the host store and reserving prompt-group host headroom in the host expert bank ([#402](https://github.com/magnitudedev/magnitude/issues/402)).
  - Bound Vulkan `VK_INCOMPLETE` and Windows `ERROR_INSUFFICIENT_BUFFER` enumeration loops against legacy drivers, check Vulkan 1.3 support before chaining 1.1–1.3 `pNext` structs, and add debug breadcrumbs around startup device discovery ([#408](https://github.com/magnitudedev/magnitude/issues/408)).

- [`e1af998`](https://github.com/magnitudedev/magnitude/commit/e1af998c6d93add55740d4ae40989f5b465b03c4) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan numerical corruption and false-negative cooperative-matrix probing on NVIDIA R570 drivers:

  - Replace `vec4(unpack8(uint))` (8-bit `OpConvertUToF`) in Vulkan K8V4 KV-cache attention (`history.glsl`) and `packets.glsl`, and forbid 8-bit `OpConvertUToF` in `seismic-vulkan`'s SPIR-V contract (`seal::contract`), preventing NVIDIA R570 from miscompiling unsigned 8-bit unpacks as signed under `RoundingModeRTE 32`.
  - Remove the subgroup-divergent early return before `subgroupBarrier()` in `wide_accumulators.glsl` and bump the Vulkan probe revision so NVIDIA R570 devices correctly pass `cooperative_matrix_f16` and `wide_accumulators` probing.

- [#414](https://github.com/magnitudedev/magnitude/pull/414) [`fa8d72a`](https://github.com/magnitudedev/magnitude/commit/fa8d72a274972a1ec134378602bb5d24892a2b47) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Redesign first-run onboarding and unify the Models hub around curated Magnitude Picks and live Hugging Face discovery:

  - Streamline first-run onboarding into a single ranked hero pick with an inline `1 · 2 · 3` switcher, explicit `Est. XX tok/s` speeds, borderless header exits (`Existing (N) →`, `Hugging Face →`, `Skip`), and direct routing to **Your models** when starting a download.
  - Unify the Models page with a top-right **`Your models (N)` / `Explore`** toggle, add a **`Model folders`** modal trigger and calm bottom Explore kick-out card on **Your models**, and add an independent **Supported families** search dropdown.
  - Upgrade **Explore** with interactive hoverable mini placement bars on ranked **Magnitude Picks** cards (expanding in-place with live **View all repo quants** and **Explore finetunes & uncensored versions →**), a live **Popular on Hugging Face** feed (`Popular` / `Uncensored` / `Finetunes`) preloaded in the background, and a collapsible disclosure for unsupported architectures in search results.
  - Support empty-query Hugging Face trending GGUFs and direct catalog repository lookups in the inference service, and accept schemeless `hf.co/...`, `@rev`, and `.gguf` references in the CLI.

- [#405](https://github.com/magnitudedev/magnitude/pull/405) [`1b3a2dc`](https://github.com/magnitudedev/magnitude/commit/1b3a2dc085e08b96fb7d59a8bf09a7f1b807d800) Thanks [@mehmetnadir](https://github.com/mehmetnadir)! - Allow whole-bank resident MoE loads without a `StreamedVerifyPrior` to settle and periodically probe plain decode (`V(1)`) in `DraftController`, and batch `StreamedTable` missed-row gathers into a single multi-offset reader request per step.

## 0.3.20

### Patch Changes

- [`f634e8a`](https://github.com/magnitudedev/magnitude/commit/f634e8a226187da6be912b7be6662da17b1337f2) Thanks [@anerli](https://github.com/anerli)! - Add full Amazon Ergo (1.1T / 55B active MoE) family support and Magnitude-native `rht256` input-basis rotation across CPU, Metal, CUDA, and Vulkan:

  - Add the `magnitude-family-ergo` family crate and registry wiring for Ergo's 64-layer hybrid attention (3:1 local 512-window SWA with interleaved RoPE / global NoPE), leading dense non-gated ReLU^2 layer, biased sigmoid top-8 MoE with per-expert and shared-expert output RMSNorm, and spherical gated post-norm residuals.
  - Add cross-backend `gated_post_norm_residual`, `routed_expert_norm`, fused `routed_down_norm_combine`, and streamed plain-expansion `routed_up_part` kernels with import-time spherical skip/sigmoid folding and CPU-site 5-stage `NORM_COMBINE` support.
  - Add fail-closed `magnitude.input_basis` (`rht256`) support with exact 256-lane SplitMix64 Sylvester FWHT kernels (`block_fwht_256` and fused `routed_experts_up` RHT across BF16 and INT8 paths) for high-fidelity 2-bit routed expert quants (`IQ2_XXS`, `IQ2_S`).
  - Add native Ergo chat template parsing (`parsers/ergo.cpp`), Jinja `**kwargs` unpacking, the `ergo` tokenizer profile, and GGUF conversion for Ergo and `Ergo-DSpark` (`magnitude_conversion/ergo.py`).

- [`f634e8a`](https://github.com/magnitudedev/magnitude/commit/f634e8a226187da6be912b7be6662da17b1337f2) Thanks [@anerli](https://github.com/anerli)! - Add multi-device (multi-GPU) inference across the engine, service, CLI, and web UI ([#354](https://github.com/magnitudedev/magnitude/issues/354)):

  - Add cross-GPU topology link discovery, communication cost modeling, and a multi-device placement solver supporting automatic device subset selection (`AutoMesh`), tensor-parallel / expert-parallel sharded execution, data-parallel routing, and distributed streamed expert banks with sharded KV and recurrent state stores.
  - Add whole-step CUDA prefill DAGs (1 graph per rank), static streamed expert parallelism, unrounded attention output and expert-ownership routed kernels, two-phase barriers, and rank-local admission.
  - Expose multi-device selection, live runtime swap, and mesh placement previews through the service API, `magnitude devices` CLI subcommand, and web UI GPU picker and placement views.

- [#380](https://github.com/magnitudedev/magnitude/pull/380) [`9b26ef5`](https://github.com/magnitudedev/magnitude/commit/9b26ef58932de8a17272cedac3bfde46bc5d2a7c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add per-model configurable context windows across the inference engine, CLI, Desktop app, and coding harness integrations, plus live compaction and routing fixes for Codex and Hermes:

  - Allow pinning each local model to a specific context window or leaving it on Automatic (`magnitude models context <model> <auto | size>` and the Desktop Models context picker), with real-time per-tier memory, speed, drafter, and MoE residency previews across the half-step context ladder (including tight-fit contexts below 32K) and zero-disruption reload on active streams.
  - Automatically resync all connected coding harnesses (Claude Code, Codex, OpenCode V1/V2, Pi, Hermes, Oh My Pi, Cline, OpenClaw) whenever a model's served context window or fitting model set changes.
  - Support Codex `0.173.0+` / `0.174.0` `responses_compaction_v2` (`compaction_trigger`, `compaction` output items, replay closure, mid-conversation `developer`/`system` messages, WebSocket history reset, and local-to-OpenAI compaction portability in the Codex proxy).
  - Add a dedicated `/inference/v1/proxies/hermes` proxy exposing local models under `magnitude-local/<id>` so Hermes `v0.23.6+` routes directly to Magnitude without `hf:`/`local:` provider-alias hijacking while preserving per-model `context_length` and `reasoning_overrides`.

- [`37a7a15`](https://github.com/magnitudedev/magnitude/commit/37a7a156bad47d24123aaf07fa57b195deb6b66b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows WDDM CUDA OOMs, grammar compilation OOM, long-context streamed MoE memory leaks, Vulkan preparation/barrier bugs, OpenAI/Qoder API compatibility, and Usage tab layout:

  - Prevent Windows WDDM discrete CUDA VRAM and shared-memory OOMs (`CUDA upload: out of memory (2)`) on 8 GB GPUs by enabling projected-occupancy elastic cache reserve on WDDM CUDA, querying `DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL` headroom with live `cuMemHostRegister` tracking, deferring `begin_host_backing()` past `measure_load()` and `warm_up()`, using inline `cuMemcpyHtoD_v2` for tiny control-word uploads, and propagating CUDA upload OOM as typed `InsufficientMemory` ([#375](https://github.com/magnitudedev/magnitude/issues/375), [#377](https://github.com/magnitudedev/magnitude/issues/377)).
  - Eliminate system RAM OOMs when compiling large tool-calling GBNF grammars (e.g., OpenCode / Qwen4) by bounding `certify` context/simultaneity sets, avoiding fuel exhaustion during unpeeled `Plan::build()` fanout reduction, short-circuiting zero-fuel `Regexes` queries with memoization and a `derivre` panic guard, and adding single-flight deduplication to `CompileCache` ([#374](https://github.com/magnitudedev/magnitude/issues/374)).
  - Prevent 50 GB prefill overhead spikes and permanent `GroupClass` leaks on long-context streamed MoE models (e.g., DeepSeek V4.1 Flash at 173K+ context) by capping streamed MoE `pass` width, pricing prefill at real coexisting bank residency + refill cost, pricing and bounding chained tentative `Window` state slabs, and unconditionally rolling back unchained `CommittedKind::GroupClass` on `provision()` / `can_reserve()` / `submit_group()` failure ([#378](https://github.com/magnitudedev/magnitude/issues/378)).
  - Eliminate permanent `PoolClass::State` `releasing`/`shed` headroom leaks and enable synchronous whole-bank shrinking on growing context (fixing premature `context_exceeds_memory` refusals on 12 GB CUDA); eliminate all 9 `SubmitError` capacity bypass wrappers, add bounded mid-submit capacity relief/retry, and retain steady-state Vulkan argument upload chunks (fixing spurious `device_lost` HTTP 500s on 8 GB Vulkan).
  - Precompile zero-parameter `tuned*` vision kernels and linked-tier `routed_stage_host` during `Prepare`, fix `vision.glsl` preprocessor integer suffixes for non-matrix Vulkan devices, remove redundant `vkGetPipelineCacheData` calls in `DirectModule::load`, and emit `>= 10s` formation diagnostics ([#371](https://github.com/magnitudedev/magnitude/issues/371)).
  - Replace legacy `memoryBarrierShared()` / `memoryBarrierBuffer()` calls in Vulkan streaming shaders and `routed_output.comp` with explicit Vulkan Memory Model `controlBarrier`/`memoryBarrier` (`MakeAvailable | MakeVisible`) semantics ([#355](https://github.com/magnitudedev/magnitude/issues/355)).
  - Broaden OpenAI Chat Completions, Responses, and Anthropic API compatibility for Qoder and Go-based clients (nullable/omitted tool `parameters`, Go null JSON Schema keywords, `system`/`developer`/`assistant` content-part arrays, mid-conversation `system` projection, negative `seed`, optional `ResponseText.format`, empty Anthropic `system`) and add `reasoning` / `enable_thinking` parity on `/v1/chat/completions` ([#376](https://github.com/magnitudedev/magnitude/issues/376)).
  - Prevent Desktop Settings → Usage tab token figures from overlapping on wide windows by using responsive wrapping columns ([#368](https://github.com/magnitudedev/magnitude/issues/368)).

- [`6320144`](https://github.com/magnitudedev/magnitude/commit/632014415c6ad58f4750974f465b88536486795b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix cross-backend inference stability, speculative decoding, multi-GPU, memory admission, and desktop/CLI bugs across CUDA, Metal, Vulkan, and CPU:

  - Restore DFlash2 speculative decoding acceptance on Qwen4 and low-rank multi-stream models by tapping mixed sublayer inputs at `completed + 1` layers (`qwen4exp`), canonicalizing DFlash confidence head weight shapes, and fixing `P >= 2` sharded DFlash2/MTP vocabulary, `head_seq`, and output-slot sizing.
  - Eliminate streamed-vs-resident logit corruption on discrete GPUs by clamping mid-step `DeviceTableMirror` bank reclamation and reading live `tier_map` on VRAM misses only, and break Phase B `FILE_ANSWER` deadlocks in GPU-repack staging (`StagingPool`/`HostTier` recycling) and boundary-parked Vulkan unified decode (`Parks` visibility).
  - Fix multi-GPU (`P >= 2`) stability and placement across PCIe and NVLink: fix inverted `AutoMesh` subset selection on PCIe hosts, admit streamed MoE placement monotonically across `P = 1..N`, deduplicate physical weight layers for looped-core models (`Inkling-2-Mini`), fix `BatchMemOp` teardown `SIGSEGV`, odd/non-divisor sharding, `StateStore` granule mismatches, and `P = 2` rank-0 NVFP4 `NaN`s.
  - Harden CUDA kernel correctness and 8 GB GPU memory admission: enforce `__launch_bounds__` on `> 256`-thread CUDA kernels (fixing RTX 3060 `shape_rows_select` load failures), bound one-row GEMV dynamic shared memory and `form_packed_row` register paths, widen dense F16-accumulate MMA per k-block to prevent `NaN`, align startup target-import and elastic prefill VRAM claims on 8 GB CUDA, fix CUDA 700 repack/import illegal memory accesses (`SmallTransferStaging`), and shed Auto drafters cleanly when explicit fixed context overrides exhaust VRAM.
  - Fix Windows and Linux Vulkan stability: eliminate AMD RDNA2/RDNA3 subgroup-uniformity GPU hangs/TDRs in `gemm.glsl` and `prefill.glsl`, fix RADV `NaN` route tie-breaking, enforce Windows WDDM Vulkan `bank_budget` shrink and VRAM eviction detection, fix Pascal/discrete Vulkan `TierCopy` remeasurement and write-back link panics, and bound Windows integrated UMA APU (e.g. Radeon 780M / Strix Halo) bank admission and 2-heap Vulkan `reconcile()` `submit_reserve` ([#393](https://github.com/magnitudedev/magnitude/issues/393)).
  - Fix shortlist quantization hangs on IQ2/IQ3/IQ4/Q4_0 GGUFs, unified-memory resident host-byte admission on macOS, `seismic-memory` parallel mmap races, CPU `causal_short_conv`/`routed` parity and Gated DeltaNet stack overflow, and CLI/Desktop UX issues (`models context` rung projection, live GPU swap download progress, `SwappableRuntime` cancellation safety, and Windows PE resource compiler selection).

- [#381](https://github.com/magnitudedev/magnitude/pull/381) [`ef84f0d`](https://github.com/magnitudedev/magnitude/commit/ef84f0d3ad0738361102c13539dd54e6fb1fdde0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Harden Windows code signing, PE metadata, and installer packaging to eliminate antivirus false positives and Smart App Control blocks ([#335](https://github.com/magnitudedev/magnitude/issues/335)):

  - Embed complete Windows PE `VS_VERSION_INFO` (`CompanyName = Magnitude AI Inc.`, proper `InternalName`/`OriginalFilename`), application icons, and Windows 10/11 `asInvoker` `RT_MANIFEST` across `magnitude-cli.exe`, `magnitude-service.exe`, `magnitude-inference.exe`, `magnitude-launcher.exe`, `desktop-host.node`, `MagnitudeInstallGuard.dll`, `Magnitude.exe`, and the NSIS installer/uninstaller.
  - Authenticode-sign embedded `desktop-host.node` and `rg.exe` before Bun compiles them, sign all unsigned Electron helper DLLs (`dxcompiler.dll`, `ffmpeg.dll`, `libEGL.dll`, `libGLESv2.dll`, `vk_swiftshader.dll`, `vulkan-1.dll`) while preserving valid Microsoft signatures, stop obfuscating NSIS payloads as `000000.bin`, and enforce zero unsigned binaries in build/acceptance checks.
  - Authenticode-sign `install.ps1` during install-script sync and add a WinGet 1.6.0 manifest generator (`MagnitudeAI.Magnitude`).

- [`6320144`](https://github.com/magnitudedev/magnitude/commit/632014415c6ad58f4750974f465b88536486795b) Thanks [@anerli](https://github.com/anerli)! - Major cross-backend streaming MoE, CUDA, Metal, Vulkan, and CPU performance improvements and macOS UMA memory stability:

  - Accelerate streamed MoE decode and prefill on discrete CUDA via unified MoE flight, direct-tier VRAM table mirroring, async DMA overlap, batched GPU `repack_weight` bypassing CPU repack, prefill bubble elimination, and elimination of decode stored-table, memory-probe, and trace host stalls.
  - Boost CUDA dense, routed, attention, and speculative decode throughput with narrow-MMA k-block pipelining, routed fast-exit, `M = 1..8` `stream_mix` saturation, packed FP4 operands, `M = 2..8` routed MoE and fused on-device DFlash2 verification, `K64`-fold INT32 S8 prefill GEMMs, and whole-step / 1-graph-per-rank CUDA prefill DAGs.
  - Accelerate Apple Silicon Metal 4 (NAX dense, routed, and WorkList prefill) and Metal 3/4 attention prefill and routed MoE decode, and fix macOS wired Metal bank ratcheting, compressor blindness, and cap oscillation under memory pressure ([#383](https://github.com/magnitudedev/magnitude/issues/383)).
  - Accelerate Vulkan and CPU backends with tighter Vulkan submission boundaries, DMA overlap, discrete VRAM residency, faster Vulkan GEMM/routed/attention and cooperative-matrix `gated_delta_chunk` kernels, pipelined `rows8` VNNI single-row CPU decode, and vectorized L1D-blocked CPU Gated DeltaNet WY prefill.

- [`ad5cc9c`](https://github.com/magnitudedev/magnitude/commit/ad5cc9cca250e945bb8a5ca696207ca001bdc4b1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add full-release version pinning and rollback across installers, CLI, Desktop UI, and `~/.magnitude/config.json` ([#343](https://github.com/magnitudedev/magnitude/issues/343)):
  - Store the pinned version in `~/.magnitude/config.json` (`pinnedVersion`), pausing automatic updates and idle background installs while keeping scheduled `/api/update?pinned=1` checks active, and automatically staging a target version when `config.json` is edited.
  - Support `--version` / `MAGNITUDE_VERSION` in `install.sh` and `-Version` / `MAGNITUDE_VERSION` in `install.ps1` (for both CLI-only and Desktop installs, including Linux package downgrades and pre-pin release fallbacks).
  - Add `magnitude update install <version>`, `magnitude update pin`, and `magnitude update unpin`, plus pinned state reporting in `magnitude status` and `magnitude update status`.
  - Add **Settings → About → Release** dropdown with quick **`Revert to <previous>`** rollback (when a prior older release exists) and native confirmation dialog, plus paused **Settings → General → Automatic updates** with one-click **Unpin**.

## 0.3.19

### Patch Changes

- [`e377f22`](https://github.com/magnitudedev/magnitude/commit/e377f2207a549667551674dab2f355fc4c2822f8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix runtime `bar shared_slot` VRAM exhaustion and unbounded graph cache growth on BlockAttnRes (Inkling 2) and RNN/DSpark drafter models ([#370](https://github.com/magnitudedev/magnitude/issues/370)):

  - Deduplicate and eagerly materialize BlockAttnRes fused projection weights at bind time with exact certify/prepare/bind parity, eliminating ~46–87 MiB of unbudgeted lazy allocations out of `constants_claim`.
  - Pre-allocate a single shared `NativeExecutionArena` and 2-slot reusable `decode_bufs` at `BoundBlockAttnRes::bind`, binding prefill `shared_slot` and `decode_ring` slots via `new_slot_in` (zero standalone runtime `shared_slot` allocations) and removing the unbacked `576 MiB` elastic headroom inflation.
  - Replace unbounded `bound_bar.families` accumulation with `BarFamilyCache` eviction across KV layout growths (evicting stale `layer_shapes`, inactive tail prefill families, and LRU-capping decode families) so device memory and recorded CUDA graphs stay strictly O(1).
  - Attach arena `runtime_scratch` reserves directly to their owning claim in `Recorded::claim_arena` so graph `scratch` cannot steal `constants_claim`'s reserved floor.
  - Apply the same pre-allocated workspace arena, exact budgeting, and KV-aware bounded cache eviction to `native_draft_rnn.rs`, and preserve typed `SubmitError::Capacity` / `RequestError::InsufficientMemory` so capacity refusals never misclassify as `DeviceLost` or unload the model.

- [`4990f19`](https://github.com/magnitudedev/magnitude/commit/4990f1924c89659a478850412f6acf5c167167b8) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan Memory Model cross-Shader-Array coherency and streamed MoE display freezes/qualification mismatches on AMD RDNA2/RDNA3 ([#355](https://github.com/magnitudedev/magnitude/issues/355)):

  - Emit `#pragma use_vulkan_memory_model` in generated Vulkan shader headers (`OpMemoryModel PhysicalStorageBuffer64 Vulkan`) and bump `SEAL_VERSION` from 14 to 15 so cached pipelines recompile under the Vulkan Memory Model, ensuring `coherent` buffers emit explicit `MakePointerAvailable`/`MakePointerVisible` operands across separate Shader Array GL1 caches.
  - Upgrade `routed_output.comp` arrival barriers, `vulkan/lib/streaming/control.glsl` (`streaming_atomic_load` acquire semantics plus `MakeAvailable`/`MakeVisible` device fences/barriers), and `vulkan/lib/attention/prefill.glsl` to full VMM semantics.
  - Eliminate the unnecessary 64-workgroup cross-Shader-Array `LAND_LEAD`/`LAND_HEARD` spin-lock in `streaming/land.hpp` on Vulkan (`SEISMIC_PARKS_IN_KERNELS == 0`), reading the final head count and landing entries directly without spinning.
  - Add detailed byte-diff diagnostics (tensor kind, mismatching byte count, first offset, actual/expected/marker bytes) to `require_bytes` in bank qualification and add SPIR-V VMM formation tests across default, `AMD_PROPRIETARY`, and `MESA_RADV` driver targets.

- [`0b30605`](https://github.com/magnitudedev/magnitude/commit/0b30605a8fdb7fd8def7e8e2ca64858659ef41a9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan hardware probe interception (`seismic-probe`) and chat completions stuck at `prices_pending` on fresh caches and multi-volume model folders ([#371](https://github.com/magnitudedev/magnitude/issues/371)):
  - Serve `seismic-probe` invocations before CLI parsing via `seismic::is_probe_invocation()` and `magnitude_executor::main_with_setup`, restoring all Vulkan capability probes (including `cooperative_matrix_f16` and `wide_accumulators`) on fresh installs and cleared caches, backed by a `magnitude-inference seismic-probe` subprocess integration test.
  - Prioritize blocking `Loads` storage/cost probes ahead of optional `Costs(Whole)` background refinement in `Outstanding::ordered()` so models on external folders/drives are measured immediately instead of waiting behind whole-walk refinement.
  - Advance `SustainedClock::establish()` past early doubling stages already covered by a single pass so slow fallback kernels settle in a few passes instead of exhausting the measurement job budget.
  - Track per-job progress via `SettleProgress` and `DeviceLock` release events so `run_priced` / `settle_prices` waits across progressing measurement jobs and only returns `prices_pending` when measurement actually stalls.

## 0.3.18

### Patch Changes

- [`ea659e3`](https://github.com/magnitudedev/magnitude/commit/ea659e34050bf2e51aaeb4e9318bc1fa6c7ddcf3) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix post-long-prefill decode collapse and prompt-group VRAM/host-RAM stranding on streamed MoE models ([#194](https://github.com/magnitudedev/magnitude/issues/194)):

  - Guard `ExecutorDomain::yield_state` with `StoreBindings::has_shrinkable` and `seismic::Pool::can_return_freed` so unvacatable `CacheKind::Spare` slabs in partially-occupied state pool blocks no longer call `Queue::conclude` on every flight boundary (eliminating per-token pipelined decode successor orphaning and `cuGraphExecKernelNodeSetParams` thrash that collapsed post-16k decode by 3–4×).
  - Pause `Behind::Continuation` decode pipelining for a single quiet flight gap when an open `group_class` needs to close into `IdleClass` or a yielding `IdleClass` (`CacheKind::GraphSlots`) release is waiting for a quiet gap, so prompt-group buffers detach immediately at decode start and return VRAM/host RAM to the expert bank.
  - Generalize `grow_expert_bank` and `value_cache` `CacheKind::GraphSlots` marginal valuation/eviction to `BankHolding::Host` on tiered discrete GPUs so host-tier expert slots can also reclaim yielding `IdleClass` host buffers.

- [`f5d75aa`](https://github.com/magnitudedev/magnitude/commit/f5d75aa4f259f6e83859dfcc6cba96c7cdd4a19d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Gate standing `ConvertForm::reference` measurement and `StreamedFigures.convert` on unified-memory executors so discrete GPUs (which place through their host tier and never execute `routed_land`'s device convert at runtime) neither run `routed_land` during standing assessment nor fail streamed MoE load preview on an unobtainable convert record ([#355](https://github.com/magnitudedev/magnitude/issues/355)).

- [`42d8db2`](https://github.com/magnitudedev/magnitude/commit/42d8db237decf505e74766261bc00b3bc8328b08) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix cold-start drafter reloads and UMA partial-lease deadlocks:

  - Settle automatic drafter admission against measured standing records before locking the load target, and keep in-flight and ready instances stable across background `Auto` drafter transitions without triggering unnecessary replacement reloads.
  - Bound partial host-record leases to `seeded_from` and scope extension membership to `lent_claimed` so released or seeding bulk-extension records cannot deadlock subsequent passes on unified-memory devices.

- [#366](https://github.com/magnitudedev/magnitude/pull/366) [`92f86b1`](https://github.com/magnitudedev/magnitude/commit/92f86b1934f8a322e1ef95cf53d94860b85d2559) Thanks [@RishabhChangwani](https://github.com/RishabhChangwani)! - Give the DSpark draft block graph's `dense_output` an empty inject with one row per block row, so RNN DSpark drafters no longer fail the first draft with "parameter `product` axis 0 does not satisfy the call schema".

- [#366](https://github.com/magnitudedev/magnitude/pull/366) [`07dac3c`](https://github.com/magnitudedev/magnitude/commit/07dac3c1ef2c40a88833f6b05e1265ab1234f68b) Thanks [@RishabhChangwani](https://github.com/RishabhChangwani)! - Prepare each DSpark draft kernel once per draft instead of again for every new inject/block graph, removing multi-second draft stalls on the first draft steps and as the context grows.

- [`7db23d3`](https://github.com/magnitudedev/magnitude/commit/7db23d3ed71d6afe8af3308df6fa482047f1c371) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a Metal shader compilation failure in `per_layer_gate_stage` (`no member named 'form' in 'projection::operands<0>'`) that prevented Gemma 4 E2B/E4B models with non-NVFP4/MXFP8 weights (such as `q4g32s@rows32`) from loading on Apple Silicon Macs ([#367](https://github.com/magnitudedev/magnitude/issues/367)).

- [`5b597c1`](https://github.com/magnitudedev/magnitude/commit/5b597c1ed7cb028de57dfee87e96d49ed968bade) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix pre-release QA issues across Vulkan, Linux worker allocation, Metal tuning, catalog downloads, and sharded local model paths:

  - Run `DeadBranchElim` and `MergeReturn` before `InlineExhaustive` on Mesa RADV whenever a called helper has an early or loop return, eliminating 20+ minute SPIRV-Tools `PrettyPrint` shader compile hangs on models such as Inkling-2-Mini, Gemma 4 26B-A4B, and Qwen4-35B-A3B.
  - Apply the `M_ARENA_MAX=2` glibc heap policy only to `serve`, not `inference-worker`, removing multi-core futex contention during parallel Linux shader compilation.
  - Update the pinned revision for `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` in `models.lock.json` after the upstream repo rewrite so downloads no longer fail with HTTP 403.
  - Fix unsigned underflow (`max(0, G - 8)`) in Metal `attention_decode_k8v4` `WIDE_BANDED` launch conditions for `G < 8` models (such as Gemma 4 E4B and Qwen3.5-4B) and reject `max(0, a - b)` at check time in `seismic-lang`.
  - Resolve `InstalledModelPackage.path` to the snapshot root consistently and join relative components natively so `/api/v1/local-models` `primaryPath` no longer duplicates subdirectories on sharded Hugging Face packages.

- [`650c041`](https://github.com/magnitudedev/magnitude/commit/650c0416d67d8a0305e0dbd2af41a344a00e0159) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve tight-VRAM and older-GPU support across CUDA and Vulkan:

  - Phase-accurate `Vision` XOR `Head` auxiliary residency and runtime `vision_idle` release so multimodal models with `mmproj` and `DFlash 2` fit together in 6 GB VRAM.
  - Speed-aware drafter admission with `ModelAssessor::adopt` re-evaluation, plus CLI/ACN/OpenAPI single-source-of-truth wiring for `DrafterWithheldReason` and Explore storage sizing.
  - `settle_bank` PCIe/chunk_div pricing and capacity-neutral conveyor widening on discrete GPUs to fix plain prefill regressions.
  - Vulkan VRAM overcharge fixes (`recorded_graph_upload_bytes`, `VULKAN_BLOCK_SLACK`, driver-aware `VkDriverId` costs), `hard_least_object` allocator floor separation, Pascal SPIR-V workgroup reconvergence in `reduce_group_exclusive_add`, and Linux `KReclaimable` host-RAM accounting.

- [`448476f`](https://github.com/magnitudedev/magnitude/commit/448476f4dddcc48afe96cae9c91ea91b64071367) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate early returns in Vulkan `attention_span`, separate static `ATTENTION_FRESH` guards across Vulkan attention shaders, and prune unreachable functions and dead instructions on `AMD_PROPRIETARY` Vulkan (`SEAL_VERSION` 13) so history-only (`F=0`) attention pipelines (such as Gemma 4 12B) do not ship dead fresh-row barriers or synthetic `MergeReturn` switches into `amdvlk64.dll` LLPC ([#355](https://github.com/magnitudedev/magnitude/issues/355)).

- [`01cbe55`](https://github.com/magnitudedev/magnitude/commit/01cbe55c2c469c333e8b0be81e6e3f68ee995fc7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a deterministic Vulkan warm-up and decode deadlock on fused streamed MoE models (such as Qwen4-35B-A3B) when CPU sites are admitted and host RAM backs all routed experts (`POLICY_RESOLVED == 1 && POLICY_WHOLE == 0`):
  - Add conditional `TimelineNode::Publish` (`publish_under`) to `seismic` with exact planned host-heap accounting so `Publish` nodes evaluate explicit launch conditions instead of inheriting an omitted `routed_land` launch.
  - Emit mutually exclusive early (`WhileClear(POLICY_WHOLE) && WhileSet(POLICY_RESOLVED)` right after `routed_route_streamed`) and post-land (`WhileClear(POLICY_WHOLE) && WhileClear(POLICY_RESOLVED)`) site publications on Vulkan fused streamed MoE layers, unblocking `ParkKind::Site` and improving CPU/GPU overlap.

## 0.3.17

### Patch Changes

- [`3c786e4`](https://github.com/magnitudedev/magnitude/commit/3c786e4a512c873051a5d3d813bb5454e574bea2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Attribute host-memory allocation and admission refusals (`RefusalReading::Host` and host `claim_units` shortfalls) on discrete GPUs to `ResourceKind::HostStaging` instead of `ResourceKind::DeviceMemory`, and route `claim_group_class` synchronous reclaim to the refusing store so host pinned-memory refusals reclaim host-tier expert blocks instead of repeatedly draining GPU VRAM expert slots ([#194](https://github.com/magnitudedev/magnitude/issues/194)).

- [`bfe9528`](https://github.com/magnitudedev/magnitude/commit/bfe9528b589261b20b4edbd099d36ccf21670e40) Thanks [@anerli](https://github.com/anerli)! - Fix Metal `MTLCompilerService` crash on Apple M5 / macOS 27 when loading MoE models with a shared expert (Qwen3.5, Qwen3.6, Qwen4, DeepSeek, GLM, Kimi, Nemotron, resident and streamed), and avoid a register-spill hazard in `gemv_prestaged_one` at `SIMDGROUPS=16, ROWS=4` on M5 Pro.

## 0.3.16

### Patch Changes

- [`ee4ea8a`](https://github.com/magnitudedev/magnitude/commit/ee4ea8a2842048abecb9e3e0fab2a50b91ddf852) Thanks [@anerli](https://github.com/anerli)! - Add full Qwen4 support and register Qwen4 35B-A3B (`qwen4-35b-a3b`) in the release model catalog with calibrated NVFP4 weights, DFlash2 speculative decoding, BF16 vision projector, and Unsloth GGUF quants (Q2/Q3/Q6/Q8). Generalize dense FFN over hyper-connection streams across Metal, CUDA, Vulkan, and CPU; extend `qwen4exp` for dense variants, optional PLE n-gram tables, merged shared-input GGUF tensors, and QSA-selected MTP blocks; and add the `qwen4` tokenizer pre-type and compact `<think>` / tool role chat parsing.

- [`c33f6e8`](https://github.com/magnitudedev/magnitude/commit/c33f6e8ed167e5c4361bed157136c55f00cf564e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix CPU kernel qualification for multi-stream hyper-connection models (including Qwen3.8 Flash Next with MTP drafter) by deriving readout partial counts and progressive code depth from the authoritative domain `InputForm` and `ProgressiveReadoutKernels` instead of backend specialization statics ([#359](https://github.com/magnitudedev/magnitude/issues/359)). Also fix Desktop Usage viewer compositor/DOM spikes and blank-window persistence: consolidate Usage loading skeletons to a single animated layer and replace 368 per-cell tooltip roots with a single shared tooltip on an LTR CSS grid, add React error boundaries at the app root and Settings modal, route Electron renderer console/preload/GPU/unresponsive events into `desktop.log`, and immediately recreate wedged or GPU-lost desktop windows on tray reopen ([#357](https://github.com/magnitudedev/magnitude/issues/357)).

- [`a9cf3c2`](https://github.com/magnitudedev/magnitude/commit/a9cf3c29262ce8b10f6c633c2e1c5737b61c954f) Thanks [@anerli](https://github.com/anerli)! - Fix decode speed estimates across quantizations in Explore: stop applying the multi-row `DecodeLine` floor (measured at 4–8 rows) to single-row decode and `composition()`, restoring per-quant memory-bandwidth scaling, and compose a repository's preselected drafter consistently across all fitting quants instead of only the single recommended version.

- [`0644a6c`](https://github.com/magnitudedev/magnitude/commit/0644a6c33df98bcca7d3171d4a621e9c36e24f20) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix four inference engine, Vulkan memory, and Windows NVMe I/O issues: prune dead split-K scratch partials on wide vocabulary projections across Vulkan, Metal, and CUDA while enforcing `max_allocation_bytes` across planning and DFlash drafting step-down ([#355](https://github.com/magnitudedev/magnitude/issues/355)); bound Vulkan allocator `least_object` when drivers report `u32::MAX` (`maxMemoryAllocationCount`), align `BlockSize::absent`, remove double-counted `driver_bound` from shared-heap reserves, skip full passable heaps on dual-heap UMA, and surface refusal reasons ([#347](https://github.com/magnitudedev/magnitude/issues/347)); open Windows `seismic-io` file handles with `FILE_FLAG_OVERLAPPED` and thread-local manual-reset events for true concurrent multi-QD NVMe reads ([#334](https://github.com/magnitudedev/magnitude/issues/334)); and isolate unprobed storage volume shapes from other requests' adopted curves while prioritizing `decode` probes ahead of `loads` ([#333](https://github.com/magnitudedev/magnitude/issues/333)).

## 0.3.15

### Patch Changes

- [`4515105`](https://github.com/magnitudedev/magnitude/commit/45151053acbffab2fde6fc70480602dbdd449e49) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows WDDM CUDA hangs and fallback throughput on streamed MoE models (including Inkling 2 Mini + DFlash2) by extending host-gated flight guards and stream flushes to in-kernel spinning parks, pooling blocking sync events, eliminating per-step `host_guesses` allocations in `BlockAttnRes`, and preserving CPU-site offload when decode DMA is disabled on WDDM. Also harden Windows startup stability by fixing a concurrent `filter_statement` AST data race and MSVC `<cctype>`/`strftime` hazards in `libtemplates`, and using `notify::PollWatcher` on Windows to avoid `ReadDirectoryChangesW` teardown races.

- [`4f8fc0c`](https://github.com/magnitudedev/magnitude/commit/4f8fc0cfe423939a2b0273ea03d5898a73f359e9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve residency, GPU backend, and shutdown stability: preempt mid-load model switches with bounded shutdown and clean drop ordering, fix CUDA `MemoryGate` lost-wakeup and re-entrant host-gated flight deadlocks, and bound prefill submission chunks to prevent GPU watchdog timeouts. Also fix Vulkan workgroup-uniform loops, `slab_source_none` guards, and Mesa RADV NIR compile blowups; add a shared-memory barrier after `streaming_land`; eliminate execution-time `BarStepBuffers` allocations in `BlockAttnRes`; preserve ledger `reserved_floor` and architectural `.scale` tensors; park evicted idle drafter heads to host RAM on discrete GPUs; keep vision encoders evictable during text-only requests; and prevent Windows `PollWatcher` symlink junction loops.

- [`4f8fc0c`](https://github.com/magnitudedev/magnitude/commit/4f8fc0cfe423939a2b0273ea03d5898a73f359e9) Thanks [@anerli](https://github.com/anerli)! - Major streamed MoE and GPU/CPU kernel performance overhaul: introduce a unified `BankPool` and horizon-valued serving heap, 1-PassSet `chunk_div` prefill, GPU cold-expert conversion with batched GPU `repack_weight` on discrete CUDA decode misses, overlap-priced copy-engine DMA staging and UMA conveyor, and PLD/PAV streamed draft-width pricing. Also accelerate CUDA routed/MXFP8/NVFP4/SM120/message-gate/attention/indexer prefill kernels, fuse `block_attn_res_mix_norm` and `rms_concat_project` across backends, add a vectorized x86-64 weight repacker, offload pool drops asynchronously, preserve hot decode/draft graphs across prefill handoffs, park drafter weights during wide prefill, and unify unwired-UMA memory accounting on the `HostRam` ledger.

- [`4f8fc0c`](https://github.com/magnitudedev/magnitude/commit/4f8fc0cfe423939a2b0273ea03d5898a73f359e9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Unify catalog and custom models into a single `LocalModel` model registry keyed by canonical `hf:` IDs with a read-only Explore overlay, enabling editing and swapping drafters on recommended models and automatically migrating legacy `<base>:<variant>` IDs across `config.json`, `serving-usage.sqlite`, and transcripts. Also unify Explore group slug resolution across `models show` and `models pull`, prevent `withheld` from coexisting with an active built-in drafter, deduplicate the `models show` Drafter row, resolve release bundle headers when assessing explicit drafters, and report active download outcomes on sync.

## 0.3.14

### Patch Changes

- [`054cfb0`](https://github.com/magnitudedev/magnitude/commit/054cfb06e70afda203a108b9c0105eaee7839474) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows WDDM CUDA streamed-MoE decode deadlocks by detecting WDDM via `cuDeviceGetLuid` (`Executor::is_wddm`) and gating unified `decode_dma` (`BatchMemOp(WAIT_VALUE_32)` compute-stream parks) off on WDDM while keeping Linux, Windows TCC, and prefill `tier_copy_dma` intact.

## 0.3.13

### Patch Changes

- [`da548ed`](https://github.com/magnitudedev/magnitude/commit/da548ed103dd19e71e35b53e082cff8d58f5333c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan GLSL empty `struct packets_packet` syntax error (`packets.glsl:602`) that prevented vision-enabled (`vision_norm`) and banked MoE (`routed_output_sited`) models from compiling on Vulkan.

- [`829c293`](https://github.com/magnitudedev/magnitude/commit/829c293c8236d7d93df38c521f4181758780623f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Windows WDDM CUDA streamed-MoE decode deadlocks by synchronizing the transfer stream directly with `cuStreamSynchronize` without holding `TransferInner::issuing`, removing `cuLaunchHostFunc` from host-gated CUDA graph replays, and pre-warming `EventPool` for multi-step 40+ layer overlap.

## 0.3.12

### Patch Changes

- [`3759598`](https://github.com/magnitudedev/magnitude/commit/3759598a77f1580b21f69aaf84fd65acaad2e3ac) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Stabilize chat kernel optimization status copy and anchor the right-aligned progress counter with `tabular-nums` so loading status no longer jumps during tuning.

- [`3759598`](https://github.com/magnitudedev/magnitude/commit/3759598a77f1580b21f69aaf84fd65acaad2e3ac) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Separate Linux cgroup v2 `memory.high` from `memory.max` in host memory discovery, gate and back off discrete-GPU host-RAM bank passes during planning, and preserve Host RAM vs GPU VRAM store attribution in `memory_shortage` diagnostics ([#156](https://github.com/magnitudedev/magnitude/issues/156)).

- [`3759598`](https://github.com/magnitudedev/magnitude/commit/3759598a77f1580b21f69aaf84fd65acaad2e3ac) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Pair repository-root vision projectors (`mmproj`) for subdirectory-sharded VLMs ([#301](https://github.com/magnitudedev/magnitude/issues/301)), partition target vs banked drafter streaming misses in `SpeculativePrice::streamed` ([#294](https://github.com/magnitudedev/magnitude/issues/294), [#326](https://github.com/magnitudedev/magnitude/issues/326)), and enforce matching operand recipes on `gated_delta_project_convolved` ([#328](https://github.com/magnitudedev/magnitude/issues/328)).

- [`3759598`](https://github.com/magnitudedev/magnitude/commit/3759598a77f1580b21f69aaf84fd65acaad2e3ac) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan SPIR-V uniformity contract violations in DFlash2 kernels (`draft_select_chain` and `draft_top_k`) and stop misclassifying `owner/repo:file.gguf` drafter references as local paths in the CLI ([#327](https://github.com/magnitudedev/magnitude/issues/327)).

- [`3759598`](https://github.com/magnitudedev/magnitude/commit/3759598a77f1580b21f69aaf84fd65acaad2e3ac) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate heavy GRF register spilling, local-array bloat, and cold-compile stalls across Vulkan decode kernels (`dense_expand`, `dense_output`, `gated_delta_project`, `routed_gate_up`, `routed_output`, `attention_decode`) and replace the `units = 1` fallback on Intel and other non-AMD/NVIDIA Vulkan GPUs ([#314](https://github.com/magnitudedev/magnitude/issues/314)).

- [`3759598`](https://github.com/magnitudedev/magnitude/commit/3759598a77f1580b21f69aaf84fd65acaad2e3ac) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Prevent whole-bank MTP speculative decode from poisoning `T(0)` baseline timings or locking into slower passes by isolating cold/chained/re-anchor timings, accounting for flight-boundary observation overhead, and adding symmetric verify/plain backoff ([#322](https://github.com/magnitudedev/magnitude/issues/322)).

## 0.3.11

### Patch Changes

- [`900887a`](https://github.com/magnitudedev/magnitude/commit/900887aa123d17abf6fa316b66dd9fae7f4ac41e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix BlockAttnRes multi-domain prefill history reads past 1024 tokens and restore prefill serving after elastic expert bank shrink from whole.

- [`900887a`](https://github.com/magnitudedev/magnitude/commit/900887aa123d17abf6fa316b66dd9fae7f4ac41e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Eliminate CUDA `libcuda` context rwlock deadlocks during host-gated streamed MoE decode by removing `cuLaunchHostFunc` from `TransferQueue` and pooling CUDA transfer events ([#330](https://github.com/magnitudedev/magnitude/issues/330)).

- [`900887a`](https://github.com/magnitudedev/magnitude/commit/900887aa123d17abf6fa316b66dd9fae7f4ac41e) Thanks [@anerli](https://github.com/anerli)! - Bound macOS wired Metal elastic expert banks and streamable MoE whole-vs-streamed placement by immediate host supply minus XNU's active reclaim band (`reclaim_band`), preventing wired allocations from spending `cold_reclaimable`, crushing desktop apps, or driving free RAM to near zero ([#328](https://github.com/magnitudedev/magnitude/issues/328)).

- [`900887a`](https://github.com/magnitudedev/magnitude/commit/900887aa123d17abf6fa316b66dd9fae7f4ac41e) Thanks [@anerli](https://github.com/anerli)! - Fix Metal 3 (`M1`-`M4`) routed-expert tuning shader compilation failures on `128x64` tiles (`projection.h` `threads == 64U * 2U` `static_assert`), restoring full NVFP4 MoE tuning on Metal 3 ([#328](https://github.com/magnitudedev/magnitude/issues/328)).

- [`900887a`](https://github.com/magnitudedev/magnitude/commit/900887aa123d17abf6fa316b66dd9fae7f4ac41e) Thanks [@anerli](https://github.com/anerli)! - Flush the CUDA compute stream immediately after host-gated graph launches on Windows WDDM so queued decode flights reach the GPU before later layers wait for slot reuse ([#330](https://github.com/magnitudedev/magnitude/issues/330)).

## 0.3.10

### Patch Changes

- [`db87c6d`](https://github.com/magnitudedev/magnitude/commit/db87c6dd53be3e82aa6bad0e990bfe852c711cc7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Pre-stage target inference runtime bundles during background updates for faster post-update starts, report engine-measured TTFT and total inference time in Chat and Usage, display live optimization sub-operations with the engine budget timer, and clarify the SSD lookup table tooltip.

- [`db87c6d`](https://github.com/magnitudedev/magnitude/commit/db87c6dd53be3e82aa6bad0e990bfe852c711cc7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Enable the resident home fast path and bounded whole import when grown elastic MoE expert banks fit completely in memory.

- [`db87c6d`](https://github.com/magnitudedev/magnitude/commit/db87c6dd53be3e82aa6bad0e990bfe852c711cc7) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Metal model load failure (`no type named 'located_row'`) on models using progressive `Q8_0` readout heads ([#328](https://github.com/magnitudedev/magnitude/issues/328)).

## 0.3.9

### Patch Changes

- [#323](https://github.com/magnitudedev/magnitude/pull/323) [`e38fd24`](https://github.com/magnitudedev/magnitude/commit/e38fd2455d44a3db37a271ebc8770fadcd66b4de) Thanks [@rohan-patra](https://github.com/rohan-patra)! - Reduce CUDA sparse index scoring time by reusing each query load across two keys.

- [`eae8827`](https://github.com/magnitudedev/magnitude/commit/eae8827cb396b042c104e0bd7e5c1147bc0982ab) Thanks [@anerli](https://github.com/anerli)! - Replace the fixed alpha rounding-step precision threshold with a single-parameter fidelity-margin admission rule tied to structural weight rounding noise, and unify native kernel tuning around physics-seeded workload ranking so quantized models unlock faster kernels without sacrificing output accuracy.

- [`eae8827`](https://github.com/magnitudedev/magnitude/commit/eae8827cb396b042c104e0bd7e5c1147bc0982ab) Thanks [@anerli](https://github.com/anerli)! - Fix multi-group MoE residency repricing capping VRAM below full capacity, discrete CUDA `DecodeReactor` warm-up failures on grown streamed banks, discrete CUDA upload-mirroring and `GraphCensus` accounting, bank VRAM reclamation on state-pool growth, and cold banked DSpark drafting lockout.

- [`eae8827`](https://github.com/magnitudedev/magnitude/commit/eae8827cb396b042c104e0bd7e5c1147bc0982ab) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Metal inference stability by periodically renewing `MTLResidencySet` while allocations are held ([#318](https://github.com/magnitudedev/magnitude/issues/318)) and simplifying the mixed segmented ordered GEMV control flow graph to prevent `MTLCompilerService` crashes during kernel compilation ([#288](https://github.com/magnitudedev/magnitude/issues/288), [#316](https://github.com/magnitudedev/magnitude/issues/316)).

- [#317](https://github.com/magnitudedev/magnitude/pull/317) [`46cda07`](https://github.com/magnitudedev/magnitude/commit/46cda07d94a74df860f5696f5fb346fa566993f2) Thanks [@qoder3](https://github.com/qoder3)! - Fix quadratic slot-reclamation stalls and watchdog timeouts in `StoredTable` after banked table shrink via lock-free slab backing mirrors, O(1) unbacked-record clock skipping, cached timeline reads, and wait-free record/byte census queries.

- [`eae8827`](https://github.com/magnitudedev/magnitude/commit/eae8827cb396b042c104e0bd7e5c1147bc0982ab) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve Vulkan MoE inference reliability and memory headroom: allocate secondary command buffers lazily per segment while skipping empty `vkCmdExecuteCommands` ([#320](https://github.com/magnitudedev/magnitude/issues/320)), fix `routed_route_shared` workgroup sizing for batched selection ([#300](https://github.com/magnitudedev/magnitude/issues/300)), place unified expert banks in the `Upload` contract with reserved shared-heap submit headroom ([#322](https://github.com/magnitudedev/magnitude/issues/322)), and probe `cooperative_matrix_f16` correctness while zeroing prefill query slack.

- [`eae8827`](https://github.com/magnitudedev/magnitude/commit/eae8827cb396b042c104e0bd7e5c1147bc0982ab) Thanks [@anerli](https://github.com/anerli)! - Add Inkling 2 Mini and Inkling 2 Small support across CUDA, Metal, Vulkan, and CPU, including looped-core expert streaming, BlockAttnRes, vision, RNN DSpark and DFlash 2 speculative drafting, native Blackwell NVFP4 four-over-six MAE and MXFP8 kernels, Metal 4 Tensor Ops optimizations, and DGX Spark long-prefill direct submission.

- [`eae8827`](https://github.com/magnitudedev/magnitude/commit/eae8827cb396b042c104e0bd7e5c1147bc0982ab) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add live model-store hot-swap and an onboarding storage folder picker so users can choose or change where local models are stored without restarting the server, and close the onboarding storage menu on outside clicks or Escape.

## 0.3.8

### Patch Changes

- [`070e365`](https://github.com/magnitudedev/magnitude/commit/070e36597f7f4c5316cd6225ea4c4ef9743a3aec) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve Desktop Explore and Chat UI: show Magnitude Picks in Explore idle and search views, add Hugging Face sign-in and accept-terms actions on gated cards, show 30-day monthly downloads while fixing HF search stalls and card/quant stability, and add startup loading states for Chat and sidebar.

- [`070e365`](https://github.com/magnitudedev/magnitude/commit/070e36597f7f4c5316cd6225ea4c4ef9743a3aec) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Detect OpenCode desktop installations in harness connections even when `opencode` is not on `PATH` ([#312](https://github.com/magnitudedev/magnitude/issues/312)).

- [#309](https://github.com/magnitudedev/magnitude/pull/309) [`5360997`](https://github.com/magnitudedev/magnitude/commit/5360997a3baace64c704cf8982ba12676d4419ef) Thanks [@najibninaba](https://github.com/najibninaba)! - Accept a per-request `cache_salt` that confines KV prefix cache reuse and in-flight prefill sharing to requests with the same salt.

- [`070e365`](https://github.com/magnitudedev/magnitude/commit/070e36597f7f4c5316cd6225ea4c4ef9743a3aec) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix Vulkan and Metal inference stability: expand repeat-block launch counts in `NativeGraphMetadata` ([#303](https://github.com/magnitudedev/magnitude/issues/303), [#308](https://github.com/magnitudedev/magnitude/issues/308), [#310](https://github.com/magnitudedev/magnitude/issues/310), [#314](https://github.com/magnitudedev/magnitude/issues/314)), charge first-block Vulkan allocations to the caller entry, and apply the discrete GPU elastic context cache reserve on Vulkan.

## 0.3.7

### Patch Changes

- [`7e287aa`](https://github.com/magnitudedev/magnitude/commit/7e287aa1a7bf14b608978dc463968e8f59cb8823) Thanks [@anerli](https://github.com/anerli)! - Fix a streamed MoE expert-watcher panic (`scratch.rs`) when mid-layer host-record lease extensions evict an expert already routed as a hit in the same prompt group ([#292](https://github.com/magnitudedev/magnitude/issues/292)).

- [`5e4bab1`](https://github.com/magnitudedev/magnitude/commit/5e4bab140f7b4a11bc811c5a671c5495c403f330) Thanks [@anerli](https://github.com/anerli)! - Fix a panic in expert shadow tracking (`shadows.rs`) when running streamed MoE models without speculative drafting.

- [`b621376`](https://github.com/magnitudedev/magnitude/commit/b621376996a8500f719886362b68e9abadf7feb1) Thanks [@anerli](https://github.com/anerli)! - Fix foreground `magnitude serve` printing systemd shutdown instructions when launched from a shell inheriting `INVOCATION_ID` ([#296](https://github.com/magnitudedev/magnitude/issues/296)).

- [`656920a`](https://github.com/magnitudedev/magnitude/commit/656920a2735def43e105b14f09123cde29ec81ab) Thanks [@anerli](https://github.com/anerli)! - Fix Vulkan device initialization failing on GPUs where memory type 0 cannot back storage buffers (such as Intel Arc Pro B70 on Mesa ANV) by resolving allocations against buffer `memoryTypeBits` ([#297](https://github.com/magnitudedev/magnitude/issues/297)).

- [`5515ddf`](https://github.com/magnitudedev/magnitude/commit/5515ddfc4c7548bbad40e4e548ab69b4db49d465) Thanks [@anerli](https://github.com/anerli)! - Fix a Vulkan long-context prefill panic (`graph_replays.rs`) where `GraphCensus` under-counted repeated launch arguments for multi-round prefill kernels ([#303](https://github.com/magnitudedev/magnitude/issues/303)).

- [`df6e671`](https://github.com/magnitudedev/magnitude/commit/df6e67172412882e9c14c860e9cb48d3847b3753) Thanks [@anerli](https://github.com/anerli)! - Allow stored-table steps to reclaim speculative prefetch holds after table shrinks and prevent prefetches from overwriting in-flight step slot retention.

## 0.3.6

### Patch Changes

- [#273](https://github.com/magnitudedev/magnitude/pull/273) [`9af6ef3`](https://github.com/magnitudedev/magnitude/commit/9af6ef389cd66e729c00b4f26a8df2daf0c17b76) Thanks [@najibninaba](https://github.com/najibninaba)! - Declare Apache-2.0 in the Rust workspace and package manifests, so `cargo metadata`, `cargo deny` and SBOM tools no longer report the engine as `UNLICENSED`.

- [`5bece14`](https://github.com/magnitudedev/magnitude/commit/5bece14cf35369f9f00d0724f0e440e969b98f2d) Thanks [@anerli](https://github.com/anerli)! - Fix excessive GPU memory allocation on large resident MoE models and non-finite outputs on long prompts ([#294](https://github.com/magnitudedev/magnitude/issues/294), [#238](https://github.com/magnitudedev/magnitude/issues/238)):

  - **Bounded whole-model prefill workspace arenas:** Caps merged prefill pass sizing for resident MoE models to tile saturation instead of scaling linearly with full context length, eliminating 16–57 GB of unused workspace/graph allocations on 64K–256K context models (such as DeepSeek-V4.1-Flash on 256 GB Apple Silicon and Qwen3.8-Flash-Next NVFP4 on 128 GB Apple Silicon).
  - **Consistent merged prompt-group cancellation:** Shares pulse-expiry and taint state across all steps of a scratch-served merged prompt group so mid-group interruptions cannot produce non-finite outputs or poisoned prefix cache checkpoints.

- [#291](https://github.com/magnitudedev/magnitude/pull/291) [`1d5c25d`](https://github.com/magnitudedev/magnitude/commit/1d5c25de7ed5b8d3dadd23cacd8003c0a65d4982) Thanks [@rohan-patra](https://github.com/rohan-patra)! - Use the sliding-window history limit when backing and reclaiming request memory, so long prompts are not rejected for requesting window storage they do not need.

- [`9a314a9`](https://github.com/magnitudedev/magnitude/commit/9a314a99dae3506fc966043ea6de28880047175d) Thanks [@anerli](https://github.com/anerli)! - Give freshly retained zero-hit KV prefix cache entries their initial prefill recompute value so memory relief does not evict active conversation prefixes before lower-value cache tiers.

- [`6498b5a`](https://github.com/magnitudedev/magnitude/commit/6498b5ac67dbd0a26ca34d8f4faae37fa4bcf951) Thanks [@anerli](https://github.com/anerli)! - Major performance and memory upgrades for streamed MoE inference across Apple Silicon and NVIDIA GPUs — delivering up to 1.88× faster decode, up to 2.07× faster prefill, and ~2.6 GB lower host memory usage on large MoE models (DeepSeek-V4.1-Flash, Qwen3.8-Flash-Next, and GLM-5.3 Flash):

  - **Unified VRAM / RAM / SSD expert streaming:** Replaces the old dual-mode streaming path with a single 3-tier pipeline that overlaps resident expert compute with host transfers, uses marginal-value residency, and consolidates staging pools (~2.2 GB host RAM saved).
  - **Faster GPU execution:** Adds on-device CUDA host staging, zero-rebind CUDA graph replay, coalesced quantized tile packing across all 29 CUDA formats, Metal command-batch coalescing, and better canonical kernel defaults.
  - **Faster storage I/O and scheduling:** Unifies storage and transfer admission with batched Linux `io_uring` direct I/O (with automatic fallback), eliminates super-linear prefix-cache and residency scans, and reclaims ~350 MB of tokenizer host memory.

## 0.3.5

### Patch Changes

- [`80058fe`](https://github.com/magnitudedev/magnitude/commit/80058fead4cc41ad68d96a8ccb277b1f4721949b) Thanks [@anerli](https://github.com/anerli)! - Preserve multi-turn reasoning history and KV prefix cache across chat templates and multi-step tool loops.

- [`e56de29`](https://github.com/magnitudedev/magnitude/commit/e56de29efb5e87e93fd1e5d5cb9f1213849c13d0) Thanks [@anerli](https://github.com/anerli)! - Fix non-finite NVFP4 verify outputs on Apple M5 ([#284](https://github.com/magnitudedev/magnitude/issues/284)).

- [#285](https://github.com/magnitudedev/magnitude/pull/285) [`66af400`](https://github.com/magnitudedev/magnitude/commit/66af4001ea076bee8d76508c56470317c15f1c70) Thanks [@dongreer](https://github.com/dongreer)! - Fix assessment of streamed Gemma 4 26B GGUFs failing with "a plan's tiers hold more than its weights" instead of Fits or DoesNotFit. Placement now counts each row slice of a stored tensor, so fused gate and up experts sum to the tensor's stored bytes.

## 0.3.4

### Patch Changes

- [`84c55f9`](https://github.com/magnitudedev/magnitude/commit/84c55f97be3eb65f71d0bd24130dc8c7bb501c40) Thanks [@anerli](https://github.com/anerli)! - Fix Windows 10 startup NUMA discovery, catalog drafter attribution, and streamed Gemma 4 CUDA startup panics.

  - Fixed startup panic on Windows 10 (builds prior to 20348) by requesting `RelationNumaNode` instead of `RelationNumaNodeEx` during host NUMA discovery ([#277](https://github.com/magnitudedev/magnitude/issues/277), [#279](https://github.com/magnitudedev/magnitude/issues/279)).
  - Fixed catalog drafter downloads (such as DSpark) being misattributed as their target model by including architecture in package identity and repairing stores that recorded one on load ([#280](https://github.com/magnitudedev/magnitude/issues/280)).
  - Fixed CUDA startup assessment panic on streamed Gemma 4 26B-A4B partial expert banks by deriving each block's served decode split once and carrying it across certification, graphs, and runtime ([#276](https://github.com/magnitudedev/magnitude/issues/276)).

## 0.3.3

### Patch Changes

- [`4dbdce0`](https://github.com/magnitudedev/magnitude/commit/4dbdce032e9b234a2ff2d07e7d568708dc7df663) Thanks [@anerli](https://github.com/anerli)! - Fix Windows memory sizing and iGPU/WDDM support, AMD RDNA3 Vulkan kernel crashes, Engram slab memory blowup, Apple Silicon startup crashes, and streaming decode throughput.

  - Fixed Windows CUDA VRAM budgeting via DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`, stopped host-tier resize oscillation from fake trimmed RAM, and rejected mismatched shape-only drafter fallbacks ([#269](https://github.com/magnitudedev/magnitude/issues/269)).
  - Fixed Windows host-tier startup starvation on tight RAM by reserving drafter head upload before bank growth and classifying host-staging shortfalls as insufficient memory instead of unsupported model ([#274](https://github.com/magnitudedev/magnitude/issues/274)).
  - Enabled full shared system RAM grants on Windows integrated GPUs (such as Intel Arc 140V and AMD Strix Halo) and displayed shared memory in CLI/UI ([#275](https://github.com/magnitudedev/magnitude/issues/275)).
  - Fixed Apple Silicon 16 GB startup crash-loops (`assess.rs` fixed-point oscillation) via bracketed bisection when settling bank path records ([#272](https://github.com/magnitudedev/magnitude/issues/272)).
  - Fixed Windows AMD RDNA3 Vulkan vision/routed NaNs and `gated_delta_project` LLPC crashes by gating optional vision buffers on static presence, adding Vulkan Memory Model device-scope acquire-release semantics, and unifying segmented projection GEMV dispatch ([#201](https://github.com/magnitudedev/magnitude/issues/201), [#257](https://github.com/magnitudedev/magnitude/issues/257)).
  - Fixed CUDA illegal memory access (700) on vacant decode-row attention tiles, 60s stalls on `DeviceLost`, and `AdoptFence::wait` inside no-blocking-allocation lease paths.
  - Fixed Engram recurrent-bank heap blowup (making slab tracking `O(backed)` instead of `O(total_slabs)`), stopped the `split_dma` VRAM-to-NVMe eviction pump (`2×` Qwen3.8 Q2 speedup on RTX 3060, `+28%` DS4 on RTX 5090), and fixed canonical Metal routed projection defaults.

## 0.3.2

### Patch Changes

- [`755cc57`](https://github.com/magnitudedev/magnitude/commit/755cc57727924bfc5a9409cd91be876c362bd2b9) Thanks [@anerli](https://github.com/anerli)! - Fix banked MoE drafter assessment failures, CUDA multi-turn prefill hangs/graph-recording OOM, and idle worker CPU burn.

  - Fixed catalog assessment dropping DeepSeek-V4.1-Flash and GLM-5.3-Flash on CUDA, Metal, and Vulkan (`routed_land: launch condition reads policy[10], which was not supplied`, [#267](https://github.com/magnitudedev/magnitude/issues/267)) by supplying expert bank policy words in `DraftDemand`.
  - Fixed CUDA multi-turn/long-prefill hangs and graph-recording OOM when VRAM is tight by evicting unused cached graphs on `DeviceRefused` / `AllocationCapacity`, falling back to zero-VRAM direct launch, and immediately surfacing uncommitted/partial CUDA submission failures instead of blocking prefill sync.
  - Restored the strict `all_served` gate in async-DMA prefill and added non-blocking prefill transport/scratch diagnostics.
  - Fixed >100% idle CPU usage on loaded banked models by parking `expert-exchange-pulse` and `expert-exchange-watchdog` threads while no inference steps are in flight.

## 0.3.1

### Patch Changes

- [`79f9cc4`](https://github.com/magnitudedev/magnitude/commit/79f9cc40c2398ed0555541b37eff097c22786661) Thanks [@anerli](https://github.com/anerli)! - Fix streaming deadlocks, short-prompt decode panics, CPU livelocks, and high-acceptance MTP head crashes across all backends.

  - Fixed `LandingList::append` overflow panics (`landing entry K of a list of K`) on short multi-token prompts and multi-row verification batches, and aligned decode bank floors, boundary-parked staging, and chained head site slots to worst-case decode capacities.
  - Fixed mid-generation stalls and deadlocks during elastic expert-bank resizes and memory reclaim (including synchronous host/expert reclaim during active decoding, queued link promotions and write-backs during traffic holds, and unconditional liveness publication across resize turns).
  - Fixed `expert-requests`, cross-layer lookahead, and teardown CPU livelocks after host-tier reclaim, eliminating unnecessary background CPU burn and NVMe read churn.
  - Fixed `seismic-io` read-completion lost wakeups under lock contention and eliminated unbounded CPU-site wait spins.
  - Fixed native head routing buffer sizing for chained MTP drafting steps under high draft acceptance.

## 0.3.0

### Minor Changes

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@anerli](https://github.com/anerli)! - Stream mixture-of-experts (MoE) models that are larger than your GPU memory or system RAM. Magnitude now keeps hot routed experts resident in the fastest available tier and streams the rest across GPU memory, host RAM, and disk as tokens are generated.

  - Models that previously wouldn't fit in VRAM or unified memory can now load and run by caching active experts in GPU/RAM and reading colder experts from host RAM or SSD on demand.
  - Streaming adapts automatically while serving, balancing expert cache residency, prompt processing, and KV cache room based on measured hardware and decode timings.
  - The app's Status card, Models page, and CLI show how a model is placed across GPU memory, host RAM, and SSD, including live expert residency while running.

### Patch Changes

- [`373e998`](https://github.com/magnitudedev/magnitude/commit/373e998fa4953912803de494a5d75f72e170aedd) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Lower recommendation target speed to 10 tok/s and include Vulkan routed VERIFY_ROWS=16 fix plus latest streaming performance improvements.

- [#262](https://github.com/magnitudedev/magnitude/pull/262) [`a6cde4b`](https://github.com/magnitudedev/magnitude/commit/a6cde4b4b18019c720c8f4ae5389bbe61d3b0ffe) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Stability, memory, and backend fixes for the 0.3.0 alpha.

  - Fixed Metal working-set headroom enforcement, bank cushion accounting, in-flight memory relief deadlocks, and dense tight-memory step-down (including worker draft-width alignment) so 16 GB and 32 GB Apple Silicon Macs load and run sustained long-context chats reliably.
  - Fixed expert scratch lease scoping (`leased lent record` panic), tiered bank pricing before warm-up (`link.rs` warm-cache load panic), and preemption before load preview.
  - Fixed Windows WDDM CUDA async submission deadlocks (`cuStreamQuery` flush), skipped CUDA memory probes on unadmitted pre-`sm_80` GPUs, and fixed Vulkan MoE kernel workgroup barrier and subgroup shuffle uniformity on RADV and non-maximal-reconvergence drivers.
  - Fixed pure-attention prefix cache retention under tight memory, raw GBNF grammar parsing on thinking models, closed `<think></think>` template extraction in Qwen3-Coder and LFM2/LFM3, and multi-shard GGUF quant labels.
  - Fixed web UI unsupported row priority, 0-bit quant labels, and slow-host onboarding fallback; improved CLI GPU diagnostics, `magnitude update check` exit codes, `magnitude hardware` memory rows, and Hugging Face network search errors.
  - Added opt-in `--channel alpha` / `-Channel alpha` installer support, fixed Windows `install.ps1` `System32\tar.exe` handling, and degraded non-owner macOS Desktop launches cleanly to read-only.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Standalone CLI-only installation and smoother headless serving.

  - Added a CLI-only install path for running Magnitude without the desktop app, with `magnitude app open` opening the browser UI (or printing its URL when running headless or over SSH) and `magnitude update install` handling self-updates.
  - Improved handoff between `magnitude serve` and the desktop app: installing or starting the desktop app cleanly yields an active `magnitude serve`, waiting `serve` instances stay alive through updates, and `magnitude serve` restores previously loaded models when taking back over.
  - Removed the `magnitude://` protocol handler and its OS registrations across all platforms.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@anerli](https://github.com/anerli)! - Faster inference and kernel tuning across Metal, CUDA, Vulkan, and CPU.

  - Added resident launches on Metal and hardware-derived kernel defaults across Metal, CUDA, and Vulkan, preventing register spills and reducing tuning overhead.
  - Unified projection operators across all backends and unified speculative decoding round pricing across model assessment and live draft control.
  - Broad kernel speedups across CUDA, Metal, and Vulkan for MLA attention, recurrent chunk scans, vision, readout, routed expert gather/combine, sampling, and draft/corrector passes.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@anerli](https://github.com/anerli)! - Memory accounting, stability, and platform fixes.

  - Improved memory accounting and headroom across platforms: reclaimable macOS file cache and Metal wired ceilings, CUDA discrete VRAM headroom, Vulkan `VK_EXT_memory_budget` caps and command-buffer recycling, and Linux CMA exclusion and transparent huge-page compaction stall fixes.
  - Fixed a Windows WDDM circular deadlock during slab growth on CUDA and fixed unwakeable memory waits under fragmented state pools.
  - Fixed Windows installer/uninstaller cleanup of pre-existing Magnitude CLI `PATH` entries, added retry/cleanup for transient macOS `hdiutil` busy errors, handled missing `systemctl` on Linux, and added a light rim to the macOS Dock icon.
  - Auto-completed onboarding on upgrade when existing models or chats are present, fixed starting new chats on the currently loaded model without swapping it out, and fixed surfacing deprecated/retired catalog models and rejected load errors.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Overhauled onboarding, model browsing, and the `magnitude models` CLI.

  - Added a first-run onboarding flow with live hardware benchmark progress, and replaced the old Discover and Catalog pages with the new **Models** page and **Explore** modal.
  - Paged Hugging Face search in both Explore and the CLI now groups results by repository, lets you inspect every quant, and lets you choose or change a model's speculative drafter at download time or from Your Models.
  - Updated memory displays across the app and CLI to show hardware-capacity units, placement bars (GPU, RAM, and SSD), and available disk space, and added the ability to hide and re-show models discovered from other apps.
  - Replaced `magnitude catalog` commands with `magnitude models` (`models show`, `models pull`, and `models status`), accepting Hugging Face model IDs directly before download.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@anerli](https://github.com/anerli)! - New models, native weight formats, and a refreshed recommended catalog.

  - Added support for **DeepSeek V4.1 Flash** (including its tokenizer, tool calling, and attention/engram architecture), **GLM-5.3 Flash** (with vision and multi-token prediction across all backends), and **Nemotron 3.5 Bolt E4B**.
  - Added native in-place **FP8** (`F8_E4M3` / `mxfp8g32`) and **GGUF `Q2_0`** weight support across all backends.
  - Refreshed the recommended catalog around tested quantization ladders and Epoch Capabilities Index scores (% of frontier), deprecating models superseded by newer ones (Gemma 4 26B-A4B, Gemma 4 31B, Gemma 4 E4B, Liquid LFM2.5 24B-A2B, and Qwen3.5 9B) while continuing to surface and serve already-installed deprecated models.

## 0.3.0-alpha.2

### Patch Changes

- [`373e998`](https://github.com/magnitudedev/magnitude/commit/373e998fa4953912803de494a5d75f72e170aedd) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Lower recommendation target speed to 10 tok/s and include Vulkan routed VERIFY_ROWS=16 fix plus latest streaming performance improvements.

## 0.3.0-alpha.1

### Patch Changes

- [#262](https://github.com/magnitudedev/magnitude/pull/262) [`a6cde4b`](https://github.com/magnitudedev/magnitude/commit/a6cde4b4b18019c720c8f4ae5389bbe61d3b0ffe) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Stability, memory, and backend fixes for the 0.3.0 alpha.

  - Fixed Metal working-set headroom enforcement, bank cushion accounting, in-flight memory relief deadlocks, and dense tight-memory step-down (including worker draft-width alignment) so 16 GB and 32 GB Apple Silicon Macs load and run sustained long-context chats reliably.
  - Fixed expert scratch lease scoping (`leased lent record` panic), tiered bank pricing before warm-up (`link.rs` warm-cache load panic), and preemption before load preview.
  - Fixed Windows WDDM CUDA async submission deadlocks (`cuStreamQuery` flush), skipped CUDA memory probes on unadmitted pre-`sm_80` GPUs, and fixed Vulkan MoE kernel workgroup barrier and subgroup shuffle uniformity on RADV and non-maximal-reconvergence drivers.
  - Fixed pure-attention prefix cache retention under tight memory, raw GBNF grammar parsing on thinking models, closed `<think></think>` template extraction in Qwen3-Coder and LFM2/LFM3, and multi-shard GGUF quant labels.
  - Fixed web UI unsupported row priority, 0-bit quant labels, and slow-host onboarding fallback; improved CLI GPU diagnostics, `magnitude update check` exit codes, `magnitude hardware` memory rows, and Hugging Face network search errors.
  - Added opt-in `--channel alpha` / `-Channel alpha` installer support, fixed Windows `install.ps1` `System32\tar.exe` handling, and degraded non-owner macOS Desktop launches cleanly to read-only.

## 0.3.0-alpha.0

### Minor Changes

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@anerli](https://github.com/anerli)! - Stream mixture-of-experts (MoE) models that are larger than your GPU memory or system RAM. Magnitude now keeps hot routed experts resident in the fastest available tier and streams the rest across GPU memory, host RAM, and disk as tokens are generated.

  - Models that previously wouldn't fit in VRAM or unified memory can now load and run by caching active experts in GPU/RAM and reading colder experts from host RAM or SSD on demand.
  - Streaming adapts automatically while serving, balancing expert cache residency, prompt processing, and KV cache room based on measured hardware and decode timings.
  - The app's Status card, Models page, and CLI show how a model is placed across GPU memory, host RAM, and SSD, including live expert residency while running.

### Patch Changes

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Standalone CLI-only installation and smoother headless serving.

  - Added a CLI-only install path for running Magnitude without the desktop app, with `magnitude app open` opening the browser UI (or printing its URL when running headless or over SSH) and `magnitude update install` handling self-updates.
  - Improved handoff between `magnitude serve` and the desktop app: installing or starting the desktop app cleanly yields an active `magnitude serve`, waiting `serve` instances stay alive through updates, and `magnitude serve` restores previously loaded models when taking back over.
  - Removed the `magnitude://` protocol handler and its OS registrations across all platforms.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@anerli](https://github.com/anerli)! - Faster inference and kernel tuning across Metal, CUDA, Vulkan, and CPU.

  - Added resident launches on Metal and hardware-derived kernel defaults across Metal, CUDA, and Vulkan, preventing register spills and reducing tuning overhead.
  - Unified projection operators across all backends and unified speculative decoding round pricing across model assessment and live draft control.
  - Broad kernel speedups across CUDA, Metal, and Vulkan for MLA attention, recurrent chunk scans, vision, readout, routed expert gather/combine, sampling, and draft/corrector passes.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@anerli](https://github.com/anerli)! - Memory accounting, stability, and platform fixes.

  - Improved memory accounting and headroom across platforms: reclaimable macOS file cache and Metal wired ceilings, CUDA discrete VRAM headroom, Vulkan `VK_EXT_memory_budget` caps and command-buffer recycling, and Linux CMA exclusion and transparent huge-page compaction stall fixes.
  - Fixed a Windows WDDM circular deadlock during slab growth on CUDA and fixed unwakeable memory waits under fragmented state pools.
  - Fixed Windows installer/uninstaller cleanup of pre-existing Magnitude CLI `PATH` entries, added retry/cleanup for transient macOS `hdiutil` busy errors, handled missing `systemctl` on Linux, and added a light rim to the macOS Dock icon.
  - Auto-completed onboarding on upgrade when existing models or chats are present, fixed starting new chats on the currently loaded model without swapping it out, and fixed surfacing deprecated/retired catalog models and rejected load errors.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Overhauled onboarding, model browsing, and the `magnitude models` CLI.

  - Added a first-run onboarding flow with live hardware benchmark progress, and replaced the old Discover and Catalog pages with the new **Models** page and **Explore** modal.
  - Paged Hugging Face search in both Explore and the CLI now groups results by repository, lets you inspect every quant, and lets you choose or change a model's speculative drafter at download time or from Your Models.
  - Updated memory displays across the app and CLI to show hardware-capacity units, placement bars (GPU, RAM, and SSD), and available disk space, and added the ability to hide and re-show models discovered from other apps.
  - Replaced `magnitude catalog` commands with `magnitude models` (`models show`, `models pull`, and `models status`), accepting Hugging Face model IDs directly before download.

- [`cb058cf`](https://github.com/magnitudedev/magnitude/commit/cb058cf6990c118a46d7a18f788520ab453c0cce) Thanks [@anerli](https://github.com/anerli)! - New models, native weight formats, and a refreshed recommended catalog.

  - Added support for **DeepSeek V4.1 Flash** (including its tokenizer, tool calling, and attention/engram architecture), **GLM-5.3 Flash** (with vision and multi-token prediction across all backends), and **Nemotron 3.5 Bolt E4B**.
  - Added native in-place **FP8** (`F8_E4M3` / `mxfp8g32`) and **GGUF `Q2_0`** weight support across all backends.
  - Refreshed the recommended catalog around tested quantization ladders and Epoch Capabilities Index scores (% of frontier), deprecating models superseded by newer ones (Gemma 4 26B-A4B, Gemma 4 31B, Gemma 4 E4B, Liquid LFM2.5 24B-A2B, and Qwen3.5 9B) while continuing to surface and serve already-installed deprecated models.

## 0.2.17

### Patch Changes

- [`a68074a`](https://github.com/magnitudedev/magnitude/commit/a68074ae49f6c6bdfb3a41943883d79d6adf8261) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Faster CPU inference on ARM. On ARM CPUs with the dot-product instructions, such as AWS Graviton and Ampere, Q8_0 models use new kernels for prompt processing and generation, and Linux ARM64 builds now detect these instructions at run time.

  - Prompt processing is 4–13× faster and generation 1.4–5× faster than 0.2.16. For example, Qwen3.5 4B Q4 on Graviton4 goes from 3.8 to 45 tokens/s for prompts and from 3.0 to 14.7 tokens/s for generation.

- [`a68074a`](https://github.com/magnitudedev/magnitude/commit/a68074ae49f6c6bdfb3a41943883d79d6adf8261) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Removing one version of a catalog model no longer deletes the image file shared by another installed version, which left that version unable to read images.

  - Concurrent requests to a model that drafts with its own MTP heads no longer fail with "a causal head in a drafting batch has no selection".
  - A dropped connection while a download is starting is now retried instead of failing the download, and a failed download logs the reason.
  - When a newer release comes out after an update was downloaded, Magnitude offers the newer one and replaces the older download.
  - The macOS app icon has its tighter rounded corners back.

- [`a68074a`](https://github.com/magnitudedev/magnitude/commit/a68074ae49f6c6bdfb3a41943883d79d6adf8261) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - See what a model's memory is made of: weights, context and overhead.

  - In the app, the info icon next to a model's memory on its card, and next to Fit on the Discover radar, shows the breakdown.
  - `magnitude catalog show`, `magnitude models status` and their `--json` output include the breakdown. `magnitude hardware` shows a loaded model's weights, context and overhead separately, counted the same way as in Settings.

- [`a68074a`](https://github.com/magnitudedev/magnitude/commit/a68074ae49f6c6bdfb3a41943883d79d6adf8261) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - More accurate memory estimates on NVIDIA and AMD GPUs, so models fit when they should and don't run out of memory when loaded.

  - On CUDA, the estimate counts only memory the allocator can't reuse instead of a fixed 1 GB allowance. Small GPUs fit more: models on an 8 GB card that were limited to 32K now get up to their full 128K context.
  - Mixture-of-experts models no longer use gigabytes more GPU memory than their estimate on CUDA and Vulkan.
  - On CUDA, memory the driver reserves for running kernels is now counted, so it can't push a loaded model past what was estimated.

- [`a68074a`](https://github.com/magnitudedev/magnitude/commit/a68074ae49f6c6bdfb3a41943883d79d6adf8261) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Run models your computer can't hold at full context. Each model is now served at the largest context that fits in memory, from 32K up to its full length, instead of being refused when its full context doesn't fit.

  - Discover recommends the highest-quality version that reaches 64K context, falling back to 32K.
  - Chat, the API (`/v1/models`) and connected agents such as Claude Code, Codex and OpenCode use the served context. Claude Code compacts before reaching it instead of assuming 200K. A prompt longer than the served context is refused with `context_length_exceeded`.
  - A model's memory breakdown shows the context it's served at when the full context doesn't fit, and `models status` explains why a model doesn't fit.
  - A model waits for its memory check before loading, so it never loads at a context the computer can't hold.

## 0.2.16

### Patch Changes

- [`b4eb689`](https://github.com/magnitudedev/magnitude/commit/b4eb689ee384cfdc16fd628de0727f3044eddc7f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix concurrent chats with a shared prompt prefix unloading the model with "target state capacity changed after availability check" ([#237](https://github.com/magnitudedev/magnitude/issues/237), reported by @Wenjix). Requests that continue the same cached prefix now grow together instead of failing every request in flight.

  Concurrent requests that share a long prompt, such as an agent's parallel subagents, are also much faster:

  - A request now waits for another request that is already computing their shared prefix and reuses it, instead of computing it again. With a draft model, 8 concurrent requests sharing a 15K-token prompt went from 226 s each to 3.5 s on an NVIDIA A10G.
  - A shared prefix stays cached after a batch finishes, so repeating it is fast: 4 concurrent requests on a 13.6K-token prompt went from 12 s to 0.7 s, and 8 from 24 s to 1.2 s.
  - Long conversations running side by side recompute their history from scratch less often.

- [`b4eb689`](https://github.com/magnitudedev/magnitude/commit/b4eb689ee384cfdc16fd628de0727f3044eddc7f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Run Magnitude in Docker with the official image, `magnitudedev/magnitude`, for x64 and ARM64 Linux. See [Docker](https://docs.magnitude.dev/installation/docker).

  - NVIDIA GPUs work through the NVIDIA Container Toolkit, and AMD and Intel GPUs through Vulkan. On a Mac, a container can't use the GPU through Metal, so install the macOS app for full speed.
  - Models, settings and the network key live on the `/data` volume and survive upgrades. On first start the container creates a network key and prints it to `docker logs`.
  - A container's memory limit sets which models fit, so models aren't loaded into memory the container can't use.
  - Update notices tell you which `docker pull` to run, since the container doesn't update itself.
  - Docker Compose, Kubernetes and Podman, including rootless Podman, are supported, and a native installation's data can be mounted to keep its models.

- [`b764553`](https://github.com/magnitudedev/magnitude/commit/b7645534de59b20de335800e241eac58f8f67399) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Removing a downloaded model no longer unloads and reloads the model in use, which paused its requests and dropped its cached prompts.

  - Stopping a model while it is still preparing no longer starts another load.
  - Fix the service sometimes stopping responding when the model list was read while a download or removal was being recorded.
  - On Linux, a software Vulkan device such as llvmpipe is no longer counted as a GPU.
  - After a model fails to load, the message suggests trying again only when trying again can help.

- [`b4eb689`](https://github.com/magnitudedev/magnitude/commit/b4eb689ee384cfdc16fd628de0727f3044eddc7f) Thanks [@anerli](https://github.com/anerli)! - Run more GGUF quantizations, and run several existing ones smaller and faster, on CUDA, Metal, Vulkan and CPU.

  - Q1_0, IQ1_S, IQ1_M, IQ2_S and TQ1_0 models now load and run.
  - Q2_K, Q3_K, Q4_1, IQ3_S, IQ4_XS, IQ4_NL and TQ2_0 stay at their own size instead of being expanded when loaded. For example, Q3_K goes from 6.56 to 3.44 bits per weight, so larger models fit.
  - Decoding is faster for many formats: on CUDA, 13–23% for Q4_1, Q5_0, Q5_1, Q2_K, Q4_K and Q5_K, and 2.5× for IQ3_XXS. On Metal, small batches of Q8_0, Q5_0 and several IQ formats are 29–35% faster. Q3_K prefill on CUDA is 29% faster.

- [`b4eb689`](https://github.com/magnitudedev/magnitude/commit/b4eb689ee384cfdc16fd628de0727f3044eddc7f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - With network access on all interfaces, Magnitude now accepts IPv6 connections as well as IPv4.

  - A model loaded on a GPU and sitting idle no longer writes a log line every second.

- [`b764553`](https://github.com/magnitudedev/magnitude/commit/b7645534de59b20de335800e241eac58f8f67399) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix a model staying slower than it should when it was used while its one-time optimization was running after download. Loading it, chatting with it in the app, or sending it a request from the API or an agent stopped the optimization part way, and the model kept the untuned settings. The optimization now finishes, either during that load or later when the device is free.

  - Discover and My Models show "Optimizing" while the optimization runs, and "Optimization pending" while it waits to run when no model is loaded.
  - After this update, each downloaded model optimizes once more, so its next optimization or first load takes about a minute longer.

- [`8972965`](https://github.com/magnitudedev/magnitude/commit/8972965f49543f86734ff1b4ffb9acbe1587d52e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Save chat settings as defaults for each model ([#234](https://github.com/magnitudedev/magnitude/issues/234)). Chat settings now show whether a chat uses the standard settings, your defaults for its model, or has changed from them, with Save as default, Revert and Reset to standard. New chats and model switches start from that model's defaults, including the thinking level, system prompt, sampling settings, seed and stop sequences, and the defaults are kept across restarts and updates.

- [`3b0cabd`](https://github.com/magnitudedev/magnitude/commit/3b0cabd99addac637de414b16eba1b474890b08c) Thanks [@anerli](https://github.com/anerli)! - Fix slow decoding on Linux with NVIDIA GPUs ([#235](https://github.com/magnitudedev/magnitude/issues/235), reported by @puhuk). Every memory check during decoding read the memory budget of every GPU through every backend, re-enumerating Vulkan devices each time, even when the model ran on CUDA. Memory checks now read only the device in use, and Vulkan budgets are read from the device handle found at discovery. On two A100s with the reported driver (580.178.04), a Qwen3.5 4B decode step went from 13.0 to 6.7 ms, and prefill is 32% faster.

## 0.2.15

### Patch Changes

- [`ae7875a`](https://github.com/magnitudedev/magnitude/commit/ae7875a7b347817abce5f8efbbe8aec40d39595f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - The inference engine's Anthropic-compatible messages and token-counting endpoints now accept any `anthropic-version` header value, or no header, instead of rejecting clients that do not send `2023-06-01`.

- [`ae7875a`](https://github.com/magnitudedev/magnitude/commit/ae7875a7b347817abce5f8efbbe8aec40d39595f) Thanks [@anerli](https://github.com/anerli)! - Fix model loading on Metal exceeding its reserved weight-import memory when streaming weight tables ([#231](https://github.com/magnitudedev/magnitude/issues/231)). Import batches now share the memory plan used to reserve their budget, accounting for mapped file spans and simultaneous staged uploads.

## 0.2.14

### Patch Changes

- [`5a61bfd`](https://github.com/magnitudedev/magnitude/commit/5a61bfde3f9443b83156b2e1917238d0867dca92) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Sort the model catalog by Fastest, using each model's estimated speed on your machine at 50K context, or by Most intelligent, using the catalog's intelligence score. Models without an estimate or score go last.

- [`5a61bfd`](https://github.com/magnitudedev/magnitude/commit/5a61bfde3f9443b83156b2e1917238d0867dca92) Thanks [@anerli](https://github.com/anerli)! - Quantized GGUF models decode faster on CPU: each token takes about 13% less time for a Q4 Qwen3.5 4B on an M4 Pro.

- [`5a61bfd`](https://github.com/magnitudedev/magnitude/commit/5a61bfde3f9443b83156b2e1917238d0867dca92) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Downloading the inference engine survives outages and slow connections. Each part retries until 10 minutes pass without data (it gave up after two quick retries before), partial downloads resume after a restart instead of starting over, and the service keeps retrying a failed download while `magnitude status` shows the error and when it tries again. Startup is no longer cancelled after five minutes while a download is still progressing.

- [`5a61bfd`](https://github.com/magnitudedev/magnitude/commit/5a61bfde3f9443b83156b2e1917238d0867dca92) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Launching OpenCode 2 with a Magnitude model works again. OpenCode 2 dropped `--model` and shares one background server across launches, so Magnitude now detects the installed version and starts OpenCode 2 on its own server with the model set in its config. OpenCode 1 launches as before.

- [`5a61bfd`](https://github.com/magnitudedev/magnitude/commit/5a61bfde3f9443b83156b2e1917238d0867dca92) Thanks [@anerli](https://github.com/anerli)! - Fix Qwen3.8 Flash Next failing to load on Apple silicon with "prepared 105 bytes but the ordered program plan charged 102" ([#227](https://github.com/magnitudedev/magnitude/issues/227)). Kernel memory is now derived instead of counted by hand, so the two counts can no longer disagree.

## 0.2.13

### Patch Changes

- [`bb3f182`](https://github.com/magnitudedev/magnitude/commit/bb3f18270352322b83850c59d5a818737fec4119) Thanks [@anerli](https://github.com/anerli)! - The Discover page and model cards no longer flash back to assessing every few seconds after startup.

- [`bb3f182`](https://github.com/magnitudedev/magnitude/commit/bb3f18270352322b83850c59d5a818737fec4119) Thanks [@anerli](https://github.com/anerli)! - LFM3-1.7B and LFM3-VL-2B are now in the catalog, in Q4 QAT, Q6 and Q8. LFM3-VL-2B accepts images.

## 0.2.12

### Patch Changes

- [`73f7c06`](https://github.com/magnitudedev/magnitude/commit/73f7c068c3f98a243955bceb4791ded6d4b14590) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - App improvements.

  - A Docs link sits above Settings in the sidebar.
  - Chat follows new output only while you're at the bottom: scrolling up to read stops it, and returning to the bottom resumes it.
  - While a model is reassessed, its previous fit result stays visible instead of going back to assessing.
  - Intel GPUs are listed as supported hardware.

- [`73f7c06`](https://github.com/magnitudedev/magnitude/commit/73f7c068c3f98a243955bceb4791ded6d4b14590) Thanks [@anerli](https://github.com/anerli)! - Qwen3.8 Flash Next NVFP4 is now a variant of Qwen3.8 Flash Next instead of a separate model. Its ID is now `qwen3.8-flash-next:gguf:nvfp4` (was `qwen3.8-flash-next-nvfp4:gguf:nvfp4`).

- [`73f7c06`](https://github.com/magnitudedev/magnitude/commit/73f7c068c3f98a243955bceb4791ded6d4b14590) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Install Magnitude with one command on every platform, with clearer progress and fewer failed installs.

  - The README and installation guides now use the install script on macOS, Linux and Windows.
  - The installer shows each download's speed and time remaining, redraws without blank frames, and opens the desktop app when it's done.
  - Slow connections no longer fail a download after 10 minutes; a download fails only when no data arrives for 60 seconds, and says so.
  - On Windows, silent setup works again, and the installer asks you to quit a running Magnitude before downloading instead of failing at the end.
  - On macOS before 15, the installer says Magnitude needs macOS 15 or later instead of installing an app that won't open.
  - Ctrl-C, a closed terminal or a killed installer stops the download at once and cleans up after itself.
  - On Linux without systemd, such as containers or WSL, the installer no longer offers server mode.

- [`73f7c06`](https://github.com/magnitudedev/magnitude/commit/73f7c068c3f98a243955bceb4791ded6d4b14590) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - More reliable Linux server setup and removal.

  - Network access is on from the server's first start, so a `magnitude server setup` that's interrupted still leaves a server other computers can reach; running setup again shows its access key.
  - `magnitude server remove` closes the firewalld port that setup opened.
  - If the installer is interrupted while setting up the server, it says how to finish: `magnitude server setup`.

## 0.2.11

### Patch Changes

- [`2e321c6`](https://github.com/magnitudedev/magnitude/commit/2e321c6d221edc0717a751270b480dbe1f08403c) Thanks [@thrgreenwald](https://github.com/thrgreenwald), [@anerli](https://github.com/anerli)! - Run custom models: any GGUF of a model family Magnitude supports, not just catalog models, including other quantizations, finetunes, merges and uncensored versions.

  - Search Hugging Face and add models from the desktop app, the web app or the CLI (`magnitude catalog search`, `inspect` and `pull`). Every version shows its size and whether it fits your computer, can't run (with the reason) or is gated, before you download it.
  - Sign in to Hugging Face once to download gated models; Magnitude says when a model needs sign-in, its terms accepted, or the author's approval.
  - Models already on your computer are found and used in place, without copying: the Hugging Face cache, LM Studio, the llama.cpp cache, Ollama, and folders you add. Found models can be hidden without touching their files, and a catalog model already on your computer is used instead of downloaded again.
  - Each model gets the best drafter known to work with it, when there is one: from its own repository or folder, the matching catalog model, or its built-in MTP heads. You can choose a different drafter or none.
  - Models that can't run are listed with the reason, such as an architecture without kernels yet or an unsupported weight type.

- [`2e321c6`](https://github.com/magnitudedev/magnitude/commit/2e321c6d221edc0717a751270b480dbe1f08403c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Discover and the model catalog are now one page.

  - Model cards show one clear status and an estimated download time, and catalog and custom models share the same details view.
  - Loading and optimizing show live progress.
  - Service status and model memory moved into Settings.

- [`2e321c6`](https://github.com/magnitudedev/magnitude/commit/2e321c6d221edc0717a751270b480dbe1f08403c) Thanks [@thrgreenwald](https://github.com/thrgreenwald), [@anerli](https://github.com/anerli)! - Faster generation.

  - On x86 CPUs with AVX2 or VNNI, k-quant, Q8 and 4-bit codebook weights run faster.
  - On NVIDIA GPUs, IQ2_XXS weights read faster, and models that stream a token table decode faster: Nemotron 3.5 Bolt on a GB10 went from 36.0 to 41.9 tok/s with drafting off.
  - Drafting decides from the time recent steps actually took, so one slow step no longer turns it off, and it resumes once it pays off again.
  - AMD GPUs on Linux (Vulkan, RADV) prepare a model's programs in a fraction of the time and memory.
  - Chat templates that scan the whole conversation for every message no longer take seconds to render, and short follow-up turns resume from the cached conversation.
  - A catalog model's one-time optimization waits until the GPU is free, and loading a model you want takes priority over it.

- [`2e321c6`](https://github.com/magnitudedev/magnitude/commit/2e321c6d221edc0717a751270b480dbe1f08403c) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix installation and platform issues.

  - On Windows 10, upgrades no longer fail to replace the installed app.
  - The desktop app no longer takes over a Magnitude server running as a Windows service, and says why.
  - Hermes connections on Windows are written where Hermes reads them.
  - Fix installer readiness checks, macOS onboarding, and verification error messages.
  - CLI commands piped into a reader that stops early end quietly instead of crashing.

- [`2e321c6`](https://github.com/magnitudedev/magnitude/commit/2e321c6d221edc0717a751270b480dbe1f08403c) Thanks [@thrgreenwald](https://github.com/thrgreenwald), [@anerli](https://github.com/anerli)! - More accurate memory planning and more reliable loading.

  - Fit checks count each backend's own memory costs, so a model shown as fitting loads, and a long conversation's cached prompt no longer grows past what was planned.
  - Models too large for a small GPU show as not fitting instead of failing to load.
  - Magnitude serves on the discrete GPU when your computer also has an integrated one, and shows which device it's using.
  - Requested downloads, drafters and projectors included, resume after a restart, and a cancelled download stays cancelled.
  - A large image no longer holds a model running on the CPU for minutes.

- [`2e321c6`](https://github.com/magnitudedev/magnitude/commit/2e321c6d221edc0717a751270b480dbe1f08403c) Thanks [@thrgreenwald](https://github.com/thrgreenwald), [@anerli](https://github.com/anerli)! - Fix incorrect output and load failures for several models.

  - Reasoning works with LFM2.5 Instruct and Thinking models, Gemma 4 thinks unless thinking is turned off, and a response that ends inside its reasoning keeps that reasoning instead of failing.
  - Default sampling is now temperature 1.0, top_p 0.95 and top_k 20 on the OpenAI and Anthropic APIs alike. The OpenAI APIs used 0.8 and 0.95, and the Anthropic API 1.0 and 1.0, with no top_k on either. The Anthropic API now accepts `top_k`.
  - Finetunes run with their base model's vision projector, and Qwen 3.5 models without built-in prediction heads run.
  - Fix Vulkan sampling probabilities, Vulkan weight formats failing to compile, and a Metal weight-packing bug.

- [`ac67c47`](https://github.com/magnitudedev/magnitude/commit/ac67c472d049e6899a0ba9782c39ca17d8ff8671) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add a native Chat tab with local model streaming, performance metrics, reasoning controls, generation settings, and SQLite conversation history.

  Render code blocks with language labels, syntax highlighting, and individual copy actions, and improve Markdown headings and nested spacing.

- [`2e321c6`](https://github.com/magnitudedev/magnitude/commit/2e321c6d221edc0717a751270b480dbe1f08403c) Thanks [@anerli](https://github.com/anerli)! - Add Nemotron 3.5 Bolt 74B-A9B, Nemotron 3.5 Super VL 120B-A12B with vision, and Qwen 3.8 Flash Next NVFP4 to the catalog.

  - Nemotron 3.5 models draft with LiLiCorr, a new drafting method ranked above DFlash2. On a GB10, Bolt decodes at 55.7 tok/s against llama.cpp's 51.6.
  - NVFP4 models that carry NVIDIA's activation scales, such as Qwen 3.8 Flash Next NVFP4 and Super VL's NVFP4 variant, run on FP4 tensor cores on GPUs that have them. On a GB10, Super VL NVFP4 prefills at 826 tok/s against llama.cpp's 552.
  - Nemotron 3 Super and Ultra can now run as custom models.

- [`2e321c6`](https://github.com/magnitudedev/magnitude/commit/2e321c6d221edc0717a751270b480dbe1f08403c) Thanks [@anerli](https://github.com/anerli), [@thrgreenwald](https://github.com/thrgreenwald)! - Speed estimates in Discover are now based on measurements of your own hardware instead of a generic memory-bandwidth figure, so they track real performance more closely. The measurement runs once, in the background, and never while a model is in use.

## 0.2.10

### Patch Changes

- [`15ff695`](https://github.com/magnitudedev/magnitude/commit/15ff69513ec4ce5a2420cbdaf5bde9657493f8b4) Thanks [@anerli](https://github.com/anerli)! - Fix memory planning on unified-memory and integrated GPUs.

  - On NVIDIA GB10 and Apple Silicon, the one-time optimization counts the memory the loaded model already uses instead of overcommitting it ([#199](https://github.com/magnitudedev/magnitude/issues/199), [#206](https://github.com/magnitudedev/magnitude/issues/206)).
  - Integrated GPUs such as AMD Strix Halo use their shared memory as well as the dedicated carve-out, instead of stopping when the carve-out is full ([#207](https://github.com/magnitudedev/magnitude/issues/207)).
  - The optimization retries an allocation the GPU refuses instead of failing.
  - The app lists each GPU once and shows the backend Magnitude uses for it.

- [`7f02906`](https://github.com/magnitudedev/magnitude/commit/7f029060a37ed1f7884db038222dc8f36430a08e) Thanks [@anerli](https://github.com/anerli)! - Support models with IQ2_XXS weights on every backend, and fix models with IQ2_XS weights failing to load on a Mac ([#195](https://github.com/magnitudedev/magnitude/issues/195)).

- [`7ec9327`](https://github.com/magnitudedev/magnitude/commit/7ec93279cbd5aa32ae9aa7c6078a1248aec181d9) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix model loads failing on Linux machines and virtual machines ([#196](https://github.com/magnitudedev/magnitude/issues/196)).

  - Memory held by the file cache counts as available, so loads no longer fail for lack of memory that the system could free.
  - A real memory shortage at startup is reported as one that can be retried, instead of failing the load partway through.
  - A CPU without the instructions the engine needs is reported plainly before loading starts.

- [`151bf9a`](https://github.com/magnitudedev/magnitude/commit/151bf9aefcbda14ffa4b420b40a25830fbe7af7b) Thanks [@anerli](https://github.com/anerli)! - Fix models with a Q8_0 output head failing to load, including MiniCPM5 1B Q8 and, with drafting off, Qwen3.6 35B-A3B and Qwen3.5 9B Q6. Faster output for large vocabularies can be selected again during the one-time optimization.

- [`1f54d5b`](https://github.com/magnitudedev/magnitude/commit/1f54d5b7e871aff1d1ae276d6a7cc3a3553baabf) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - The web app's model status explains that a model loads automatically on the first request, and the Update button explains what an update brings.

- [`fc5e2e8`](https://github.com/magnitudedev/magnitude/commit/fc5e2e8adebfe9ab84ccbc95cdf5886c282ace40) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix the RPM package conflicting with other installed applications over shared build IDs ([#200](https://github.com/magnitudedev/magnitude/issues/200)).

## 0.2.9

### Patch Changes

- [`5bbdd73`](https://github.com/magnitudedev/magnitude/commit/5bbdd73809a17be7f4dae2e0aed25eac800eb158) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Connect Claude Code without a Claude login. Requests, including those from its built-in subagents, use the loaded local model. If you sign in later, reconnect to use your own login for Claude models.

- [`195481a`](https://github.com/magnitudedev/magnitude/commit/195481a154c389cfd4b1c9c00d7c08baf3209408) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Clarify Discover's speed-versus-quality preference under "Recommended for your machine", and update the README and documentation to explain hardware-specific kernel tuning and the performance comparison with Ollama.

- [`ff42cdb`](https://github.com/magnitudedev/magnitude/commit/ff42cdb2a12d1c33a61bbaff1a97525f81829475) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Fix installation, update and reliability problems found in release testing.

  - Linux packages install on RHEL 9 and other systems with glibc 2.34, and the Ubuntu and Debian package no longer pulls a KDE desktop onto headless machines.
  - The Linux desktop app no longer crashes when it restarts to apply a setting.
  - On Windows, the app window comes back after Restart to update, and the Magnitude app and service show Magnitude's name, publisher and version in firewall prompts, Task Manager and file properties.
  - On a Mac, another account's leftover installation lock no longer stops the app from opening, and installing says plainly when another account owns the app or left an update behind.
  - An update that installs but never starts is reported as failed by the desktop app too, and isn't installed again automatically. `magnitude update status` and Settings show a failed update as failed, update errors are readable sentences, and `magnitude update check` prints its result. Linux updates wait for another package manager to finish instead of failing.
  - A failed inference engine download is reported in one plain sentence instead of an internal error, and when port 10100 is taken, Magnitude says whether another account's Magnitude or another program holds it.
  - Cancelling a model download removes its partial files, and the free-space check counts a model and its separate draft together. A model folder Magnitude can't write to is refused, and an unusable saved folder no longer stops Magnitude from starting.
  - `magnitude status` shows the address the service actually listens on, and `magnitude connections list` shows agents you never connected as not connected.

- [`00f2045`](https://github.com/magnitudedev/magnitude/commit/00f20455cb9dc643da59edbc2115c520984300b9) Thanks [@anerli](https://github.com/anerli)! - Improve inference performance through better kernel tuning and token packing.

  - The one-time optimization spends its time on the kernels that account for the most measured work, within the existing time budget. This improves generation speed, including Gemma 4 on Apple Silicon.
  - Token packing on Apple Silicon now supports 8-bit weight formats, including DFlash draft models, and improves packing accuracy for existing formats. This also speeds up prompt processing.

- [`ce324d2`](https://github.com/magnitudedev/magnitude/commit/ce324d23b7f85f3f1de806900d97b5f698e7e4bf) Thanks [@anerli](https://github.com/anerli)! - Add Liquid LFM2.5 24B-A2B to the catalog in Q4, Q5, Q6 and Q8. This reasoning model supports local agents, coding and tool use.

- [`707b012`](https://github.com/magnitudedev/magnitude/commit/707b012cba52a043a1eae8a557893572c6353df8) Thanks [@anerli](https://github.com/anerli)! - Add MiniCPM-V 4.7 1B and 35B-A3B in Q4, Q5, Q6 and Q8, with image understanding and DSpark speculative decoding. Both models include their 4x vision projectors and Q8 drafters. Image processing reuses identical crops and checks memory capacity before allocating resized images; 16x visual compression is not supported.

- [`f462efd`](https://github.com/magnitudedev/magnitude/commit/f462efd6b822042ea153efe06306050f264931a1) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve model memory management and loading reliability.

  - Keep loaded models' GPU memory resident through idle gaps on Macs, avoiding the delay of wiring it back into memory when the next request arrives.
  - Fix large model loads being rejected because of brief memory pressure caused by the load itself. Memory protection now responds to sustained thrashing or swapping.
  - Refuse to load a model assessed as not fitting before unloading the current model, and disable its Load action in the desktop.
  - Fix NVIDIA GPU capacity being underestimated on Linux when other programs hold GPU memory at startup, so model recommendations and fit assessments use the device's usable capacity.

- [`539c333`](https://github.com/magnitudedev/magnitude/commit/539c3333864bbd19e1db9030821802eece049e46) Thanks [@anerli](https://github.com/anerli)! - Add Qwen3.8 Flash Next in Q2, Q4, Q6 and Q8, with its shared MTP drafting head for faster generation. Its large n-gram tables stream from storage instead of being held whole in memory. Also add a smaller Q2 variant of Qwen3.6 35B A3B, with DFlash speculative decoding.

- [`33907ee`](https://github.com/magnitudedev/magnitude/commit/33907ee513b7291c1227ebdfdbefbd80b187e353) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Run Magnitude as a server. `magnitude server setup` makes it a background service that starts at boot, keeps running after you log out, restarts if it crashes, updates itself, and serves browsers and agents on other computers. `magnitude server remove` stops it and keeps your models and settings.

  - Linux: a systemd service running as a dedicated `magnitude` system account, with its data in `/var/lib/magnitude`. On Fedora and other firewalld systems, setup opens port 10100 for you.
  - macOS: a background service that runs as you, starts before anyone logs in, and keeps using your models and settings in `~/.magnitude`.
  - Windows: the remote server guide shows how to run `magnitude serve` as a Windows service with NSSM.
  - Install from a terminal: `curl -fsSL https://magnitude.dev/install.sh | sh` on macOS and Linux, or `irm https://magnitude.dev/install.ps1 | iex` in Windows PowerShell. On Linux the installer asks once, up front, whether to run Magnitude as a server (default no, skipped automatically after 60 seconds or when there's no terminal), then installs without further questions. It doesn't ask for a password when your account already has password-free sudo, refreshes the package lists so it works on fresh Ubuntu and Debian cloud images, waits for another package manager to finish instead of failing, refuses unsupported systems before downloading anything, and says which version it installed or upgraded from.
  - Servers update themselves, including on Ubuntu 25.10 and later, where sudo is sudo-rs: a downloaded update installs when Magnitude is idle, never in the middle of a request, and the server comes back on the new version on its own. If an update fails to install, the server keeps running the current version and won't keep retrying it; a newer release installs normally, and `magnitude update check` retries on demand. If a new version installs but fails to start, the server reports it, won't install that version again on its own, and keeps checking so a fixed release reaches it.
  - Updates never install at startup any more on any platform: Magnitude always starts right away, and tells you when an update is ready (Restart in the desktop app, or `magnitude update install`).
  - On Linux desktops, installing an update with Restart no longer asks for your password.
  - When Magnitude runs as a server, `magnitude serve` and `magnitude status` show how to reach it: the address on this computer, the addresses other devices can use, and the address for apps and agents. The network access key is shown once during setup and never in logs or status. If network access is turned on in `config.json` without a key, Magnitude creates one.
  - `magnitude server setup` refuses to start if another account's Magnitude is already using port 10100, and changes nothing. If the service can't start, setup and `magnitude status` show why, including when it keeps restarting. On Ubuntu with ufw active, setup prints the command that opens the port.
  - Reinstalling the package keeps a server able to update itself, and purging the Debian or Ubuntu package removes the server's setup.
  - If you open the desktop app while the server is running, it explains that the two can't run together and lets you keep the server (and open it in your browser) or stop it and use the app, without a password on Linux.
  - `magnitude connections connect <agent>` sets up the agent for the person running the command, so connecting an agent on a server configures your own account rather than the service's.
  - `magnitude serve` on Windows keeps running when another user logs off the machine.
  - Fixes: update reports now say which version a computer updated from, and successful updates installed from the terminal are reported; installing on a Mac no longer fails when your shell profile can't be edited; a failed reinstall no longer leaves the server stopped.

- [#176](https://github.com/magnitudedev/magnitude/pull/176) [`c57fcea`](https://github.com/magnitudedev/magnitude/commit/c57fceadfd01a3580fa3c2d29b56a30b2c567f37) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve grammar preparation for structured output and parallel tool calls. Large repetition bounds and shared rules no longer unnecessarily inflate certification and flattening work, and loop handling accounts for overlapping text. Fix JSON-schema additional-property keys to use valid JSON string grammar.

- [#176](https://github.com/magnitudedev/magnitude/pull/176) [`c57fcea`](https://github.com/magnitudedev/magnitude/commit/c57fceadfd01a3580fa3c2d29b56a30b2c567f37) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Use Magnitude from a web browser. The Magnitude service now serves the full app at `http://<computer>:10100`, the same interface as the desktop app: Discover, Catalog, My Models, Connections, Usage, Status and Settings.
  - Open the app from another device on your network. Turn on Network access in Settings, then sign in from the other device's browser with the network access key. You stay signed in across restarts and updates until you sign out or the key changes, and the app warns you before changes that would disconnect your browser (turning off network access, a new key, a different address, or a restart).
  - Run Magnitude on a headless machine with `magnitude serve` and manage it entirely from your browser: download and load models, watch usage, connect agents and change settings without the desktop app.
  - Settings that belong to the machine running Magnitude now work from every app and browser: agent connections, the model storage folder (with a folder picker inside the app that refuses folders the service can't write to), network access and machine details.
  - Updates, launch at login, restart and quit can be controlled from any connected app or browser, not only the desktop window. Controls that a headless server can't offer are hidden there.
  - If the browser loses the service, it shows "Can't reach Magnitude" and keeps retrying, so it reconnects on its own when the service comes back, however long it was gone.
  - The app works in narrow windows and on phones: below tablet width it switches to a top bar and a navigation drawer, and every page reflows to fit.
  - Removed the old unused agent web app.

## 0.2.8

### Patch Changes

- [#182](https://github.com/magnitudedev/magnitude/pull/182) [`cee4780`](https://github.com/magnitudedev/magnitude/commit/cee47802fadac4632e7d27b453650d84644777f2) Thanks [@Fazmin](https://github.com/Fazmin)! - Stop decoding a zstd Codex request once it passes the 128 MB routing limit, so a few kilobytes of compressed input can no longer expand to gigabytes of memory before being rejected.

- [`16021a5`](https://github.com/magnitudedev/magnitude/commit/16021a53aecb0efa39eed257a61b8aad0830e7bd) Thanks [@anerli](https://github.com/anerli)! - - Gemma 4 models are now paired with their assistant models in the catalog, so they use them as a draft head for faster generation.

  - Embedding tables are streamed instead of held whole in memory, so large models use less memory (Qwen3.8 27B about 600 MB less).
  - Faster Gemma decoding after the first-load optimization, and the first load stays within its time budget, so it no longer runs partly unoptimized after an upgrade.

- [`157ab94`](https://github.com/magnitudedev/magnitude/commit/157ab941334644745dc91a006470768e04a07197) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix Qwen 3.5, 3.6 and 3.8 models failing with "sampling distribution is nonfinite" on M1 Max and M1 Ultra Macs.
  - Fix 8 GB NVIDIA and AMD GPUs unloading the model when several requests run together after a long prompt. Long prompts also go much further on these GPUs (MiniCPM5 2B now handles about 78K tokens instead of failing near 26K).
  - Model recommendations and "Fits" labels on NVIDIA and AMD GPUs now match what actually loads, because memory the GPU driver keeps for itself is no longer counted as available.
  - Fix requests occasionally failing with "target rows differ" when several run at once.
  - Fix every model load crashing on AMD GPUs on Windows.
  - Fix long prompts hanging on 8 GB AMD GPUs.
  - Computers whose integrated GPU doesn't meet Magnitude's requirements, such as Intel UHD 770, now run models on the CPU instead of failing to load.

## 0.2.7

### Patch Changes

- [`3fe2c30`](https://github.com/magnitudedev/magnitude/commit/3fe2c30b6c8daa58211947df822fd67c2424fb94) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Magnitude is available for Arch Linux, Omarchy, and other Arch-based distributions (x64) as a pacman package. Install it with `sudo pacman -U ./magnitude-desktop.pkg.tar.zst` or the install script, and in-app updates install through pacman. As with the Debian and RPM packages, pacman refuses to upgrade or remove Magnitude while it is running.

- [`c74b8b0`](https://github.com/magnitudedev/magnitude/commit/c74b8b00b1971f910d8e5a73ae9719516363bb01) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix OpenClaw requests hanging: its `automations` tool kept the server busy without answering and could push the loaded model out of memory. These requests now answer in seconds.

  - Fix Claude Code and Oh My Pi requests failing with "Too many items" on MiniCPM5 and LFM2.5, and Oh My Pi failing on Qwen3.5 with reasoning off.
  - A response cut off by its output limit in the middle of a tool call now ends as an ordinary length stop (`length`, `max_tokens`, or `incomplete`) instead of failing with an error.
  - Fix connecting Codex from the Magnitude app on Windows, which always failed.

- [`b2f79f0`](https://github.com/magnitudedev/magnitude/commit/b2f79f00f4aa8d4ca6ad97f37a8c457ddba4e8a9) Thanks [@anerli](https://github.com/anerli)! - - Faster local inference across the board: decoding is up to about 3× faster with several requests at once, and prompt processing up to 4.5× faster (Gemma 4 E2B on Apple Silicon), on Apple Silicon and NVIDIA GPUs.

  - The one-time optimization after a download now runs in its own process within a fixed time budget, and loading a model never tunes again afterwards. A model also starts optimizing much sooner on first load (Qwen 3.8 27B: 1.9 s instead of 12.6 s).
  - Gemma 4 models use their assistant model as a draft head for faster generation.
  - Qwen3.5 4B and 9B now use their DFlash drafters for speculative decoding, so they generate considerably faster.
  - Faster prefill and decode on Apple Silicon Macs (M1 through M4): weights use a new tiled layout, prompt processing packs tokens, and attention runs on the matrix and scalar units together. The one-time optimization now plans its time across every kernel instead of searching them in order.
  - Faster time to the first token for models with a built-in drafting head: each prompt chunk is no longer computed twice.
  - Follow-up turns in a conversation reuse the previous turn's prompt even when the template renders past turns differently, so later turns start sooner.

- [`44e9fd5`](https://github.com/magnitudedev/magnitude/commit/44e9fd5d1e2fe5f5cd00c5ed5be0e0780231ec8d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix a request without a `seed` repeating the same sample on every retry, which made some requests (such as Gemma 4 E2B over the Responses API with reasoning off) return an empty answer every time. Each request now samples with a fresh seed unless it names one, and the Responses and Anthropic APIs accept `seed` like Chat Completions.

- [`7d62661`](https://github.com/magnitudedev/magnitude/commit/7d626619f4bed1da6611028e0f27acc1e9a6f071) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix long agent sessions on Macs running the GPU out of memory, which unloaded the model mid-session. Memory used for earlier turns is now released before the GPU fills.

  - Fix NVIDIA GPUs crashing with an illegal memory access when several requests run together after a long prompt.
  - Fix large images and long prompts resetting AMD GPUs on Linux and unloading the model: GPU work is now split so no single piece runs past the driver's time limit.
  - On computers without a supported GPU, replies now stream as they are written instead of arriving all at once, stopping or abandoning a request stops it promptly instead of holding up the next one, and generation is faster on Intel and other x86 processors.
  - Fix the one-time optimization never running on Windows, which left every model on slower untuned kernels.
  - Fix Qwen3.5 4B and 9B never finishing their one-time optimization on Macs, which re-ran it on every load.
  - Fix the optimization failing on GPUs with 8 GB of memory, and on computers without a supported GPU when optimization runs again.
  - Restarting Magnitude or the computer no longer repeats the optimization on the next load.
  - The first use of a model on AMD GPUs on Linux is much faster: the optimization now prepares every kernel instead of leaving them to the first load.
  - Fix image requests failing with "insufficient memory" after a long session on AMD GPUs on Linux.
  - Fix Magnitude closing at launch when it is opened while a previous instance is still quitting, or while it takes over from `magnitude serve`.
  - `magnitude models load` no longer reports a transport error when a model takes longer than five minutes to load.
  - When the inference engine stops unexpectedly, its exit code and log now appear in Magnitude's logs.

- [`a54897b`](https://github.com/magnitudedev/magnitude/commit/a54897b2993dab95352737532531efa2468e820b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix large images failing in vision models. An image that needed more rows than the engine's per-launch limit failed; images now encode up to 4,096 cells, and larger images are resized to fit.

- [`d066f74`](https://github.com/magnitudedev/magnitude/commit/d066f740578212b106d8316c75fcf25259256a5b) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix agent checkpoints and undo failing on Linux systems whose default file permissions are group-writable, such as Ubuntu.

  - Purging the Debian package removes Magnitude's installation state, and the login item no longer points at a removed application.
  - If an unfinished package change keeps Magnitude from starting on Linux, opening it from the application menu now shows a notice with repair steps instead of doing nothing.
  - `pacman -Qkk` reports no permission mismatch for the Arch package.
  - `nohup magnitude serve &` keeps running after you log out of an SSH session.

- [`7f65eb3`](https://github.com/magnitudedev/magnitude/commit/7f65eb322422a4679c6455b4c442ba969f2c3844) Thanks [@anerli](https://github.com/anerli)! - - macOS loads a model that fits beside wired and compressed memory instead of refusing it, including right after a download.

  - Qwen 3.8 27B loads on NVIDIA GPUs, and Gemma 4 E2B and E4B no longer hit an illegal memory access on NVIDIA GPUs.
  - The one-time optimization is more reliable: it no longer settles on slow defaults for large contexts (Gemma 4 12B at a 65,536-token context decoded at 4.8 tok/s), tunes sliding-window layers at the history they keep, and finishes in bounded time on first load.
  - Muse Glimmer can turn reasoning off.

- [`9452ff4`](https://github.com/magnitudedev/magnitude/commit/9452ff4e59517ea197597521c8fa53545b2e7626) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - A download that stops receiving data now reports that it can't reach the model source and offers Retry, which resumes from where it stopped, instead of freezing.

  - Clicking Download right after cancelling a download now starts it again instead of doing nothing.
  - An expired or revoked `HF_TOKEN` no longer blocks downloads of public models.
  - Removing a model on Windows now deletes its files and frees the disk space.
  - Fix retrying a model download with a draft model after a network outage, which could fail again.

- [`4dba3cd`](https://github.com/magnitudedev/magnitude/commit/4dba3cd7d018660673d6b7edb303fee981bbc187) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix a stray horizontal scrollbar on Windows and Linux in windows narrower than about 1,380 pixels. Page content now fits beside the vertical scrollbar instead of extending under it.

- [`541ccf1`](https://github.com/magnitudedev/magnitude/commit/541ccf13192dab55472e1a03bb8a9a80a9d20cda) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Magnitude writes logs again: `service.log`, `inference.log` and `desktop.log` in `~/.magnitude/logs` record the service, the inference engine and the app, including crashes and restarts. Each file is size-capped. Attach them when reporting a problem.

## 0.2.6

### Patch Changes

- [`02568d6`](https://github.com/magnitudedev/magnitude/commit/02568d6dd2ec52edd8b521e49d8571301f87a5ab) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix Codex failing to send tool results back to a local model. Reasoning items that a client replays with `content` or `summary` set to null are now accepted as empty.

- [`835a476`](https://github.com/magnitudedev/magnitude/commit/835a4761bca9b2bbc619e11c14586c49d3e1bbdc) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix an OpenCode session being rejected with "assistant content is required unless tool_calls are present" after a step that failed before producing any output. An empty assistant turn in the history is now skipped, in both the Chat Completions and Anthropic APIs.

- [`2a481f7`](https://github.com/magnitudedev/magnitude/commit/2a481f7c5d3c78e8e16ddf4f551ba0c13ba9c16f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix a headless `magnitude serve` that failed to start crashing with EBADF instead of reporting the error that stopped it.

- [`76d35d7`](https://github.com/magnitudedev/magnitude/commit/76d35d737355f0f5dc3aad3c36ec7ecf5611cfa2) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix long requests to a local model failing with a 502 after about five minutes. A non-streaming generation or a long prompt sends nothing until it finishes, and the connection to the engine no longer times out while it waits.

- [`d5bf92d`](https://github.com/magnitudedev/magnitude/commit/d5bf92d087805b6d78cebe8a918fcece824fd20d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix models failing on M1 and M2 Macs during long prompts with "device lost: … Impacting Interactivity", after which the model stayed unloaded. The engine now relaxes the macOS GPU watchdog at start (as llama.cpp does), so prompts of 35k and 69k tokens on Gemma 4 26B complete instead of failing at about 20k.

- [`01a1728`](https://github.com/magnitudedev/magnitude/commit/01a17287bd4dfb15b61e0861a8f17a6db12eadcf) Thanks [@anerli](https://github.com/anerli)! - - Speed up prompt processing on M5 and later Macs by about 50%: Qwen3.5-4B at a 64K context now processes prompts at about 970 tok/s (previously 652). Attention over the prompt reads keys and values directly through the GPU's tensor operations instead of staging them, and kernel tuning no longer keeps a slower default whose own timing was unstable.

  - Speed up prompt processing on every Mac by decoding each block of weights once for up to 512 rows instead of once per 64: matrix multiplies run 7–11% faster on an M4 Pro and 17–25% faster on an M1, with identical output. Qwen3.5-4B at a 64K context processes prompts at 534 tok/s on an M4 Pro (previously 513).

- [#166](https://github.com/magnitudedev/magnitude/pull/166) [`c738ead`](https://github.com/magnitudedev/magnitude/commit/c738ead74d6176861311ac43567eb36d8023d8c7) Thanks [@aaronjensen](https://github.com/aaronjensen)! - - Fix models failing to load on some Macs (for example Qwen 3.6 on an M5 Max) with a Metal shader compilation error such as "no template named 'extents' in namespace 'metal'". Metal kernels are now compiled with the same language version the device was probed with, so kernels that use tensor operations build wherever the probe found them available.

- [`44af293`](https://github.com/magnitudedev/magnitude/commit/44af293bd9968ba0e428437bd5bdc6f5274218a4) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix Oh My Pi and OpenClaw failing on Qwen models when their tools take free-form JSON among optional properties. Where a model's grammar for parallel tool calls cannot be compiled efficiently but its grammar for a single call can, the request now allows one tool call per turn.

- [`048a92d`](https://github.com/magnitudedev/magnitude/commit/048a92de8c5fc971250207cb5dea7890a8b39ccf) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix the Windows engine aborting when a chat template or tool call produced invalid JSON. The template library is now built with C++ exception handling on MSVC, so JSON errors are reported instead of crashing the engine.

## 0.2.5

### Patch Changes

- [`32e095e`](https://github.com/magnitudedev/magnitude/commit/32e095e6561b2e58daaaf1438604a21d36ee827f) Thanks [@anerli](https://github.com/anerli)! - - Speed up generation for mixture-of-experts models with multi-token prediction by drafting three tokens ahead instead of one: Qwen3.6-35B-A3B now generates 106–138 tok/s on a GB10 (previously 97–105) and 109–138 tok/s on an M4 Pro (previously 103–111).

  - Speed up generation at a 16K context by about 8% on Macs (67.0 → 72.4 tok/s) and 11% on NVIDIA GPUs (66.3 → 73.4 tok/s), with the same output, by choosing each token while reading less of the output layer and doing more of each step in fewer GPU launches.
  - Speed up multi-token prediction on NVIDIA GPUs by loading each expert's weights once per step when several drafted tokens choose it, cutting verification time by up to 11%.

- [`32e095e`](https://github.com/magnitudedev/magnitude/commit/32e095e6561b2e58daaaf1438604a21d36ee827f) Thanks [@anerli](https://github.com/anerli)! - - Speed up prompt processing on M5 and later Macs about 2x by running matrix multiplies and attention on the GPU's tensor operations: Qwen3.5-4B at a 64K context now processes prompts at 649 tok/s (previously 308), cutting time to first token from 213 to 101 seconds, with identical output. Other Macs are unchanged.

- [`7aea836`](https://github.com/magnitudedev/magnitude/commit/7aea83653a5acf2035d6d3229efd5700ff684e8d) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix models failing to load on M1 and M2 Macs with "requests N threads per threadgroup; the pipeline allows M". Metal kernels are now built to accept the thread count they launch with, which fixes Qwen3.8 27B on M1 Max and similar errors in other kernels.

  - Fix models with 16 or more query heads per key (Gemma 4 12B, Muse Glimmer 30B, Nemotron 3.5 Lightning, Qwen3.5 122B, Nemotron 3 Super) failing on M1 and M2 Macs. Prefill attention now splits a key's query heads into groups, so it fits every Mac's thread limit, with no change in speed or output elsewhere.

- [`cffe46e`](https://github.com/magnitudedev/magnitude/commit/cffe46e77af5f45ce99565f096d545443dbbd3d0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix removing a model that is running or loading failing with a misleading error. Removing it now stops the model first, and the confirmation says so.

- [`a3e5422`](https://github.com/magnitudedev/magnitude/commit/a3e542241b075567894881290aad2a5ed2f94aaf) Thanks [@anerli](https://github.com/anerli)! - - Fix models with DFlash2 speculative decoding (Qwen3.8 27B) and Nemotron models failing to load on Vulkan GPUs with a shader compilation error. Every GPU kernel is now compiled for Vulkan, CUDA and Metal before each release, including every kernel each catalog model loads.

## 0.2.4

### Patch Changes

- [`f0498ce`](https://github.com/magnitudedev/magnitude/commit/f0498ce285e4e97815ba16dd74044ce5efebb63a) Thanks [@anerli](https://github.com/anerli)! - - Keep first-load kernel tuning within its minute for large models too, such as Gemma 4 26B: preparing each kernel's test data now counts against the same time, is done once instead of twice, and is skipped for kernels whose share of the minute cannot cover it, which keep their default configuration.

- [`e38af0e`](https://github.com/magnitudedev/magnitude/commit/e38af0e9a232293dca12c5bad3a91b96e58ca12e) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix models failing to load on M1 and M2 Macs when a kernel's default configuration needs more threads than the chip allows for it. Tuning now starts from the nearest configuration that runs.

- [`cef7f3b`](https://github.com/magnitudedev/magnitude/commit/cef7f3bb9c2dd06d96aeb59dde8039b6f83386a5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix requests that fail partway through, for example when memory runs short during a long conversation, returning an empty reply that looked like success. They now return a 503 with `Retry-After` and a message agent harnesses recognize, so Pi, OpenCode, Claude Code and others retry them automatically.

  - Log memory pressure and request failures from the inference engine, which previously failed silently.

- [`4713d97`](https://github.com/magnitudedev/magnitude/commit/4713d97b4b913a3ed2194f53826ae01658600839) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix `magnitude serve` failing to start on a Mac reached over SSH with nobody logged in at the console.

- [`7eabf99`](https://github.com/magnitudedev/magnitude/commit/7eabf993ebbd96a4ab2c067d2c7f2e7d3e4ff8f8) Thanks [@anerli](https://github.com/anerli)! - - Reduce the memory a model needs beyond its weights, so larger models and longer contexts fit: Qwen3.5-4B's working memory fell from 3.7 GB to 120 MB, and the memory reserved to run it from 10.0 GB to 5.9 GB, at the same speed. Image-processing memory is now claimed on the first image and released when idle.

- [`7eabf99`](https://github.com/magnitudedev/magnitude/commit/7eabf993ebbd96a4ab2c067d2c7f2e7d3e4ff8f8) Thanks [@anerli](https://github.com/anerli)! - - Fix the first load of a model taking 20–50 minutes and appearing to hang on CPU-only machines. Kernel tuning now takes at most about a minute on any device, instead of a fixed number of configurations whose time grew with the device's slowness, and its progress reports that minute. On an M4 Max, a first load of Qwen3.5-4B now tunes in about 50 seconds (previously 149 on the GPU and 279 on the CPU) with the same speed afterwards.
  - Speed up CPU inference on x86 for models with Q6_K weights by converting their half-precision scales without a slow processor path.

## 0.2.3

### Patch Changes

- [`5b1aba8`](https://github.com/magnitudedev/magnitude/commit/5b1aba81185ac8b07ba363ba2a11427c3447d62a) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Fix the Windows installer failing on Windows 10 with "An interrupted installation could not be recovered (code 4395)". Setup now installs normally and publishes the `magnitude` command to PATH, which also failed on Windows 10 once installation got past that error.

## 0.2.2

### Patch Changes

- [`1588451`](https://github.com/magnitudedev/magnitude/commit/1588451a88f979a70c1f6385599d50de029064f7) Thanks [@anerli](https://github.com/anerli)! - - Fix the app getting stuck on "Assessing models" on some hardware: model speed is now estimated from the device's memory bandwidth instead of running kernels on the GPU, which could hang or fail.

- [`3940408`](https://github.com/magnitudedev/magnitude/commit/394040878bd6cf10bf5a9addd9a3791d8eb2ef9f) Thanks [@anerli](https://github.com/anerli)! - - Fix Codex hanging after its first tool call over the Responses WebSocket: follow-up requests now continue from the previous response's output, and request errors end the request instead of leaving it waiting.
  - Fix requests that repeat the same image, in one message or across turns, failing with a 400. A repeated image is now encoded once.
  - Fix tool call IDs repeating across turns (every turn's first call was `call_0`), which made Claude Code drop tool calls and loop.
  - Fix Anthropic token usage counting cached tokens twice in responses and reporting none when streaming, and `count_tokens` requiring `max_tokens`.
  - Fix large system prompts being re-read in full when only the last message changes: later requests now resume from the cached prompt.
  - Fix tools with free-form object parameters failing on Gemma 4 with "Too many items" (breaking Claude Code and Oh My Pi), Cline failing mid-task with "Output parser would retract a published tool call", and forced tool calls (`tool_choice` "required", "any" or a named tool) repeating until the token limit.

## 0.2.1

### Patch Changes

- [`0476b71`](https://github.com/magnitudedev/magnitude/commit/0476b71a0fb772245328529312a3392d77b630aa) Thanks [@anerli](https://github.com/anerli)! - - Fix the local model hanging forever when a request arrived while another was generating, as with Qwen3.6 35B-A3B: every later request waited without a response while the model still reported Ready, and the engine held a CPU core at 100%. Admission no longer waits on the running generation, and the engine can no longer wait on work only it could release.
  - Fix speculative-decoding models failing mid-request with "only a blocked last page is relocated" during long prompts.

## 0.2.0

### Minor Changes

- [`f0cd67e`](https://github.com/magnitudedev/magnitude/commit/f0cd67ed900fe76022273081490be0939908df70) Thanks [@anerli](https://github.com/anerli)! - Replace the llama.cpp-based inference engine with Magnitude's own engine which automatically optimizes itself for any hardware and has efficient kernels for several open-weight model families.

### Patch Changes

- [`9b929cf`](https://github.com/magnitudedev/magnitude/commit/9b929cfef434742e0f43043dfbf212f7801d5ba5) Thanks [@anerli](https://github.com/anerli)! - - Fix models that load and run, such as Gemma 4 26B-A4B and Qwen3.6 35B-A3B on Apple Silicon, being reported as unable to run on this computer.

  - A model is reported as unsupported only when Magnitude cannot actually run it. A gap in the device's speed measurements now shows "Speed estimate unavailable" instead of hiding the model.

- [`482e6ab`](https://github.com/magnitudedev/magnitude/commit/482e6abbb94f4081c19e223fef09263ac559df14) Thanks [@anerli](https://github.com/anerli)! - - Make DFlash, DSpark, and DFlash2 speculative decoding faster than plain decoding on Apple Silicon (Qwen3.6-35B-A3B at 65k tokens: 10.7% faster, previously 7% slower) and faster on NVIDIA (38.8% over plain, previously 28.7%), with better draft acceptance at long context.

  - Fix speculative drafts whose layers are all sliding-window (such as Muse-Glimmer's DFlash) failing to load.
  - Reduce the time to first token added by speculative decoding from about 2.6% to 0.6% of prompt processing on NVIDIA and from about 1.5% to 0.7% on Apple Silicon.
  - Speed up long-context decoding and speculative verification by reading each attention head group's history once, on Apple Silicon, NVIDIA, and Vulkan GPUs.
  - Speed up mixture-of-experts decoding on Apple Silicon and prompt processing on NVIDIA.

- [`07c39a1`](https://github.com/magnitudedev/magnitude/commit/07c39a14870d8691d7762a3601b913b140ba3319) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Add `magnitude serve` to run inference without a desktop window on macOS, Windows, and Linux. Opening Desktop takes over from the foreground server and reports why it stopped.

  - Replace the `magnitude service` commands with `magnitude serve` and `magnitude status`. Model, catalog, hardware, and connection commands require an existing Desktop or server instead of starting one automatically. Startup errors identify which application must be stopped.
  - Share application updates between Desktop and the CLI. A running server can prepare updates without being interrupted; prepared updates install at the next startup. The `magnitude update` commands support checking, downloading, inspecting, installing, and discarding updates while Desktop is closed. Failed installations require an explicit retry.
  - Fix Windows update preparation when the update folder has inherited permissions, and improve update recovery and command continuation. Existing affected releases still require a manual installer to receive the fix.
  - Add shell and PowerShell installation scripts for the complete application, including its CLI.
  - Improve `magnitude app open` during Desktop takeover. On Windows, clicking the tray icon opens Desktop, and sharper tray icons adapt to the system's light or dark theme.
  - Add a remote server guide and update network access, CLI, and installation documentation.

- [`f29bcb2`](https://github.com/magnitudedev/magnitude/commit/f29bcb218cc60d6cf01c930a54cd6e735ba4ba7f) Thanks [@anerli](https://github.com/anerli)! - - Fix long prompts failing partway through with "target graph class ... was not sealed" and the model server going down, as with Qwen3.8-27B on a 64k-token prompt on Apple Silicon. Attention history now stays within the bound its kernels were prepared for on every model, however requests interleave, fork or are reclaimed.

- [#125](https://github.com/magnitudedev/magnitude/pull/125) [`fd37123`](https://github.com/magnitudedev/magnitude/commit/fd37123a374ee4931a0f2bb28e6b3cb091a6d601) Thanks [@Nitish-1303](https://github.com/Nitish-1303)! - Gate remote callers in the /rpc and inference route handlers instead of the middleware, so case, slash, and percent-encoded path variants can no longer skip the API key check.

## 0.2.0-alpha.2

### Patch Changes

- [`9b929cf`](https://github.com/magnitudedev/magnitude/commit/9b929cfef434742e0f43043dfbf212f7801d5ba5) Thanks [@anerli](https://github.com/anerli)! - - Fix models that load and run, such as Gemma 4 26B-A4B and Qwen3.6 35B-A3B on Apple Silicon, being reported as unable to run on this computer.

  - A model is reported as unsupported only when Magnitude cannot actually run it. A gap in the device's speed measurements now shows "Speed estimate unavailable" instead of hiding the model.

- [`f29bcb2`](https://github.com/magnitudedev/magnitude/commit/f29bcb218cc60d6cf01c930a54cd6e735ba4ba7f) Thanks [@anerli](https://github.com/anerli)! - - Fix long prompts failing partway through with "target graph class ... was not sealed" and the model server going down, as with Qwen3.8-27B on a 64k-token prompt on Apple Silicon. Attention history now stays within the bound its kernels were prepared for on every model, however requests interleave, fork or are reclaimed.

## 0.2.0-alpha.1

### Patch Changes

- [`482e6ab`](https://github.com/magnitudedev/magnitude/commit/482e6abbb94f4081c19e223fef09263ac559df14) Thanks [@anerli](https://github.com/anerli)! - - Make DFlash, DSpark, and DFlash2 speculative decoding faster than plain decoding on Apple Silicon (Qwen3.6-35B-A3B at 65k tokens: 10.7% faster, previously 7% slower) and faster on NVIDIA (38.8% over plain, previously 28.7%), with better draft acceptance at long context.
  - Fix speculative drafts whose layers are all sliding-window (such as Muse-Glimmer's DFlash) failing to load.
  - Reduce the time to first token added by speculative decoding from about 2.6% to 0.6% of prompt processing on NVIDIA and from about 1.5% to 0.7% on Apple Silicon.
  - Speed up long-context decoding and speculative verification by reading each attention head group's history once, on Apple Silicon, NVIDIA, and Vulkan GPUs.
  - Speed up mixture-of-experts decoding on Apple Silicon and prompt processing on NVIDIA.

## 0.2.0-alpha.0

### Minor Changes

- [`f0cd67e`](https://github.com/magnitudedev/magnitude/commit/f0cd67ed900fe76022273081490be0939908df70) Thanks [@anerli](https://github.com/anerli)! - Replace the llama.cpp-based inference engine with Magnitude's own engine which automatically optimizes itself for any hardware and has efficient kernels for several open-weight model families.

### Patch Changes

- [`07c39a1`](https://github.com/magnitudedev/magnitude/commit/07c39a14870d8691d7762a3601b913b140ba3319) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - - Add `magnitude serve` to run inference without a desktop window on macOS, Windows, and Linux. Opening Desktop takes over from the foreground server and reports why it stopped.

  - Replace the `magnitude service` commands with `magnitude serve` and `magnitude status`. Model, catalog, hardware, and connection commands require an existing Desktop or server instead of starting one automatically. Startup errors identify which application must be stopped.
  - Share application updates between Desktop and the CLI. A running server can prepare updates without being interrupted; prepared updates install at the next startup. The `magnitude update` commands support checking, downloading, inspecting, installing, and discarding updates while Desktop is closed. Failed installations require an explicit retry.
  - Fix Windows update preparation when the update folder has inherited permissions, and improve update recovery and command continuation. Existing affected releases still require a manual installer to receive the fix.
  - Add shell and PowerShell installation scripts for the complete application, including its CLI.
  - Improve `magnitude app open` during Desktop takeover. On Windows, clicking the tray icon opens Desktop, and sharper tray icons adapt to the system's light or dark theme.
  - Add a remote server guide and update network access, CLI, and installation documentation.

- [`fd37123`](https://github.com/magnitudedev/magnitude/commit/fd37123a374ee4931a0f2bb28e6b3cb091a6d601) - Gate remote callers in the /rpc and inference route handlers instead of the middleware, so case, slash, and percent-encoded path variants can no longer skip the API key check.

## 0.1.5

### Patch Changes

- [`d157b35`](https://github.com/magnitudedev/magnitude/commit/d157b35a79f41ebd3d8b0017d7f2ee0471173a62) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Clamp reported available system memory to physical capacity so model loading does not fail on macOS memory samples that briefly exceed installed RAM, stop an inherited `ELECTRON_RUN_AS_NODE` (for example from a VS Code terminal) from breaking desktop app launch, and size the macOS app icon to Apple's icon grid so it matches other Dock icons.

## 0.1.4

### Patch Changes

- [`6b56b68`](https://github.com/magnitudedev/magnitude/commit/6b56b68640051e65b4a1e28e053e3b11d74518b0) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add a configurable model storage folder, opt-in network access with a generated API key so other devices, containers, and WSL can use local inference, a redesigned Settings page, the real version in development builds, and tighter CORS and WebSocket origin checks on the local service.

## 0.1.3

### Patch Changes

- [#113](https://github.com/magnitudedev/magnitude/pull/113) [`8440631`](https://github.com/magnitudedev/magnitude/commit/84406317e6df9a62ad54e0e0dc117e7898ca034f) Thanks [@lepsistemas](https://github.com/lepsistemas)! - Handle native driver output preceding the backend eligibility JSON record.

## 0.1.2

### Patch Changes

- [`5bcb95b`](https://github.com/magnitudedev/magnitude/commit/5bcb95b2b6449ca5e74b3d28b6b22cb2a52549a3) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add model-specific copyable agent commands with compact model selectors, guide downloaded Discover recommendations to Connections, and improve dropdown and copy feedback.

## 0.1.1

### Patch Changes

- [`e216361`](https://github.com/magnitudedev/magnitude/commit/e216361bffd4b0d53459299b1caa7f61e571cdb5) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Smoothly upgrade previous standalone macOS and Linux installations while preserving downloaded models. Fix macOS window dragging and automatically register fresh installed macOS apps for launch at login while preserving later opt-outs. Simplify connection refresh controls and keep recommendation names on one line with quantization visible.

## 0.1.0

### Minor Changes

- [#105](https://github.com/magnitudedev/magnitude/pull/105) [`9d52ca8`](https://github.com/magnitudedev/magnitude/commit/9d52ca81d18fc98a26f81c7a8e7b40c064392ca6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Move local-model onboarding into the Magnitude desktop application. The bundled CLI is headless and no longer hosts interactive onboarding or the Magnitude harness. Desktop installation exposes the magnitude command without npm. Pi connections configure the external harness without installing the Magnitude Pi extension.

## 0.1.0-alpha.0

### Minor Changes

- [#105](https://github.com/magnitudedev/magnitude/pull/105) [`9d52ca8`](https://github.com/magnitudedev/magnitude/commit/9d52ca81d18fc98a26f81c7a8e7b40c064392ca6) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Move local-model onboarding into the Magnitude desktop application. The bundled CLI is headless and no longer hosts interactive onboarding or the Magnitude harness. Desktop installation exposes the magnitude command without npm. Pi connections configure the external harness without installing the Magnitude Pi extension.

## 0.0.15

### Patch Changes

- [`a5a5711`](https://github.com/magnitudedev/magnitude/commit/a5a5711a7d7c0deee96f3c476df4711bc1df409c) Thanks [@anerli](https://github.com/anerli)! - Add AssociatedBundleIdentifiers to launchd plist for macOS so login item shows correct icon and name

- [`d349ed8`](https://github.com/magnitudedev/magnitude/commit/d349ed8d06308f140393270eab7168fe793b38fd) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Show a desktop migration notice during installation and setup.

- [`1cbaafc`](https://github.com/magnitudedev/magnitude/commit/1cbaafc04ad38393c7c54b1ae4ea70dc5ab4c32f) Thanks [@anerli](https://github.com/anerli)! - Apple signing

## 0.0.15-alpha.1

### Patch Changes

- [`a5a5711`](https://github.com/magnitudedev/magnitude/commit/a5a5711a7d7c0deee96f3c476df4711bc1df409c) Thanks [@anerli](https://github.com/anerli)! - Add AssociatedBundleIdentifiers to launchd plist for macOS so login item shows correct icon and name

## 0.0.15-alpha.0

### Patch Changes

- [`1cbaafc`](https://github.com/magnitudedev/magnitude/commit/1cbaafc04ad38393c7c54b1ae4ea70dc5ab4c32f) Thanks [@anerli](https://github.com/anerli)! - Apple signing

## 0.0.14

### Patch Changes

- [`cfe32b7`](https://github.com/magnitudedev/magnitude/commit/cfe32b74c9cb03fc428e5a03abaee39899749c53) Thanks [@anerli](https://github.com/anerli)! - update pi plugin UI

## 0.0.13

### Patch Changes

- [`d7ad43d`](https://github.com/magnitudedev/magnitude/commit/d7ad43df99763a7460f0e0449ad9cab606ca6648) Thanks [@anerli](https://github.com/anerli)! - fix: use Standard instead of Background process type for macOS service to prevent throttling

## 0.0.12

### Patch Changes

- [`183f48c`](https://github.com/magnitudedev/magnitude/commit/183f48c9a7b146549ce24c9d52e1ea171376f176) Thanks [@anerli](https://github.com/anerli)! - Fix macOS service detection under non-C locales by making process-start identity formatting consistent with the background service.

- [`6b894d9`](https://github.com/magnitudedev/magnitude/commit/6b894d93c709b98e11470356ebb3030401fbdfdf) Thanks [@anerli](https://github.com/anerli)! - fix pi package pre tag parsing

- [`6fbb57f`](https://github.com/magnitudedev/magnitude/commit/6fbb57fed6c1c0e833a0109a24b3485773899f9d) Thanks [@anerli](https://github.com/anerli)! - simplify pi onboard logic

- [`d7a26c9`](https://github.com/magnitudedev/magnitude/commit/d7a26c9aa3a6fe72a950e727512f9ab11937e744) Thanks [@anerli](https://github.com/anerli)! - pi onboard

- [#71](https://github.com/magnitudedev/magnitude/pull/71) [`afe6288`](https://github.com/magnitudedev/magnitude/commit/afe6288841ace31b4a4f974003ce9e9f0430ae62) Thanks [@lloydgreenwald](https://github.com/lloydgreenwald)! - Set an explicit HTTP request-body limit so larger image requests are no longer rejected before reaching the handler.

- [`dc36e21`](https://github.com/magnitudedev/magnitude/commit/dc36e2191652ae8a8eea35bddf8ef6ad32f76aa7) Thanks [@anerli](https://github.com/anerli)! - fix: assume rpc revision version 0 when not included in health, also try start cli from sdk once if version mismatch

## 0.0.12-alpha.4

### Patch Changes

- [`6b894d9`](https://github.com/magnitudedev/magnitude/commit/6b894d93c709b98e11470356ebb3030401fbdfdf) Thanks [@anerli](https://github.com/anerli)! - fix pi package pre tag parsing

## 0.0.12-alpha.3

### Patch Changes

- [`6fbb57f`](https://github.com/magnitudedev/magnitude/commit/6fbb57fed6c1c0e833a0109a24b3485773899f9d) Thanks [@anerli](https://github.com/anerli)! - simplify pi onboard logic

## 0.0.12-alpha.2

### Patch Changes

- [`d7a26c9`](https://github.com/magnitudedev/magnitude/commit/d7a26c9aa3a6fe72a950e727512f9ab11937e744) Thanks [@anerli](https://github.com/anerli)! - pi onboard

## 0.0.12-alpha.1

### Patch Changes

- [`183f48c`](https://github.com/magnitudedev/magnitude/commit/183f48c9a7b146549ce24c9d52e1ea171376f176) Thanks [@anerli](https://github.com/anerli)! - Fix macOS service detection under non-C locales by making process-start identity formatting consistent with the background service.

- [`dc36e21`](https://github.com/magnitudedev/magnitude/commit/dc36e2191652ae8a8eea35bddf8ef6ad32f76aa7) Thanks [@anerli](https://github.com/anerli)! - fix: assume rpc revision version 0 when not included in health, also try start cli from sdk once if version mismatch

## 0.0.12-alpha.0

### Patch Changes

- [#71](https://github.com/magnitudedev/magnitude/pull/71) [`afe6288`](https://github.com/magnitudedev/magnitude/commit/afe6288841ace31b4a4f974003ce9e9f0430ae62) Thanks [@lloydgreenwald](https://github.com/lloydgreenwald)! - Set an explicit HTTP request-body limit so larger image requests are no longer rejected before reaching the handler.

## 0.0.11

### Patch Changes

- [`a18e40a`](https://github.com/magnitudedev/magnitude/commit/a18e40a26c75ae30e005ea6b2a87d70208bfcebf) Thanks [@anerli](https://github.com/anerli)! - More robust service health checks

- [`a18e40a`](https://github.com/magnitudedev/magnitude/commit/a18e40a26c75ae30e005ea6b2a87d70208bfcebf) Thanks [@anerli](https://github.com/anerli)! - Better inference errors for context length exceeded

- [`a18e40a`](https://github.com/magnitudedev/magnitude/commit/a18e40a26c75ae30e005ea6b2a87d70208bfcebf) Thanks [@anerli](https://github.com/anerli)! - Improve agent onboarding doc

## 0.0.10

### Patch Changes

- [`88a9987`](https://github.com/magnitudedev/magnitude/commit/88a9987267c58ed1633ffa58a896dd3c55dfb6e0) Thanks [@anerli](https://github.com/anerli)! - fix: template inspections failing after model download through CLI

- [`88a9987`](https://github.com/magnitudedev/magnitude/commit/88a9987267c58ed1633ffa58a896dd3c55dfb6e0) Thanks [@anerli](https://github.com/anerli)! - fix: CLI commands hanging after completion

## 0.0.9

### Patch Changes

- [`7f0ef1b`](https://github.com/magnitudedev/magnitude/commit/7f0ef1bcc83fc80e2b606b7f48aee85ed7316457) Thanks [@anerli](https://github.com/anerli)! - Load heavy CLI command runtimes only when their command is selected, reducing version and help startup overhead.

- [`7759adf`](https://github.com/magnitudedev/magnitude/commit/7759adf540c22141597bd4b7743db6fe310533c8) Thanks [@anerli](https://github.com/anerli)! - Better headless CLI interface

## 0.0.9-alpha.0

### Patch Changes

- [`7f0ef1b`](https://github.com/magnitudedev/magnitude/commit/7f0ef1bcc83fc80e2b606b7f48aee85ed7316457) Thanks [@anerli](https://github.com/anerli)! - Load heavy CLI command runtimes only when their command is selected, reducing version and help startup overhead.

## 0.0.8

### Patch Changes

- [`0c82137`](https://github.com/magnitudedev/magnitude/commit/0c82137eb9a4d5042a42accfb3235b0505e479fd) Thanks [@anerli](https://github.com/anerli)! - Add Qwen 3.8 Flash Next to catalog

- [`5e46594`](https://github.com/magnitudedev/magnitude/commit/5e4659408029d20ec056fad8c3967a37c553c2fb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve onboarding model selection, responsive layout, and mouse interactions

- [`a35372a`](https://github.com/magnitudedev/magnitude/commit/a35372aeadac5fd6e0ef1bd574116fe504dab3b8) Thanks [@anerli](https://github.com/anerli)! - DSpark support for LFM 2.5 models

- [`1af97f8`](https://github.com/magnitudedev/magnitude/commit/1af97f8df0110295bec46acdc652ed18cc1b05e3) Thanks [@anerli](https://github.com/anerli)! - move setup from --setup flag to setup subcommand

- [`2f4ce23`](https://github.com/magnitudedev/magnitude/commit/2f4ce23de9fc75a82b652ff60eb96f2fb2508585) Thanks [@anerli](https://github.com/anerli)! - Connect inference to other harnesses, direct CLI controls, more intuitive onboarding

## 0.0.8-alpha.3

### Patch Changes

- [`a35372a`](https://github.com/magnitudedev/magnitude/commit/a35372aeadac5fd6e0ef1bd574116fe504dab3b8) Thanks [@anerli](https://github.com/anerli)! - DSpark support for LFM 2.5 models

## 0.0.8-alpha.2

### Patch Changes

- [`1af97f8`](https://github.com/magnitudedev/magnitude/commit/1af97f8df0110295bec46acdc652ed18cc1b05e3) Thanks [@anerli](https://github.com/anerli)! - move setup from --setup flag to setup subcommand

## 0.0.8-alpha.1

### Patch Changes

- [`5e46594`](https://github.com/magnitudedev/magnitude/commit/5e4659408029d20ec056fad8c3967a37c553c2fb) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Improve onboarding model selection, responsive layout, and mouse interactions

## 0.0.8-alpha.0

### Patch Changes

- [`2f4ce23`](https://github.com/magnitudedev/magnitude/commit/2f4ce23de9fc75a82b652ff60eb96f2fb2508585) Thanks [@anerli](https://github.com/anerli)! - Connect inference to other harnesses, direct CLI controls, more intuitive onboarding

## 0.0.7

### Patch Changes

- [`413fbdf`](https://github.com/magnitudedev/magnitude/commit/413fbdfd1f73dfec53fe87e89626a3e6034faef3) Thanks [@anerli](https://github.com/anerli)! - auto-update system

- [`e8d8204`](https://github.com/magnitudedev/magnitude/commit/e8d82048aad277e37e7eb5739f68cfe095fbdf4c) Thanks [@anerli](https://github.com/anerli)! - fix: race condition in rpc finalization sometimes causing defect on auto-update

- [`3414375`](https://github.com/magnitudedev/magnitude/commit/3414375095513a1ac5a2bcef0ce543bcd00e0720) Thanks [@anerli](https://github.com/anerli)! - fix: daemon process coordination issues

- [`f6e1a09`](https://github.com/magnitudedev/magnitude/commit/f6e1a090dbc8a46daed20e8e2f6b008d73a92532) Thanks [@anerli](https://github.com/anerli)! - Update Qwen 3.8 27B to use Unsloth Dynamic V3.0 GGUFs

## 0.0.7-alpha.3

### Patch Changes

- [`3414375`](https://github.com/magnitudedev/magnitude/commit/3414375095513a1ac5a2bcef0ce543bcd00e0720) Thanks [@anerli](https://github.com/anerli)! - fix: daemon process coordination issues

## 0.0.7-alpha.2

### Patch Changes

- [`e8d8204`](https://github.com/magnitudedev/magnitude/commit/e8d82048aad277e37e7eb5739f68cfe095fbdf4c) Thanks [@anerli](https://github.com/anerli)! - fix: race condition in rpc finalization sometimes causing defect on auto-update

## 0.0.7-alpha.1

### Patch Changes

- [`f6e1a09`](https://github.com/magnitudedev/magnitude/commit/f6e1a090dbc8a46daed20e8e2f6b008d73a92532) Thanks [@anerli](https://github.com/anerli)! - Update Qwen 3.8 27B to use Unsloth Dynamic V3.0 GGUFs

## 0.0.7-alpha.0

### Patch Changes

- [`413fbdf`](https://github.com/magnitudedev/magnitude/commit/413fbdfd1f73dfec53fe87e89626a3e6034faef3) Thanks [@anerli](https://github.com/anerli)! - auto-update system

## 0.0.6

### Patch Changes

- [`f9eb747`](https://github.com/magnitudedev/magnitude/commit/f9eb747e260acc35cd5695f779c067911bc0f7e7) Thanks [@anerli](https://github.com/anerli)! - better onboarding view, better model catalog view

- [`f9eb747`](https://github.com/magnitudedev/magnitude/commit/f9eb747e260acc35cd5695f779c067911bc0f7e7) Thanks [@anerli](https://github.com/anerli)! - fix: support multimodal projectors properly and fix multimodal interactions with dflash/dspark

## 0.0.5

### Patch Changes

- [`e23e3f2`](https://github.com/magnitudedev/magnitude/commit/e23e3f2c5e42e86b348cb91b79cd30036721ed36) Thanks [@anerli](https://github.com/anerli)! - update drafters for deepseek v4 flash, nemotron lightning, muse glimmer

- [`d319b12`](https://github.com/magnitudedev/magnitude/commit/d319b1221b39f4f9e36521367721e75b9a11c840) Thanks [@anerli](https://github.com/anerli)! - add qwen 3.8 27b support

## 0.0.4

### Patch Changes

- [`228d2c3`](https://github.com/magnitudedev/magnitude/commit/228d2c33a9ed60e3fc4bc163d84b043baed1d252) Thanks [@anerli](https://github.com/anerli)! - feat: dflash and dspark support

- [`228d2c3`](https://github.com/magnitudedev/magnitude/commit/228d2c33a9ed60e3fc4bc163d84b043baed1d252) Thanks [@anerli](https://github.com/anerli)! - fix: simplify stored installations

## 0.0.3

### Patch Changes

- [`a3df81f`](https://github.com/magnitudedev/magnitude/commit/a3df81f0b4098572dc595abdb620b620b019e3fb) Thanks [@anerli](https://github.com/anerli)! - fix: preserve prompt cache on interrupt

- [`f368a70`](https://github.com/magnitudedev/magnitude/commit/f368a70dd879a185b85688a71e28294b83067600) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add support for Nvidia Nemotron 3.5 Lightning and NVFP4

- [#28](https://github.com/magnitudedev/magnitude/pull/28) [`f9d692c`](https://github.com/magnitudedev/magnitude/commit/f9d692c5c0d431002a6158cfa63461771348517e) Thanks [@fabianhug](https://github.com/fabianhug)! - Exit with WSL guidance instead of failing to download artifacts when the launcher runs on native Windows.

## 0.0.2

### Patch Changes

- [`5635b0a`](https://github.com/magnitudedev/magnitude/commit/5635b0a667fab490974e11aebfae768167e8da74) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - Add Muse Glimmer 30B to catalog, update llama.cpp version

## 0.0.1

### Patch Changes

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - rm advisor

- [`d5489f6`](https://github.com/magnitudedev/magnitude/commit/d5489f6ea193a3d8b30173e2f8b3a06104c470bc) Thanks [@anerli](https://github.com/anerli)! - feat: configurable custom chat completions endpoints

- [#19](https://github.com/magnitudedev/magnitude/pull/19) [`fcdd491`](https://github.com/magnitudedev/magnitude/commit/fcdd491ad6e813feb47601b084b4187645be123a) Thanks [@nicolasdmolina](https://github.com/nicolasdmolina)! - Fix first-run install failing with "ACN candidate … no longer available" when daemon startup phases (Resolving / PreparingBackend / Starting) hold a stable progress key longer than 30s

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fix tui defects

- [`fedb8dc`](https://github.com/magnitudedev/magnitude/commit/fedb8dc8b56315d8b799d4bd4f556ee16b6db935) Thanks [@anerli](https://github.com/anerli)! - fix: remove unnecessary acn coordination historical revision check

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - words

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - response format overhaul, grammar, provider, etc

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - advisor improvements

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - provider

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - pass NO_COLOR=1 for shell tool

- [`7a49f4a`](https://github.com/magnitudedev/magnitude/commit/7a49f4ae329713d9955aed3951eb6d1caf9cfdf2) Thanks [@anerli](https://github.com/anerli)! - download/load endpoint termination fixes

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - advisor

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - file picker

- [`d3b10cb`](https://github.com/magnitudedev/magnitude/commit/d3b10cb558907fbce6de26a60b257574d0a473fe) Thanks [@anerli](https://github.com/anerli)! - fix cuda resolution issues

- [`847d612`](https://github.com/magnitudedev/magnitude/commit/847d612bf97fd27e5598d0a3d93f06d50957fa1c) Thanks [@anerli](https://github.com/anerli)! - local

- [`c7d2298`](https://github.com/magnitudedev/magnitude/commit/c7d2298b503f7d8852572488746a6adbca43120f) Thanks [@anerli](https://github.com/anerli)! - improve icn lifecycle error specificity

- [`72dbf86`](https://github.com/magnitudedev/magnitude/commit/72dbf8693d76d0c2083704a2a4dcc187b1920b3a) Thanks [@anerli](https://github.com/anerli)! - daemon fixes

- [`262f85d`](https://github.com/magnitudedev/magnitude/commit/262f85d7a4b220732819ac861603bf862e1c1d43) Thanks [@anerli](https://github.com/anerli)! - fix inference workers missing native libs

- [`6401c9c`](https://github.com/magnitudedev/magnitude/commit/6401c9c0346a98e47cd8a3de31452bd6ac36ff3d) Thanks [@anerli](https://github.com/anerli)! - fix linux arm64 dynamic bindings

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fix: turn off baml logs env var on cli entry

- [`9151adc`](https://github.com/magnitudedev/magnitude/commit/9151adca5170626bebd76c213a3f7196c44cc174) Thanks [@nicolasdmolina](https://github.com/nicolasdmolina)! - fix: do not retire live Starting ACN on stable progress key

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - Switch Linux x64 binary to bun-linux-x64-baseline target to fix SIGILL crash on CPUs without BMI2 support

- [`90ffcb5`](https://github.com/magnitudedev/magnitude/commit/90ffcb5787ab67249b1b3e0741a3bf9c44fdd2e3) Thanks [@anerli](https://github.com/anerli)! - local

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - various improvements

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fixes

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - task system

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fix: auth refresh coordination with multiple sessions

- [`b0e72cc`](https://github.com/magnitudedev/magnitude/commit/b0e72cc96232d81967eeb969468a51de30ca643a) Thanks [@anerli](https://github.com/anerli)! - fix: build linux with ubuntu 22 to lower floor of required glibc support

- [`497c151`](https://github.com/magnitudedev/magnitude/commit/497c151272dc7ae5bb6892ed746b74a3bed3900b) Thanks [@anerli](https://github.com/anerli)! - fix: remove native openssl implicit dep

- [`311dcb6`](https://github.com/magnitudedev/magnitude/commit/311dcb68e1186b8f4df039c95717577ad7cbdbfb) Thanks [@anerli](https://github.com/anerli)! - fix inference worker timeout

- [`7ea43d0`](https://github.com/magnitudedev/magnitude/commit/7ea43d07185933a182ae95d1680a675c6b206089) Thanks [@anerli](https://github.com/anerli)! - allow launcher to use node or bun

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fix cli entry

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fixes

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - compaction fixes

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fixes

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - better shell tool

- [`f76256c`](https://github.com/magnitudedev/magnitude/commit/f76256c00739bf172e6d6a91da922345cba52e08) Thanks [@anerli](https://github.com/anerli)! - fix timeouts

- [`94ecdde`](https://github.com/magnitudedev/magnitude/commit/94ecdde39a164c5791950a5b92fd106261a3493d) Thanks [@anerli](https://github.com/anerli)! - installation and acn lifecycle fixes

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - init

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - vcs fixes, load skills

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fix ripgrep packaging

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fix: lead hang on subagent idle with no message

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fix render crash

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - fix distributed executable name

- [`76f39df`](https://github.com/magnitudedev/magnitude/commit/76f39df010704575e8881e04e21d7fe8d45c4360) Thanks [@anerli](https://github.com/anerli)! - fix: preserve logic shard paths

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - Parse file mentions in CLI options with support for line ranges and support line ranges in the TUI file picker.

- [`041bd76`](https://github.com/magnitudedev/magnitude/commit/041bd764075fbad1965afebeb7881a4046e74003) Thanks [@anerli](https://github.com/anerli)! - fix: ensure hardware calibration during ICN startup and other calibration issues

- [`ba17e6f`](https://github.com/magnitudedev/magnitude/commit/ba17e6f967fc9ed3eaa991d8a8da547cd6867e3f) Thanks [@anerli](https://github.com/anerli)! - update package info, use root README

- [`cd89dfc`](https://github.com/magnitudedev/magnitude/commit/cd89dfcca87c5862374b4daa910fb2124f0975fb) Thanks [@anerli](https://github.com/anerli)! - timeout fixes, daemon coordination fixes

- [`e948b25`](https://github.com/magnitudedev/magnitude/commit/e948b256416245846b7c4f60695b0c97076f650d) Thanks [@anerli](https://github.com/anerli)! - fix: support macOS 13 and above instead of only 15 and above

## 0.0.1-alpha.41

### Patch Changes

- [`e948b25`](https://github.com/magnitudedev/magnitude/commit/e948b256416245846b7c4f60695b0c97076f650d) Thanks [@anerli](https://github.com/anerli)! - fix: support macOS 13 and above instead of only 15 and above

## 0.0.1-alpha.40

### Patch Changes

- [`fedb8dc`](https://github.com/magnitudedev/magnitude/commit/fedb8dc8b56315d8b799d4bd4f556ee16b6db935) Thanks [@anerli](https://github.com/anerli)! - fix: remove unnecessary acn coordination historical revision check

- [`c7d2298`](https://github.com/magnitudedev/magnitude/commit/c7d2298b503f7d8852572488746a6adbca43120f) Thanks [@anerli](https://github.com/anerli)! - improve icn lifecycle error specificity

## 0.0.1-alpha.39

### Patch Changes

- [#19](https://github.com/magnitudedev/magnitude/pull/19) [`fcdd491`](https://github.com/magnitudedev/magnitude/commit/fcdd491ad6e813feb47601b084b4187645be123a) Thanks [@nicolasdmolina](https://github.com/nicolasdmolina)! - Fix first-run install failing with "ACN candidate … no longer available" when daemon startup phases (Resolving / PreparingBackend / Starting) hold a stable progress key longer than 30s

- [`9151adc`](https://github.com/magnitudedev/magnitude/commit/9151adca5170626bebd76c213a3f7196c44cc174) Thanks [@nicolasdmolina](https://github.com/nicolasdmolina)! - fix: do not retire live Starting ACN on stable progress key

## 0.0.1-alpha.38

### Patch Changes

- [`b0e72cc`](https://github.com/magnitudedev/magnitude/commit/b0e72cc96232d81967eeb969468a51de30ca643a) Thanks [@anerli](https://github.com/anerli)! - fix: build linux with ubuntu 22 to lower floor of required glibc support

## 0.0.1-alpha.37

### Patch Changes

- [`311dcb6`](https://github.com/magnitudedev/magnitude/commit/311dcb68e1186b8f4df039c95717577ad7cbdbfb) Thanks [@anerli](https://github.com/anerli)! - fix inference worker timeout

## 0.0.1-alpha.36

### Patch Changes

- [`847d612`](https://github.com/magnitudedev/magnitude/commit/847d612bf97fd27e5598d0a3d93f06d50957fa1c) Thanks [@anerli](https://github.com/anerli)! - local

## 0.0.1-alpha.35

### Patch Changes

- [`cd89dfc`](https://github.com/magnitudedev/magnitude/commit/cd89dfcca87c5862374b4daa910fb2124f0975fb) Thanks [@anerli](https://github.com/anerli)! - timeout fixes, daemon coordination fixes

## 0.0.1-alpha.34

### Patch Changes

- [`f76256c`](https://github.com/magnitudedev/magnitude/commit/f76256c00739bf172e6d6a91da922345cba52e08) Thanks [@anerli](https://github.com/anerli)! - fix timeouts

## 0.0.1-alpha.33

### Patch Changes

- [`76f39df`](https://github.com/magnitudedev/magnitude/commit/76f39df010704575e8881e04e21d7fe8d45c4360) Thanks [@anerli](https://github.com/anerli)! - fix: preserve logic shard paths

## 0.0.1-alpha.32

### Patch Changes

- [`041bd76`](https://github.com/magnitudedev/magnitude/commit/041bd764075fbad1965afebeb7881a4046e74003) Thanks [@anerli](https://github.com/anerli)! - fix: ensure hardware calibration during ICN startup and other calibration issues

## 0.0.1-alpha.31

### Patch Changes

- [`7a49f4a`](https://github.com/magnitudedev/magnitude/commit/7a49f4ae329713d9955aed3951eb6d1caf9cfdf2) Thanks [@anerli](https://github.com/anerli)! - download/load endpoint termination fixes

## 0.0.1-alpha.30

### Patch Changes

- [`72dbf86`](https://github.com/magnitudedev/magnitude/commit/72dbf8693d76d0c2083704a2a4dcc187b1920b3a) Thanks [@anerli](https://github.com/anerli)! - daemon fixes

## 0.0.1-alpha.29

### Patch Changes

- [`7ea43d0`](https://github.com/magnitudedev/magnitude/commit/7ea43d07185933a182ae95d1680a675c6b206089) Thanks [@anerli](https://github.com/anerli)! - allow launcher to use node or bun

## 0.0.1-alpha.28

### Patch Changes

- [`d3b10cb`](https://github.com/magnitudedev/magnitude/commit/d3b10cb558907fbce6de26a60b257574d0a473fe) Thanks [@anerli](https://github.com/anerli)! - fix cuda resolution issues

## 0.0.1-alpha.27

### Patch Changes

- [`497c151`](https://github.com/magnitudedev/magnitude/commit/497c151272dc7ae5bb6892ed746b74a3bed3900b) Thanks [@anerli](https://github.com/anerli)! - fix: remove native openssl implicit dep

## 0.0.1-alpha.26

### Patch Changes

- [`262f85d`](https://github.com/magnitudedev/magnitude/commit/262f85d7a4b220732819ac861603bf862e1c1d43) Thanks [@anerli](https://github.com/anerli)! - fix inference workers missing native libs

## 0.0.1-alpha.25

### Patch Changes

- [`94ecdde`](https://github.com/magnitudedev/magnitude/commit/94ecdde39a164c5791950a5b92fd106261a3493d) Thanks [@anerli](https://github.com/anerli)! - installation and acn lifecycle fixes

## 0.0.1-alpha.24

### Patch Changes

- [`6401c9c`](https://github.com/magnitudedev/magnitude/commit/6401c9c0346a98e47cd8a3de31452bd6ac36ff3d) Thanks [@anerli](https://github.com/anerli)! - fix linux arm64 dynamic bindings

## 0.0.1-alpha.23

### Patch Changes

- [`90ffcb5`](https://github.com/magnitudedev/magnitude/commit/90ffcb5787ab67249b1b3e0741a3bf9c44fdd2e3) Thanks [@anerli](https://github.com/anerli)! - local

## 0.0.1-alpha.22

### Patch Changes

- [`a768913`](https://github.com/magnitudedev/agent/commit/a76891391d06d2b0ed2a298ce5dbe36b1e0104da) Thanks [@anerli](https://github.com/anerli)! - Switch Linux x64 binary to bun-linux-x64-baseline target to fix SIGILL crash on CPUs without BMI2 support

## 0.0.1-alpha.21

### Patch Changes

- [`4be25fe`](https://github.com/magnitudedev/agent/commit/4be25fe96942a56d2895923fc3f9d5b872a269d8) Thanks [@anerli](https://github.com/anerli)! - fix tui defects

## 0.0.1-alpha.20

### Patch Changes

- [`29bfbe4`](https://github.com/magnitudedev/agent/commit/29bfbe478e2899cfeb5c6d592a0ab4e05a8b237a) Thanks [@anerli](https://github.com/anerli)! - words

## 0.0.1-alpha.19

### Patch Changes

- [`77909b9`](https://github.com/magnitudedev/agent/commit/77909b95ccd091aa7e970e5c6b9773aa83d982ae) Thanks [@anerli](https://github.com/anerli)! - rm advisor

## 0.0.1-alpha.18

### Patch Changes

- [`4859b4d`](https://github.com/magnitudedev/agent/commit/4859b4d4d4ba326e8fca593ede00354b5532a6b5) Thanks [@anerli](https://github.com/anerli)! - advisor improvements

## 0.0.1-alpha.17

### Patch Changes

- [`81a5f3b`](https://github.com/magnitudedev/agent/commit/81a5f3bdfea1d70069bc49722d8b16d9a28de3cf) Thanks [@anerli](https://github.com/anerli)! - fix ripgrep packaging

## 0.0.1-alpha.16

### Patch Changes

- [`a624e85`](https://github.com/magnitudedev/agent/commit/a624e85c0d7abd17d656f4703b75de596d6ae3b0) Thanks [@anerli](https://github.com/anerli)! - vcs fixes, load skills

## 0.0.1-alpha.15

### Patch Changes

- [`9875960`](https://github.com/magnitudedev/magnitude/commit/98759603110c688dfcc4342af350645bb50270c2) Thanks [@anerli](https://github.com/anerli)! - advisor

- [#25](https://github.com/magnitudedev/magnitude/pull/25) [`653c925`](https://github.com/magnitudedev/magnitude/commit/653c9259bb9d46368ac1edb6ae5fae77fe4580cb) Thanks [@ewired](https://github.com/ewired)! - Parse file mentions in CLI options with support for line ranges and support line ranges in the TUI file picker.

## 0.0.1-alpha.14

### Patch Changes

- [`8c51027`](https://github.com/magnitudedev/magnitude/commit/8c51027c7af629ca91f9a5c507c273729e3847e3) Thanks [@anerli](https://github.com/anerli)! - fix render crash

## 0.0.1-alpha.13

### Patch Changes

- [`79eeafc`](https://github.com/magnitudedev/magnitude/commit/79eeafcbb73970e50d4713c930a4fc78cb2980c7) Thanks [@anerli](https://github.com/anerli)! - response format overhaul, grammar, provider, etc

- [`fa3975e`](https://github.com/magnitudedev/magnitude/commit/fa3975e80ef972c49b67daef3382b1f6588cba74) Thanks [@anerli](https://github.com/anerli)! - provider

## 0.0.1-alpha.12

### Patch Changes

- [`211166d`](https://github.com/magnitudedev/magnitude/commit/211166db38500080d669e0dba53ab87d286c0737) Thanks [@anerli](https://github.com/anerli)! - fixes

## 0.0.1-alpha.11

### Patch Changes

- [`ce95b6b`](https://github.com/magnitudedev/magnitude/commit/ce95b6bddc06b346a4af5fff732525c770af94f8) Thanks [@anerli](https://github.com/anerli)! - fixes

## 0.0.1-alpha.10

### Patch Changes

- [`fe9a864`](https://github.com/magnitudedev/magnitude/commit/fe9a864c8fe669b3f875f25478a4dd6964f7641e) Thanks [@anerli](https://github.com/anerli)! - fixes

## 0.0.1-alpha.9

### Patch Changes

- [`ceaa3d3`](https://github.com/magnitudedev/magnitude/commit/ceaa3d38983061481c89a1e31c4bb402b3c3bfae) Thanks [@anerli](https://github.com/anerli)! - task system

## 0.0.1-alpha.8

### Patch Changes

- [`283de77`](https://github.com/magnitudedev/magnitude/commit/283de77fbf444a4fb3608bc915cb6209b9694c39) Thanks [@anerli](https://github.com/anerli)! - compaction fixes

## 0.0.1-alpha.7

### Patch Changes

- [`94f637d`](https://github.com/magnitudedev/magnitude/commit/94f637ded5c390cca0490c43d8fe829ab9e44ae9) Thanks [@anerli](https://github.com/anerli)! - fix: lead hang on subagent idle with no message

## 0.0.1-alpha.6

### Patch Changes

- [`4ba9d87`](https://github.com/magnitudedev/magnitude/commit/4ba9d877ecf1264dab209a6263c9c9885b79f780) Thanks [@anerli](https://github.com/anerli)! - various improvements

## 0.0.1-alpha.5

### Patch Changes

- [`5620e60`](https://github.com/magnitudedev/magnitude/commit/5620e60904710fad26937366460d7c2bcb1dad79) Thanks [@anerli](https://github.com/anerli)! - better shell tool

## 0.0.1-alpha.4

### Patch Changes

- [`cdfd178`](https://github.com/magnitudedev/magnitude/commit/cdfd178cb108314d75ce57ea7bc3ce779719fe82) Thanks [@anerli](https://github.com/anerli)! - pass NO_COLOR=1 for shell tool

- [`b34cba1`](https://github.com/magnitudedev/magnitude/commit/b34cba17b094a330b7a4ec30a8c51f7ce3fd5eba) Thanks [@thrgreenwald](https://github.com/thrgreenwald)! - file picker

- [`241a629`](https://github.com/magnitudedev/magnitude/commit/241a6293d33dbe2b8edc3446ed40e65cff64e8be) Thanks [@anerli](https://github.com/anerli)! - fix: auth refresh coordination with multiple sessions

## 0.0.1-alpha.3

### Patch Changes

- [`0cead3d`](https://github.com/magnitudedev/magnitude/commit/0cead3deff16482e654d5f38192a84e78da95861) Thanks [@anerli](https://github.com/anerli)! - fix: turn off baml logs env var on cli entry

- [`948ecb1`](https://github.com/magnitudedev/magnitude/commit/948ecb10f22424f057589675481049cf39fa7576) Thanks [@anerli](https://github.com/anerli)! - update package info, use root README

## 0.0.1-alpha.2

### Patch Changes

- [`0093019`](https://github.com/magnitudedev/magnitude/commit/00930198daf8759ee705b50587ec7ce4d2a1d1f1) Thanks [@anerli](https://github.com/anerli)! - fix distributed executable name

## 0.0.1-alpha.1

### Patch Changes

- [`2cb6b70`](https://github.com/magnitudedev/magnitude/commit/2cb6b705126dac832bffad3e98dbfe3079fa4e54) Thanks [@anerli](https://github.com/anerli)! - fix cli entry

## 0.0.1-alpha.0

### Patch Changes

- [`3f9b563`](https://github.com/magnitudedev/magnitude/commit/3f9b563cb408ccd8deddcf23c773cce8cb589763) Thanks [@anerli](https://github.com/anerli)! - init
