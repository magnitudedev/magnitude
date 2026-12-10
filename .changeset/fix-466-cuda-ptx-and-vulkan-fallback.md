---
"@magnitudedev/cli": patch
---

Support newer CUDA architectures outside bundled NVRTC 12.9's native target set (such as NVIDIA Jetson AGX Thor `sm_110` and future architectures) by compiling CUDA C++ kernels to forward-compatible baseline PTX (`compute_100`) and linking to native cached CUBIN via the CUDA driver JIT, and validate NVRTC availability, architecture support, and PTX driver floor at CUDA discovery time so unformable CUDA devices cleanly fall back to Vulkan (#466).
