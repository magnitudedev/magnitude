---
"@magnitudedev/cli": patch
---

Fix load-time SIGABRT (`an opened executor places every contract` at `seismic/runtime/src/memory.rs:187`) on Intel Arrow Lake / Meteor Lake iGPUs (and other Vulkan devices without a combined `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` memory type) by falling back to coherent uncached `HOST_VISIBLE | HOST_COHERENT` memory for `Shared`/`Words` when no cached coherent type exists, and enforce complete contract placement before marking any executor `Available` (#423).
