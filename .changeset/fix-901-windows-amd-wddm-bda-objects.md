---
"@magnitudedev/cli": patch
---

Reduce Windows WDDM Vulkan `VkDeviceMemory` BDA object count on unified APUs and discrete GPUs, apply the WDDM shared-heap reserve to unified multi-heap APUs, and mark the device lost and invalidate the Vulkan instance on `VK_ERROR_DEVICE_LOST` during shader formation and allocation (#901).
