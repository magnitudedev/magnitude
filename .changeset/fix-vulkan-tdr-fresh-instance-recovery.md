---
"@magnitudedev/cli": patch
---

Fix Windows Vulkan immediate `opening the Vulkan device failed: device lost: vkQueueSubmit2` retry failures after a driver reset/TDR by invalidating poisoned `VkInstance` handles on `VK_ERROR_DEVICE_LOST`, retrying `Device::open` on a fresh `VkInstance` across the WDDM reset window, preserving `LoadError::DeviceLost` across open/tuning/qualification, and stopping `prepare()` from absorbing `DeviceLost` into `Preparation::Incomplete` (#393).
