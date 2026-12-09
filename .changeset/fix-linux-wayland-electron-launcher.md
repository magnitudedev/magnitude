---
"@magnitudedev/cli": patch
---

Fix Linux Desktop crashes under GNOME Wayland (such as Ubuntu 26.04 LTS) by passing `--ozone-platform-hint=auto` and `--disable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan` in the Linux launcher unless overridden by the caller (#451).
