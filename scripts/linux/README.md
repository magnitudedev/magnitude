# Magnitude Desktop Wayland Compatibility Workaround

## Problem

Magnitude Desktop 0.3.23 may crash under GNOME Wayland
when Chromium initializes Vulkan rendering.

Observed errors:

- ozone-platform=wayland is not compatible with Vulkan
- GPU process launch failed: error_code=1002
- GPU process isn't usable. Goodbye.

## Tested environment

- Ubuntu 26.04.1 LTS
- GNOME Wayland
- NVIDIA RTX PRO 6000 Blackwell Max-Q
- NVIDIA driver 620.85.02
- Magnitude Desktop 0.3.23

## Installation

Run:

    bash scripts/linux/fix-magnitude-wayland.sh

Quit Magnitude Desktop completely and launch it again
using the original application icon.

## Implementation

The script copies the system desktop launcher into:

    ~/.local/share/applications/magnitude-desktop.desktop

It adds:

    --ozone-platform=wayland
    --disable-features=Vulkan,VulkanFromANGLE,DefaultANGLEVulkan
    --disable-vulkan

The original application icon and native launcher are preserved.

## Verification

Run:

    magnitude status

Expected:

    Runtime Ready
    Owner Desktop

Check the running process:

    ps -eo pid,args | grep magnitude

Verify that the Vulkan-disabling flags are present.

## Rollback

Run:

    bash scripts/linux/rollback-magnitude-wayland.sh

## Notes

This workaround disables Vulkan for the Magnitude
Desktop Chromium interface.

It does not disable NVIDIA CUDA model inference.

This is an optional compatibility workaround,
not a permanent upstream Electron fix.
