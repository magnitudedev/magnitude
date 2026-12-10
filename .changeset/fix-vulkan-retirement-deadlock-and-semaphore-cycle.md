---
"@magnitudedev/cli": patch
---

Fix a Vulkan `Inner::recording` re-entrant mutex deadlock and `Opened`/`TimelineSemaphore` reference cycle during cross-queue submission retirement: `TimelineSemaphore` now retains `Arc<Inner>` instead of `Device` (`Arc<Opened>`), and `Inner::retire_up_to` defers dropping retired wait owners and `Arc<Opened>` references until after `self.recording` is unlocked.
