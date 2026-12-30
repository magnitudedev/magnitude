---
"@magnitudedev/cli": patch
---

Order live slab address-table repoints behind in-flight GPU work, use single 64-bit loads in Vulkan/CUDA `slab_region` (#991), and defer releasing evicted `BankTier::Host` and `BankTier::Bank` slabs until in-flight steps reach the eviction frontier so concurrent CPU-site reads never hit freed holes.
