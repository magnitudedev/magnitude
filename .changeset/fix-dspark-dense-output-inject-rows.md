---
"@magnitudedev/cli": patch
---

Give the DSpark draft block graph's `dense_output` an empty inject with one row per block row, so RNN DSpark drafters no longer fail the first draft with "parameter `product` axis 0 does not satisfy the call schema".
