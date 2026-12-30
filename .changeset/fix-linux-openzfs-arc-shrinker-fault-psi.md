---
"@magnitudedev/cli": patch
---

Account for OpenZFS ARC floors and shrinker limits on Linux, use reclaim-safe sequential faulting when free RAM is low, run a startup reclaim PSI probe before growing host banks, and warn when OpenZFS < 2.3 ignores `O_DIRECT`.
