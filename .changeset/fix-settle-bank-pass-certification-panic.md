---
"@magnitudedev/cli": patch
---

Stop a streamed-bank load from aborting when a pass certifies to different bytes than the ladder priced. A certified footprint above the ladder price is returned as a device-memory shortfall so pass and window backoff can try a smaller configuration. A certified footprint at or under the ladder price settles on the certified charge instead of panicking.
