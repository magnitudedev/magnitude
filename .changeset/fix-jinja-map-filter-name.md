---
"@magnitudedev/cli": patch
---

Fix Gemma 4 requests failing with `map: filter-mapping not implemented` when a tool has an array parameter whose items list several types (`"items": {"type": ["string", "null"]}`): chat templates can now use `map` with a filter name.
