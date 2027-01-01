---
"@magnitudedev/cli": patch
---

Mixture-of-experts models whose experts all fit in GPU memory and RAM together use several hundred MB less RAM: the buffers for reading experts from disk are only as large as loading needs.
