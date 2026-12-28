---
"@magnitudedev/cli": patch
---

Filter Windows Indirect Display (IddCx) virtual displays and WDDM display-only (KMDOD) adapters via `D3DKMT_ADAPTERTYPE` and deduplicate by `AdapterLuid` when aggregating WDDM `NON_LOCAL` video memory usage, preventing virtual display drivers from double-counting pinned host RAM and halving the usable shared GPU memory aperture (#956).
