---
"@magnitudedev/cli": patch
---

Redesign first-run onboarding and unify the Models hub around curated Magnitude Picks and live Hugging Face discovery:
- Streamline first-run onboarding into a single ranked hero pick with an inline `1 · 2 · 3` switcher, explicit `Est. XX tok/s` speeds, borderless header exits (`Existing (N) →`, `Hugging Face →`, `Skip`), and direct routing to **Your models** when starting a download.
- Unify the Models page with a top-right **`Your models (N)` / `Explore`** toggle, add a **`Model folders`** modal trigger and calm bottom Explore kick-out card on **Your models**, and add an independent **Supported families** search dropdown.
- Upgrade **Explore** with interactive hoverable mini placement bars on ranked **Magnitude Picks** cards (expanding in-place with live **View all repo quants** and **Explore finetunes & uncensored versions →**), a live **Popular on Hugging Face** feed (`Popular` / `Uncensored` / `Finetunes`) preloaded in the background, and a collapsible disclosure for unsupported architectures in search results.
- Support empty-query Hugging Face trending GGUFs and direct catalog repository lookups in the inference service, and accept schemeless `hf.co/...`, `@rev`, and `.gguf` references in the CLI.
