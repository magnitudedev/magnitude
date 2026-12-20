---
"@magnitudedev/cli": patch
---

Improve cold-cache Explore, Search, and Magnitude Picks responsiveness:

- Add a 4-tier priority `AssessmentScheduler` (`Interactive`, `CatalogFrontier`, `BackgroundCatalog`, `IdleDrip`) with a reserved interactive fast-lane slot and concurrency-1 idle drip that yields to higher-priority work.
- Prioritize catalog assessment, drafter fitting, and incremental post-measurement refinish in descending intelligence (ECI) order with top global and top-3 US ladders in the frontier, unlocking Magnitude Picks as soon as the contiguous settled top-ECI frontier (`picksComplete`) settles and displaying real `measured / rungs` ranking progress in the benchmark status view.
- Partition Hugging Face browse tabs (`Popular`, `Uncensored`, `Finetunes`) fit-first with oversized models under a quiet `Needs more memory` divider, defer ambient `Popular` loading until `picksComplete` settles so `CatalogFrontier` is never starved on cold caches while keeping explicit Search and tab switches immediate, gently idle-warm the top 5 Popular repositories with shared foreground/background cache entries, and stabilize the Popular header and sort/filter controls across tab switches with zero horizontal or vertical layout shift.
