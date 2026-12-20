---
"@magnitudedev/cli": patch
---

Eliminate lock contention and multi-thread certification thundering herds across Seismic's scalar recipe, registry, and graph-planning caches (GitHub #723):

- Replace the global `Mutex<HashMap<RecipeKey, Arc<ReferenceRecipe>>>` in `seismic_lang::reference_math` with a thread-local L1 cache backed by a per-key `OnceLock` singleflight L2 returning `&'static ReferenceRecipe` (eliminating cross-core mutex contention and `Arc` refcount cache-line bouncing), replace heap-allocated `Vec<DType>` recipe keys with a zero-alloc fixed `[DType; 3]` key, eliminate duplicate `scalar_recipe` lookups during `ExprArena::scalar_integer` interning, and memoize visited DAG nodes in `xfer::transfer`.
- Add per-key `OnceLock` singleflight to `Module::entry_contract` and `ModuleSlot::module_from_bundle` so concurrent certification threads share one bundle decode and one entry monomorphization instead of repeating cold work in lockstep while preserving exact `PlanningSession` weak-module reclamation.
- Key `PlanningCaches::checked_entries` by `(BackendName, TypeId::of::<E>(), ...)` with per-`NativeGraphMetadata` L1 caches and generation-stamped lock-free module pinning, remove the shared `Mutex<HashMap<...>>` from `CompiledEntryShapes` (along with `RETAINED_ENTRY_SHAPES`), and convert `registry::decode_recipe`, `Element::integer_codes`, and `GridCodes::point_values` to lock-free `OnceLock<Vec<...>>` tables.
