# Authored Metal entries

Each function in `elementwise.seismic` defines one checked interface and a
portable body. A `native` declaration associates a Metal asset and launch
geometry with that entry. The runner's build script uses
`seismic_build::bindings::BindingBuild` to check the module, resolve the
authored assets and their library includes, and generate typed Rust bindings.

Both preparations return a `CompiledKernel<add_f32::Entry>` and take the same
generated arguments.

```rust
let spec = add_f32::Spec { precision: Default::default() };
let portable = device.prepare_kernel::<add_f32::Entry>(&spec)?;
let authored = device.prepare_native_kernel::<add_f32::Entry>(&spec)?;

authored.call(&charges, add_f32::Args {
    x: &x,
    y: &y,
    result: &mut result,
})?;
```

The caller explicitly chooses an authored implementation. Its shader body is
opaque to the optimizer. It accepts the default precision policy and cannot
establish an exactness guarantee.

The runtime generates the Metal buffer and parameter macros from the physical
launch bindings. `SEISMIC_BUFFER_X` names an input, `SEISMIC_BUFFER_RESULT` a
mutable parameter, and `SEISMIC_RESULT_0_BUFFER` the first owned result.
`SEISMIC_DIM_M` and `SEISMIC_PARAM_FACTOR` read the dimensions and scalar bits
for that invocation. In `read_first.metal`, the element library selects
`ELEMENT_OF(SEISMIC_ELEMENT_E)` using the checked representation of `E`.
The runner exercises F16, BF16 and F32 with that single source.

The runner checks the two addition implementations against the same expected
result, verifies shape errors and owned returns, and binds preallocated
outputs and reshaped or sliced tensors. Its replay example builds a
`CompiledStepPlan` from two launches of a single prepared scale kernel.
Both launches share an intermediate allocation, each receives a different
scalar argument, and the second execution changes both scalars while reusing
the plan and scratch arena.
