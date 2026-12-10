---
"@magnitudedev/cli": patch
---

Catch Objective-C exceptions across Metal FFI boundaries (`objc2` `exception` feature) and guard newer macOS Metal classes/selectors (`MTLResidencySetDescriptor`, `newResidencySetWithDescriptor:error:`, `setMathMode:`, `setMathFloatingPointFunctions:`, `architecture`, `supportsCounterSampling:`, `counterSets`, `setShouldMaximizeConcurrentCompilation:`) during Metal discovery, probing, device opening, compilation, and status sampling so legacy or OpenCore Legacy Patcher macOS systems cleanly reject unsupported Metal devices and fall back to Host CPU instead of aborting at startup with `SIGABRT` ([#476](https://github.com/magnitudedev/magnitude/issues/476)).
