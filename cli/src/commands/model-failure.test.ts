import { describe, expect, it } from "vitest"
import { makeHardware, makeInstalledCatalogModel } from "./fixtures/inference"
import { renderModelDetail } from "./models-status-runtime"

describe("a model that failed to load", () => {
  it("says what the failure means and gives the engine's own message as its reason", () => {
    const model = makeInstalledCatalogModel({
      acquisitionState: {
        _tag: "Installed",
        installation: { _tag: "Resolved", installedBytes: 1, primaryPath: "/models/catalog-model.gguf", ownership: "Magnitude" },
        residencyState: { _tag: "Failed", failure: { code: "worker_exited", message: "worker exited with status 134", retryable: true } },
      },
    })
    const detail = renderModelDetail({ model, models: [model], hardware: makeHardware(), drafters: { _tag: "NotApplicable" }, hidden: false })
    expect(detail).toMatch(/Runtime\s+Failed - The model’s engine stopped unexpectedly/)
    expect(detail).toMatch(/Reason\s+worker exited with status 134/)
  })

  it("surfaces GPU VRAM required/available figures and GPU-process hint for a DeviceMemory shortage (#504)", () => {
    const model = makeInstalledCatalogModel({
      acquisitionState: {
        _tag: "Installed",
        installation: { _tag: "Resolved", installedBytes: 1, primaryPath: "/models/catalog-model.gguf", ownership: "Magnitude" },
        residencyState: {
          _tag: "Failed",
          failure: {
            _tag: "MemoryShortage",
            code: "memory_shortage",
            message: "Not enough GPU memory (VRAM) right now.",
            retryable: true,
            shortage: {
              _tag: "Blocked",
              requiredBytes: 12_701_536_596,
              availableBytes: 10_595_991_552,
              domain: "gpu_memory",
            },
          },
        },
      },
    })
    const detail = renderModelDetail({ model, models: [model], hardware: makeHardware(), drafters: { _tag: "NotApplicable" }, hidden: false })
    expect(detail).toContain("Failed - Not enough GPU memory right now. This model needs 12.8 GB of GPU memory (VRAM) and 10.6 GB is available. Close other apps or services using the GPU, or choose a smaller model.")
  })
})
