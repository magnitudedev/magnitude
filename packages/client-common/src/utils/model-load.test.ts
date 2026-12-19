import { describe, expect, it } from "vitest"
import { Option } from "effect"
import type { LocalInferenceHardware, ModelLoadDevice, ModelOptimizationProgress, ModelResidency } from "@magnitudedev/sdk"
import {
  modelOptimizationPendingIdle,
  MEMORY_SHORTAGE_TITLE,
  memoryShortageTitle,
  describeMemoryShortage,
  describeModelLoadFailure,
  modelFailureLabel,
  describeModelOptimization,
  formatModelOptimization,
  modelOptimizationFraction,
  modelStoppedForMemory,
} from "./model-load"

const device = { deviceId: "metal:0", backend: "metal" } as unknown as ModelLoadDevice
const hardware = Option.some({
  accelerators: [{ acceleratorId: "apple", name: "Apple M3 Max", executors: [{ deviceId: "metal:0", backend: "metal", memoryDomainIds: ["unified"] }] }],
} as unknown as LocalInferenceHardware)

describe("model optimization wording", () => {
  it("names the accelerator while tuning, reports compiling progress, and has no share while preparing", () => {
    const preparing: ModelOptimizationProgress = { stage: "preparing", completed: 0, total: 0, device: Option.some(device) }
    const compiling: ModelOptimizationProgress = { stage: "compiling", completed: 140, total: 315, device: Option.some(device) }
    const tuning: ModelOptimizationProgress = { stage: "tuning", completed: 42, total: 100, device: Option.some(device) }

    expect(describeModelOptimization(preparing, hardware)).toBe("Preparing to optimize…")
    expect(describeModelOptimization(compiling, hardware)).toBe("Compiling kernels…")
    expect(describeModelOptimization(tuning, hardware)).toBe("Optimizing for Apple M3 Max…")
    expect(describeModelOptimization(tuning, Option.none())).toBe("Optimizing…")
    expect(modelOptimizationFraction(preparing)).toEqual(Option.none())
    expect(modelOptimizationFraction(compiling)).toEqual(Option.some(140 / 315))
    expect(formatModelOptimization(preparing)).toBe("Optimizing")
    expect(formatModelOptimization(compiling)).toBe("Compiling 44%")
    expect(formatModelOptimization(tuning)).toBe("Optimizing 42%")
    expect(formatModelOptimization({ ...tuning, completed: 232, total: 400 })).toBe("Optimizing 58%")
  })

  it("reads a pending optimization as pending only while nothing of the model runs", () => {
    const installation = { _tag: "Resolved", installedBytes: 1, primaryPath: "/m.gguf", ownership: "Magnitude" } as never
    const pending = (residencyState: ModelResidency) => ({ _tag: "OptimizationPending" as const, installation, residencyState })

    expect(modelOptimizationPendingIdle(pending({ _tag: "Unloaded" }))).toBe(true)
    expect(modelOptimizationPendingIdle(pending({ _tag: "Stopped", reason: "user_stop" }))).toBe(true)
    expect(modelOptimizationPendingIdle(pending({ _tag: "Ready" } as never))).toBe(false)
    expect(modelOptimizationPendingIdle(pending({ _tag: "Requested" }))).toBe(false)
    expect(modelOptimizationPendingIdle({ _tag: "Installed", installation, residencyState: { _tag: "Unloaded" } })).toBe(false)
    expect(modelOptimizationPendingIdle({
      _tag: "Optimizing", installation, residencyState: { _tag: "Unloaded" },
      progress: { stage: "tuning", completed: 1, total: 2, device: Option.none() },
    })).toBe(false)
  })
})

describe("memory shortage and stop wording", () => {
  it("states a shortage with its two figures and names the failing memory domain when known", () => {
    const blocked = describeMemoryShortage({ _tag: "Blocked", requiredBytes: 30 * 2 ** 30, availableBytes: 24 * 2 ** 30 })
    expect(blocked).toBe("This model needs 32.3 GB and 25.8 GB is available. Quit apps you aren’t using, or choose a smaller model.")

    const vram = {
      _tag: "Blocked" as const,
      requiredBytes: 12_701_536_596,
      availableBytes: 10_595_991_552,
      domain: "gpu_memory" as const,
    }
    expect(memoryShortageTitle(vram)).toBe("Not enough GPU memory right now")
    expect(describeMemoryShortage(vram)).toBe(
      "This model needs 12.8 GB of GPU memory (VRAM) and 10.6 GB is available. Close other apps or services using the GPU, or choose a smaller model.",
    )

    const ram = {
      _tag: "Blocked" as const,
      requiredBytes: 30 * 2 ** 30,
      availableBytes: 24 * 2 ** 30,
      domain: "system_memory" as const,
    }
    expect(memoryShortageTitle(ram)).toBe("Not enough system memory right now")
    expect(describeMemoryShortage(ram)).toBe(
      "This model needs 32.3 GB of system memory and 25.8 GB is available. Quit apps you aren’t using, or choose a smaller model.",
    )
  })

  it("describes a shortage in the user's terms and any other failure by its code, never by the service's message", () => {
    expect(describeModelLoadFailure({
      _tag: "MemoryShortage", code: "memory_shortage", message: "private bytes", retryable: true,
      shortage: { _tag: "Blocked", requiredBytes: 30 * 2 ** 30, availableBytes: 24 * 2 ** 30 },
    })).toBe(`${MEMORY_SHORTAGE_TITLE}. This model needs 32.3 GB and 25.8 GB is available. Quit apps you aren’t using, or choose a smaller model.`)
    expect(describeModelLoadFailure({
      _tag: "MemoryShortage", code: "memory_shortage", message: "private bytes", retryable: true,
      shortage: { _tag: "Blocked", requiredBytes: 12_701_536_596, availableBytes: 10_595_991_552, domain: "gpu_memory" },
    })).toBe(
      "Not enough GPU memory right now. This model needs 12.8 GB of GPU memory (VRAM) and 10.6 GB is available. Close other apps or services using the GPU, or choose a smaller model.",
    )
    expect(describeModelLoadFailure({ code: "worker_exited", message: "the worker exited", retryable: true }))
      .toBe("The model’s engine stopped unexpectedly. Try again, or choose another model.")
    expect(describeModelLoadFailure({ code: "overloaded", message: "raw capacity text", retryable: true }))
      .toBe("The inference engine is busy with other work. Try again in a moment.")
  })

  it("says a model couldn't load only when its failure is one only a load can end in", () => {
    const failure = (code: string) => ({ code, message: "x", retryable: true })
    expect(modelFailureLabel(failure("model_load_failed"))).toBe("Couldn’t load")
    expect(modelFailureLabel(failure("insufficient_memory"))).toBe("Couldn’t load")
    expect(modelFailureLabel({ _tag: "MemoryShortage", code: "memory_shortage", message: "x", retryable: true, shortage: { _tag: "Blocked", requiredBytes: 2, availableBytes: 1 } })).toBe("Couldn’t load")
    // A worker exits while a model answers as well as while it loads (Gemma on the V710 loaded, then failed answering).
    expect(modelFailureLabel(failure("worker_exited"))).toBe("Stopped unexpectedly")
    expect(modelFailureLabel(failure("device_lost"))).toBe("Stopped unexpectedly")
  })

  it("recognizes only a stop for memory pressure", () => {
    expect(modelStoppedForMemory({ _tag: "Stopped", reason: "memory_pressure" })).toBe(true)
    expect(modelStoppedForMemory({ _tag: "Stopped", reason: "user_stop" })).toBe(false)
    expect(modelStoppedForMemory({ _tag: "Unloaded" })).toBe(false)
  })
})
