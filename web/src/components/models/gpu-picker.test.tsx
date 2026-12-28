import { renderToStaticMarkup } from "react-dom/server"
import { afterEach, describe, expect, it, vi } from "vitest"
import { Cause, Option } from "effect"
import { Result } from "@effect-atom/atom-react"
import {
  LocalInferenceAcceleratorIdSchema,
  LocalInferenceDeviceIdSchema,
  LocalInferenceMemoryDomainIdSchema,
  ServerSettingsFailed,
  type LocalInferenceHardware,
} from "@magnitudedev/sdk"
import { gpuPickerErrorMessage, useMachineGpuPicker } from "./gpu-picker"
import { RemoteAccessProvider, type RemoteAccess } from "../../remote-access"
import type { MachineGpuPickerProps } from "./parts"

const fake = vi.hoisted(() => {
  const setGpuDevicesAtom = { atom: "setGpuDevices" }
  return {
    setGpuDevicesAtom,
    client: {
      Configuration: {
        SetGpuDevices: setGpuDevicesAtom,
      },
    },
    setter: vi.fn(),
    value: undefined as Result.Result<unknown, unknown> | undefined,
  }
})

vi.mock("@magnitudedev/client-common", async importOriginal => ({
  ...await importOriginal<typeof import("@magnitudedev/client-common")>(),
  useAgentClient: () => fake.client,
}))

vi.mock("@effect-atom/atom-react", async importOriginal => {
  const original = await importOriginal<typeof import("@effect-atom/atom-react")>()
  return {
    ...original,
    useAtomValue: () => fake.value ?? original.Result.initial(),
    useAtomSet: () => fake.setter,
  }
})

const GiB = 1024 ** 3

const dualGpuHardware: LocalInferenceHardware = {
  platform: "Linux",
  architecture: "X64",
  productName: Option.some("Workstation"),
  identity: { _tag: "Unavailable", formFactor: "Desktop" },
  processor: Option.some("AMD Threadripper"),
  chipCores: 32,
  logicalCpus: 64,
  cpuPoolCores: 32,
  totalSystemMemoryBytes: 128 * GiB,
  accelerators: [
    {
      acceleratorId: LocalInferenceAcceleratorIdSchema.make("gpu-0"),
      name: "NVIDIA GeForce RTX 3090",
      executors: [{
        deviceId: LocalInferenceDeviceIdSchema.make("cuda:0"),
        backend: "cuda",
        memoryDomainIds: [LocalInferenceMemoryDomainIdSchema.make("vram-0")],
      }],
    },
    {
      acceleratorId: LocalInferenceAcceleratorIdSchema.make("gpu-1"),
      name: "NVIDIA GeForce RTX 3090",
      executors: [{
        deviceId: LocalInferenceDeviceIdSchema.make("cuda:1"),
        backend: "cuda",
        memoryDomainIds: [LocalInferenceMemoryDomainIdSchema.make("vram-1")],
      }],
    },
  ],
  activeDeviceId: LocalInferenceDeviceIdSchema.make("cuda:0"),
  activeDeviceIds: [
    LocalInferenceDeviceIdSchema.make("cuda:0"),
    LocalInferenceDeviceIdSchema.make("cuda:1"),
  ],
  deviceSelectionMode: "custom",
  interconnect: "pcie",
  memoryDomains: [
    {
      memoryDomainId: LocalInferenceMemoryDomainIdSchema.make("host-ram"),
      kind: "System",
      totalBytes: 128 * GiB,
      availableBytes: Option.some(96 * GiB),
    },
    {
      memoryDomainId: LocalInferenceMemoryDomainIdSchema.make("vram-0"),
      kind: "PhysicalDevice",
      totalBytes: 24 * GiB,
      availableBytes: Option.some(24 * GiB),
    },
    {
      memoryDomainId: LocalInferenceMemoryDomainIdSchema.make("vram-1"),
      kind: "PhysicalDevice",
      totalBytes: 24 * GiB,
      availableBytes: Option.some(24 * GiB),
    },
  ],
  modelStorage: Option.some({ freeBytes: 500 * GiB }),
}

function capturePicker(hardware: LocalInferenceHardware | null, access?: RemoteAccess): MachineGpuPickerProps | undefined {
  let captured: MachineGpuPickerProps | undefined
  function Harness() {
    captured = useMachineGpuPicker(hardware)
    return null
  }
  renderToStaticMarkup(access ? <RemoteAccessProvider access={access}><Harness /></RemoteAccessProvider> : <Harness />)
  return captured
}

afterEach(() => {
  fake.setter.mockReset()
  fake.value = undefined
})

describe("gpuPickerErrorMessage", () => {
  it("extracts ServerSettingsFailed messages", () => {
    const failed = Result.failure(Cause.fail(new ServerSettingsFailed({ message: "Select at least one GPU." })))
    expect(gpuPickerErrorMessage(failed)).toBe("Select at least one GPU.")
  })

  it("falls back to a clear message for unexpected failures", () => {
    const failed = Result.failure(Cause.fail(new Error("socket closed")))
    expect(gpuPickerErrorMessage(failed)).toBe("Couldn’t update GPU selection. Try again.")
  })

  it("clears the error while waiting or after success", () => {
    const failedWaiting = Result.waiting(
      Result.failure(Cause.fail(new ServerSettingsFailed({ message: "stale error" }))),
    )
    expect(gpuPickerErrorMessage(failedWaiting)).toBeNull()
    expect(gpuPickerErrorMessage(Result.success({ mode: "custom", deviceIds: ["cuda:0"] }))).toBeNull()
    expect(gpuPickerErrorMessage(Result.initial())).toBeNull()
  })
})

describe("useMachineGpuPicker", () => {
  it("exposes pending state and blocks concurrent toggles while SetGpuDevices is in flight", () => {
    fake.value = Result.initial(true)
    const picker = capturePicker(dualGpuHardware)
    expect(picker?.pending).toBe(true)
    expect(picker?.error).toBeNull()

    picker?.onModeChange("automatic")
    picker?.onToggleGpu("cuda:1", false)
    expect(fake.setter).not.toHaveBeenCalled()
  })

  it("surfaces ServerSettingsFailed errors and dispatches changes when idle", () => {
    fake.value = Result.failure(
      Cause.fail(new ServerSettingsFailed({ message: "Magnitude couldn't update GPU selection." })),
    )
    const picker = capturePicker(dualGpuHardware)
    expect(picker?.pending).toBe(false)
    expect(picker?.error).toBe("Magnitude couldn't update GPU selection.")

    picker?.onToggleGpu("cuda:1", false)
    expect(fake.setter).toHaveBeenCalledWith({ mode: "custom", deviceIds: ["cuda:0"] })
  })

  it("hides the GPU picker for remote browser sessions where SetGpuDevices is loopback-only", () => {
    const picker = capturePicker(dualGpuHardware, {
      origin: "http://100.64.1.5:10100",
      canSignIn: true,
      remote: true,
    })
    expect(picker).toBeUndefined()
  })
})
