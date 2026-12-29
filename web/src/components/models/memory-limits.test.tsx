import { localizeMemorySummary } from "./parts"
import { translateUi } from "../../i18n/draft"
import { renderToStaticMarkup } from "react-dom/server"
import { Option } from "effect"
import { describe, expect, it } from "vitest"
import {
  LocalInferenceAcceleratorIdSchema,
  LocalInferenceDeviceIdSchema,
  LocalInferenceMemoryDomainIdSchema,
  type LocalInferenceHardware,
} from "@magnitudedev/sdk"
import { MachineCard, type MachineMemoryLimitsProps } from "./parts"
import {
  buildMemoryLimitDomains,
  buildMemoryLimitsPayload,
  computeSliderBounds,
  planMemoryLimitsApply,
  resetDraftToAuto,
  toggleGpuInDraft,
  type MemoryLimitsDraftState,
} from "./memory-limits"
import { machineView } from "./machine"
import type { MachineView } from "./view"

const GiB = 1024 ** 3

const macMachine: MachineView = {
  name: "16-inch MacBook Pro",
  chip: "Apple M3 Max",
  photo: null,
  unifiedMemoryBytes: 64 * GiB,
  ramBytes: 64 * GiB,
  freeDiskBytes: 412 * GiB,
  servingGpu: 0,
  gpus: [],
}

const dualGpuMachine: MachineView = {
  name: "Linux workstation",
  chip: "AMD Threadripper PRO 7965WX",
  photo: null,
  unifiedMemoryBytes: null,
  ramBytes: 128 * GiB,
  freeDiskBytes: 840 * GiB,
  servingGpu: 0,
  interconnect: "nvlink",
  gpuMode: "automatic",
  gpus: [
    { id: "cuda:0", name: "NVIDIA GeForce RTX 4090", memoryBytes: 24 * GiB, active: true, backend: "CUDA" },
    { id: "cuda:1", name: "NVIDIA GeForce RTX 4090", memoryBytes: 24 * GiB, active: true, backend: "CUDA" },
  ],
}

const unifiedProps: MachineMemoryLimitsProps = {
  severalGpus: false,
  disclosureLabel: "Memory limits",
  collapsedSummary: "Automatic",
  customized: false,
  domains: [
    {
      domainId: "host",
      kind: "UnifiedMemory",
      label: "Unified memory",
      shortLabel: "Unified memory",
      systemLabel: "macOS & other apps",
      totalGb: 64,
      minGb: 8,
      maxGb: 60,
      stepGb: 1,
      autoMaxGb: 48,
      tightHeadroomGb: 8,
      active: true,
      isCustom: false,
      configuredMaxGb: 48,
      leftForSystemGb: 16,
    },
  ],
  isDirty: false,
  pending: false,
  justSaved: false,
  error: null,
  loadedModelName: "Qwen3-32B (Q4_K_M)",
  onToggleGpu: () => {},
  onChangeMaxGb: () => {},
  onResetToAuto: () => {},
  onCancelDraft: () => {},
  onApply: () => {},
}

describe("MachineCard memory limits progressive disclosure", () => {
  it("renders collapsed by default with whisper-quiet footer disclosure strip", () => {
    const html = renderToStaticMarkup(<MachineCard machine={macMachine} memoryLimits={unifiedProps} />)
    expect(html).toContain("Memory limits")
    expect(html).toContain("Automatic")
    expect(html).toContain('aria-expanded="false"')
    expect(html).not.toContain("Max memory Magnitude can use for models")
    expect(html).not.toContain("Apply")
  })

  it("renders expanded slider, Auto notch, muted caption, and single-line Applying stops bar", () => {
    const html = renderToStaticMarkup(
      <MachineCard
        machine={macMachine}
        memoryLimits={{
          ...unifiedProps,
          defaultExpanded: true,
          customized: true,
          collapsedSummary: "44 GB max",
          isDirty: true,
          domains: [
            {
              ...unifiedProps.domains[0]!,
              isCustom: true,
              configuredMaxGb: 44,
              leftForSystemGb: 20,
            },
          ],
        }}
      />,
    )
    expect(html).toContain('aria-expanded="true"')
    expect(html).toContain("Max memory Magnitude can use for models")
    expect(html).toContain("44 GB")
    expect(html).toContain("of 64 GB")
    expect(html).toContain("20 GB left for macOS &amp; other apps")
    expect(html).toContain("Reset to Auto")
    expect(html).toContain("Applying stops")
    expect(html).toContain("Qwen3-32B (Q4_K_M)")
    expect(html).toContain("flex-nowrap")
    expect(html).toContain("Cancel")
    expect(html).toContain("Apply")
  })

  it("renders cohesive GPUs & memory drawer on multi-GPU with asymmetric shares and collapsed off-GPU slider", () => {
    const html = renderToStaticMarkup(
      <MachineCard
        machine={dualGpuMachine}
        memoryLimits={{
          ...unifiedProps,
          severalGpus: true,
          disclosureLabel: "GPUs & memory",
          collapsedSummary: "GPU 1 16 GB · GPU 2 8 GB",
          customized: true,
          defaultExpanded: true,
          domains: [
            {
              domainId: "gpu-0",
              kind: "PhysicalDevice",
              label: "GPU 1 · NVIDIA GeForce RTX 4090",
              shortLabel: "GPU 1 · RTX 4090",
              systemLabel: "display & system",
              totalGb: 24,
              minGb: 4,
              maxGb: 23,
              stepGb: 1,
              autoMaxGb: 22,
              tightHeadroomGb: 2,
              active: true,
              isCustom: true,
              configuredMaxGb: 16,
              leftForSystemGb: 8,
              gpuIndex: 0,
              gpuDeviceId: "cuda:0",
              sharePercent: 67,
            },
            {
              domainId: "gpu-1",
              kind: "PhysicalDevice",
              label: "GPU 2 · NVIDIA GeForce RTX 4090",
              shortLabel: "GPU 2 · RTX 4090",
              systemLabel: "display & system",
              totalGb: 24,
              minGb: 4,
              maxGb: 23,
              stepGb: 1,
              autoMaxGb: 22,
              tightHeadroomGb: 2,
              active: false,
              isCustom: false,
              configuredMaxGb: 22,
              leftForSystemGb: 2,
              gpuIndex: 1,
              gpuDeviceId: "cuda:1",
            },
          ],
        }}
      />,
    )
    expect(html).toContain("GPUs &amp; memory")
    expect(html).toContain("· 67% share")
    expect(html).toContain("Off")
    // Only 1 range slider rendered since GPU 2 is Off
    const sliders = html.match(/type="range"/g) ?? []
    expect(sliders).toHaveLength(1)
  })

  it("computes sane slider bounds and preserves per-GPU overrides when building payload", () => {
    const bounds = computeSliderBounds(64 * GiB, "UnifiedMemory", 48 * GiB)
    expect(bounds.totalGb).toBe(64)
    expect(bounds.autoMaxGb).toBe(48)
    expect(bounds.minGb).toBe(8)
    expect(bounds.maxGb).toBe(60)

    const payload = buildMemoryLimitsPayload(
      [
        {
          domainId: "gpu-0",
          kind: "PhysicalDevice",
          label: "GPU 1",
          shortLabel: "GPU 1",
          systemLabel: "display & system",
          totalBytes: 24 * GiB,
          bounds: computeSliderBounds(24 * GiB, "PhysicalDevice"),
          gpuIndex: 0,
          gpuDeviceId: "cuda:0",
          physicalDeviceId: "uuid:11111111111111111111111111111111",
          appliedActive: true,
          appliedMaxBytes: null,
          appliedReserveBytes: null,
        },
        {
          domainId: "gpu-1",
          kind: "PhysicalDevice",
          label: "GPU 2",
          shortLabel: "GPU 2",
          systemLabel: "display & system",
          totalBytes: 24 * GiB,
          bounds: computeSliderBounds(24 * GiB, "PhysicalDevice"),
          gpuIndex: 1,
          gpuDeviceId: "cuda:1",
          physicalDeviceId: "uuid:22222222222222222222222222222222",
          appliedActive: false,
          appliedMaxBytes: 12 * GiB,
          appliedReserveBytes: null,
        },
      ],
      {
        devices: {
          "uuid:22222222222222222222222222222222": { maxBytes: 12 * GiB },
        },
      },
      {
        "gpu-0": 16 * GiB,
        "gpu-1": 12 * GiB,
      },
    )
    expect(payload).toEqual({
      devices: {
        "uuid:11111111111111111111111111111111": { maxBytes: 16 * GiB },
        "uuid:22222222222222222222222222222222": { maxBytes: 12 * GiB },
      },
    })
  })

  it("orders multi-GPU memory-limit domains and machineView GPUs consistently with active GPU first (#588)", () => {
    const uuidA = LocalInferenceAcceleratorIdSchema.make("uuid:aaaa")
    const uuidB = LocalInferenceAcceleratorIdSchema.make("uuid:bbbb")
    const devA = LocalInferenceDeviceIdSchema.make("vulkan:0")
    const devB = LocalInferenceDeviceIdSchema.make("vulkan:1")
    const vramA = LocalInferenceMemoryDomainIdSchema.make("vram-a")
    const vramB = LocalInferenceMemoryDomainIdSchema.make("vram-b")
    const sys = LocalInferenceMemoryDomainIdSchema.make("system")
    const hw: LocalInferenceHardware = {
      platform: "Linux",
      architecture: "X64",
      productName: Option.some("Dual AMD Box"),
      identity: { _tag: "Unavailable", formFactor: "Desktop" },
      processor: Option.some("AMD Ryzen 9 9950X"),
      chipCores: 16,
      logicalCpus: 32,
      cpuPoolCores: 16,
      totalSystemMemoryBytes: 64 * GiB,
      accelerators: [
        { acceleratorId: uuidA, name: "AMD Radeon RX 7900 XTX", executors: [{ deviceId: devA, backend: "vulkan", memoryDomainIds: [vramA] }] },
        { acceleratorId: uuidB, name: "AMD Radeon RX 7900 XTX", executors: [{ deviceId: devB, backend: "vulkan", memoryDomainIds: [vramB] }] },
      ],
      activeDeviceId: devB,
      activeDeviceIds: [devB],
      deviceSelectionMode: "custom",
      memoryDomains: [
        { memoryDomainId: sys, kind: "System", totalBytes: 64 * GiB, availableBytes: Option.some(48 * GiB) },
        { memoryDomainId: vramA, kind: "PhysicalDevice", totalBytes: 24 * GiB, availableBytes: Option.some(23 * GiB), physicalDeviceId: uuidA },
        { memoryDomainId: vramB, kind: "PhysicalDevice", totalBytes: 24 * GiB, availableBytes: Option.some(22 * GiB), physicalDeviceId: uuidB },
      ],
      modelStorage: Option.some({ freeBytes: 500 * GiB }),
    }

    const machine = machineView(hw)
    expect(machine.gpus.map(g => [g.id, g.active])).toEqual([
      [devB, true],
      [devA, false],
    ])

    const domains = buildMemoryLimitDomains(hw, { devices: { [uuidB]: { maxBytes: 8 * GiB } } })
    expect(domains.filter(d => d.kind === "PhysicalDevice").map(d => ({
      label: d.label,
      physicalDeviceId: d.physicalDeviceId,
      gpuDeviceId: d.gpuDeviceId,
      appliedActive: d.appliedActive,
      appliedMaxBytes: d.appliedMaxBytes,
    }))).toEqual([
      {
        label: "GPU 1 · AMD Radeon RX 7900 XTX",
        physicalDeviceId: uuidB,
        gpuDeviceId: devB,
        appliedActive: true,
        appliedMaxBytes: 8 * GiB,
      },
      {
        label: "GPU 2 · AMD Radeon RX 7900 XTX",
        physicalDeviceId: uuidA,
        gpuDeviceId: devA,
        appliedActive: false,
        appliedMaxBytes: null,
      },
    ])
  })

  it("clears shared vram cap when setting one GPU to Auto on multi-GPU while keeping the other GPU capped", () => {
    const gpu0Uuid = LocalInferenceAcceleratorIdSchema.make("uuid:11111111111111111111111111111111")
    const gpu1Uuid = LocalInferenceAcceleratorIdSchema.make("uuid:22222222222222222222222222222222")
    const dualGpuHardware: LocalInferenceHardware = {
      platform: "Linux",
      architecture: "X64",
      productName: Option.none(),
      identity: { _tag: "Unavailable", formFactor: "Desktop" },
      processor: Option.some("AMD Threadripper PRO 7965WX"),
      chipCores: 24,
      logicalCpus: 48,
      cpuPoolCores: 24,
      totalSystemMemoryBytes: 128 * GiB,
      activeDeviceId: LocalInferenceDeviceIdSchema.make("cuda:0"),
      activeDeviceIds: [
        LocalInferenceDeviceIdSchema.make("cuda:0"),
        LocalInferenceDeviceIdSchema.make("cuda:1"),
      ],
      deviceSelectionMode: "automatic",
      interconnect: "nvlink",
      modelStorage: Option.none(),
      accelerators: [
        {
          acceleratorId: gpu0Uuid,
          name: "NVIDIA GeForce RTX 4090",
          executors: [
            {
              deviceId: LocalInferenceDeviceIdSchema.make("cuda:0"),
              backend: "cuda",
              memoryDomainIds: [LocalInferenceMemoryDomainIdSchema.make("gpu-0")],
            },
          ],
        },
        {
          acceleratorId: gpu1Uuid,
          name: "NVIDIA GeForce RTX 4090",
          executors: [
            {
              deviceId: LocalInferenceDeviceIdSchema.make("cuda:1"),
              backend: "cuda",
              memoryDomainIds: [LocalInferenceMemoryDomainIdSchema.make("gpu-1")],
            },
          ],
        },
      ],
      memoryDomains: [
        {
          memoryDomainId: LocalInferenceMemoryDomainIdSchema.make("gpu-0"),
          kind: "PhysicalDevice",
          totalBytes: 24 * GiB,
          availableBytes: Option.none(),
          physicalDeviceId: gpu0Uuid,
          configuredLimit: { maxBytes: 12 * GiB },
        },
        {
          memoryDomainId: LocalInferenceMemoryDomainIdSchema.make("gpu-1"),
          kind: "PhysicalDevice",
          totalBytes: 24 * GiB,
          availableBytes: Option.none(),
          physicalDeviceId: gpu1Uuid,
          configuredLimit: { maxBytes: 12 * GiB },
        },
        {
          memoryDomainId: LocalInferenceMemoryDomainIdSchema.make("host"),
          kind: "System",
          totalBytes: 128 * GiB,
          availableBytes: Option.none(),
        },
      ],
    }

    const sharedVramLimits = { vram: { maxBytes: 12 * GiB } }
    const metas = buildMemoryLimitDomains(dualGpuHardware, sharedVramLimits)
    expect(metas.map(m => [m.domainId, m.appliedMaxBytes])).toEqual([
      ["gpu-0", 12 * GiB],
      ["gpu-1", 12 * GiB],
      ["host", null],
    ])

    // Full draft: GPU 1 switched to Auto (null), GPU 2 kept at 12 GiB.
    const payload = buildMemoryLimitsPayload(metas, sharedVramLimits, {
      "gpu-0": null,
      "gpu-1": 12 * GiB,
      host: null,
    })
    expect(payload).toEqual({
      devices: {
        [gpu1Uuid]: { maxBytes: 12 * GiB },
      },
    })

    // Rebuilding domains with the saved payload (even before hardware.configuredLimit refreshes)
    // must keep GPU 1 Auto and GPU 2 capped at 12 GiB.
    const reloaded = buildMemoryLimitDomains(dualGpuHardware, payload)
    expect(reloaded.map(m => [m.domainId, m.appliedMaxBytes])).toEqual([
      ["gpu-0", null],
      ["gpu-1", 12 * GiB],
      ["host", null],
    ])

    // Partial draft (only GPU 1 specified as Auto): GPU 2 still keeps its 12 GiB cap.
    const partialPayload = buildMemoryLimitsPayload(metas, sharedVramLimits, { "gpu-0": null })
    expect(partialPayload).toEqual({
      devices: {
        [gpu1Uuid]: { maxBytes: 12 * GiB },
      },
    })

    // Setting both GPUs to Auto while keeping System RAM capped clears vram cleanly.
    const hostPlusVram = { host: { maxBytes: 64 * GiB }, vram: { maxBytes: 12 * GiB } }
    const hostPlusVramMetas = buildMemoryLimitDomains(dualGpuHardware, hostPlusVram)
    expect(
      buildMemoryLimitsPayload(hostPlusVramMetas, hostPlusVram, {
        "gpu-0": null,
        "gpu-1": null,
        host: 64 * GiB,
      }),
    ).toEqual({
      host: { maxBytes: 64 * GiB },
    })

    // Shared vram with both maxBytes and reserveBytes preserves reserveBytes on both GPUs.
    const sharedWithReserve = { vram: { maxBytes: 12 * GiB, reserveBytes: 2 * GiB } }
    const reserveMetas = buildMemoryLimitDomains(dualGpuHardware, sharedWithReserve)
    const reservePayload = buildMemoryLimitsPayload(reserveMetas, sharedWithReserve, {
      "gpu-0": null,
      "gpu-1": 12 * GiB,
      host: null,
    })
    expect(reservePayload).toEqual({
      vram: { reserveBytes: 2 * GiB },
      devices: {
        [gpu1Uuid]: { maxBytes: 12 * GiB, reserveBytes: 2 * GiB },
      },
    })

    // Editing only System RAM leaves shared vram intact without needlessly expanding into devices.
    expect(
      buildMemoryLimitsPayload(metas, sharedVramLimits, {
        "gpu-0": 12 * GiB,
        "gpu-1": 12 * GiB,
        host: 64 * GiB,
      }),
    ).toEqual({
      host: { maxBytes: 64 * GiB },
      vram: { maxBytes: 12 * GiB },
    })
  })

  it("sends custom mode when enabling a secondary-backend GPU that Automatic excluded (#854)", () => {
    const rtxUuid = LocalInferenceAcceleratorIdSchema.make("uuid:3060")
    const quadroUuid = LocalInferenceAcceleratorIdSchema.make("uuid:p5000")
    const rtxDev = LocalInferenceDeviceIdSchema.make("cuda:0")
    const quadroDev = LocalInferenceDeviceIdSchema.make("vulkan:1")
    const vramRtx = LocalInferenceMemoryDomainIdSchema.make("vram-rtx")
    const vramQuadro = LocalInferenceMemoryDomainIdSchema.make("vram-quadro")
    const sys = LocalInferenceMemoryDomainIdSchema.make("system")
    const mixedHw: LocalInferenceHardware = {
      platform: "Windows",
      architecture: "X64",
      productName: Option.none(),
      identity: { _tag: "Unavailable", formFactor: "Desktop" },
      processor: Option.some("AMD Ryzen 9"),
      chipCores: 12,
      logicalCpus: 24,
      cpuPoolCores: 12,
      totalSystemMemoryBytes: 64 * GiB,
      accelerators: [
        { acceleratorId: rtxUuid, name: "NVIDIA GeForce RTX 3060", executors: [{ deviceId: rtxDev, backend: "cuda", memoryDomainIds: [vramRtx] }] },
        { acceleratorId: quadroUuid, name: "Quadro P5000", executors: [{ deviceId: quadroDev, backend: "vulkan", memoryDomainIds: [vramQuadro] }] },
      ],
      activeDeviceId: rtxDev,
      activeDeviceIds: [rtxDev],
      deviceSelectionMode: "automatic",
      memoryDomains: [
        { memoryDomainId: sys, kind: "System", totalBytes: 64 * GiB, availableBytes: Option.some(48 * GiB) },
        { memoryDomainId: vramRtx, kind: "PhysicalDevice", totalBytes: 12 * GiB, availableBytes: Option.some(11 * GiB), physicalDeviceId: rtxUuid },
        { memoryDomainId: vramQuadro, kind: "PhysicalDevice", totalBytes: 16 * GiB, availableBytes: Option.some(15 * GiB), physicalDeviceId: quadroUuid },
      ],
      modelStorage: Option.some({ freeBytes: 500 * GiB }),
    }

    const metas = buildMemoryLimitDomains(mixedHw, {})
    const allGpuIds = [rtxDev as string, quadroDev as string]
    const appliedAuto: MemoryLimitsDraftState = {
      gpuSelectionMode: "automatic",
      enabledGpuDeviceIds: [rtxDev as string],
      maxBytesByDomain: { [vramRtx]: null, [vramQuadro]: null, [sys]: null },
    }

    // Enabling GPU 2 (Quadro P5000 on Vulkan) must send custom mode with BOTH
    // GPUs instead of falling back to automatic (which would drop GPU 2 again).
    const enabledBoth = toggleGpuInDraft(appliedAuto, appliedAuto, quadroDev as string, true)
    expect(enabledBoth.gpuSelectionMode).toBe("custom")
    expect(enabledBoth.enabledGpuDeviceIds).toEqual([rtxDev, quadroDev])
    expect(planMemoryLimitsApply(enabledBoth, appliedAuto, metas, {})).toEqual({
      gpuDevices: { mode: "custom", deviceIds: [rtxDev, quadroDev] },
    })

    // Toggling GPU 2 back off before applying restores unedited Automatic state.
    const reverted = toggleGpuInDraft(enabledBoth, appliedAuto, quadroDev as string, false)
    expect(reverted.gpuSelectionMode).toBe("automatic")
    expect(planMemoryLimitsApply(reverted, appliedAuto, metas, {})).toEqual({})

    // When already in custom mode with both GPUs enabled, Reset to Auto must
    // still emit `{ mode: "automatic", deviceIds: [] }`.
    const appliedCustomBoth: MemoryLimitsDraftState = {
      gpuSelectionMode: "custom",
      enabledGpuDeviceIds: [rtxDev as string, quadroDev as string],
      maxBytesByDomain: { [vramRtx]: null, [vramQuadro]: null, [sys]: null },
    }
    const resetDraft = resetDraftToAuto(metas, appliedCustomBoth, allGpuIds)
    expect(resetDraft.gpuSelectionMode).toBe("automatic")
    expect(planMemoryLimitsApply(resetDraft, appliedCustomBoth, metas, {})).toEqual({
      gpuDevices: { mode: "automatic", deviceIds: [] },
      memoryLimits: {},
    })
  })

  it("migrates single-GPU per-device reserveBytes onto vram and removes devices[id] so slider edits cannot be shadowed (#975)", () => {
    const gpuUuid = "uuid:11111111111111111111111111111111"
    const singleGpuMetas = [
      {
        domainId: "gpu-0",
        kind: "PhysicalDevice" as const,
        label: "NVIDIA GeForce RTX 4060 Ti",
        shortLabel: "RTX 4060 Ti",
        systemLabel: "display & system",
        totalBytes: 16 * GiB,
        bounds: computeSliderBounds(16 * GiB, "PhysicalDevice"),
        gpuIndex: 0,
        gpuDeviceId: "cuda:0",
        physicalDeviceId: gpuUuid,
        appliedActive: true,
        appliedMaxBytes: 10 * GiB,
        appliedReserveBytes: 2 * GiB,
      },
      {
        domainId: "host",
        kind: "System" as const,
        label: "System RAM",
        shortLabel: "System RAM",
        systemLabel: "Linux & other apps",
        totalBytes: 64 * GiB,
        bounds: computeSliderBounds(64 * GiB, "System"),
        appliedActive: true,
        appliedMaxBytes: null,
        appliedReserveBytes: null,
      },
    ]

    // CLI set both maxBytes and reserveBytes on --device 1; editing the Desktop slider to 12 GiB
    // must migrate reserveBytes onto vram and delete devices[gpuUuid] completely.
    expect(
      buildMemoryLimitsPayload(
        singleGpuMetas,
        { devices: { [gpuUuid]: { maxBytes: 10 * GiB, reserveBytes: 2 * GiB } } },
        { "gpu-0": 12 * GiB, host: null },
      ),
    ).toEqual({
      vram: { maxBytes: 12 * GiB, reserveBytes: 2 * GiB },
    })

    // Reserve-only per-device override from CLI: editing slider to 12 GiB migrates reserve and removes devices[gpuUuid].
    expect(
      buildMemoryLimitsPayload(
        singleGpuMetas,
        { devices: { [gpuUuid]: { reserveBytes: 2 * GiB } } },
        { "gpu-0": 12 * GiB, host: null },
      ),
    ).toEqual({
      vram: { maxBytes: 12 * GiB, reserveBytes: 2 * GiB },
    })

    // Existing vram.reserveBytes takes precedence over migrating devices[gpuUuid].reserveBytes, and devices[gpuUuid] is still removed.
    expect(
      buildMemoryLimitsPayload(
        singleGpuMetas,
        {
          vram: { maxBytes: 14 * GiB, reserveBytes: 1 * GiB },
          devices: { [gpuUuid]: { maxBytes: 10 * GiB, reserveBytes: 2 * GiB } },
        },
        { "gpu-0": 12 * GiB, host: null },
      ),
    ).toEqual({
      vram: { maxBytes: 12 * GiB, reserveBytes: 1 * GiB },
    })

    // Clearing the slider back to Auto migrates reserveBytes onto vram and removes devices[gpuUuid].
    expect(
      buildMemoryLimitsPayload(
        singleGpuMetas,
        { devices: { [gpuUuid]: { maxBytes: 10 * GiB, reserveBytes: 2 * GiB } } },
        { "gpu-0": null, host: null },
      ),
    ).toEqual({
      vram: { reserveBytes: 2 * GiB },
    })
  })
})

it("localizes memory summaries and preserves exact capacities", () => {
  const tr = (key: Parameters<typeof translateUi>[1], params?: Parameters<typeof translateUi>[2]) => translateUi("ko", key, params)
  expect(localizeMemorySummary("Automatic", tr)).toBe(translateUi("ko", "Automatic"))
  expect(localizeMemorySummary("Keep 4 GiB free", tr)).toContain("4 GiB")
  expect(localizeMemorySummary("GPU 1 16 GB · RAM 24 GB", tr)).toBe("GPU 1 16 GB · RAM 24 GB")
})
