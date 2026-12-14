import { Option } from "effect"
import {
  deriveHardwareRoles,
  formatContext,
  formatLocalInferenceBackend,
  formatMemoryCapacity,
} from "@magnitudedev/client-common"
import type { LocalInferenceHardware } from "@magnitudedev/sdk"

export { formatContext }

/** Command arguments must select the exact rung, even when its display label is rounded. */
export const formatContextArgument = (tokens: number): string =>
  tokens % 1_024 === 0 ? formatContext(tokens).toLowerCase() : String(tokens)

export interface LocalHardwarePresentation {
  readonly system: { readonly name: string; readonly details: readonly string[] }
  readonly accelerators: readonly { readonly name: string; readonly details: string }[]
}

const count = (value: number, noun: string) => `${value} ${noun}${value === 1 ? "" : "s"}`

export const formatInterconnect = (interconnect: LocalInferenceHardware["interconnect"]): string | null => {
  switch (interconnect) {
    case "nvlink": return "NVLink"
    case "pcie_p2p": return "PCIe P2P"
    case "pcie": return "PCIe"
    default: return null
  }
}

export const describeLocalHardware = (
  hardware: LocalInferenceHardware,
): LocalHardwarePresentation => {
  const roles = deriveHardwareRoles(hardware)
  // With unified memory, the device in use is the system memory line's GPU.
  const [first] = roles.devices
  const unifiedGpu = roles.unifiedMemory && first?.role._tag === "InUse" ? first.role : undefined
  const discreteDevices = roles.devices.slice(unifiedGpu === undefined ? 0 : 1)
  const activeDiscrete = discreteDevices.filter(({ role }) => role._tag === "InUse")
  const dedicatedDiscrete = discreteDevices.filter(({ dedicatedMemoryBytes }) => Option.isSome(dedicatedMemoryBytes))
  const interconnect = formatInterconnect(hardware.interconnect)
  const poolLine = activeDiscrete.length > 1 || dedicatedDiscrete.length > 1 || hardware.deviceSelectionMode === "custom"
    ? [
        `${activeDiscrete.length} of ${discreteDevices.length} GPUs active (${hardware.deviceSelectionMode ?? "automatic"})`,
        ...(activeDiscrete.length > 1 && interconnect !== null ? [interconnect] : []),
      ].join(" · ")
    : null
  const memoryLabel = roles.unifiedMemory
    && hardware.unifiedGpuCapacityBytes !== undefined
    && hardware.unifiedGpuCapacityBytes < hardware.totalSystemMemoryBytes
    ? `${formatMemoryCapacity(hardware.totalSystemMemoryBytes)} unified memory (${formatMemoryCapacity(hardware.unifiedGpuCapacityBytes)} GPU)`
    : `${formatMemoryCapacity(hardware.totalSystemMemoryBytes)} ${roles.unifiedMemory ? "unified" : "system"} memory`
  return {
    system: {
      name: roles.machineName,
      details: [
        `${hardware.platform === "MacOS" ? "macOS" : hardware.platform} · ${hardware.architecture === "Arm64" ? "ARM64" : "x86-64"} · CPU inference on ${count(hardware.cpuPoolCores, "core")}, ${count(hardware.logicalCpus, "logical CPU")}`,
        `${memoryLabel}${unifiedGpu === undefined ? "" : ` · ${formatLocalInferenceBackend(unifiedGpu.backend)} GPU acceleration · in use`}`,
        ...(poolLine !== null ? [poolLine] : []),
        ...(hardware.gpuUnusedReason !== undefined
          ? [
              roles.devices.some(({ role }) => role._tag === "InUse")
                ? `Preferred backend unavailable: ${hardware.gpuUnusedReason}`
                : `GPU unavailable: ${hardware.gpuUnusedReason}`,
            ]
          : []),
      ],
    },
    accelerators: discreteDevices.map(({ accelerator, role, dedicatedMemoryBytes, placesOnHost }) => ({
      name: accelerator.name.trim() || "GPU",
      details: [
        Option.match(dedicatedMemoryBytes, {
          onNone: () => "shares system memory",
          onSome: bytes => `${formatMemoryCapacity(bytes)} VRAM${placesOnHost ? " + shared system RAM" : ""}`,
        }),
        ...(role._tag === "InUse" ? [`${formatLocalInferenceBackend(role.backend)} acceleration`, "in use"] : ["available"]),
      ].join(" · "),
    })),
  }
}
