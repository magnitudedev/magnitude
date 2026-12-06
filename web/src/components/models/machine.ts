import { Option } from "effect"
import type { LocalInferenceHardware } from "@magnitudedev/sdk"
import { deriveHardwareRoles, formatLocalInferenceBackend } from "@magnitudedev/client-common"
import { hardwarePresentation } from "../hardware-photos"
import type { MachineView } from "./view"

/** The machine card's view of the service's hardware report, the machine's identity among it. */
export const machineView = (hardware: LocalInferenceHardware): MachineView => {
  const domains = new Map(hardware.memoryDomains.map(domain => [domain.memoryDomainId, domain]))
  const activeIds = new Set(
    hardware.activeDeviceIds && hardware.activeDeviceIds.length > 0
      ? hardware.activeDeviceIds
      : [hardware.activeDeviceId],
  )
  const gpus = hardware.accelerators.flatMap(accelerator => {
    const own = accelerator.executors.flatMap(executor => executor.memoryDomainIds)
      .filter((id, index, ids) => ids.indexOf(id) === index)
      .flatMap(id => { const domain = domains.get(id); return domain?.kind === "PhysicalDevice" ? [domain] : [] })
    if (own.length === 0) return []
    const activeExecutor = accelerator.executors.find(executor => activeIds.has(executor.deviceId))
    const primaryExecutor = activeExecutor ?? accelerator.executors[0]
    return [{
      id: primaryExecutor?.deviceId,
      name: accelerator.name,
      memoryBytes: own.reduce((sum, domain) => sum + domain.totalBytes, 0),
      active: activeExecutor !== undefined,
      backend: primaryExecutor ? formatLocalInferenceBackend(primaryExecutor.backend) : undefined,
      serving: accelerator.executors.some(executor => executor.deviceId === hardware.activeDeviceId),
    }]
  })
  const unified = hardware.memoryDomains.find(domain => domain.kind === "UnifiedMemory")
  const presentation = hardwarePresentation(hardware.identity, gpus.map(gpu => gpu.name), hardware.processor)
  return {
    name: Option.getOrElse(presentation.name, () => deriveHardwareRoles(hardware).machineName),
    chip: Option.getOrNull(hardware.processor),
    photo: Option.getOrNull(presentation.photo),
    unifiedMemoryBytes: unified?.totalBytes ?? null,
    gpus: gpus.map(({ id, name, memoryBytes, active, backend }) => ({
      ...(id !== undefined ? { id } : {}),
      name,
      memoryBytes,
      active,
      ...(backend !== undefined ? { backend } : {}),
    })),
    servingGpu: Math.max(0, gpus.findIndex(gpu => gpu.serving)),
    gpuMode: hardware.deviceSelectionMode ?? "automatic",
    interconnect: hardware.interconnect ?? null,
    ramBytes: hardware.totalSystemMemoryBytes,
    freeDiskBytes: Option.getOrNull(Option.map(hardware.modelStorage, storage => storage.freeBytes)),
  }
}
