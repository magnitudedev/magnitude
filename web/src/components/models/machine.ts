import { Option } from "effect"
import type { LocalInferenceHardware } from "@magnitudedev/sdk"
import { deriveHardwareRoles, formatLocalInferenceBackend, orderedHardwareDevices } from "@magnitudedev/client-common"
import { hardwarePresentation } from "../hardware-photos"
import type { MachineView } from "./view"

/** The machine card's view of the service's hardware report, the machine's identity among it. */
export const machineView = (hardware: LocalInferenceHardware): MachineView => {
  const gpus = orderedHardwareDevices(hardware).flatMap(device => {
    if (Option.isNone(device.dedicatedMemoryBytes)) return []
    return [{
      id: device.deviceId,
      name: device.accelerator.name,
      memoryBytes: device.dedicatedMemoryBytes.value,
      active: device.active,
      backend: device.primaryExecutor ? formatLocalInferenceBackend(device.primaryExecutor.backend) : undefined,
      serving: device.accelerator.executors.some(executor => executor.deviceId === hardware.activeDeviceId),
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
