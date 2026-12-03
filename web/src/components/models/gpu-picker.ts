import { useAtomSet } from "@effect-atom/atom-react"
import type { LocalInferenceHardware } from "@magnitudedev/sdk"
import { useAgentClient } from "@magnitudedev/client-common"
import { machineView } from "./machine"
import type { MachineGpuPickerProps } from "./parts"

/**
 * Live GPU selection controller shared by Onboarding and Settings.
 * Returns undefined on machines with 0 or 1 discrete GPUs so the Manage control stays hidden.
 */
export function useMachineGpuPicker(
  hardware: LocalInferenceHardware | null,
): MachineGpuPickerProps | undefined {
  const client = useAgentClient()
  const setGpuDevices = useAtomSet(client.Configuration.SetGpuDevices)
  if (!hardware) return undefined
  const view = machineView(hardware)
  if (view.gpus.length < 2) return undefined

  const mode = view.gpuMode ?? "automatic"
  const activeIds = view.gpus
    .filter(gpu => gpu.active !== false && !gpu.unavailableReason && gpu.id)
    .map(gpu => gpu.id!)

  return {
    mode,
    onModeChange: nextMode => {
      if (nextMode === "automatic") {
        setGpuDevices({ mode: "automatic", deviceIds: [] })
      } else {
        const fallbackIds = activeIds.length > 0
          ? activeIds
          : view.gpus.flatMap(gpu => gpu.id ? [gpu.id] : [])
        if (fallbackIds.length > 0) {
          setGpuDevices({ mode: "custom", deviceIds: fallbackIds })
        }
      }
    },
    onToggleGpu: (gpuId, enabled) => {
      const next = enabled
        ? [...new Set([...activeIds, gpuId])]
        : activeIds.filter(id => id !== gpuId)
      if (next.length === 0) return
      setGpuDevices({ mode: "custom", deviceIds: next })
    },
  }
}
