import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Cause, Option } from "effect"
import { ServerSettingsFailed, type LocalInferenceHardware } from "@magnitudedev/sdk"
import { useAgentClient } from "@magnitudedev/client-common"
import { useRemoteAccess } from "../../remote-access"
import { machineView } from "./machine"
import type { MachineGpuPickerProps } from "./parts"

const FALLBACK_GPU_ERROR = "Couldn’t update GPU selection. Try again."

/** Extracts a user-facing error message from the `SetGpuDevices` mutation result, clearing while in flight. */
export function gpuPickerErrorMessage(result: Result.Result<unknown, unknown>): string | null {
  if (result.waiting || !Result.isFailure(result)) return null
  const refusal = Option.flatMap(Cause.failureOption(result.cause), error =>
    error instanceof ServerSettingsFailed && error.message.trim().length > 0
      ? Option.some(error.message)
      : Option.none(),
  )
  return Option.getOrElse(refusal, () => FALLBACK_GPU_ERROR)
}

/**
 * Live GPU selection controller shared by Onboarding and Settings.
 * Returns undefined on machines with 0 or 1 discrete GPUs so the Manage control stays hidden.
 */
export function useMachineGpuPicker(
  hardware: LocalInferenceHardware | null,
): MachineGpuPickerProps | undefined {
  const { remote } = useRemoteAccess()
  const client = useAgentClient()
  const setGpuDevices = useAtomSet(client.Configuration.SetGpuDevices)
  const updating = useAtomValue(client.Configuration.SetGpuDevices)
  if (remote || !hardware) return undefined
  const view = machineView(hardware)
  if (view.gpus.length < 2) return undefined

  const mode = view.gpuMode ?? "automatic"
  const pending = updating.waiting
  const error = gpuPickerErrorMessage(updating)
  const activeIds = view.gpus
    .filter(gpu => gpu.active !== false && !gpu.unavailableReason && gpu.id)
    .map(gpu => gpu.id!)

  return {
    mode,
    pending,
    error,
    onModeChange: nextMode => {
      if (pending) return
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
      if (pending) return
      const next = enabled
        ? [...new Set([...activeIds, gpuId])]
        : activeIds.filter(id => id !== gpuId)
      if (next.length === 0) return
      setGpuDevices({ mode: "custom", deviceIds: next })
    },
  }
}
