import { useEffect, useMemo, useState } from "react"
import { Result, useAtomSet, useAtomValue } from "@effect-atom/atom-react"
import { Cause, Option } from "effect"
import {
  ServerSettingsFailed,
  type LocalInferenceHardware,
  type MemoryLimitsSettings,
  type StoreMemoryLimit,
} from "@magnitudedev/sdk"
import { formatMemoryCapacity, orderedPhysicalMemoryDomains, useAgentClient } from "@magnitudedev/client-common"
import type { MachineMemoryLimitDomain, MachineMemoryLimitsProps } from "./parts"

const GIB = 1024 ** 3
const MIN_LIMIT_BYTES = 512 * 1024 ** 2
const FALLBACK_MEMORY_LIMITS_ERROR = "Couldn’t update memory limits. Try again."

export function memoryLimitsErrorMessage(result: Result.Result<unknown, unknown>): string | null {
  if (result.waiting || !Result.isFailure(result)) return null
  const refusal = Option.flatMap(Cause.failureOption(result.cause), error =>
    error instanceof ServerSettingsFailed && error.message.trim().length > 0
      ? Option.some(error.message)
      : Option.none(),
  )
  return Option.getOrElse(refusal, () => FALLBACK_MEMORY_LIMITS_ERROR)
}

const platformOsLabel = (platform: LocalInferenceHardware["platform"]): string => {
  switch (platform) {
    case "MacOS": return "macOS"
    case "Windows": return "Windows"
    case "Linux": return "Linux"
  }
}

const shortGpuLabel = (name: string): string =>
  name.replace(/^NVIDIA\s+GeForce\s+/i, "").replace(/^AMD\s+Radeon\s+/i, "").trim() || name

const roundToStep = (value: number, step: number): number =>
  Math.round(value / step) * step

interface DomainBounds {
  readonly totalGb: number
  readonly minGb: number
  readonly maxGb: number
  readonly stepGb: number
  readonly autoMaxGb: number
  readonly tightHeadroomGb: number
}

export function computeSliderBounds(
  totalBytes: number,
  kind: "UnifiedMemory" | "System" | "PhysicalDevice",
  autoBytesHint?: number,
): DomainBounds {
  const totalGb = Math.max(1, Math.round(totalBytes / GIB))
  const stepGb = totalGb >= 128 ? 2 : 1
  const minGb = kind === "PhysicalDevice"
    ? Math.max(1, Math.min(4, Math.floor(totalGb / 4)))
    : Math.max(1, Math.min(8, Math.floor(totalGb / 4)))
  const topMargin = kind === "PhysicalDevice"
    ? (totalGb > 4 ? 1 : 0)
    : Math.max(1, Math.min(4, Math.round(totalGb * 0.06)))
  const rawMax = Math.max(minGb, totalGb - topMargin)
  // Rounding up to the next slider step would consume the reserved headroom.
  const maxGb = minGb + Math.floor((rawMax - minGb) / stepGb) * stepGb

  const defaultAutoGb = kind === "PhysicalDevice"
    ? Math.max(minGb, totalGb - Math.min(2, Math.max(1, Math.round(totalGb * 0.08))))
    : Math.max(minGb, Math.round(totalGb * 0.75))
  const hintGb = autoBytesHint !== undefined && autoBytesHint > 0
    ? Math.round(autoBytesHint / GIB)
    : defaultAutoGb
  const autoMaxGb = Math.max(minGb, Math.min(maxGb, roundToStep(hintGb, stepGb)))
  const tightHeadroomGb = kind === "PhysicalDevice"
    ? Math.max(1, Math.min(2, Math.round(totalGb * 0.1)))
    : Math.max(2, Math.min(12, Math.round(totalGb * 0.125)))

  return { totalGb, minGb, maxGb, stepGb, autoMaxGb, tightHeadroomGb }
}

export interface MemoryLimitsDraftState {
  readonly gpuSelectionMode: "automatic" | "custom"
  readonly enabledGpuDeviceIds: readonly string[]
  /** Keyed by domainId (`null` means Automatic). */
  readonly maxBytesByDomain: Readonly<Record<string, number | null>>
  readonly resetAll?: boolean
}

const sameDeviceIdSet = (a: readonly string[], b: readonly string[]): boolean =>
  JSON.stringify([...a].sort()) === JSON.stringify([...b].sort())

const draftSignature = (draft: MemoryLimitsDraftState): string =>
  JSON.stringify({
    gpuSelectionMode: draft.gpuSelectionMode,
    enabledGpuDeviceIds: [...draft.enabledGpuDeviceIds].sort(),
    maxBytesByDomain: Object.fromEntries(
      Object.entries(draft.maxBytesByDomain).sort(([a], [b]) => a.localeCompare(b)),
    ),
    resetAll: Boolean(draft.resetAll),
  })

export function toggleGpuInDraft(
  prev: MemoryLimitsDraftState,
  appliedDraft: MemoryLimitsDraftState,
  gpuDeviceId: string,
  nextEnabled: boolean,
): MemoryLimitsDraftState {
  const nextIds = nextEnabled
    ? [...new Set([...prev.enabledGpuDeviceIds, gpuDeviceId])]
    : prev.enabledGpuDeviceIds.filter(id => id !== gpuDeviceId)
  if (nextIds.length === 0) return prev
  const matchesAppliedAuto = appliedDraft.gpuSelectionMode === "automatic"
    && sameDeviceIdSet(nextIds, appliedDraft.enabledGpuDeviceIds)
  return {
    ...prev,
    gpuSelectionMode: matchesAppliedAuto ? "automatic" : "custom",
    enabledGpuDeviceIds: nextIds,
    resetAll: false,
  }
}

export function resetDraftToAuto(
  metas: readonly ResolvedDomainMeta[],
  appliedDraft: MemoryLimitsDraftState,
  allGpuDeviceIds: readonly string[],
): MemoryLimitsDraftState {
  const resetMax: Record<string, number | null> = {}
  for (const meta of metas) {
    resetMax[meta.domainId] = null
  }
  return {
    gpuSelectionMode: "automatic",
    enabledGpuDeviceIds: appliedDraft.gpuSelectionMode === "automatic"
      ? [...appliedDraft.enabledGpuDeviceIds]
      : [...allGpuDeviceIds],
    maxBytesByDomain: resetMax,
    resetAll: true,
  }
}

export interface MemoryLimitsApplyPlan {
  readonly gpuDevices?: { readonly mode: "automatic" | "custom"; readonly deviceIds: string[] }
  readonly memoryLimits?: MemoryLimitsSettings
}

export function planMemoryLimitsApply(
  draft: MemoryLimitsDraftState,
  appliedDraft: MemoryLimitsDraftState,
  metas: readonly ResolvedDomainMeta[],
  currentLimits: MemoryLimitsSettings,
): MemoryLimitsApplyPlan {
  const severalGpus = metas.filter(m => m.kind === "PhysicalDevice").length > 1
  const gpuSelectionDirty = severalGpus && (
    draft.gpuSelectionMode !== appliedDraft.gpuSelectionMode
    || !sameDeviceIdSet(draft.enabledGpuDeviceIds, appliedDraft.enabledGpuDeviceIds)
  )
  const limitsDirty = JSON.stringify(draft.maxBytesByDomain) !== JSON.stringify(appliedDraft.maxBytesByDomain)

  const gpuDevices = (gpuSelectionDirty || (Boolean(draft.resetAll) && appliedDraft.gpuSelectionMode !== "automatic"))
    ? draft.gpuSelectionMode === "automatic"
      ? { mode: "automatic" as const, deviceIds: [] }
      : { mode: "custom" as const, deviceIds: [...draft.enabledGpuDeviceIds] }
    : undefined

  const memoryLimits = (limitsDirty || Boolean(draft.resetAll))
    ? draft.resetAll
      ? {}
      : buildMemoryLimitsPayload(metas, currentLimits, draft.maxBytesByDomain)
    : undefined

  return {
    ...(gpuDevices !== undefined ? { gpuDevices } : {}),
    ...(memoryLimits !== undefined ? { memoryLimits } : {}),
  }
}

interface ResolvedDomainMeta {
  readonly domainId: string
  readonly kind: "UnifiedMemory" | "System" | "PhysicalDevice"
  readonly label: string
  readonly shortLabel: string
  readonly systemLabel: string
  readonly totalBytes: number
  readonly bounds: DomainBounds
  readonly gpuIndex?: number
  readonly gpuDeviceId?: string
  readonly physicalDeviceId?: string
  readonly appliedActive: boolean
  readonly appliedMaxBytes: number | null
  readonly appliedReserveBytes: number | null
}

export function buildMemoryLimitDomains(
  hardware: LocalInferenceHardware,
  limits: MemoryLimitsSettings | undefined,
): readonly ResolvedDomainMeta[] {
  const osLabel = platformOsLabel(hardware.platform)
  const orderedPhysical = orderedPhysicalMemoryDomains(hardware)
  const severalGpus = orderedPhysical.length > 1

  const gpuMetas: ResolvedDomainMeta[] = orderedPhysical.map(({ index, domain, device, physicalDeviceId }): ResolvedDomainMeta => {
    const rawName = device?.accelerator.name ?? `GPU ${index}`
    const shortName = shortGpuLabel(rawName)
    const shortLabel = severalGpus ? `GPU ${index} · ${shortName}` : shortName
    const label = severalGpus ? `GPU ${index} · ${rawName}` : rawName
    const perDevice = physicalDeviceId ? limits?.devices?.[physicalDeviceId] : undefined
    const effectiveConfig: StoreMemoryLimit | undefined =
      limits !== undefined ? (perDevice ?? limits.vram) : domain.configuredLimit
    const appliedMaxBytes = effectiveConfig?.maxBytes ?? null
    const appliedReserveBytes = effectiveConfig?.reserveBytes ?? null
    const bounds = computeSliderBounds(domain.totalBytes, "PhysicalDevice")
    return {
      domainId: domain.memoryDomainId as string,
      kind: "PhysicalDevice",
      label,
      shortLabel,
      systemLabel: "display & system",
      totalBytes: domain.totalBytes,
      bounds,
      gpuIndex: index - 1,
      ...(device?.deviceId ? { gpuDeviceId: device.deviceId as string } : {}),
      ...(physicalDeviceId ? { physicalDeviceId: physicalDeviceId as string } : {}),
      appliedActive: (device?.active ?? false) || !severalGpus,
      appliedMaxBytes,
      appliedReserveBytes,
    }
  })

  const hostMetas: ResolvedDomainMeta[] = hardware.memoryDomains
    .filter(d => d.kind !== "PhysicalDevice")
    .map((domain): ResolvedDomainMeta => {
      const isUnified = domain.kind === "UnifiedMemory"
      const effectiveConfig: StoreMemoryLimit | undefined =
        limits !== undefined ? limits.host : domain.configuredLimit
      const appliedMaxBytes = effectiveConfig?.maxBytes ?? null
      const appliedReserveBytes = effectiveConfig?.reserveBytes ?? null
      const autoHint = isUnified ? hardware.unifiedGpuCapacityBytes : undefined
      const bounds = computeSliderBounds(domain.totalBytes, domain.kind, autoHint)
      return {
        domainId: domain.memoryDomainId as string,
        kind: domain.kind,
        label: isUnified ? "Unified memory" : "System RAM",
        shortLabel: isUnified ? "Unified memory" : "System RAM",
        systemLabel: `${osLabel} & other apps`,
        totalBytes: domain.totalBytes,
        bounds,
        appliedActive: true,
        appliedMaxBytes,
        appliedReserveBytes,
      }
    })

  return [...gpuMetas, ...hostMetas]
}

const clampLimitBytes = (bytes: number | null, totalBytes: number): number | null =>
  bytes === null ? null : Math.max(MIN_LIMIT_BYTES, Math.min(totalBytes, Math.trunc(bytes)))

const resolveDraftMaxBytes = (
  meta: ResolvedDomainMeta,
  draftMaxBytes: Readonly<Record<string, number | null>>,
): number | null => {
  const draftVal = draftMaxBytes[meta.domainId]
  return draftVal !== undefined ? draftVal : meta.appliedMaxBytes
}

export function buildMemoryLimitsPayload(
  metas: readonly ResolvedDomainMeta[],
  currentLimits: MemoryLimitsSettings,
  draftMaxBytes: Readonly<Record<string, number | null>>,
): MemoryLimitsSettings {
  const gpuMetas = metas.filter(m => m.kind === "PhysicalDevice")
  const singleGpu = gpuMetas.length === 1
  let nextHost: { maxBytes?: number; reserveBytes?: number } | undefined =
    currentLimits.host ? { ...currentLimits.host } : undefined
  let nextVram: { maxBytes?: number; reserveBytes?: number } | undefined =
    currentLimits.vram ? { ...currentLimits.vram } : undefined
  const nextDevices: Record<string, StoreMemoryLimit> = { ...(currentLimits.devices ?? {}) }

  for (const meta of metas) {
    if (meta.kind === "PhysicalDevice" && !singleGpu) continue
    const draftVal = draftMaxBytes[meta.domainId]
    if (draftVal === undefined) continue
    const clamped = clampLimitBytes(draftVal, meta.totalBytes)

    if (meta.kind !== "PhysicalDevice") {
      const updated: { maxBytes?: number; reserveBytes?: number } = { ...(nextHost ?? {}) }
      if (clamped === null) {
        delete updated.maxBytes
      } else {
        updated.maxBytes = clamped
      }
      nextHost = updated.maxBytes === undefined && updated.reserveBytes === undefined ? undefined : updated
    } else {
      const updated: { maxBytes?: number; reserveBytes?: number } = { ...(nextVram ?? {}) }
      // Single-GPU slider writes to `vram`; migrate any per-device `reserveBytes` and remove
      // the per-device entry completely so it cannot shadow `vram.maxBytes` under whole-struct
      // `devices[id] ?? vram` precedence.
      if (meta.physicalDeviceId && nextDevices[meta.physicalDeviceId]) {
        const devReserve = nextDevices[meta.physicalDeviceId]?.reserveBytes
        if (devReserve !== undefined && devReserve > 0 && updated.reserveBytes === undefined) {
          updated.reserveBytes = devReserve
        }
        delete nextDevices[meta.physicalDeviceId]
      }
      if (clamped === null) {
        delete updated.maxBytes
      } else {
        updated.maxBytes = clamped
      }
      nextVram = updated.maxBytes === undefined && updated.reserveBytes === undefined ? undefined : updated
    }
  }

  // Multi-GPU: store per-GPU caps under `devices[physicalId]` so turning a GPU off preserves its
  // custom limit cleanly and asymmetric splits work out of the box. When any GPU changes while a
  // shared `vram.maxBytes` cap exists, materialize every other GPU's effective cap into `devices`
  // and clear `vram.maxBytes` so an Auto (`null`) GPU never silently inherits the old shared cap.
  if (gpuMetas.length > 1) {
    const anyGpuEdited = gpuMetas.some(m => resolveDraftMaxBytes(m, draftMaxBytes) !== m.appliedMaxBytes)
    if (anyGpuEdited) {
      const anyAuto = gpuMetas.some(m => resolveDraftMaxBytes(m, draftMaxBytes) === null)
      const allHavePhysicalId = gpuMetas.every(m => Boolean(m.physicalDeviceId))
      const inheritedVramReserve = currentLimits.vram?.reserveBytes

      for (const meta of gpuMetas) {
        if (!meta.physicalDeviceId) continue
        const clamped = clampLimitBytes(resolveDraftMaxBytes(meta, draftMaxBytes), meta.totalBytes)
        const existing = nextDevices[meta.physicalDeviceId]
        const updated: { maxBytes?: number; reserveBytes?: number } = existing
          ? { ...existing }
          : clamped !== null && inheritedVramReserve !== undefined
            ? { reserveBytes: inheritedVramReserve }
            : {}
        if (clamped === null) {
          delete updated.maxBytes
        } else {
          updated.maxBytes = clamped
        }
        if (updated.maxBytes === undefined && updated.reserveBytes === undefined) {
          delete nextDevices[meta.physicalDeviceId]
        } else {
          nextDevices[meta.physicalDeviceId] = updated
        }
      }

      if (nextVram?.maxBytes !== undefined && (anyAuto || allHavePhysicalId)) {
        const copy: { maxBytes?: number; reserveBytes?: number } = { ...nextVram }
        delete copy.maxBytes
        nextVram = copy.reserveBytes === undefined ? undefined : copy
      }
    }
  }

  return {
    ...(nextHost !== undefined ? { host: nextHost } : {}),
    ...(nextVram !== undefined ? { vram: nextVram } : {}),
    ...(Object.keys(nextDevices).length > 0 ? { devices: nextDevices } : {}),
  }
}

export function useMachineMemoryLimits(
  hardware: LocalInferenceHardware | null,
  loadedModelName: string | null,
): MachineMemoryLimitsProps | undefined {
  const client = useAgentClient()
  const limitsQuery = useAtomValue(client.Configuration.GetMemoryLimits({})).result
  const setMemoryLimits = useAtomSet(client.Configuration.SetMemoryLimits)
  const memoryMutation = useAtomValue(client.Configuration.SetMemoryLimits)
  const setGpuDevices = useAtomSet(client.Configuration.SetGpuDevices)
  const gpuMutation = useAtomValue(client.Configuration.SetGpuDevices)

  const loadedLimits: MemoryLimitsSettings | undefined = Result.isSuccess(limitsQuery)
    ? limitsQuery.value
    : undefined
  const currentLimits: MemoryLimitsSettings = loadedLimits ?? {}

  const metas = useMemo(
    () => (hardware ? buildMemoryLimitDomains(hardware, loadedLimits) : []),
    [hardware, loadedLimits],
  )

  const appliedGpuSelectionMode: "automatic" | "custom" = hardware?.deviceSelectionMode ?? "automatic"
  const appliedDraft: MemoryLimitsDraftState = useMemo(() => {
    const enabledGpuDeviceIds = metas
      .filter(m => m.kind === "PhysicalDevice" && m.appliedActive && m.gpuDeviceId)
      .map(m => m.gpuDeviceId!)
    const maxBytesByDomain: Record<string, number | null> = {}
    for (const meta of metas) {
      maxBytesByDomain[meta.domainId] = meta.appliedMaxBytes
    }
    return { gpuSelectionMode: appliedGpuSelectionMode, enabledGpuDeviceIds, maxBytesByDomain }
  }, [metas, appliedGpuSelectionMode])

  const appliedKey = useMemo(() => draftSignature(appliedDraft), [appliedDraft])
  const [draft, setDraft] = useState<MemoryLimitsDraftState>(appliedDraft)
  const [justSaved, setJustSaved] = useState(false)

  useEffect(() => {
    setDraft(appliedDraft)
  }, [appliedKey])

  useEffect(() => {
    if (!justSaved) return
    const timer = window.setTimeout(() => setJustSaved(false), 2600)
    return () => window.clearTimeout(timer)
  }, [justSaved])

  if (!hardware || metas.length === 0) return undefined

  const gpuMetas = metas.filter(m => m.kind === "PhysicalDevice")
  const severalGpus = gpuMetas.length > 1
  const allGpuDeviceIds = gpuMetas.flatMap(m => m.gpuDeviceId ? [m.gpuDeviceId] : [])
  const activeGpuSet = new Set(
    draft.enabledGpuDeviceIds.length > 0
      ? draft.enabledGpuDeviceIds
      : allGpuDeviceIds.slice(0, 1),
  )

  // Compute asymmetric share percentages across active GPUs when 2+ GPUs are enabled.
  const activeGpuMetas = gpuMetas.filter(m => !m.gpuDeviceId || activeGpuSet.has(m.gpuDeviceId))
  const activeGpuBudgets = activeGpuMetas.map(m => {
    const maxBytes = draft.maxBytesByDomain[m.domainId] ?? null
    return maxBytes !== null ? Math.min(maxBytes, m.totalBytes) : m.bounds.autoMaxGb * GIB
  })
  const totalGpuBudget = activeGpuBudgets.reduce((sum, b) => sum + b, 0)
  const shareByDomain = new Map<string, number>()
  if (activeGpuMetas.length >= 2 && totalGpuBudget > 0) {
    const rounded = activeGpuBudgets.map(b => Math.round((b / totalGpuBudget) * 100))
    const diff = 100 - rounded.reduce((s, v) => s + v, 0)
    if (rounded.length > 0) rounded[0] = (rounded[0] ?? 0) + diff
    const allEqual = rounded.every(p => p === rounded[0])
    if (!allEqual) {
      activeGpuMetas.forEach((m, idx) => {
        const pct = rounded[idx]
        if (pct !== undefined) shareByDomain.set(m.domainId, pct)
      })
    }
  }

  const domains: MachineMemoryLimitDomain[] = metas.map(meta => {
    const active = meta.kind !== "PhysicalDevice" || !severalGpus || !meta.gpuDeviceId || activeGpuSet.has(meta.gpuDeviceId)
    const customBytes = draft.maxBytesByDomain[meta.domainId] ?? null
    const isCustom = active && customBytes !== null
    const configuredMaxGb = isCustom
      ? Math.max(meta.bounds.minGb, Math.min(meta.bounds.totalGb, Math.round(customBytes / GIB)))
      : meta.bounds.autoMaxGb
    const leftForSystemGb = Math.max(0, meta.bounds.totalGb - configuredMaxGb)
    const sharePercent = shareByDomain.get(meta.domainId)
    return {
      domainId: meta.domainId,
      kind: meta.kind,
      label: meta.label,
      shortLabel: meta.shortLabel,
      systemLabel: meta.systemLabel,
      totalGb: meta.bounds.totalGb,
      minGb: meta.bounds.minGb,
      maxGb: meta.bounds.maxGb,
      stepGb: meta.bounds.stepGb,
      autoMaxGb: meta.bounds.autoMaxGb,
      tightHeadroomGb: meta.bounds.tightHeadroomGb,
      active,
      isCustom,
      configuredMaxGb,
      leftForSystemGb,
      ...(meta.gpuIndex !== undefined ? { gpuIndex: meta.gpuIndex } : {}),
      ...(meta.gpuDeviceId !== undefined ? { gpuDeviceId: meta.gpuDeviceId } : {}),
      ...(sharePercent !== undefined ? { sharePercent } : {}),
    }
  })

  const isDirty = draftSignature(draft) !== appliedKey

  const hasAppliedReserve = !draft.resetAll && metas.some(m => m.appliedReserveBytes !== null && m.appliedReserveBytes > 0)
  const gpuSelectionCustomized = severalGpus && draft.gpuSelectionMode === "custom"
  const customized = gpuSelectionCustomized
    || domains.some(d => d.active && d.isCustom)
    || hasAppliedReserve

  const customParts: string[] = []
  if (gpuSelectionCustomized) {
    customParts.push(`${activeGpuMetas.length} of ${gpuMetas.length} GPUs`)
  }
  for (const d of domains) {
    if (!d.active || !d.isCustom) continue
    if (d.kind === "UnifiedMemory") {
      customParts.push(`${d.configuredMaxGb} GB max`)
    } else if (d.kind === "PhysicalDevice") {
      const label = severalGpus ? `GPU ${(d.gpuIndex ?? 0) + 1}` : d.shortLabel
      customParts.push(`${label} ${d.configuredMaxGb} GB`)
    } else {
      customParts.push(`RAM ${d.configuredMaxGb} GB`)
    }
  }
  if (customParts.length === 0 && hasAppliedReserve) {
    const hostMeta = metas.find(m => m.kind !== "PhysicalDevice")
    if (hostMeta?.appliedReserveBytes) {
      customParts.push(`Keep ${formatMemoryCapacity(hostMeta.appliedReserveBytes)} free`)
    } else {
      customParts.push("Custom")
    }
  }

  const collapsedSummary = customParts.length === 0 ? "Automatic" : customParts.join(" · ")
  const pending = memoryMutation.waiting || gpuMutation.waiting
  const error = memoryLimitsErrorMessage(memoryMutation) ?? memoryLimitsErrorMessage(gpuMutation)

  return {
    severalGpus,
    disclosureLabel: severalGpus ? "GPUs & memory" : "Memory limits",
    collapsedSummary,
    customized,
    domains,
    isDirty,
    pending,
    justSaved,
    error,
    loadedModelName,
    onToggleGpu: (gpuDeviceId, nextEnabled) => {
      if (pending) return
      setJustSaved(false)
      setDraft(prev => toggleGpuInDraft(prev, appliedDraft, gpuDeviceId, nextEnabled))
    },
    onChangeMaxGb: (domainId, nextGb) => {
      if (pending) return
      setJustSaved(false)
      setDraft(prev => ({
        ...prev,
        resetAll: false,
        maxBytesByDomain: {
          ...prev.maxBytesByDomain,
          [domainId]: nextGb === null ? null : Math.round(nextGb * GIB),
        },
      }))
    },
    onResetToAuto: () => {
      if (pending) return
      setJustSaved(false)
      setDraft(resetDraftToAuto(metas, appliedDraft, allGpuDeviceIds))
    },
    onCancelDraft: () => {
      if (pending) return
      setDraft(appliedDraft)
    },
    onApply: () => {
      if (pending || !isDirty) return
      const plan = planMemoryLimitsApply(draft, appliedDraft, metas, currentLimits)
      if (plan.gpuDevices !== undefined) {
        setGpuDevices(plan.gpuDevices)
      }
      if (plan.memoryLimits !== undefined) {
        setMemoryLimits(plan.memoryLimits)
      }
      setJustSaved(true)
    },
  }
}
