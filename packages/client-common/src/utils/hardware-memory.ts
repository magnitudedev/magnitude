import { Option } from "effect"
import type {
  LocalInferenceAcceleratorId,
  LocalInferenceBackend,
  LocalInferenceDeviceId,
  LocalInferenceHardware,
  LocalInferenceMemoryDomainId,
  ModelInstanceAllocation,
} from "@magnitudedev/sdk"

export type HardwareMemoryBreakdownStatus =
  | "complete"
  | "rounding_adjusted"
  | "inconsistent"
  | "missing_free"

export interface MemoryDomainLimitOverlay {
  readonly tickLeftPct: number
  readonly shadedLeftPct: number
  readonly shadedWidthPct: number
  readonly limitBytes: number
}

export interface HardwareMemoryDomainView {
  readonly id: LocalInferenceMemoryDomainId
  readonly label: string
  readonly kind: LocalInferenceHardware["memoryDomains"][number]["kind"]
  readonly totalBytes: number
  readonly usedBytes: number | null
  readonly weightsBytes: number | null
  readonly overheadBytes: number | null
  readonly kvCacheBytes: number | null
  readonly systemAndAppsBytes: number | null
  readonly freeBytes: number | null
  readonly status: HardwareMemoryBreakdownStatus
  readonly notice: string | null
  readonly participatesInModelServing: boolean
  readonly allocationCapacityBytes?: number
  readonly configuredLimit?: LocalInferenceHardware["memoryDomains"][number]["configuredLimit"]
  readonly limitOverlay: MemoryDomainLimitOverlay | null
}

export interface HardwareMemoryView {
  readonly domains: readonly HardwareMemoryDomainView[]
  readonly compact: { readonly usedBytes: number; readonly totalBytes: number } | null
}

export type MemoryBarSegmentKey = "weights" | "cache" | "runtime" | "other"

export interface MemoryBarSegment {
  readonly key: MemoryBarSegmentKey
  readonly label: string
  readonly bytes: number
  /** Percentage of total domain capacity (0..100). */
  readonly widthPercent: number
}

export interface MemoryDomainBarLayout {
  readonly domain: HardwareMemoryDomainView
  /** Total bytes owned by the loaded model in this domain, or null when observations are inconsistent. */
  readonly modelBytes: number | null
  /** Left-anchored model segments (Weights, Context, Overhead), in order. */
  readonly leftSegments: readonly MemoryBarSegment[]
  /** Right-anchored segment (Other apps), present when observed. */
  readonly rightSegment: MemoryBarSegment | null
  /** Free headroom in the middle, present when observed. */
  readonly freeBytes: number | null
  /** Hatched reserved/limit zone on the right edge when a user memory limit is configured. */
  readonly limitOverlay: MemoryDomainLimitOverlay | null
}

const MIB = 1024 ** 2

/** The memory domains an accelerator places on: every domain any of its executors places on. */
export const acceleratorMemoryDomainIds = (
  accelerator: LocalInferenceHardware["accelerators"][number],
): ReadonlySet<LocalInferenceMemoryDomainId> =>
  new Set(accelerator.executors.flatMap(({ memoryDomainIds }) => memoryDomainIds))

/** An accelerator's role: it holds the active device (in use, on that device's backend), or it is available. */
export type LocalHardwareRole =
  | { readonly _tag: "InUse"; readonly backend: LocalInferenceBackend }
  | { readonly _tag: "Available" }

export interface LocalHardwareDevice {
  readonly accelerator: LocalInferenceHardware["accelerators"][number]
  readonly role: LocalHardwareRole
  /** Its own memory's total; none for a GPU whose memory is host RAM. */
  readonly dedicatedMemoryBytes: Option.Option<number>
  /** Whether it can place memory in host RAM. */
  readonly placesOnHost: boolean
}

/**
 * The memory a model is held in while it serves: unified memory, a GPU's own memory beside host RAM, or system memory
 * when it runs on the CPU.
 */
export type ServingMemory = "Unified" | "Device" | "System"

export interface LocalHardwareRoles {
  /** The machine's title: its product name, then its CPU; never an accelerator's name. */
  readonly machineName: string
  /** Whether host RAM is the active device's own memory (Apple Silicon, or a serving integrated GPU). */
  readonly unifiedMemory: boolean
  readonly servingMemory: ServingMemory
  /** Every usable accelerator, the one holding the active device first. */
  readonly devices: readonly LocalHardwareDevice[]
}

const uniqueNames = (values: readonly string[]): string[] =>
  [...new Set(values.map((value) => value.trim()).filter(Boolean))]

/** The roles of the machine and its devices; every surface reads them from here. */
export const deriveHardwareRoles = (hardware: LocalInferenceHardware): LocalHardwareRoles => {
  const domains = new Map(hardware.memoryDomains.map((domain) => [domain.memoryDomainId, domain]))
  const activeIds = new Set(
    hardware.activeDeviceIds && hardware.activeDeviceIds.length > 0
      ? hardware.activeDeviceIds
      : [hardware.activeDeviceId],
  )
  const devices = hardware.accelerators.map((accelerator): LocalHardwareDevice => {
    const own = [...acceleratorMemoryDomainIds(accelerator)].flatMap((id) => {
      const domain = domains.get(id)!
      return domain.kind === "PhysicalDevice" ? [domain] : []
    })
    const active = accelerator.executors.find(({ deviceId }) => activeIds.has(deviceId))
    return {
      accelerator,
      role: active === undefined ? { _tag: "Available" } : { _tag: "InUse", backend: active.backend },
      dedicatedMemoryBytes: own.length === 0 ? Option.none() : Option.some(own.reduce((sum, domain) => sum + domain.totalBytes, 0)),
      placesOnHost: acceleratorMemoryDomainIds(accelerator).size > own.length,
    }
  })
  const isAppleSilicon = hardware.platform === "MacOS" && hardware.architecture === "Arm64"
  const unifiedMemory = hardware.memoryDomains.some((domain) => domain.kind === "UnifiedMemory")
  const servingGpu = devices.some(({ role, dedicatedMemoryBytes }) => role._tag === "InUse" && Option.isSome(dedicatedMemoryBytes))
  return {
    machineName: uniqueNames([...Option.toArray(hardware.productName), ...Option.toArray(hardware.processor)]).join(" · ")
      || (isAppleSilicon ? "Apple Silicon" : "CPU"),
    unifiedMemory,
    servingMemory: unifiedMemory ? "Unified" : servingGpu ? "Device" : "System",
    devices: [...devices.filter(({ role }) => role._tag === "InUse"), ...devices.filter(({ role }) => role._tag === "Available")],
  }
}

/** One device in the canonical user-facing order shared across CLI and UI surfaces. */
export interface OrderedHardwareDevice {
  /** 1-based device number shared across `devices list`, `devices set`, `memory show`, `memory set --device`, and GPU labels. */
  readonly index: number
  readonly accelerator: LocalInferenceHardware["accelerators"][number]
  readonly role: LocalHardwareRole
  readonly active: boolean
  /** Active executor when in use, otherwise the accelerator's first executor. */
  readonly primaryExecutor: LocalInferenceHardware["accelerators"][number]["executors"][number] | undefined
  readonly deviceId: LocalInferenceDeviceId | undefined
  readonly dedicatedMemoryBytes: Option.Option<number>
  readonly placesOnHost: boolean
  /** Discrete `PhysicalDevice` memory domains owned by this accelerator. */
  readonly physicalDomainIds: readonly LocalInferenceMemoryDomainId[]
  /** Physical GPU identity used for per-device VRAM limits (`limits.devices[physicalDeviceId]`). */
  readonly physicalDeviceId: LocalInferenceAcceleratorId | undefined
}

/** One discrete `PhysicalDevice` memory domain ordered to match `orderedHardwareDevices(hardware)`. */
export interface OrderedPhysicalMemoryDomain {
  /** 1-based GPU number matching `orderedHardwareDevices(hardware)`. */
  readonly index: number
  readonly domain: LocalInferenceHardware["memoryDomains"][number]
  readonly device: OrderedHardwareDevice | undefined
  readonly physicalDeviceId: LocalInferenceAcceleratorId | undefined
}

const activeHardwareDeviceIds = (hardware: LocalInferenceHardware): ReadonlySet<LocalInferenceDeviceId> =>
  new Set(
    hardware.activeDeviceIds && hardware.activeDeviceIds.length > 0
      ? hardware.activeDeviceIds
      : [hardware.activeDeviceId],
  )

const parsePositiveDeviceIndex = (token: string): number | undefined => {
  if (!/^\d+$/.test(token)) return undefined
  const value = Number(token)
  return Number.isSafeInteger(value) && value >= 1 ? value : undefined
}

/**
 * The canonical 1-based device list shared across `devices list`, `devices set`,
 * `memory show`, `memory set --device`, and GPU labels: discrete GPUs when present
 * (otherwise all accelerators), active devices first in `deriveHardwareRoles` order.
 */
export const orderedHardwareDevices = (
  hardware: LocalInferenceHardware,
): readonly OrderedHardwareDevice[] => {
  const roles = deriveHardwareRoles(hardware)
  const activeIds = activeHardwareDeviceIds(hardware)
  const discrete = roles.devices.filter(({ dedicatedMemoryBytes }) => Option.isSome(dedicatedMemoryBytes))
  const list = discrete.length > 0 ? discrete : roles.devices
  return list.map((device, i): OrderedHardwareDevice => {
    const activeExec = device.accelerator.executors.find((executor) => activeIds.has(executor.deviceId))
    const primaryExecutor = activeExec ?? device.accelerator.executors[0]
    const domainIds = acceleratorMemoryDomainIds(device.accelerator)
    const physicalDomains = hardware.memoryDomains.filter((domain) =>
      domain.kind === "PhysicalDevice" && domainIds.has(domain.memoryDomainId))
    const physicalDeviceId = physicalDomains.find((domain) => domain.physicalDeviceId !== undefined)?.physicalDeviceId
      ?? (physicalDomains.length > 0 ? device.accelerator.acceleratorId : undefined)
    return {
      index: i + 1,
      accelerator: device.accelerator,
      role: device.role,
      active: activeExec !== undefined,
      primaryExecutor,
      deviceId: primaryExecutor?.deviceId,
      dedicatedMemoryBytes: device.dedicatedMemoryBytes,
      placesOnHost: device.placesOnHost,
      physicalDomainIds: physicalDomains.map((domain) => domain.memoryDomainId),
      physicalDeviceId,
    }
  })
}

/**
 * Every `PhysicalDevice` memory domain in canonical GPU order (`orderedHardwareDevices`),
 * followed by any unattached physical domains in their reported order.
 */
export const orderedPhysicalMemoryDomains = (
  hardware: LocalInferenceHardware,
): readonly OrderedPhysicalMemoryDomain[] => {
  const devices = orderedHardwareDevices(hardware)
  const domainsById = new Map(hardware.memoryDomains.map((domain) => [domain.memoryDomainId, domain]))
  const seen = new Set<LocalInferenceMemoryDomainId>()
  const ordered: OrderedPhysicalMemoryDomain[] = []
  let maxIndex = 0
  for (const device of devices) {
    if (device.physicalDomainIds.length === 0) continue
    maxIndex = Math.max(maxIndex, device.index)
    for (const domainId of device.physicalDomainIds) {
      if (seen.has(domainId)) continue
      const domain = domainsById.get(domainId)
      if (!domain || domain.kind !== "PhysicalDevice") continue
      seen.add(domainId)
      ordered.push({
        index: device.index,
        domain,
        device,
        physicalDeviceId: domain.physicalDeviceId ?? device.physicalDeviceId,
      })
    }
  }
  for (const domain of hardware.memoryDomains) {
    if (domain.kind !== "PhysicalDevice" || seen.has(domain.memoryDomainId)) continue
    seen.add(domain.memoryDomainId)
    maxIndex += 1
    ordered.push({
      index: maxIndex,
      domain,
      device: undefined,
      physicalDeviceId: domain.physicalDeviceId,
    })
  }
  return ordered
}

const deviceMatchesIdentifier = (device: OrderedHardwareDevice, token: string): boolean =>
  device.deviceId === token
  || device.accelerator.executors.some((executor) => executor.deviceId === token)
  || device.physicalDeviceId === token
  || device.accelerator.acceleratorId === token

/** Resolves a 1-based device number (from `devices list`) or device/physical identifier. */
export const resolveHardwareDevice = (
  hardware: LocalInferenceHardware,
  token: string,
): Option.Option<OrderedHardwareDevice> => {
  const trimmed = token.trim()
  if (trimmed.length === 0) return Option.none()
  const devices = orderedHardwareDevices(hardware)
  const index = parsePositiveDeviceIndex(trimmed)
  if (index !== undefined && index <= devices.length) {
    return Option.fromNullable(devices[index - 1])
  }
  return Option.fromNullable(devices.find((device) => deviceMatchesIdentifier(device, trimmed)))
}

/**
 * Resolves a discrete GPU target (`--device <N | physical-id | device-id>`) using the exact
 * same 1-based ordering as `devices list` and `devices set`, returning its physical GPU identity
 * for per-device VRAM limits.
 */
export const resolveDiscreteGpuPhysicalDeviceId = (
  hardware: LocalInferenceHardware,
  token: string,
): Option.Option<LocalInferenceAcceleratorId> => {
  const trimmed = token.trim()
  if (trimmed.length === 0) return Option.none()
  const discreteDevices = orderedHardwareDevices(hardware).filter((device) => device.physicalDomainIds.length > 0)
  const index = parsePositiveDeviceIndex(trimmed)
  if (index !== undefined) {
    if (index <= discreteDevices.length) {
      return Option.fromNullable(discreteDevices[index - 1]?.physicalDeviceId)
    }
    const orphan = orderedPhysicalMemoryDomains(hardware).find((entry) => entry.index === index)
    return Option.fromNullable(orphan?.physicalDeviceId)
  }
  const byDevice = discreteDevices.find((device) => deviceMatchesIdentifier(device, trimmed))
  if (byDevice !== undefined) {
    return Option.fromNullable(byDevice.physicalDeviceId)
  }
  const byDomain = orderedPhysicalMemoryDomains(hardware).find((entry) => entry.physicalDeviceId === trimmed)
  return Option.fromNullable(byDomain?.physicalDeviceId)
}

/** Every memory domain's name: system or unified memory, or a device's accelerators and its canonical GPU ordinal. */
export const memoryDomainLabels = (
  hardware: LocalInferenceHardware,
): ReadonlyMap<LocalInferenceMemoryDomainId, string> => {
  const ordinalByDomain = new Map(
    orderedPhysicalMemoryDomains(hardware).map(({ domain, index }) => [domain.memoryDomainId, index] as const),
  )
  return new Map(hardware.memoryDomains.map((domain) => {
    if (domain.kind === "System") return [domain.memoryDomainId, "System memory"]
    if (domain.kind === "UnifiedMemory") return [domain.memoryDomainId, "Unified memory"]
    const physicalOrdinal = ordinalByDomain.get(domain.memoryDomainId) ?? 1
    const accelerators = hardware.accelerators.filter((accelerator) =>
      acceleratorMemoryDomainIds(accelerator).has(domain.memoryDomainId))
    return [
      domain.memoryDomainId,
      `${uniqueNames(accelerators.map(({ name }) => name)).join(" + ") || "Accelerator"} · GPU ${physicalOrdinal}`,
    ]
  }))
}

export interface HardwareMemoryViewOptions {
  readonly participatingDomainIds?: readonly LocalInferenceMemoryDomainId[]
  readonly fallbackToAccelerators?: boolean
}

export const deriveHardwareMemoryView = (
  hardware: LocalInferenceHardware,
  modelAllocation: Option.Option<ModelInstanceAllocation>,
  options: HardwareMemoryViewOptions = {},
): HardwareMemoryView => {
  const knownDomainIds = new Set(hardware.memoryDomains.map((domain) => domain.memoryDomainId))
  const unifiedDomainId = hardware.memoryDomains.find((domain) => domain.kind === "UnifiedMemory")?.memoryDomainId
  const allocations = new Map<LocalInferenceMemoryDomainId, ModelInstanceAllocation["memoryDomains"][number]>()
  if (Option.isSome(modelAllocation)) {
    for (const domain of modelAllocation.value.memoryDomains) {
      // On Windows/Linux APUs with BIOS carve-outs, the runtime ledger names the
      // primary unified store after the carve-out device identity while hardware
      // projection collapses it into the single UnifiedMemory domain.
      const targetId = knownDomainIds.has(domain.memoryDomainId)
        ? domain.memoryDomainId
        : unifiedDomainId ?? domain.memoryDomainId
      const existing = allocations.get(targetId)
      allocations.set(targetId, existing === undefined ? { ...domain, memoryDomainId: targetId } : {
        memoryDomainId: targetId,
        modelBytes: existing.modelBytes + domain.modelBytes,
        contextBytes: existing.contextBytes + domain.contextBytes,
        computeBytes: existing.computeBytes + domain.computeBytes,
        auxiliaryBytes: existing.auxiliaryBytes + domain.auxiliaryBytes,
      })
    }
  }
  const explicitFallbackIds = Option.isSome(modelAllocation)
    ? []
    : options.participatingDomainIds ?? []
  const acceleratorDomainIds = hardware.accelerators.flatMap((accelerator) =>
    [...acceleratorMemoryDomainIds(accelerator)])
  const fallbackModelServingDomainIds = new Set(explicitFallbackIds.length > 0
    ? explicitFallbackIds
    : options.fallbackToAccelerators === false
      ? []
      : acceleratorDomainIds.length > 0
        ? acceleratorDomainIds
        : hardware.memoryDomains.map(({ memoryDomainId }) => memoryDomainId))
  const labels = memoryDomainLabels(hardware)
  const orderedPhysical = orderedPhysicalMemoryDomains(hardware)
  let nextPhysical = 0
  const orderedMemoryDomains = hardware.memoryDomains.map((domain) =>
    domain.kind === "PhysicalDevice" ? orderedPhysical[nextPhysical++]!.domain : domain,
  )
  const domains = orderedMemoryDomains.map((domain): HardwareMemoryDomainView => {
    const allocation = Option.fromNullable(allocations.get(domain.memoryDomainId))
    const participatesInModelServing = fallbackModelServingDomainIds.has(domain.memoryDomainId)
      || Option.exists(allocation, (resident) =>
        resident.modelBytes + resident.contextBytes + resident.computeBytes + resident.auxiliaryBytes > 0)
    const freeBytes = Option.getOrNull(Option.map(domain.availableBytes, (available) =>
      Math.min(domain.totalBytes, Math.max(0, available))))
    const usedBytes = freeBytes === null ? null : domain.totalBytes - freeBytes
    const weightsBytes = Option.match(allocation, {
      onNone: () => 0,
      onSome: (resident) => resident.modelBytes + resident.auxiliaryBytes,
    })
    const overheadBytes = Option.match(allocation, {
      onNone: () => 0,
      onSome: (resident) => resident.computeBytes,
    })
    const kvCacheBytes = Option.match(allocation, {
      onNone: () => 0,
      onSome: (resident) => resident.contextBytes,
    })
    const limitOverlay = computeMemoryLimitOverlay(domain.totalBytes, domain.configuredLimit)
    const base = {
      id: domain.memoryDomainId,
      label: labels.get(domain.memoryDomainId)!,
      kind: domain.kind,
      totalBytes: domain.totalBytes,
      participatesInModelServing,
      ...(domain.allocationCapacityBytes !== undefined
        ? { allocationCapacityBytes: domain.allocationCapacityBytes }
        : {}),
      ...(domain.configuredLimit !== undefined
        ? { configuredLimit: domain.configuredLimit }
        : {}),
      limitOverlay,
    }
    if (freeBytes === null || usedBytes === null) return {
      ...base,
      usedBytes: null,
      weightsBytes,
      overheadBytes,
      kvCacheBytes,
      systemAndAppsBytes: null,
      freeBytes: null,
      status: "missing_free",
      notice: "Current memory usage is unavailable.",
    }
    const ownedBytes = weightsBytes + overheadBytes + kvCacheBytes
    const excessBytes = ownedBytes - usedBytes
    const toleranceBytes = Math.max(64 * MIB, domain.totalBytes * 0.001)
    if (excessBytes > toleranceBytes) return {
      ...base,
      usedBytes,
      weightsBytes: null,
      overheadBytes: null,
      kvCacheBytes: null,
      systemAndAppsBytes: null,
      freeBytes,
      status: "inconsistent",
      notice: "Allocation and resident usage could not be reconciled.",
    }
    const adjusted = excessBytes > 0
    const displayedUsedBytes = adjusted ? ownedBytes : usedBytes
    return {
      ...base,
      usedBytes: displayedUsedBytes,
      weightsBytes,
      overheadBytes,
      kvCacheBytes,
      systemAndAppsBytes: Math.max(0, displayedUsedBytes - ownedBytes),
      freeBytes: domain.totalBytes - displayedUsedBytes,
      status: adjusted ? "rounding_adjusted" : "complete",
      notice: null,
    }
  })
  const participating = domains.filter(
    (domain) => domain.participatesInModelServing && domain.usedBytes !== null,
  )
  return {
    domains,
    compact: participating.length === 0 ? null : {
      usedBytes: participating.reduce((sum, domain) => sum + (domain.usedBytes ?? 0), 0),
      totalBytes: participating.reduce((sum, domain) => sum + domain.totalBytes, 0),
    },
  }
}

const capacityPercent = (bytes: number, totalBytes: number): number =>
  totalBytes > 0 ? (bytes / totalBytes) * 100 : 0

export const computeMemoryLimitOverlay = (
  totalBytes: number,
  configuredLimit: LocalInferenceHardware["memoryDomains"][number]["configuredLimit"] | undefined,
): MemoryDomainLimitOverlay | null => {
  if (!configuredLimit || totalBytes <= 0) return null
  const { maxBytes, reserveBytes } = configuredLimit
  if (maxBytes === undefined && (reserveBytes === undefined || reserveBytes <= 0)) return null
  const fromReserve = reserveBytes !== undefined && reserveBytes > 0
    ? Math.max(0, totalBytes - reserveBytes)
    : totalBytes
  const fromMax = maxBytes !== undefined ? Math.min(totalBytes, maxBytes) : totalBytes
  const limitBytes = Math.min(fromMax, fromReserve)
  if (limitBytes >= totalBytes) return null
  const tickLeftPct = capacityPercent(limitBytes, totalBytes)
  return {
    tickLeftPct,
    shadedLeftPct: tickLeftPct,
    shadedWidthPct: Math.max(0, 100 - tickLeftPct),
    limitBytes,
  }
}

/**
 * The participating memory domains to display as full-capacity bars, device memory first.
 * Falls back to all domains when none are marked participating.
 */
export const participatingMemoryDomains = (
  view: HardwareMemoryView,
): readonly HardwareMemoryDomainView[] => {
  const active = view.domains.filter((domain) => domain.participatesInModelServing)
  const domains = active.length > 0 ? active : view.domains
  return [
    ...domains.filter((domain) => domain.kind === "PhysicalDevice"),
    ...domains.filter((domain) => domain.kind !== "PhysicalDevice"),
  ]
}

/**
 * Full-capacity bar layout for one memory domain: model segments anchored left, free headroom in
 * the middle, and other apps anchored right. Widths are percentages of `domain.totalBytes`.
 */
export const memoryDomainBarLayout = (domain: HardwareMemoryDomainView): MemoryDomainBarLayout => {
  const leftSegments: readonly MemoryBarSegment[] =
    domain.weightsBytes === null || domain.kvCacheBytes === null || domain.overheadBytes === null
      ? []
      : [
          { key: "weights", label: "Weights", bytes: domain.weightsBytes, widthPercent: capacityPercent(domain.weightsBytes, domain.totalBytes) },
          { key: "cache", label: "Context", bytes: domain.kvCacheBytes, widthPercent: capacityPercent(domain.kvCacheBytes, domain.totalBytes) },
          { key: "runtime", label: "Overhead", bytes: domain.overheadBytes, widthPercent: capacityPercent(domain.overheadBytes, domain.totalBytes) },
        ]
  const modelBytes = leftSegments.length === 0
    ? null
    : leftSegments.reduce((sum, segment) => sum + segment.bytes, 0)
  const rightSegment: MemoryBarSegment | null = domain.systemAndAppsBytes === null
    ? null
    : {
        key: "other",
        label: "Other apps",
        bytes: domain.systemAndAppsBytes,
        widthPercent: capacityPercent(domain.systemAndAppsBytes, domain.totalBytes),
      }
  return {
    domain,
    modelBytes,
    leftSegments,
    rightSegment,
    freeBytes: domain.freeBytes,
    limitOverlay: domain.limitOverlay,
  }
}
