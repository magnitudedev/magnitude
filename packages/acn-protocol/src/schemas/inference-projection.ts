import { Data, Effect, Option } from "effect"
import type * as InferenceSchema from "@magnitudedev/icn-protocol/schemas"
import {
  LocalInferenceAcceleratorIdSchema,
  LocalInferenceDeviceIdSchema,
  LocalInferenceMemoryDomainIdSchema,
  type LocalInferenceHardware,
  type LocalInferenceMemoryDomainId,
  type MachineFormFactor,
  type MachineIdentityObservation,
} from "./model-state"
import type { AcnHardwareSummary } from "./acn-health"
import { projectInferenceInterconnect } from "../inference-projection"

export class InferenceHardwareProjectionError extends Data.TaggedError(
  "InferenceHardwareProjectionError",
)<{ readonly message: string }> {}

const genericBackendOrdinal = /^(?:CUDA|MTL|Vulkan|ROCm|SYCL|OpenCL)\d+$/i

export const inferenceAcceleratorDisplayName = (
  device: Pick<InferenceSchema.HardwareExecutor, "name" | "description">,
): string => genericBackendOrdinal.test(device.name.trim()) && device.description.trim().length > 0
  ? device.description.trim()
  : device.name

type AccessPath = InferenceSchema.HardwareAccessPath

/**
 * Every executor's device placement, each index resolved to its access path. Device storage is
 * placed only in a memory domain (host RAM or a device's own memory), so a placement fails on an
 * index that names no path, a path of another executor, or a path to any other store.
 */
const resolvePlacements = (
  hardware: InferenceSchema.HardwareSnapshot,
): Effect.Effect<ReadonlyMap<string, readonly AccessPath[]>, InferenceHardwareProjectionError> => {
  const paths = new Map(hardware.access_paths.map(path => [path.id, path]))
  const memoryDomains = new Set([hardware.host_ram.store, ...hardware.device_memory.map(memory => memory.store)]
    .map(store => store.id))
  const executors = hardware.physical_devices.flatMap(physical => physical.executors)
  return Effect.forEach(executors, executor => Effect.forEach(executor.device_placement, index => {
    const path = paths.get(index)
    return path && path.executor === executor.id && memoryDomains.has(path.store)
      ? Effect.succeed(path)
      : Effect.fail(new InferenceHardwareProjectionError({
          message: `Executor ${executor.id} references invalid placement path ${index}`,
        }))
  }).pipe(Effect.map(placement => [executor.id, placement] as const))).pipe(Effect.map(entries => new Map(entries)))
}

type SnapshotExecutor = { readonly executor: InferenceSchema.HardwareExecutor; readonly physical: InferenceSchema.HardwarePhysicalDevice }

const snapshotExecutors = (hardware: InferenceSchema.HardwareSnapshot): readonly SnapshotExecutor[] =>
  hardware.physical_devices.flatMap(physical => physical.executors.map(executor => ({ executor, physical })))

/**
 * The active device: the device a resident (Ready) model runs on, and otherwise the service's
 * serving device. A device naming no reported executor breaks ICN's contract.
 */
const resolveActive = (
  hardware: InferenceSchema.HardwareSnapshot,
  instances: InferenceSchema.ModelInstancesSnapshot,
): Effect.Effect<SnapshotExecutor, InferenceHardwareProjectionError> => {
  const id = instances.instances.flatMap(({ lifecycle }) => lifecycle._tag === "Ready" ? [lifecycle.device.id] : [])[0]
    ?? hardware.selected_executor
  return Option.match(Option.fromNullable(snapshotExecutors(hardware).find(({ executor }) => executor.id === id)), {
    onNone: () => Effect.fail(new InferenceHardwareProjectionError({ message: `Active device ${id} is not a reported executor` })),
    onSome: Effect.succeed,
  })
}

const formFactors = {
  portable: "Portable", desktop: "Desktop", all_in_one: "AllInOne", mini_pc: "MiniPc", server: "Server", unknown: "Unknown",
} as const satisfies Record<InferenceSchema.HardwareFormFactor, MachineFormFactor>

/** The machine as the service's firmware reader names it. */
const machineIdentity = (hardware: InferenceSchema.HardwareSnapshot): MachineIdentityObservation => {
  const formFactor = formFactors[hardware.form_factor]
  return Option.match(Option.flatMap(hardware.machine_identity, Option.fromNullable), {
    onNone: (): MachineIdentityObservation => ({ _tag: "Unavailable", formFactor }),
    onSome: ({ manufacturer, model, family, version }): MachineIdentityObservation => ({
      _tag: "Identified", manufacturer, model, formFactor,
      family: Option.flatMap(family, Option.fromNullable), version: Option.flatMap(version, Option.fromNullable),
    }),
  })
}

const projectStoreLimit = (
  limit: Option.Option<InferenceSchema.HardwareStoreMemoryLimit> | undefined,
) => {
  const raw = Option.getOrUndefined(limit ?? Option.none())
  if (!raw) return undefined
  const maxBytes = Option.getOrUndefined(raw.maxBytes)
  const reserveBytes = Option.getOrUndefined(raw.reserveBytes)
  if (maxBytes === undefined && (reserveBytes === undefined || reserveBytes <= 0)) return undefined
  return {
    ...(maxBytes !== undefined ? { maxBytes } : {}),
    ...(reserveBytes !== undefined && reserveBytes > 0 ? { reserveBytes } : {}),
  }
}

const resolveHostOsCapacity = (store: InferenceSchema.HardwareStore) => {
  const configuredLimit = projectStoreLimit(store.configured_limit)
  const explicitOsLimited = Option.getOrUndefined(store.os_limited ?? Option.none())
  const explicitOsCapacity = Option.getOrUndefined(store.os_capacity_bytes ?? Option.none())
  const isContainerLimited = explicitOsLimited !== undefined
    ? explicitOsLimited
    : (configuredLimit === undefined && store.allocation_capacity_bytes < store.total_capacity_bytes)
  const osHostCapacityBytes = explicitOsCapacity !== undefined
    ? explicitOsCapacity
    : isContainerLimited
      ? store.allocation_capacity_bytes
      : store.total_capacity_bytes
  return { configuredLimit, isContainerLimited, osHostCapacityBytes }
}

/**
 * Canonical mapping from raw ICN store IDs to projected ACN memory domain IDs.
 * Integrated GPU BIOS carve-out stores fold into the host RAM (`system`) domain
 * across hardware, allocations, streaming tiers, and assessments.
 */
export interface MemoryDomainFold {
  readonly canonicalDomainId: (storeId: string) => LocalInferenceMemoryDomainId
  readonly key: string
}

export const identityMemoryDomainFold: MemoryDomainFold = {
  canonicalDomainId: (storeId) => LocalInferenceMemoryDomainIdSchema.make(storeId),
  key: "",
}

export const memoryDomainFoldFromHardware = (
  hardware: InferenceSchema.HardwareSnapshot,
): MemoryDomainFold => {
  const hostStoreId = LocalInferenceMemoryDomainIdSchema.make(hardware.host_ram.store.id)
  const integratedPhysicalIds = new Set(
    hardware.physical_devices
      .filter((physical) => physical.kind === "integrated_gpu")
      .map((physical) => physical.id),
  )
  const integratedCarveoutStoreIds = new Set(
    hardware.device_memory
      .filter((memory) => integratedPhysicalIds.has(memory.physical_device_id))
      .map((memory) => memory.store.id),
  )
  const key = `${hostStoreId}:${[...integratedCarveoutStoreIds].sort().join(",")}`
  return {
    canonicalDomainId: (storeId) =>
      integratedCarveoutStoreIds.has(storeId)
        ? hostStoreId
        : LocalInferenceMemoryDomainIdSchema.make(storeId),
    key,
  }
}

export const projectInferenceHardware = (
  hardware: InferenceSchema.HardwareSnapshot,
  instances: InferenceSchema.ModelInstancesSnapshot,
): Effect.Effect<LocalInferenceHardware, InferenceHardwareProjectionError> => Effect.gen(function* () {
  // Host RAM counts only what this process may use: a container's memory limit, not the whole host's RAM.
  const host = hardware.host_ram
  const placements = yield* resolvePlacements(hardware)
  const active = yield* resolveActive(hardware, instances)
  const gpuUnusedReason = resolveGpuUnusedReason(hardware, active, deviceBytes(hardware, placements))
  const memoryDomainFold = memoryDomainFoldFromHardware(hardware)
  const integratedPhysicalIds = new Set(
    hardware.physical_devices
      .filter(physical => physical.kind === "integrated_gpu")
      .map(physical => physical.id),
  )
  const integratedCarveoutMemory = hardware.device_memory.filter(memory =>
    integratedPhysicalIds.has(memory.physical_device_id),
  )
  const discreteDeviceMemory = hardware.device_memory.filter(memory =>
    !integratedPhysicalIds.has(memory.physical_device_id),
  )
  const {
    configuredLimit: hostConfiguredLimit,
    isContainerLimited,
    osHostCapacityBytes,
  } = resolveHostOsCapacity(host.store)
  const integratedDedicatedBytes = isContainerLimited
    ? 0
    : integratedCarveoutMemory.reduce((sum, memory) => sum + memory.store.total_capacity_bytes, 0)
  const totalSystemMemoryBytes = osHostCapacityBytes + integratedDedicatedBytes
  const activeIntegrated = active.physical.kind === "integrated_gpu"
  const activeIntegratedCarveout = activeIntegrated
    ? integratedCarveoutMemory.find(memory => memory.physical_device_id === active.physical.id)
    : undefined
  const activeDedicatedBytes = activeIntegrated && !isContainerLimited && activeIntegratedCarveout !== undefined
    ? activeIntegratedCarveout.store.total_capacity_bytes
    : 0
  const residentCarveoutFree = activeIntegratedCarveout === undefined
    ? Option.none()
    : Option.flatMap(activeIntegratedCarveout.current_free_bytes, Option.fromNullable)
  const hostAvailableBytes = Option.match(residentCarveoutFree, {
    onSome: free => Math.min(totalSystemMemoryBytes, Math.max(0, free)),
    onNone: () => Math.min(totalSystemMemoryBytes, host.current_free_bytes + activeDedicatedBytes),
  })
  const unifiedGpuCapacityBytes = activeIntegrated && active.executor.availability.type === "available"
    ? active.executor.availability.stable_capacity_bytes
    : undefined
  const accelerators = hardware.physical_devices.flatMap(physical => {
    const executors = physical.executors.filter(executor => executor.availability.type === "available")
    const [first] = executors
    return physical.kind === "cpu" || first === undefined ? [] : [{
      acceleratorId: LocalInferenceAcceleratorIdSchema.make(physical.id),
      name: inferenceAcceleratorDisplayName(first),
      executors: executors.map(executor => ({
        deviceId: LocalInferenceDeviceIdSchema.make(executor.id),
        backend: executor.backend,
        memoryDomainIds: [...new Set(placements.get(executor.id)!.map(path =>
          memoryDomainFold.canonicalDomainId(path.store)))],
      })),
    }]
  })
  const hostAllocationCapacityBytes = Math.min(
    totalSystemMemoryBytes,
    host.store.allocation_capacity_bytes + integratedDedicatedBytes,
    hostConfiguredLimit?.maxBytes ?? Number.POSITIVE_INFINITY,
  )
  const memoryDomains = [
    {
      memoryDomainId: LocalInferenceMemoryDomainIdSchema.make(host.store.id),
      // Host RAM is unified only when it is the active device's own memory: a GPU is integrated
      // exactly when its memory is the host's. Any BIOS-carved integrated GPU memory is folded
      // into this single unified/system domain rather than double-listed as a discrete GPU.
      kind: activeIntegrated ? "UnifiedMemory" as const : "System" as const,
      totalBytes: totalSystemMemoryBytes,
      availableBytes: Option.some(hostAvailableBytes),
      ...(hostAllocationCapacityBytes < totalSystemMemoryBytes || hostConfiguredLimit !== undefined
        ? { allocationCapacityBytes: hostAllocationCapacityBytes }
        : {}),
      ...(isContainerLimited ? { osLimited: true } : {}),
      ...(hostConfiguredLimit !== undefined ? { configuredLimit: hostConfiguredLimit } : {}),
    },
    ...discreteDeviceMemory.map(memory => {
      const configuredLimit = projectStoreLimit(memory.store.configured_limit)
      return {
        memoryDomainId: LocalInferenceMemoryDomainIdSchema.make(memory.store.id),
        kind: "PhysicalDevice" as const,
        totalBytes: memory.store.total_capacity_bytes,
        availableBytes: Option.flatMap(memory.current_free_bytes, Option.fromNullable),
        ...(memory.store.allocation_capacity_bytes < memory.store.total_capacity_bytes || configuredLimit !== undefined
          ? { allocationCapacityBytes: memory.store.allocation_capacity_bytes }
          : {}),
        ...(configuredLimit !== undefined ? { configuredLimit } : {}),
        physicalDeviceId: LocalInferenceAcceleratorIdSchema.make(memory.physical_device_id),
      }
    }),
  ]
  const platform = hardware.platform === "macos"
    ? "MacOS"
    : hardware.platform === "windows"
      ? "Windows"
      : hardware.platform === "linux"
        ? "Linux"
        : yield* new InferenceHardwareProjectionError({ message: `Unsupported ICN platform ${hardware.platform}` })
  const architecture = hardware.architecture === "aarch64" || hardware.architecture === "arm64"
    ? "Arm64"
    : hardware.architecture === "x86_64" || hardware.architecture === "amd64" || hardware.architecture === "x64"
      ? "X64"
      : yield* new InferenceHardwareProjectionError({ message: `Unsupported ICN architecture ${hardware.architecture}` })
  const readyDevices = instances.instances.flatMap(({ lifecycle }) =>
    lifecycle._tag === "Ready"
      ? Option.getOrElse(lifecycle.devices ?? Option.none(), () => [lifecycle.device]).map((d) => d.id)
      : [])
  const selectedIds = Option.getOrElse(hardware.selected_executors ?? Option.none(), () => [])
  const activeIds = (readyDevices.length > 0
    ? readyDevices
    : selectedIds.length > 0
      ? selectedIds
      : [active.executor.id]
  ).map((id) => LocalInferenceDeviceIdSchema.make(id))
  const deviceSelectionMode = Option.getOrElse(hardware.device_selection_mode ?? Option.none(), () => "automatic" as const)
  const interconnect = Option.map(hardware.interconnect ?? Option.none(), projectInferenceInterconnect)
  return {
    platform,
    architecture,
    productName: Option.flatMap(hardware.system_product_name, Option.fromNullable),
    identity: machineIdentity(hardware),
    processor: Option.flatMap(hardware.cpu_model, Option.fromNullable),
    chipCores: hardware.chip_cores,
    logicalCpus: hardware.logical_cpus,
    cpuPoolCores: hardware.cpu_pool_cores,
    totalSystemMemoryBytes,
    ...(unifiedGpuCapacityBytes !== undefined ? { unifiedGpuCapacityBytes } : {}),
    accelerators,
    activeDeviceId: LocalInferenceDeviceIdSchema.make(active.executor.id),
    activeDeviceIds: activeIds,
    deviceSelectionMode,
    ...(Option.isSome(interconnect) ? { interconnect: interconnect.value } : {}),
    memoryDomains,
    modelStorage: Option.map(
      Option.fromNullable(hardware.volumes.find(volume => volume.roles.includes("model_store"))),
      volume => ({ freeBytes: volume.current_free_bytes }),
    ),
    ...(Option.isSome(gpuUnusedReason) ? { gpuUnusedReason: gpuUnusedReason.value } : {}),
  }
})


/**
 * The memory a GPU has, as its driver states it: its own memory store's total, and for host RAM
 * its placement reaches, what the paths' grants let it place there (host RAM's total where a path
 * is ungranted). An executor without a placement (unavailable) has its physical device's own
 * memory, or host RAM's total for a GPU whose memory is the host's.
 */
const deviceBytes = (
  hardware: InferenceSchema.HardwareSnapshot,
  placements: ReadonlyMap<string, readonly AccessPath[]>,
) => {
  const host = hardware.host_ram.store
  return ({ executor, physical }: SnapshotExecutor): number => {
    const placed = placements.get(executor.id)!
    if (placed.length === 0) {
      return hardware.device_memory.find(memory => memory.physical_device_id === physical.id)?.store.total_capacity_bytes
        ?? host.total_capacity_bytes
    }
    const stores = new Set(placed.map(path => path.store))
    const own = hardware.device_memory.filter(memory => stores.has(memory.store.id))
      .reduce((total, memory) => total + memory.store.total_capacity_bytes, 0)
    const onHost = placed.filter(path => path.store === host.id).reduce((total, path) =>
      total + Option.match(Option.flatMap(path.grant, Option.fromNullable), {
        onNone: () => host.total_capacity_bytes,
        onSome: grant => grant.bytes,
      }), 0)
    return own + Math.min(onHost, host.total_capacity_bytes)
  }
}

/** Automatic backend preference order (`Metal > CUDA > Vulkan > CPU`). */
const BACKEND_PRIORITY: Readonly<Record<InferenceSchema.ExecutionBackend, number>> = {
  metal: 0,
  cuda: 1,
  vulkan: 2,
  cpu: 3,
}

/**
 * Why a preferred GPU or backend is not being used:
 * - When a fallback GPU backend (e.g. Vulkan) is active on a physical GPU whose higher-priority
 *   backend (e.g. CUDA) was discovered and rejected during admission, surface that backend's
 *   typed rejection reason so CUDA->Vulkan fallbacks are never silent (#549).
 * - When running on CPU, report the largest physical GPU executor's unavailability or backend
 *   diagnostic (or "not selected"), and when no physical GPU executor was reported at all, the
 *   first non-CPU backend diagnostic.
 */
const resolveGpuUnusedReason = (
  hardware: InferenceSchema.HardwareSnapshot,
  active: SnapshotExecutor,
  bytes: (entry: SnapshotExecutor) => number,
): Option.Option<string> => {
  if (active.physical.kind !== "cpu") {
    const activePriority = BACKEND_PRIORITY[active.executor.backend]
    const rejectedHigher = active.physical.executors
      .filter(
        (executor): executor is InferenceSchema.HardwareExecutor & {
          readonly availability: { readonly type: "unavailable"; readonly reason: string }
        } =>
          BACKEND_PRIORITY[executor.backend] < activePriority
          && executor.availability.type === "unavailable"
          && executor.availability.reason.trim().length > 0,
      )
      .sort((a, b) => BACKEND_PRIORITY[a.backend] - BACKEND_PRIORITY[b.backend])[0]
    return rejectedHigher === undefined
      ? Option.none()
      : Option.some(`${rejectedHigher.backend}: ${rejectedHigher.availability.reason.trim()}`)
  }
  const diagnostics = Option.getOrElse(hardware.backend_diagnostics, () => [])
  const largestFirst = snapshotExecutors(hardware).filter(({ physical }) => physical.kind !== "cpu")
    .sort((a, b) => bytes(b) - bytes(a))
  const unused = largestFirst[0]
  if (unused !== undefined) {
    if (unused.executor.availability.type === "unavailable") {
      return Option.some(unused.executor.availability.reason)
    }
    const diagnostic = diagnostics.find(item => item.source.type === "backend" && item.source.backend === unused.executor.backend)
    if (diagnostic) return Option.some(`${unused.executor.backend}: ${diagnostic.message}`)
    return Option.some(`${unused.executor.backend}: not selected`)
  }
  const backendDiagnostic = diagnostics.find(
    (item): item is InferenceSchema.HardwareBackendDiagnostic & { readonly source: { readonly type: "backend"; readonly backend: InferenceSchema.ExecutionBackend } } =>
      item.source.type === "backend" && item.source.backend !== "cpu" && item.message.trim().length > 0,
  )
  return backendDiagnostic === undefined
    ? Option.none()
    : Option.some(`${backendDiagnostic.source.backend}: ${backendDiagnostic.message.trim()}`)
}

/** The machine as one record: the active device's backend, its GPU if it is one, and why a present GPU is not used. */
export const summarizeInferenceHardware = (
  hardware: InferenceSchema.HardwareSnapshot,
  instances: InferenceSchema.ModelInstancesSnapshot,
): Effect.Effect<AcnHardwareSummary, InferenceHardwareProjectionError> => Effect.gen(function* () {
  const bytes = deviceBytes(hardware, yield* resolvePlacements(hardware))
  const active = yield* resolveActive(hardware, instances)
  const used = active.physical.kind === "cpu" ? undefined : active
  return {
    backend: active.executor.backend,
    gpuName: Option.fromNullable(used?.executor.name).pipe(Option.filter(name => name.length > 0)),
    gpuKind: used ? Option.some(used.physical.kind === "integrated_gpu" ? "integrated" : "discrete") : Option.none(),
    gpuMemoryBytes: used ? Option.some(bytes(used)) : Option.none(),
    gpuCount: hardware.physical_devices.filter(physical => physical.kind !== "cpu").length,
    gpuUnusedReason: resolveGpuUnusedReason(hardware, active, bytes),
    cpuModel: Option.flatMap(hardware.cpu_model, Option.fromNullable).pipe(Option.filter(model => model.trim().length > 0)),
    cpuPoolCores: hardware.cpu_pool_cores,
    logicalCpus: hardware.logical_cpus,
    memoryBytes: resolveHostOsCapacity(hardware.host_ram.store).osHostCapacityBytes,
  } satisfies AcnHardwareSummary
})
