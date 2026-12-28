import { Option } from "effect"
import type * as InferenceSchema from "@magnitudedev/icn-protocol/schemas"
import {
  LocalInferenceDeviceIdSchema,
  type GpuInterconnect,
  type LocalInferenceMemoryDomainId,
  type LocalModelPlacement,
  type MemoryAssessment,
  type MemoryShortage,
  type ModelInstanceAllocation,
  type ModelLoadDevice,
  type ModelLoadPlan,
  type ModelMeshPlacement,
  type ModelResidency,
  type ModelStreamingStatus,
  type StreamingResize,
} from "./schemas/model-state"
import {
  identityMemoryDomainFold,
  type MemoryDomainFold,
} from "./schemas/inference-projection"

export const projectInferenceInterconnect = (
  interconnect: InferenceSchema.HardwareInterconnect,
): GpuInterconnect => interconnect === "nv_link" ? "nvlink" : interconnect

export const projectInferenceMeshPlacement = (
  mesh: InferenceSchema.ModelMeshPlacement,
): ModelMeshPlacement => {
  const interconnect = Option.map(mesh.interconnect ?? Option.none(), projectInferenceInterconnect)
  const singleGpuReason = Option.flatMap(mesh.singleGpuReason ?? Option.none(), (value) => value.trim().length > 0 ? Option.some(value) : Option.none())
  return {
    gpuCount: Math.max(1, mesh.gpuCount),
    devices: Option.getOrElse(mesh.devices ?? Option.none(), () => []).map((id) => LocalInferenceDeviceIdSchema.make(id)),
    splitPercents: Option.getOrElse(mesh.splitPercents ?? Option.none(), () => []),
    gpuSplitBytes: Option.getOrElse(mesh.gpuSplitBytes ?? Option.none(), () => []),
    ...(Option.isSome(interconnect) ? { interconnect: interconnect.value } : {}),
    ...(Option.isSome(singleGpuReason) ? { singleGpuReason: singleGpuReason.value } : {}),
  }
}

export const projectInferencePlacement = (
  placement: InferenceSchema.ModelPlacement,
): LocalModelPlacement => {
  const mesh = Option.map(placement.mesh ?? Option.none(), projectInferenceMeshPlacement)
  return {
    deviceBytes: placement.deviceBytes,
    hostBytes: placement.hostBytes,
    diskBytes: placement.diskBytes,
    lookupDiskBytes: placement.lookupDiskBytes,
    ...(Option.isSome(mesh) ? { mesh: mesh.value } : {}),
  }
}

const projectInferenceResize = (resize: InferenceSchema.StreamingResize): StreamingResize =>
  resize._tag === "Shrank"
    ? { _tag: "Shrank", to: resize.to, by: resize.by, atUnixMs: resize.atUnixMs }
    : { _tag: "Grew", from: resize.from, by: resize.by, atUnixMs: resize.atUnixMs }

export const projectInferenceMemoryAssessments = (
  domains: readonly InferenceSchema.MemoryAssessment[],
  fold: MemoryDomainFold = identityMemoryDomainFold,
): readonly MemoryAssessment[] => {
  const merged = new Map<LocalInferenceMemoryDomainId, MemoryAssessment>()
  for (const domain of domains) {
    const memoryDomainId = fold.canonicalDomainId(domain.memoryDomainId)
    const existing = merged.get(memoryDomainId)
    if (existing === undefined) {
      merged.set(memoryDomainId, {
        memoryDomainId,
        capacityBytes: domain.capacityBytes,
        requiredBytes: domain.requiredBytes,
        remainingBytes: domain.remainingBytes,
      })
    } else {
      const capacityBytes = existing.capacityBytes + domain.capacityBytes
      const requiredBytes = existing.requiredBytes + domain.requiredBytes
      merged.set(memoryDomainId, {
        memoryDomainId,
        capacityBytes,
        requiredBytes,
        remainingBytes: capacityBytes - requiredBytes,
      })
    }
  }
  return [...merged.values()]
}

const projectInferenceStreaming = (
  streaming: InferenceSchema.ModelStreamingStatus,
  fold: MemoryDomainFold = identityMemoryDomainFold,
): ModelStreamingStatus => {
  const tiers = new Map<LocalInferenceMemoryDomainId, ModelStreamingStatus["tiers"][number]>()
  for (const tier of streaming.tiers) {
    const memoryDomainId = fold.canonicalDomainId(tier.memoryDomainId)
    const existing = tiers.get(memoryDomainId)
    tiers.set(
      memoryDomainId,
      existing === undefined
        ? { memoryDomainId, bytes: tier.bytes }
        : { memoryDomainId, bytes: existing.bytes + tier.bytes },
    )
  }
  return {
    experts: streaming.experts,
    slots: streaming.slots,
    floorSlots: streaming.floorSlots,
    ceilingSlots: streaming.ceilingSlots,
    tiers: [...tiers.values()],
    host: Option.map(streaming.host, (host) => ({
      memoryDomainId: fold.canonicalDomainId(host.memoryDomainId),
      slots: host.slots,
      ceilingSlots: host.ceilingSlots,
      bytes: host.bytes,
      lastResize: Option.map(host.lastResize, projectInferenceResize),
    })),
    diskBytes: streaming.diskBytes,
    tables: streaming.tables.map((table) => ({
      records: table.records,
      floorRecords: table.floorRecords,
      ceilingRecords: table.ceilingRecords,
      bytes: table.bytes,
      lastResize: Option.map(table.lastResize, projectInferenceResize),
    })),
    lastResize: Option.map(streaming.lastResize, projectInferenceResize),
  }
}

export const projectInferenceAllocation = (
  allocation: InferenceSchema.ModelInstanceAllocation,
  fold: MemoryDomainFold = identityMemoryDomainFold,
): ModelInstanceAllocation => {
  const memoryDomains = new Map<LocalInferenceMemoryDomainId, ModelInstanceAllocation["memoryDomains"][number]>()
  for (const domain of allocation.memoryDomains) {
    const memoryDomainId = fold.canonicalDomainId(domain.memoryDomainId)
    const existing = memoryDomains.get(memoryDomainId)
    memoryDomains.set(
      memoryDomainId,
      existing === undefined
        ? {
            memoryDomainId,
            modelBytes: domain.modelBytes,
            contextBytes: domain.contextBytes,
            computeBytes: domain.computeBytes,
            auxiliaryBytes: domain.auxiliaryBytes,
          }
        : {
            memoryDomainId,
            modelBytes: existing.modelBytes + domain.modelBytes,
            contextBytes: existing.contextBytes + domain.contextBytes,
            computeBytes: existing.computeBytes + domain.computeBytes,
            auxiliaryBytes: existing.auxiliaryBytes + domain.auxiliaryBytes,
          },
    )
  }
  return {
    contextWindowTokens: allocation.contextWindowTokens,
    memoryDomains: [...memoryDomains.values()],
    promptGroupPlaces: allocation.promptGroupPlaces,
    streaming: Option.map(allocation.streaming, (streaming) => projectInferenceStreaming(streaming, fold)),
  }
}

export const projectInferenceLoadDevice = (
  device: InferenceSchema.ModelLoadDevice,
): ModelLoadDevice => ({
  deviceId: LocalInferenceDeviceIdSchema.make(device.id),
  backend: device.backend,
})

export const projectInferenceLoadPlan = (
  plan: InferenceSchema.ModelLoadPlan,
): ModelLoadPlan => {
  const devices = Option.getOrElse(plan.devices ?? Option.none(), () => []).map(projectInferenceLoadDevice)
  return {
    contextWindowTokens: plan.contextWindowTokens,
    requiredMemoryBytes: plan.requiredMemoryBytes,
    device: projectInferenceLoadDevice(plan.device),
    ...(devices.length > 0 ? { devices } : {}),
  }
}

const projectMemoryShortage = (shortage: InferenceSchema.MemoryShortage): MemoryShortage => {
  const domain = Option.getOrUndefined(shortage.domain ?? Option.none())
  return {
    _tag: "Blocked",
    requiredBytes: shortage.requiredBytes,
    availableBytes: shortage.availableBytes,
    ...(domain !== undefined ? { domain } : {}),
  }
}

export const projectInferenceResidency = (
  instance: InferenceSchema.ModelInstance,
  fold: MemoryDomainFold = identityMemoryDomainFold,
): ModelResidency => {
  switch (instance.lifecycle._tag) {
    case "Loading": return {
      _tag: "Loading",
      stage: instance.lifecycle.stage,
      fraction: instance.lifecycle.fraction,
      plannedAllocation: Option.map(instance.lifecycle.plannedAllocation, projectInferenceLoadPlan),
    }
    case "Ready": {
      const devices = Option.getOrElse(instance.lifecycle.devices ?? Option.none(), () => []).map(projectInferenceLoadDevice)
      const mesh = Option.map(instance.lifecycle.mesh ?? Option.none(), projectInferenceMeshPlacement)
      return {
        _tag: "Ready",
        allocation: projectInferenceAllocation(instance.lifecycle.allocation, fold),
        device: projectInferenceLoadDevice(instance.lifecycle.device),
        ...(devices.length > 0 ? { devices } : {}),
        ...(Option.isSome(mesh) ? { mesh: mesh.value } : {}),
      }
    }
    case "Stopping": return {
      _tag: "Stopping",
      reason: instance.lifecycle.reason,
      allocation: instance.lifecycle.allocation._tag === "Resident"
        ? { _tag: "Resident", allocation: projectInferenceAllocation(instance.lifecycle.allocation.allocation, fold) }
        : { _tag: "Planned", allocation: Option.map(instance.lifecycle.allocation.allocation, projectInferenceLoadPlan) },
    }
    case "Stopped": return { _tag: "Stopped", reason: instance.lifecycle.reason }
    case "Failed": return {
      _tag: "Failed",
      failure: instance.lifecycle.failure._tag === "MemoryShortage"
        ? {
            _tag: "MemoryShortage",
            code: "memory_shortage",
            message: instance.lifecycle.failure.message,
            retryable: instance.lifecycle.failure.retryable,
            shortage: projectMemoryShortage(instance.lifecycle.failure.shortage),
          }
        : {
            code: instance.lifecycle.failure.code,
            message: instance.lifecycle.failure.message,
            retryable: instance.lifecycle.failure.retryable,
          },
    }
  }
}
