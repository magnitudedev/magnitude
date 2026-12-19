import { Effect, Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import { HardwareSnapshot, MemoryAssessment, ModelInstance, ModelInstancesSnapshot, ModelPlacement } from "@magnitudedev/icn-protocol/schemas"
import {
  projectInferenceMemoryAssessments,
  projectInferencePlacement,
  projectInferenceResidency,
} from "./inference-projection"
import { memoryDomainFoldFromHardware, projectInferenceHardware } from "./schemas/inference-projection"
import { LocalModelPlacementSchema, ModelResidencySchema } from "./schemas/model-state"

const instance = (lifecycle: unknown) =>
  Schema.decodeUnknownSync(ModelInstance)({ id: "instance-1", modelId: "model:gguf:q4", lifecycle })

/** How a load serves, as the service contract carries it. */
const serving = { promptGroupPlaces: { held: 3, capacity: 8 } } as const

describe("inference residency projection", () => {
  it("keeps why a stopped instance stopped", () => {
    expect(projectInferenceResidency(instance({ _tag: "Stopped", reason: "memory_pressure" })))
      .toEqual({ _tag: "Stopped", reason: "memory_pressure" })
    expect(projectInferenceResidency(instance({ _tag: "Stopped", reason: "user_stop" })))
      .toEqual({ _tag: "Stopped", reason: "user_stop" })
  })

  it("carries the device a ready instance runs on, and how it serves", () => {
    expect(projectInferenceResidency(instance({
      _tag: "Ready", allocation: { contextWindowTokens: 4096, memoryDomains: [], ...serving }, device: { id: "cuda:0", backend: "cuda" },
    }))).toEqual({
      _tag: "Ready",
      allocation: { contextWindowTokens: 4096, memoryDomains: [], ...serving, streaming: Option.none() },
      device: { deviceId: "cuda:0", backend: "cuda" },
    })
  })

  it("carries a memory shortage with its form and optional memory domain", () => {
    const failed = (shortage: unknown) => projectInferenceResidency(instance({
      _tag: "Failed",
      failure: { _tag: "MemoryShortage", code: "memory_shortage", message: "short", retryable: true, shortage },
    }))
    expect(failed({ _tag: "Blocked", requiredBytes: 30, availableBytes: 24 })).toEqual({
      _tag: "Failed",
      failure: {
        _tag: "MemoryShortage", code: "memory_shortage", message: "short", retryable: true,
        shortage: { _tag: "Blocked", requiredBytes: 30, availableBytes: 24 },
      },
    })
    expect(failed({
      _tag: "Blocked",
      requiredBytes: 12_701_536_596,
      availableBytes: 10_595_991_552,
      domain: "gpu_memory",
    })).toEqual({
      _tag: "Failed",
      failure: {
        _tag: "MemoryShortage", code: "memory_shortage", message: "short", retryable: true,
        shortage: {
          _tag: "Blocked",
          requiredBytes: 12_701_536_596,
          availableBytes: 10_595_991_552,
          domain: "gpu_memory",
        },
      },
    })
  })

  it("carries where a streamed load's experts are, in the service contract's wire shape", () => {
    const streaming = {
      experts: 256,
      slots: 64,
      floorSlots: 26,
      ceilingSlots: 256,
      tiers: [{ memoryDomainId: "cuda-0", bytes: 300 }, { memoryDomainId: "system", bytes: 400 }],
      host: {
        memoryDomainId: "system", slots: 32, ceilingSlots: 64, bytes: 210,
        lastResize: { _tag: "Shrank", to: 32, by: 1, atUnixMs: 1234 },
      },
      diskBytes: 300,
      tables: [{
        records: 40, floorRecords: 1, ceilingRecords: 42, bytes: 500,
        lastResize: { _tag: "Grew", from: 39, by: 1, atUnixMs: 1200 },
      }],
      lastResize: { _tag: "Shrank", to: 64, by: 2, atUnixMs: 1100 },
    }
    const ready = projectInferenceResidency(instance({
      _tag: "Ready",
      allocation: { contextWindowTokens: 4096, memoryDomains: [], ...serving, streaming },
      device: { id: "cuda:0", backend: "cuda" },
    }))
    const encoded = Schema.encodeSync(ModelResidencySchema)(ready)
    expect(encoded).toEqual({
      _tag: "Ready",
      allocation: { contextWindowTokens: 4096, memoryDomains: [], ...serving, streaming },
      device: { deviceId: "cuda:0", backend: "cuda" },
    })
    expect(Schema.decodeUnknownSync(ModelResidencySchema)(encoded)).toEqual(ready)
  })

  it("leaves a load without an expert bank without streaming status", () => {
    const ready = projectInferenceResidency(instance({
      _tag: "Ready",
      allocation: { contextWindowTokens: 4096, memoryDomains: [], ...serving },
      device: { id: "cuda:0", backend: "cuda" },
    }))
    expect(ready).toMatchObject({ allocation: { streaming: Option.none() } })
  })

  it("folds integrated GPU carve-out stores into system across hardware, allocations, streaming tiers, and assessments (#612)", () => {
    const igpuId = "uuid:00000000c60000000000000000000000"
    const igpuStoreId = `device-memory:${igpuId}`
    const dgpuId = "uuid:11111111222222223333333344444444"
    const dgpuStoreId = `device-memory:${dgpuId}`
    const store = (id: string, total = 8_000) => ({
      id,
      total_capacity_bytes: total,
      capacity_basis: "vulkan_heap" as const,
      allocation_capacity_bytes: total,
    })
    const hardware = Schema.decodeUnknownSync(HardwareSnapshot)({
      captured_at: 1,
      platform: "linux",
      architecture: "x86_64",
      form_factor: "mini_pc",
      native_build: "test",
      topology_fingerprint: "test",
      chip_cores: 8,
      logical_cpus: 16,
      cpu_pool_cores: 8,
      selected_executor: "vulkan:0",
      physical_devices: [
        {
          id: "host:cpu",
          kind: "cpu",
          executors: [{
            id: "host-cpu",
            backend: "cpu",
            name: "Ryzen 7 8745HS",
            description: "Ryzen 7 8745HS (cpu)",
            device_placement: [0],
            upload_placement: [],
            availability: { type: "available", stable_capacity_bytes: 27_000 },
          }],
        },
        {
          id: igpuId,
          kind: "integrated_gpu",
          executors: [{
            id: "vulkan:0",
            backend: "vulkan",
            name: "AMD Radeon 780M",
            description: "AMD Radeon 780M (vulkan)",
            device_placement: [1, 2],
            upload_placement: [2],
            availability: { type: "available", stable_capacity_bytes: 28_000 },
          }],
        },
        {
          id: dgpuId,
          kind: "gpu",
          executors: [{
            id: "vulkan:1",
            backend: "vulkan",
            name: "AMD Radeon RX 9060 XT",
            description: "AMD Radeon RX 9060 XT (vulkan)",
            device_placement: [3],
            upload_placement: [2],
            availability: { type: "available", stable_capacity_bytes: 15_000 },
          }],
        },
      ],
      host_ram: {
        store: { ...store("system", 27_000), capacity_basis: "linux_mem_total" as const },
        current_free_bytes: 20_000,
      },
      device_memory: [
        { physical_device_id: igpuId, store: store(igpuStoreId, 4_000), current_free_bytes: 22_000 },
        { physical_device_id: dgpuId, store: store(dgpuStoreId, 16_000), current_free_bytes: 15_000 },
      ],
      volumes: [],
      access_paths: [
        { id: 0, executor: "host-cpu", store: "system" },
        { id: 1, executor: "vulkan:0", store: igpuStoreId },
        { id: 2, executor: "vulkan:0", store: "system" },
        { id: 3, executor: "vulkan:1", store: dgpuStoreId },
      ],
      transfer_paths: [],
      backend_diagnostics: [],
    })
    const fold = memoryDomainFoldFromHardware(hardware)
    const emptyInstances = Schema.decodeUnknownSync(ModelInstancesSnapshot)({ revision: 0, instances: [] })
    const projectedHardware = Effect.runSync(projectInferenceHardware(hardware, emptyInstances))
    const hardwareDomainIds = new Set(projectedHardware.memoryDomains.map((domain) => domain.memoryDomainId))
    expect(hardwareDomainIds).toEqual(new Set(["system", dgpuStoreId]))

    const ready = projectInferenceResidency(instance({
      _tag: "Ready",
      allocation: {
        contextWindowTokens: 32_768,
        memoryDomains: [
          { memoryDomainId: igpuStoreId, modelBytes: 10_000, contextBytes: 2_000, computeBytes: 500, auxiliaryBytes: 100 },
          { memoryDomainId: "system", modelBytes: 4_000, contextBytes: 500, computeBytes: 200, auxiliaryBytes: 50 },
          { memoryDomainId: dgpuStoreId, modelBytes: 1_000, contextBytes: 0, computeBytes: 0, auxiliaryBytes: 0 },
        ],
        ...serving,
        streaming: {
          experts: 128,
          slots: 64,
          floorSlots: 8,
          ceilingSlots: 96,
          tiers: [
            { memoryDomainId: igpuStoreId, bytes: 12_000 },
            { memoryDomainId: "system", bytes: 6_000 },
            { memoryDomainId: dgpuStoreId, bytes: 3_000 },
          ],
          diskBytes: 18_000,
          tables: [],
        },
      },
      device: { id: "vulkan:0", backend: "vulkan" },
    }), fold)

    expect(ready._tag).toBe("Ready")
    if (ready._tag !== "Ready") throw new Error("expected Ready")
    expect(ready.allocation.memoryDomains).toEqual([
      { memoryDomainId: "system", modelBytes: 14_000, contextBytes: 2_500, computeBytes: 700, auxiliaryBytes: 150 },
      { memoryDomainId: dgpuStoreId, modelBytes: 1_000, contextBytes: 0, computeBytes: 0, auxiliaryBytes: 0 },
    ])
    const streaming = Option.getOrThrow(ready.allocation.streaming)
    expect(streaming.tiers).toEqual([
      { memoryDomainId: "system", bytes: 18_000 },
      { memoryDomainId: dgpuStoreId, bytes: 3_000 },
    ])
    expect(streaming.tiers.every((tier) => hardwareDomainIds.has(tier.memoryDomainId))).toBe(true)

    const stopping = projectInferenceResidency(instance({
      _tag: "Stopping",
      reason: "user_stop",
      allocation: {
        _tag: "Resident",
        allocation: {
          contextWindowTokens: 32_768,
          memoryDomains: [{ memoryDomainId: igpuStoreId, modelBytes: 10_000, contextBytes: 0, computeBytes: 0, auxiliaryBytes: 0 }],
          ...serving,
          streaming: {
            experts: 128,
            slots: 64,
            floorSlots: 8,
            ceilingSlots: 96,
            tiers: [{ memoryDomainId: igpuStoreId, bytes: 12_000 }],
            diskBytes: 18_000,
            tables: [],
          },
        },
      },
    }), fold)
    expect(stopping._tag).toBe("Stopping")
    if (stopping._tag !== "Stopping" || stopping.allocation._tag !== "Resident") throw new Error("expected Resident Stopping")
    expect(Option.getOrThrow(stopping.allocation.allocation.streaming).tiers).toEqual([
      { memoryDomainId: "system", bytes: 12_000 },
    ])

    const assessments = projectInferenceMemoryAssessments(
      [
        Schema.decodeUnknownSync(MemoryAssessment)({
          memoryDomainId: igpuStoreId,
          capacityBytes: 28_000,
          requiredBytes: 20_000,
          remainingBytes: 8_000,
        }),
      ],
      fold,
    )
    expect(assessments).toEqual([
      { memoryDomainId: "system", capacityBytes: 28_000, requiredBytes: 20_000, remainingBytes: 8_000 },
    ])
  })
})

describe("inference placement projection", () => {
  const decodeNative = (raw: unknown) => Schema.decodeUnknownSync(ModelPlacement)(raw)

  it("strips an absent mesh Option so single-GPU placements decode cleanly", () => {
    const native = decodeNative({ deviceBytes: 4_096, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 })
    expect(Option.isNone(native.mesh)).toBe(true)
    const projected = projectInferencePlacement(native)
    expect(projected).toEqual({ deviceBytes: 4_096, hostBytes: 0, diskBytes: 0, lookupDiskBytes: 0 })
    expect("mesh" in projected).toBe(false)
    expect(Schema.decodeUnknownSync(LocalModelPlacementSchema)(projected)).toEqual(projected)
  })

  it("projects multi-GPU mesh metadata with interconnect and absent singleGpuReason", () => {
    const native = decodeNative({
      deviceBytes: 20_000,
      hostBytes: 0,
      diskBytes: 0,
      lookupDiskBytes: 0,
      mesh: {
        gpuCount: 2,
        devices: ["cuda:0", "cuda:1"],
        splitPercents: [55, 45],
        gpuSplitBytes: [11_000, 9_000],
        interconnect: "nv_link",
      },
    })
    const projected = projectInferencePlacement(native)
    expect(projected).toEqual({
      deviceBytes: 20_000,
      hostBytes: 0,
      diskBytes: 0,
      lookupDiskBytes: 0,
      mesh: {
        gpuCount: 2,
        devices: ["cuda:0", "cuda:1"],
        splitPercents: [55, 45],
        gpuSplitBytes: [11_000, 9_000],
        interconnect: "nvlink",
      },
    })
    expect(Schema.decodeUnknownSync(LocalModelPlacementSchema)(projected)).toEqual(projected)
  })

  it("projects singleGpuReason and omits blank reasons or absent interconnect", () => {
    const withReason = projectInferencePlacement(decodeNative({
      deviceBytes: 8_000,
      hostBytes: 0,
      diskBytes: 0,
      lookupDiskBytes: 0,
      mesh: {
        gpuCount: 1,
        devices: ["cuda:0"],
        splitPercents: [100],
        gpuSplitBytes: [8_000],
        singleGpuReason: "Fits on one GPU",
      },
    }))
    expect(withReason.mesh).toEqual({
      gpuCount: 1,
      devices: ["cuda:0"],
      splitPercents: [100],
      gpuSplitBytes: [8_000],
      singleGpuReason: "Fits on one GPU",
    })
    expect(Schema.decodeUnknownSync(LocalModelPlacementSchema)(withReason)).toEqual(withReason)

    const blankReason = projectInferencePlacement(decodeNative({
      deviceBytes: 8_000,
      hostBytes: 0,
      diskBytes: 0,
      lookupDiskBytes: 0,
      mesh: { gpuCount: 0, singleGpuReason: "   " },
    }))
    expect(blankReason.mesh).toEqual({
      gpuCount: 1,
      devices: [],
      splitPercents: [],
      gpuSplitBytes: [],
    })
    expect(Schema.decodeUnknownSync(LocalModelPlacementSchema)(blankReason)).toEqual(blankReason)
  })
})
