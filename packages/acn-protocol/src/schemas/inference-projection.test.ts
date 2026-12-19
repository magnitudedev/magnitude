import { Effect, Either, Option, Schema } from "effect"
import { expect, it } from "vitest"
import { HardwareSnapshot, ModelInstancesSnapshot } from "@magnitudedev/icn-protocol/schemas"
import { projectInferenceHardware, summarizeInferenceHardware } from "./inference-projection"

const store = (id: string) => ({
  id, total_capacity_bytes: 64, allocation_capacity_bytes: 64, capacity_basis: "linux_mem_total",
})
const host = { store: store("system"), current_free_bytes: 32 }
const executor = (id: string, backend: string, paths: number[], reason?: string) => ({
  id, backend, name: "Test GPU", description: "Test GPU", device_placement: paths, upload_placement: paths,
  availability: reason === undefined ? { type: "available", stable_capacity_bytes: 60 }
    : { type: "unavailable", reason },
})
const gpu = {
  id: "physical-gpu", kind: "integrated_gpu", executors: [executor("cuda:0", "cuda", [0]), executor("vulkan:0", "vulkan", [1])],
}
const cpu = { id: "host", kind: "cpu", executors: [executor("host-cpu", "cpu", [])] }
const paths = [
  { id: 0, executor: "cuda:0", store: "system", grant: null },
  { id: 1, executor: "vulkan:0", store: "system", grant: null },
]
const fields = (overrides: Record<string, unknown> = {}) => ({
  captured_at: 1, platform: "linux", architecture: "x86_64", form_factor: "unknown", cpu_model: "AMD EPYC 7742", chip_cores: 2, logical_cpus: 4, cpu_pool_cores: 2,
  native_build: "test", topology_fingerprint: "test", host_ram: host, device_memory: [],
  volumes: [], physical_devices: [cpu], selected_executor: "host-cpu", access_paths: [], transfer_paths: [], ...overrides,
})
const snapshot = (overrides: Record<string, unknown> = {}) => Schema.decodeUnknownSync(HardwareSnapshot)(fields(overrides))
const instances = (...ready: { id: string; backend: string }[]) => Schema.decodeUnknownSync(ModelInstancesSnapshot)({
  revision: 1,
  instances: ready.map((device, index) => ({
    id: `instance-${index}`, modelId: "model",
    lifecycle: { _tag: "Ready", allocation: { contextWindowTokens: 4096, memoryDomains: [], promptGroupPlaces: { held: 1, capacity: 1 } }, device },
  })),
})
const none = instances()

it("reports the topology's cores, its logical CPUs and the engine's pool as separate counts", () => {
  // A 4-vCPU VM of two SMT cores, the service confined to one.
  const value = Effect.runSync(projectInferenceHardware(snapshot({ chip_cores: 2, logical_cpus: 4, cpu_pool_cores: 1 }), none))
  expect([value.chipCores, value.logicalCpus, value.cpuPoolCores]).toEqual([2, 4, 1])
  expect(value.processor).toEqual(Option.some("AMD EPYC 7742"))
})
it("admits no snapshot without its core counts", () => {
  for (const field of ["chip_cores", "logical_cpus", "cpu_pool_cores"] as const) {
    const { [field]: _, ...without } = fields()
    expect(Either.isLeft(Schema.decodeUnknownEither(HardwareSnapshot)(without))).toBe(true)
  }
})
it("names the machine as the service's firmware reader does, its enclosure even where it names no model", () => {
  const machine = { manufacturer: "LENOVO", model: "21K4S2YW00", family: null, version: "ThinkPad T14 Gen 4" }
  expect(Effect.runSync(projectInferenceHardware(snapshot({ machine_identity: machine, form_factor: "portable" }), none)).identity).toEqual({
    _tag: "Identified", manufacturer: "LENOVO", model: "21K4S2YW00", family: Option.none(), version: Option.some("ThinkPad T14 Gen 4"), formFactor: "Portable" })
  expect(Effect.runSync(projectInferenceHardware(snapshot({ form_factor: "mini_pc" }), none)).identity).toEqual({ _tag: "Unavailable", formFactor: "MiniPc" })
})
it("counts host RAM within the process's memory limits, as a container's limit sets them", () => {
  const limited = { ...host, store: { ...store("system"), allocation_capacity_bytes: 6 }, current_free_bytes: 5 }
  const value = Effect.runSync(projectInferenceHardware(snapshot({ host_ram: limited }), none))
  expect(value.totalSystemMemoryBytes).toBe(6)
  expect(value.memoryDomains[0]?.totalBytes).toBe(6)
})
it("groups backend executors by reported physical identity", () => {
  const value = Effect.runSync(projectInferenceHardware(snapshot({ physical_devices: [cpu, gpu], access_paths: paths }), none))
  expect(value.accelerators).toHaveLength(1)
  expect(value.accelerators[0]?.executors.map(e => e.deviceId)).toEqual(["cuda:0", "vulkan:0"])
  expect(value.memoryDomains).toHaveLength(1)
})
it("classifies host RAM as unified only when it is the active device's own memory", () => {
  const kind = (selected: string, current = none) => Effect.runSync(projectInferenceHardware(
    snapshot({ physical_devices: [cpu, gpu], selected_executor: selected, access_paths: paths }), current)).memoryDomains[0]?.kind
  // An integrated GPU that can place in host RAM does not make it unified while the CPU serves.
  expect(kind("host-cpu")).toBe("System")
  expect(kind("vulkan:0")).toBe("UnifiedMemory")
  // A resident model on the integrated GPU makes it the active device.
  expect(kind("host-cpu", instances({ id: "vulkan:0", backend: "vulkan" }))).toBe("UnifiedMemory")
})
it("retains both stores in a placement", () => {
  const deviceMemory = { physical_device_id: gpu.id, store: store("vram"), current_free_bytes: null }
  const value = Effect.runSync(projectInferenceHardware(snapshot({
    device_memory: [deviceMemory], physical_devices: [cpu, { ...gpu, kind: "gpu", executors: [executor("vulkan:0", "vulkan", [0, 1])] }],
    selected_executor: "vulkan:0", access_paths: [{ ...paths[1], id: 0, store: "vram" }, paths[1]],
  }), none))
  expect(value.accelerators[0]?.executors[0]?.memoryDomainIds).toEqual(["vram", "system"])
  expect(value.memoryDomains.map(domain => [domain.memoryDomainId, domain.kind, domain.availableBytes])).toEqual([
    ["system", "System", Option.some(32)],
    ["vram", "PhysicalDevice", Option.none()],
  ])
})
it("omits unavailable executors and CPU physical devices from accelerators", () => {
  const value = Effect.runSync(projectInferenceHardware(snapshot({
    physical_devices: [{ ...gpu, executors: [executor("cuda:0", "cuda", [], "driver too old"), gpu.executors[1]] },
      { id: "host", kind: "cpu", executors: [executor("host-cpu", "cpu", [])] }], access_paths: paths,
  }), none))
  expect(value.accelerators.map(a => a.executors.map(e => e.deviceId))).toEqual([["vulkan:0"]])
})
it("rejects missing placement references", () => {
  expect(Effect.runSync(Effect.either(projectInferenceHardware(snapshot({ physical_devices: [gpu] }), none)))._tag).toBe("Left")
  expect(Effect.runSync(Effect.either(summarizeInferenceHardware(snapshot({ physical_devices: [gpu] }), none)))._tag)
    .toBe("Left")
})
it("rejects an active device that is not reported", () => {
  const value = snapshot({ selected_executor: "cuda:9" })
  expect(Effect.runSync(Effect.either(projectInferenceHardware(value, none)))._tag).toBe("Left")
  expect(Effect.runSync(Effect.either(summarizeInferenceHardware(value, none)))._tag).toBe("Left")
  expect(Effect.runSync(Effect.either(summarizeInferenceHardware(snapshot(), instances({ id: "cuda:9", backend: "cuda" }))))._tag)
    .toBe("Left")
})
it("rejects a device placement on a store that is not a memory domain", () => {
  const volume = { store: store("volume"), current_free_bytes: 8, roles: [] }
  const value = projectInferenceHardware(snapshot({
    volumes: [volume], physical_devices: [gpu],
    access_paths: [paths[0], { ...paths[1], store: "volume" }],
  }), none)
  expect(Effect.runSync(Effect.either(value))._tag).toBe("Left")
})
it("reports the free bytes of the model store's volume, and none without one", () => {
  const volume = (id: string, roles: string[], free: number) => ({ store: store(id), current_free_bytes: free, roles })
  const storage = (volumes: unknown[]) =>
    Effect.runSync(projectInferenceHardware(snapshot({ volumes }), none)).modelStorage
  expect(storage([volume("cache", ["kernel_cache"], 3), volume("models", ["model_store"], 8)])).toEqual(Option.some({ freeBytes: 8 }))
  expect(storage([volume("both", ["model_store", "kernel_cache"], 5)])).toEqual(Option.some({ freeBytes: 5 }))
  expect(storage([volume("cache", ["kernel_cache"], 3)])).toEqual(Option.none())
  expect(storage([])).toEqual(Option.none())
})
it("admits no snapshot without host RAM and its free reading, or without a serving device", () => {
  const { host_ram: _, ...withoutHost } = fields()
  const { selected_executor: __, ...withoutServing } = fields()
  for (const invalid of [withoutHost, fields({ host_ram: { store: host.store } }), withoutServing, fields({ selected_executor: null })]) {
    expect(Either.isLeft(Schema.decodeUnknownEither(HardwareSnapshot)(invalid))).toBe(true)
  }
})
it("summarizes the serving device and counts one GPU across backend views", () => {
  const summary = Effect.runSync(summarizeInferenceHardware(
    snapshot({ physical_devices: [gpu], selected_executor: "cuda:0", access_paths: paths, cpu_pool_cores: 8, logical_cpus: 16 }), none))
  expect(summary).toMatchObject({ backend: "cuda", gpuName: Option.some("Test GPU"), gpuKind: Option.some("integrated"),
    gpuCount: 1, gpuMemoryBytes: Option.some(64), cpuPoolCores: 8, logicalCpus: 16, memoryBytes: 64 })
  const limited = Effect.runSync(summarizeInferenceHardware(
    snapshot({ host_ram: { ...host, store: { ...host.store, total_capacity_bytes: 512, allocation_capacity_bytes: 128 } } }), none))
  expect(limited.memoryBytes).toBe(128)
})
it("names a resident model's device, and otherwise the serving device", () => {
  const discrete = { id: "physical-dgpu", kind: "gpu", executors: [{ ...executor("cuda:1", "cuda", [2]), name: "Discrete GPU" }] }
  const hybrid = snapshot({
    physical_devices: [cpu, gpu, discrete], selected_executor: "vulkan:0",
    access_paths: [...paths, { id: 2, executor: "cuda:1", store: "vram", grant: null }],
    device_memory: [{ physical_device_id: discrete.id, store: store("vram"), current_free_bytes: null }],
  })
  expect(Effect.runSync(summarizeInferenceHardware(hybrid, none))).toMatchObject({ backend: "vulkan", gpuName: Option.some("Test GPU") })
  const resident = instances({ id: "cuda:1", backend: "cuda" })
  expect(Effect.runSync(summarizeInferenceHardware(hybrid, resident)))
    .toMatchObject({ backend: "cuda", gpuName: Option.some("Discrete GPU"), gpuKind: Option.some("discrete") })
  expect(Effect.runSync(projectInferenceHardware(hybrid, resident)).activeDeviceId).toBe("cuda:1")
  expect(Effect.runSync(projectInferenceHardware(hybrid, none)).activeDeviceId).toBe("vulkan:0")
})
it("reports a GPU's memory as its own memory's total, or what its grant lets it place in host RAM", () => {
  const vram = { physical_device_id: gpu.id, store: { ...store("vram"), total_capacity_bytes: 24 }, current_free_bytes: null }
  const gpuMemory = (accessPaths: unknown[], deviceMemory: unknown[] = []) => Effect.runSync(summarizeInferenceHardware(
    snapshot({ physical_devices: [{ ...gpu, executors: [executor("vulkan:0", "vulkan", [0, 1])] }], selected_executor: "vulkan:0",
      access_paths: accessPaths, device_memory: deviceMemory }), none)).gpuMemoryBytes
  const granted = (id: number, bytes: number) => ({ id, executor: "vulkan:0", store: "system",
    grant: { bytes, basis: "vulkan_heaps", remaining_bytes: null } })
  // Two host heaps share the driver's total.
  expect(gpuMemory([granted(0, 10), granted(1, 20)])).toEqual(Option.some(30))
  // Its own memory, then host RAM beyond it.
  expect(gpuMemory([{ id: 0, executor: "vulkan:0", store: "vram", grant: null }, granted(1, 8)], [vram]))
    .toEqual(Option.some(32))
})
it("explains an unused GPU from its own reason, then the backend diagnostic, and otherwise as not selected", () => {
  const reason = (executors: unknown[], overrides: Record<string, unknown> = {}) => Effect.runSync(summarizeInferenceHardware(
    snapshot({ physical_devices: [cpu, { ...gpu, executors }], access_paths: paths, ...overrides }), none)).gpuUnusedReason
  expect(reason([executor("cuda:0", "cuda", [], "driver too old")])).toEqual(Option.some("driver too old"))
  const diagnostic = { source: { type: "backend", backend: "cuda" }, message: "no driver" }
  expect(reason([gpu.executors[0]], { backend_diagnostics: [diagnostic] })).toEqual(Option.some("cuda: no driver"))
  expect(reason([gpu.executors[0]])).toEqual(Option.some("cuda: not selected"))
})
it("surfaces rejected higher-priority backend reason when Vulkan falls back on the same GPU (#549)", () => {
  const cudaRejected = "NVIDIA GB10: NVRTC is unavailable: missing libnvrtc.so.12"
  const fallbackSnapshot = snapshot({
    physical_devices: [
      cpu,
      {
        ...gpu,
        executors: [
          executor("cuda:0", "cuda", [], cudaRejected),
          executor("vulkan:0", "vulkan", [1]),
        ],
      },
    ],
    selected_executor: "vulkan:0",
    access_paths: [paths[1]],
  })
  expect(Effect.runSync(projectInferenceHardware(fallbackSnapshot, none)).gpuUnusedReason)
    .toBe(`cuda: ${cudaRejected}`)
  expect(Effect.runSync(summarizeInferenceHardware(fallbackSnapshot, none)).gpuUnusedReason)
    .toEqual(Option.some(`cuda: ${cudaRejected}`))

  // Healthy CUDA selection produces no unused reason.
  const healthySnapshot = snapshot({
    physical_devices: [cpu, gpu],
    selected_executor: "cuda:0",
    access_paths: paths,
  })
  expect(Effect.runSync(projectInferenceHardware(healthySnapshot, none)).gpuUnusedReason)
    .toBeUndefined()
})
it("falls back to non-CPU backend diagnostics when no physical GPU executor is present", () => {
  const withDiagnostics = snapshot({
    backend_diagnostics: [
      { source: { type: "host" }, message: "ignored host note" },
      { source: { type: "backend", backend: "cpu" }, message: "ignored cpu note" },
      { source: { type: "backend", backend: "vulkan" }, message: "Vulkan loader not found" },
    ],
  })
  expect(Effect.runSync(summarizeInferenceHardware(withDiagnostics, none)).gpuUnusedReason)
    .toEqual(Option.some("vulkan: Vulkan loader not found"))
  expect(Effect.runSync(projectInferenceHardware(withDiagnostics, none)).gpuUnusedReason)
    .toBe("vulkan: Vulkan loader not found")

  const onlyCpuDiagnostics = snapshot({
    backend_diagnostics: [{ source: { type: "backend", backend: "cpu" }, message: "cpu note" }],
  })
  expect(Effect.runSync(summarizeInferenceHardware(onlyCpuDiagnostics, none)).gpuUnusedReason)
    .toEqual(Option.none())
  expect(Effect.runSync(projectInferenceHardware(onlyCpuDiagnostics, none)).gpuUnusedReason)
    .toBeUndefined()
})
it("reports no GPU fields on a CPU-only machine", () => {
  const summary = Effect.runSync(summarizeInferenceHardware(snapshot({ cpu_model: null }), none))
  expect(summary).toEqual({ backend: "cpu", gpuName: Option.none(), gpuKind: Option.none(), gpuMemoryBytes: Option.none(),
    gpuCount: 0, gpuUnusedReason: Option.none(), cpuModel: Option.none(), cpuPoolCores: 2, logicalCpus: 4, memoryBytes: 64 })
})
it("folds APU BIOS carve-out into one UnifiedMemory domain and projects unifiedGpuCapacityBytes (#492)", () => {
  // Windows Strix Halo: 32 GB WindowsTotalPhys + 96 GB BIOS carve-out, 110 GB stable Vulkan aperture.
  const apuExec = {
    ...executor("vulkan:0", "vulkan", [0, 1]),
    name: "AMD Radeon(TM) 8060S Graphics",
    availability: { type: "available", stable_capacity_bytes: 110 },
  }
  const apuDevice = { id: "uuid:strix", kind: "integrated_gpu", executors: [apuExec] }
  const projected = Effect.runSync(projectInferenceHardware(snapshot({
    platform: "windows",
    host_ram: { store: { ...store("system"), total_capacity_bytes: 32, allocation_capacity_bytes: 32 }, current_free_bytes: 20 },
    device_memory: [{
      physical_device_id: "uuid:strix",
      store: { ...store("uuid:strix"), total_capacity_bytes: 96, allocation_capacity_bytes: 96, capacity_basis: "dxgi_dedicated_memory" },
      current_free_bytes: null,
    }],
    physical_devices: [cpu, apuDevice],
    selected_executor: "vulkan:0",
    access_paths: [
      { id: 0, executor: "vulkan:0", store: "uuid:strix", grant: { bytes: 96, basis: "dxgi_dedicated_memory", remaining_bytes: null } },
      { id: 1, executor: "vulkan:0", store: "system", grant: { bytes: 14, basis: "vulkan_heaps_beyond_dedicated", remaining_bytes: null } },
    ],
  }), none))
  expect(projected.totalSystemMemoryBytes).toBe(128)
  expect(projected.unifiedGpuCapacityBytes).toBe(110)
  // Must NOT double-list UnifiedMemory + PhysicalDevice for the same APU!
  expect(projected.memoryDomains).toEqual([
    { memoryDomainId: "system", kind: "UnifiedMemory", totalBytes: 128, availableBytes: Option.some(116) },
  ])
  expect(projected.accelerators[0]?.executors[0]?.memoryDomainIds).toEqual(["system"])
})
it("excludes integrated GPU BIOS carve-out from PhysicalDevice domains on hybrid iGPU + dGPU laptops", () => {
  const igpu = { id: "uuid:igpu", kind: "integrated_gpu", executors: [executor("vulkan:0", "vulkan", [0, 1])] }
  const dgpu = { id: "uuid:dgpu", kind: "gpu", executors: [{ ...executor("cuda:0", "cuda", [2]), name: "RTX 4060" }] }
  const projected = Effect.runSync(projectInferenceHardware(snapshot({
    platform: "linux",
    host_ram: { store: { ...store("system"), total_capacity_bytes: 31, allocation_capacity_bytes: 31 }, current_free_bytes: 20 },
    device_memory: [
      { physical_device_id: "uuid:igpu", store: { ...store("uuid:igpu"), total_capacity_bytes: 1, allocation_capacity_bytes: 1 }, current_free_bytes: null },
      { physical_device_id: "uuid:dgpu", store: { ...store("uuid:dgpu"), total_capacity_bytes: 8, allocation_capacity_bytes: 8 }, current_free_bytes: 7 },
    ],
    physical_devices: [cpu, igpu, dgpu],
    selected_executor: "cuda:0",
    access_paths: [
      { id: 0, executor: "vulkan:0", store: "uuid:igpu", grant: null },
      { id: 1, executor: "vulkan:0", store: "system", grant: null },
      { id: 2, executor: "cuda:0", store: "uuid:dgpu", grant: null },
    ],
  }), none))
  expect(projected.totalSystemMemoryBytes).toBe(32)
  expect(projected.unifiedGpuCapacityBytes).toBeUndefined()
  expect(projected.memoryDomains.map(d => [d.memoryDomainId, d.kind, d.totalBytes])).toEqual([
    ["system", "System", 32],
    ["uuid:dgpu", "PhysicalDevice", 8],
  ])
})
it("clamps UnifiedMemory allocationCapacityBytes by configured host maxBytes on split-carveout Windows systems (#630)", () => {
  // Windows 11 ARM64 RTX Spark N1X: 30.5 GiB Windows host RAM + 96 GiB DXGI GPU carve-out = 126.5 GiB physical.
  const GiB = 1024 ** 3
  const osRam = Math.round(30.5 * GiB)
  const dedicated = 96 * GiB
  const totalUnified = osRam + dedicated
  const n1xExec = {
    ...executor("cuda:0", "cuda", [0, 1]),
    name: "NVIDIA RTX Spark N1X",
    availability: { type: "available", stable_capacity_bytes: 24 * GiB },
  }
  const n1xDevice = { id: "uuid:n1x", kind: "integrated_gpu", executors: [n1xExec] }
  const makeSnapshot = (hostAllocCap: number, configuredLimit: { maxBytes?: number; reserveBytes?: number }) =>
    snapshot({
      platform: "windows",
      architecture: "aarch64",
      host_ram: {
        store: {
          ...store("system"),
          total_capacity_bytes: osRam,
          allocation_capacity_bytes: hostAllocCap,
          capacity_basis: "windows_total_phys",
          configured_limit: {
            ...(configuredLimit.maxBytes !== undefined ? { maxBytes: configuredLimit.maxBytes } : {}),
            ...(configuredLimit.reserveBytes !== undefined ? { reserveBytes: configuredLimit.reserveBytes } : {}),
          },
        },
        current_free_bytes: 20 * GiB,
      },
      device_memory: [{
        physical_device_id: "uuid:n1x",
        store: {
          ...store("uuid:n1x"),
          total_capacity_bytes: dedicated,
          allocation_capacity_bytes: configuredLimit.maxBytes ? Math.min(dedicated, configuredLimit.maxBytes) : dedicated,
          capacity_basis: "dxgi_dedicated_memory",
        },
        current_free_bytes: null,
      }],
      physical_devices: [cpu, n1xDevice],
      selected_executor: "cuda:0",
      access_paths: [
        { id: 0, executor: "cuda:0", store: "uuid:n1x", grant: { bytes: dedicated, basis: "dxgi_dedicated_memory", remaining_bytes: null } },
        { id: 1, executor: "cuda:0", store: "system", grant: { bytes: 15 * GiB, basis: "cuda_total_beyond_dedicated", remaining_bytes: null } },
      ],
    })

  // --ram-max 24GiB MUST produce allocationCapacityBytes = 24 GiB (NOT 24 + 96 = 120 GiB!).
  const cap24 = Effect.runSync(projectInferenceHardware(makeSnapshot(24 * GiB, { maxBytes: 24 * GiB }), none))
  expect(cap24.totalSystemMemoryBytes).toBe(totalUnified)
  expect(cap24.memoryDomains[0]).toMatchObject({
    kind: "UnifiedMemory",
    totalBytes: totalUnified,
    allocationCapacityBytes: 24 * GiB,
    configuredLimit: { maxBytes: 24 * GiB },
  })

  // --ram-max 64GiB (above osRam, below totalUnified) MUST clamp to 64 GiB (NOT 126.5 GiB).
  const cap64 = Effect.runSync(projectInferenceHardware(makeSnapshot(osRam, { maxBytes: 64 * GiB }), none))
  expect(cap64.memoryDomains[0]?.allocationCapacityBytes).toBe(64 * GiB)

  // --ram-reserve 4GiB (no maxBytes) subtracts reserve from osRam while preserving dedicated carve-out.
  const reserve4 = Effect.runSync(projectInferenceHardware(makeSnapshot(osRam - 4 * GiB, { reserveBytes: 4 * GiB }), none))
  expect(reserve4.memoryDomains[0]?.allocationCapacityBytes).toBe(totalUnified - 4 * GiB)

  // Combined --ram-reserve 4GiB + --ram-max 24GiB clamps to 24 GiB.
  const combined = Effect.runSync(projectInferenceHardware(
    makeSnapshot(24 * GiB, { maxBytes: 24 * GiB, reserveBytes: 4 * GiB }),
    none,
  ))
  expect(combined.memoryDomains[0]?.allocationCapacityBytes).toBe(24 * GiB)
})
