import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { MachineCard, type MachineGpuPickerProps } from "./parts"
import type { MachineView } from "./view"

const GiB = 1024 ** 3

const noopPicker: MachineGpuPickerProps = {
  mode: "automatic",
  onModeChange: () => {},
  onToggleGpu: () => {},
}

const singleGpuMachine: MachineView = {
  name: "Linux workstation",
  chip: "AMD Ryzen 9 7950X",
  photo: null,
  unifiedMemoryBytes: null,
  ramBytes: 64 * GiB,
  freeDiskBytes: 512 * GiB,
  servingGpu: 0,
  gpus: [{ id: "cuda:0", name: "NVIDIA GeForce RTX 5090", memoryBytes: 32 * GiB, active: true, backend: "CUDA" }],
}

const dualGpuMachine: MachineView = {
  name: "Linux workstation",
  chip: "AMD Ryzen Threadripper 7970X",
  photo: null,
  unifiedMemoryBytes: null,
  ramBytes: 128 * GiB,
  freeDiskBytes: 840 * GiB,
  servingGpu: 0,
  interconnect: "pcie",
  gpuMode: "automatic",
  gpus: [
    { id: "cuda:0", name: "NVIDIA GeForce RTX 5090", memoryBytes: 32 * GiB, active: true, backend: "CUDA" },
    { id: "cuda:1", name: "NVIDIA GeForce RTX 5090", memoryBytes: 32 * GiB, active: true, backend: "CUDA" },
  ],
}

describe("MachineCard multi-GPU presentation", () => {
  it("omits Manage on a 1-GPU machine and shows the GPU name", () => {
    const html = renderToStaticMarkup(<MachineCard machine={singleGpuMachine} gpuPicker={noopPicker} />)
    expect(html).toContain("NVIDIA GeForce RTX 5090")
    expect(html).not.toContain("Manage")
    expect(html).not.toContain("Detected GPUs")
  })

  it("shows pooled GPU summary and inline Manage trigger on a 2-GPU machine", () => {
    const html = renderToStaticMarkup(<MachineCard machine={dualGpuMachine} gpuPicker={noopPicker} />)
    expect(html).toContain("2 GPUs")
    expect(html).toContain("2× RTX 5090 · 32 GB each · PCIe")
    expect(html).toContain("Manage")
    expect(html).toContain("64 GB")
    expect(html).not.toContain("Detected GPUs")
  })

  it("renders the inline GPU picker drawer when expanded", () => {
    const html = renderToStaticMarkup(
      <MachineCard machine={dualGpuMachine} gpuPicker={{ ...noopPicker, defaultExpanded: true }} />,
    )
    expect(html).toContain("Automatic")
    expect(html).toContain("Detected GPUs")
    expect(html).toContain("Connected via PCIe")
    expect(html).toContain("GPU 1")
    expect(html).toContain("GPU 2")
  })

  it("formats heterogeneous GPUs individually and surfaces the proportional split note", () => {
    const heterogeneous: MachineView = {
      ...dualGpuMachine,
      gpus: [
        { id: "cuda:0", name: "NVIDIA GeForce RTX 5090", memoryBytes: 32 * GiB, active: true, backend: "CUDA" },
        { id: "cuda:1", name: "NVIDIA GeForce RTX 4090", memoryBytes: 24 * GiB, active: true, backend: "CUDA" },
      ],
    }
    const html = renderToStaticMarkup(
      <MachineCard machine={heterogeneous} gpuPicker={{ ...noopPicker, defaultExpanded: true }} />,
    )
    expect(html).toContain("RTX 5090 (32 GB) + RTX 4090 (24 GB) · PCIe")
    expect(html).toContain("Mismatched GPUs are balanced automatically. Faster or larger GPUs take a larger share of each model.")
  })
})
