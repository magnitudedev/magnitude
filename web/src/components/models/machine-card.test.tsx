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

  it("disables mode and GPU switches and shows an updating indicator while a swap is pending", () => {
    const html = renderToStaticMarkup(
      <MachineCard
        machine={{ ...dualGpuMachine, gpuMode: "custom" }}
        gpuPicker={{ ...noopPicker, mode: "custom", pending: true, defaultExpanded: true }}
      />,
    )
    expect(html).toContain("Updating…")
    expect(html).toContain("Updating GPU selection…")
    const switchTags = html.match(/<[^>]*data-slot="switch"[^>]*>/g) ?? []
    expect(switchTags).toHaveLength(3)
    for (const tag of switchTags) {
      expect(tag).toMatch(/aria-disabled="true"|data-disabled/)
    }
  })

  it("renders a visible error notice when updating GPU selection fails (expanded and collapsed)", () => {
    const expanded = renderToStaticMarkup(
      <MachineCard
        machine={dualGpuMachine}
        gpuPicker={{
          ...noopPicker,
          defaultExpanded: true,
          error: "GPU device 'cuda:9' is not available on this machine.",
        }}
      />,
    )
    expect(expanded).toContain('role="alert"')
    expect(expanded).toContain("GPU selection couldn’t be updated")
    expect(expanded).toContain("GPU device &#x27;cuda:9&#x27; is not available on this machine.")

    const collapsed = renderToStaticMarkup(
      <MachineCard
        machine={dualGpuMachine}
        gpuPicker={{
          ...noopPicker,
          defaultExpanded: false,
          error: "Magnitude couldn't update GPU selection.",
        }}
      />,
    )
    expect(collapsed).toContain('role="alert"')
    expect(collapsed).toContain("GPU selection couldn’t be updated")
  })
})
