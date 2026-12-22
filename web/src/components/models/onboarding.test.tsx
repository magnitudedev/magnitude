import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { OnboardingSurface, type DiscoveredModel } from "./onboarding"
import type { OfferedModel } from "./expanding-model"
import type { Recommendation } from "./recommendations"
import type { MachineView, QuantView } from "./view"

const machine: MachineView = {
  name: "MacBook Pro (16-inch)",
  chip: "Apple M4 Max",
  photo: null,
  unifiedMemoryBytes: 64 * 1024 ** 3,
  gpus: [],
  servingGpu: 0,
  ramBytes: 64 * 1024 ** 3,
  freeDiskBytes: 400e9,
}

const makeRec = (key: string, name: string, speed: number, sizeBytes: number): Recommendation => {
  const quant: QuantView = {
    key: `${key}:gguf:q4`,
    bits: 4,
    publisher: "unsloth",
    name: "UD-Q4_K_XL",
    repository: `unsloth/${name.replace(/\s+/g, "-")}-GGUF`,
    sizeBytes,
    downloadBytes: sizeBytes,
    drafterBytes: 1e9,
    drafterTarget: null,
    assessmentStatus: "Fits",
    fits: true,
    measuring: false,
    speed,
    phrase: "Fits in memory",
    placement: [{ kind: "Unified", bytes: sizeBytes }],
    servedContext: 131_072,
    quality: null,
    missingDiskBytes: 0,
  }
  const model: OfferedModel = {
    key,
    catalog: true,
    name,
    lab: undefined,
    country: "US",
    fineTuneOf: null,
    drafter: { method: "DFlash 2", sizeBytes: 1e9 },
    contextLimit: 131_072,
    quants: [quant],
    recommended: quant.key,
    checking: false,
  }
  return { model, note: undefined }
}

const discovered: readonly DiscoveredModel[] = [
  { key: "local:a:1", name: "Qwen 4", lab: undefined, bits: 4, source: "LM Studio", fromHuggingFaceCache: false, warning: null },
  { key: "local:b:2", name: "Gemma 4", lab: undefined, bits: 4, source: "Ollama", fromHuggingFaceCache: false, warning: null },
]

describe("Onboarding", () => {
  const picks = [
    makeRec("pick-1", "DeepSeek V4.1 Flash", 24, 170e9),
    makeRec("pick-2", "Qwen4 35B-A3B", 74, 23.4e9),
    makeRec("pick-3", "Muse Glimmer 30B", 44, 20e9),
  ]

  it("renders a single hero pick with ranked 1·2·3 switcher, Est. speed, subtitle without trailing period, and borderless header exits", () => {
    const html = renderToStaticMarkup(
      <OnboardingSurface
        machine={machine}
        preparation={null}
        discovered={discovered}
        unrunnable={[]}
        recommendations={picks}
        roomNote={null}
        usOnly={false}
        setUsOnly={() => {}}
        owned={new Set()}
        onDownload={() => {}}
        onUse={() => {}}
        onFinish={() => {}}
      />,
    )
    expect(html).toContain("Start with a model")
    expect(html).toContain("You can switch models or add more anytime in Models")
    expect(html).not.toContain("anytime in Models.")
    expect(html).toContain("Existing (2)")
    expect(html).toContain("Hugging Face")
    expect(html.match(/>Skip</g)).toHaveLength(1)
    expect(html).toContain("Pick #1")
    expect(html).toContain("DeepSeek V4.1 Flash")
    expect(html).toContain("Est. 24 tok/s")
    expect(html).toContain("Download 170 GB")
    // Ranked 1, 2, 3 switcher pills present left-to-right
    expect(html.indexOf("DeepSeek V4.1 Flash")).toBeLessThan(html.indexOf("Qwen4 35B-A3B"))
    expect(html.indexOf("Qwen4 35B-A3B")).toBeLessThan(html.indexOf("Muse Glimmer 30B"))
  })

  it("hides the Existing exit when no models exist on the computer", () => {
    const html = renderToStaticMarkup(
      <OnboardingSurface
        machine={machine}
        preparation={null}
        discovered={[]}
        unrunnable={[]}
        recommendations={picks}
        roomNote={null}
        usOnly={false}
        setUsOnly={() => {}}
        owned={new Set()}
        onDownload={() => {}}
        onUse={() => {}}
        onFinish={() => {}}
      />,
    )
    expect(html).not.toContain("Existing (")
    expect(html).toContain("Hugging Face")
    expect(html).toContain(">Skip<")
  })

  it("offers Explore Hugging Face cleanly when no recommended model fits", () => {
    const html = renderToStaticMarkup(
      <OnboardingSurface
        machine={machine}
        preparation={null}
        discovered={[]}
        unrunnable={[]}
        recommendations={[]}
        roomNote={null}
        usOnly={false}
        setUsOnly={() => {}}
        owned={new Set()}
        onDownload={() => {}}
        onUse={() => {}}
        onFinish={() => {}}
      />,
    )
    expect(html).toContain("No recommended model fits this computer yet.")
    expect(html).toContain("Explore Hugging Face")
    expect(html).toContain("Continue")
  })
})
