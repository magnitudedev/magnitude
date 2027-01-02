import { readdirSync, readFileSync } from "node:fs"
import { extname, join } from "node:path"
import { fileURLToPath } from "node:url"
import { describe, expect, it } from "vitest"
import {
  blue,
  green,
  indigo,
  orange,
  red,
  rose,
  slate,
  violet,
} from "@magnitudedev/client-common"

const sourceRoot = fileURLToPath(new URL("../", import.meta.url))
const desktopSource = fileURLToPath(
  new URL("../../../desktop/src/", import.meta.url)
)

const isTestFile = (path: string): boolean => /\.test\.tsx?$/.test(path)

const sourceFiles = (directory: string): readonly string[] =>
  readdirSync(directory, { withFileTypes: true }).flatMap((entry) => {
    const path = join(directory, entry.name)
    return entry.isDirectory() ? sourceFiles(path) : isTestFile(path) ? [] : [path]
  })

describe("Tailwind styling boundary", () => {
  it("keeps one CSS entrypoint", () => {
    const cssFiles = sourceFiles(sourceRoot)
      .filter((path) => extname(path) === ".css")
      .map((path) => path.slice(sourceRoot.length).replace(/\\/g, "/"))

    expect(cssFiles).toEqual(["styles/tailwind.css"])
  })

  it("does not reintroduce the removed semantic CSS variables", () => {
    const source = sourceFiles(sourceRoot)
      .filter((path) => [".ts", ".tsx", ".css"].includes(extname(path)))
      .map((path) => readFileSync(path, "utf8"))
      .join("\n")

    expect(source).not.toMatch(
      /var\(--(?:bg|fg|accent|border|line|diff|syntax|tint)-/
    )
  })

  it.each([["web", sourceRoot], ["desktop", desktopSource]])("keeps %s component colors in the Tailwind palette", (_name, directory) => {
    const components = sourceFiles(directory)
      .filter((path) => extname(path) === ".tsx")
      .map((path) => readFileSync(path, "utf8"))
      .join("\n")

    expect(components).not.toMatch(/#[\da-f]{3,8}\b/i)
    expect(components).not.toMatch(
      /(?:rgb|hsl)a?\((?!\s*0\s*,\s*0\s*,\s*0\s*,)/i
    )

    expect(components).not.toMatch(/\bamber-\d+\b/)
    const palettes = { blue, green, indigo, orange, red, rose, slate, violet }
    const invalidTokens = Array.from(
      components.matchAll(
        /\b(blue|green|indigo|orange|red|rose|slate|violet)-(\d+)\b/g
      )
    )
      .filter(([, family, shade]) =>
        !Object.hasOwn(palettes[family as keyof typeof palettes], shade)
      )
      .map(([token]) => token)

    expect([...new Set(invalidTokens)]).toEqual([])
  })

  it("uses Tailwind v4 as the stylesheet entrypoint", () => {
    const stylesheet = readFileSync(
      join(sourceRoot, "styles/tailwind.css"),
      "utf8"
    )

    expect(stylesheet).toContain('@import "tailwindcss" source(none)')
    expect(stylesheet).toContain('@source "../"')
  })

  it("routes Tailwind font utilities through the same locale-dependent runtime tokens", () => {
    const stylesheet = readFileSync(join(sourceRoot, "styles/tailwind.css"), "utf8")
    const theme = stylesheet.match(/@theme inline\s*\{([^}]+)\}/)?.[1]
    const korean = stylesheet.match(/:root\[lang="ko"\]\s*\{([^}]+)\}/)?.[1]
    expect(theme).toBeDefined()
    expect(korean).toBeDefined()
    for (const role of ["sans", "heading", "mono"]) {
      expect(theme).toContain(`--font-${role}: var(--magnitude-font-${role});`)
      expect(korean).toMatch(new RegExp(`--magnitude-font-${role}:[^;]+"Noto Sans KR Variable"`))
    }
  })

  it("gates chat status shimmer gradients behind prefers-reduced-motion: no-preference", () => {
    const stylesheet = readFileSync(
      join(sourceRoot, "styles/tailwind.css"),
      "utf8"
    )

    const shimmerMotionBlock = stylesheet.match(
      /@media\s*\(prefers-reduced-motion:\s*no-preference\)\s*\{[^}]*\.chat-status-shimmer[\s\S]*?\n\}/
    )?.[0]
    expect(shimmerMotionBlock).toBeDefined()
    expect(shimmerMotionBlock).toContain("[data-theme=dark] .chat-status-shimmer")
    expect(shimmerMotionBlock).toContain("background-clip: text")
    expect(shimmerMotionBlock).toContain("-webkit-text-fill-color: transparent")

    // Outside the no-preference media block, shimmer rules must not attach a gradient or transparent text fill
    // (otherwise higher-specificity dark-mode gradients survive a reduced-motion reset as an unclipped box).
    const outsideMotionBlock = stylesheet.replace(shimmerMotionBlock!, "")
    const shimmerRules = outsideMotionBlock.match(/[^\n]*\.chat-status-shimmer[^\n]*/g) ?? []
    for (const rule of shimmerRules) {
      expect(rule).not.toContain("background-image:")
      expect(rule).not.toContain("-webkit-text-fill-color: transparent")
    }
  })

  it("isolates <main> stacking contexts and keeps sticky .workspace-page-head above in-page overlays", () => {
    const stylesheet = readFileSync(
      join(sourceRoot, "styles/tailwind.css"),
      "utf8"
    )

    const mainRule = stylesheet.match(/\bmain\s*\{[^}]*\}/)?.[0]
    expect(mainRule).toBeDefined()
    expect(mainRule).toMatch(/\bisolation\s*:\s*isolate\b/)

    const pageHeadRule = stylesheet.match(/\.workspace-page-head\s*\{[^}]*\}/)?.[0]
    expect(pageHeadRule).toBeDefined()
    const zIndexMatch = pageHeadRule!.match(/\bz-index\s*:\s*(\d+)\b/)
    expect(zIndexMatch).not.toBeNull()
    expect(Number(zIndexMatch![1])).toBeGreaterThanOrEqual(40)
  })
})
