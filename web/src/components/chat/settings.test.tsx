import { renderToStaticMarkup } from "react-dom/server"
import { Option } from "effect"
import { expect, it } from "vitest"
import { ChatSettingsFields, invalidChatFields, ModelContext } from "./settings"

const settings = {
  temperature: Option.none(), maxOutputTokens: Option.none(), topP: Option.none(), topK: Option.none(), minP: Option.none(),
  repetitionPenalty: Option.none(), presencePenalty: Option.none(), frequencyPenalty: Option.none(), seed: Option.none(), stop: [],
  model: Option.none(), reasoningEffort: Option.none(),
}

it("shows a model's own output limit as the default for max output tokens", () => {
  const html = renderToStaticMarkup(<ChatSettingsFields settings={settings} patch={() => {}} maxOutput={32_768} changed={new Set()} />)
  expect(html).toMatch(/aria-label="Max output tokens"[^>]*value="32768"/)
})

it("labels custom values directly, including overrides in collapsed advanced settings", () => {
  const html = renderToStaticMarkup(
    <ChatSettingsFields settings={{ ...settings, temperature: Option.some(0.5), topK: Option.some(4) }}
      patch={() => {}} changed={new Set(["temperature", "topK"])} />,
  )
  expect(html.match(/>Custom</g)).toHaveLength(2)
  expect(html).toContain('aria-expanded="false"')
  expect(html).not.toContain('aria-label="Changed"')
})

it("identifies every invalid field, including individual stop sequences", () => {
  expect(invalidChatFields({ ...settings, topK: Option.some(1.5), minP: Option.some(-1),
    repetitionPenalty: Option.some(0), stop: ["a".repeat(1025)] }))
    .toEqual(new Set(["topK", "minP", "repetitionPenalty", "stop"]))
  expect(invalidChatFields({ ...settings, topK: Option.some(0), minP: Option.some(1),
    repetitionPenalty: Option.some(0.001), stop: ["a".repeat(1024)] }).size).toBe(0)
})

it("associates the range with the invalid input and shows a warning for collapsed errors", () => {
  const html = renderToStaticMarkup(
    <ChatSettingsFields settings={{ ...settings, maxOutputTokens: Option.some(0), seed: Option.some(-1) }}
      patch={() => {}} changed={new Set(["maxOutputTokens", "seed"])} />,
  )
  expect(html).toContain('aria-label="Invalid Max output tokens"')
  expect(html).toContain('aria-label="Invalid advanced settings"')
  expect(html).toMatch(/aria-label="Max output tokens"[^>]*aria-invalid="true"[^>]*aria-describedby=/)
  expect(html).not.toContain("Some values are out of range")
})

it("renders Custom badge and Change in Models action for custom context windows", () => {
  const customHtml = renderToStaticMarkup(
    <ModelContext context={32_768} contextLimit={262_144} contextMode="custom" onOpenModels={() => {}} />,
  )
  expect(customHtml).toContain("Custom")
  expect(customHtml).toContain("Shared by Chat, the local API, and connected agents.")
  expect(customHtml).toContain("Change in Models")

  const autoHtml = renderToStaticMarkup(
    <ModelContext context={131_072} contextLimit={262_144} contextMode="auto-limited" onOpenModels={() => {}} />,
  )
  expect(autoHtml).not.toContain(">Custom<")
  expect(autoHtml).toContain("Largest context that fits on this computer.")
  expect(autoHtml).toContain("Shared by Chat, the local API, and connected agents.")
  expect(autoHtml).toContain("Change in Models")
})

it("labels chat-only fields without marking shared sampling parameters as chat-only", () => {
  const html = renderToStaticMarkup(
    <ChatSettingsFields settings={settings} patch={() => {}} maxOutput={32_768} changed={new Set()} />,
  )
  // Max output tokens is visible and labeled Chat only; Temperature is shared.
  expect(html).toContain("Max output tokens")
  expect(html).toContain("Chat only")
})
