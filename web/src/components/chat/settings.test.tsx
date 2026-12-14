import { renderToStaticMarkup } from "react-dom/server"
import { Option } from "effect"
import { expect, it } from "vitest"
import { ChatSettingsFields } from "./settings"

it("shows a model's own output limit as the default for max output tokens, not its context", () => {
  const settings = {
    systemPrompt: "", temperature: Option.none(), maxOutputTokens: Option.none(), topP: Option.none(), topK: Option.none(), minP: Option.none(),
    repetitionPenalty: Option.none(), presencePenalty: Option.none(), frequencyPenalty: Option.none(), seed: Option.none(), stop: [],
    model: Option.none(), reasoningEffort: Option.none(),
  }
  const html = renderToStaticMarkup(<ChatSettingsFields settings={settings} patch={() => {}} context={262_144} maxOutput={32_768} changed={new Set()} />)
  expect(html).toMatch(/aria-label="Max output tokens"[^>]*value="32768"/)
})

it("renders Custom badge and Change in Models action for custom context windows", () => {
  const settings = {
    systemPrompt: "", temperature: Option.none(), maxOutputTokens: Option.none(), topP: Option.none(), topK: Option.none(), minP: Option.none(),
    repetitionPenalty: Option.none(), presencePenalty: Option.none(), frequencyPenalty: Option.none(), seed: Option.none(), stop: [],
    model: Option.none(), reasoningEffort: Option.none(),
  }
  const customHtml = renderToStaticMarkup(
    <ChatSettingsFields settings={settings} patch={() => {}} context={32_768} contextLimit={262_144} contextMode="custom" onOpenModels={() => {}} changed={new Set()} />,
  )
  expect(customHtml).toContain("Custom")
  expect(customHtml).toContain("Applies to Chat, the local API, and connected coding agents.")
  expect(customHtml).toContain("Change in Models")

  const autoHtml = renderToStaticMarkup(
    <ChatSettingsFields settings={settings} patch={() => {}} context={131_072} contextLimit={262_144} contextMode="auto-limited" onOpenModels={() => {}} changed={new Set()} />,
  )
  expect(autoHtml).not.toContain(">Custom<")
  expect(autoHtml).toContain("Largest context that fits on this computer.")
  expect(autoHtml).toContain("Change in Models")
})
