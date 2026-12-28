import { renderToStaticMarkup } from "react-dom/server"
import { expect, it } from "vitest"
import { OtherApps } from "./other-apps"
import { exampleRequest } from "./example-request"

const baseUrl = "http://127.0.0.1:10100/inference/v1"
const render = (model: string | undefined) => renderToStaticMarkup(
  <OtherApps origin="http://127.0.0.1:10100" model={model} platform="darwin" onOpenSettings={() => {}} />,
)

it("shows the local base URL and a Settings link with the example request collapsed", () => {
  const html = render("qwen3-32b")
  expect(html).toContain(baseUrl)
  expect(html).toContain("https://docs.magnitude.dev/integrations/other-agents")
  expect(html).toContain("Network access in Settings")
  expect(html).toContain("Anthropic compatible")
  expect(html).toContain("OpenAI compatible")
  expect(html).toContain('aria-expanded="false"')
  expect(html).not.toContain("chat/completions")
})

it("points to the address and key in Settings once network access is on", () => {
  const html = renderToStaticMarkup(<OtherApps origin="http://127.0.0.1:10100" model="m" platform="linux" networkAccess onOpenSettings={() => {}} />)
  expect(html).toContain("Other devices use the address and API key under Network access in")
  expect(html).not.toContain("turn on network access")
})

it("quotes the example for the user's shell", () => {
  expect(exampleRequest(baseUrl, "it's", "darwin")).toContain(`'{"model":"it'\\''s"`)
  expect(exampleRequest(baseUrl, "it's", "win32")).toMatch(/^Invoke-RestMethod .* -Body '\{"model":"it''s"/)
})

it("tells another device to send the key and points it to Settings for it", () => {
  const html = renderToStaticMarkup(<OtherApps origin="http://192.168.1.20:10100" model="m" platform="win32" remote onOpenSettings={() => {}} />)
  expect(html).toContain("http://192.168.1.20:10100/inference/v1")
  expect(html).toContain("Send the Network access key")
  expect(html).not.toContain("Any API key works")
  expect(html).toContain("Copy the key from Network access in")
})

it("adds the key header to the example only from another device", () => {
  expect(exampleRequest(baseUrl, "m", "darwin", true)).toContain(`-H "Authorization: Bearer YOUR_KEY"`)
  expect(exampleRequest(baseUrl, "m", "win32", true)).toContain(`-Headers @{ Authorization = "Bearer YOUR_KEY" }`)
  expect(exampleRequest(baseUrl, "m", "darwin")).not.toContain("Authorization")
})
