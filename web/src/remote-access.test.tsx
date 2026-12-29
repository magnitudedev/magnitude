import { renderToStaticMarkup } from "react-dom/server"
import { RegistryProvider } from "@effect-atom/atom-react"
import { expect, it } from "vitest"
import { translateUi, type UiTranslator } from "./i18n/draft"
import { SignIn, disconnectWarningCopy } from "./remote-access"

const render = (keyConfigured: boolean) => renderToStaticMarkup(<RegistryProvider><SignIn origin="http://192.168.1.20:10100" keyConfigured={keyConfigured} onSignedIn={() => {}} /></RegistryProvider>)

it("asks for the Network access key in a password field with install-neutral guidance", () => {
  const html = render(true)
  expect(html).toContain("Network access key")
  expect(html).toContain("Settings → Network")
  expect(html).toContain("config.json")
  expect(html).toContain("docker logs")
  expect(html).toContain("MAGNITUDE_NETWORK_KEY")
  expect(html).toContain('type="password"')
  expect(html).toContain('autoComplete="current-password"')
})

it("explains how to create a key when the server has none", () => {
  const html = render(false)
  expect(html).toContain("No key is set")
  expect(html).toContain("Settings → Network")
  expect(html).toContain("MAGNITUDE_NETWORK_KEY")
  expect(html).not.toContain('type="password"')
})

it("localizes all five network-disconnect safety warnings without losing their consequences", () => {
  const ko: UiTranslator = (source, params) => translateUi("ko", source, params)
  const off = disconnectWarningCopy("TurnOffNetworkAccess", ko)
  expect(off.title).toBe("네트워크 접근을 끌까요?")
  expect(off.description).toContain("모든 기기, 앱, 에이전트의 접근이 차단")
  expect(disconnectWarningCopy("RegenerateKey", ko).description).toContain("새 키")
  const key = disconnectWarningCopy("StopRequiringKey", ko)
  expect(key.description).toContain("키 없이 추론")
  expect(key.description).toContain("신뢰하는 네트워크")
  expect(key.description).toContain("여전히 키가 필요")
  expect(disconnectWarningCopy("ChangeAddress", ko).description).toContain("다시 연결되지 않을")
  expect(disconnectWarningCopy("Restart", ko).description).toContain("자동으로 다시 연결")
  expect(disconnectWarningCopy("Restart").confirmLabel).toBe("Restart")
})
