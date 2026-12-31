import { renderToStaticMarkup } from "react-dom/server"
import { expect, it } from "vitest"
import { InferenceDebugPanel } from "./inference-debug"
import { RemoteAccessProvider } from "../remote-access"

it("shows capture controls, privacy notice and engine log in the native app", () => {
  const html = renderToStaticMarkup(<RemoteAccessProvider access={{ origin: "http://127.0.0.1:10100", canSignIn: false, remote: false }}><InferenceDebugPanel /></RemoteAccessProvider>)
  for (const text of ["Live inference debug", "Start capture", "kept in memory only", "Pause display", "Clear requests", "Engine log"]) expect(html).toContain(text)
})
it("omits capture controls on a remote browser", () => {
  const html = renderToStaticMarkup(<RemoteAccessProvider access={{ origin: "http://192.168.0.16:10100", canSignIn: true, remote: true }}><InferenceDebugPanel /></RemoteAccessProvider>)
  expect(html).toContain("available only on the computer running Magnitude")
  expect(html).not.toContain("Start capture")
})
