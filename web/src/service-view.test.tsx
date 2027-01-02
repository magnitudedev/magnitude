import { translateUi, type UiTranslator } from "./i18n/draft"
import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { formatStartupRetryDescription } from "./service-view"
import { MagnitudeStartupRetrying } from "./app"
import { OnboardingSurface, preparationLabels } from "./components/models/onboarding"
import { ErrorNotice } from "./components/error-notice"

describe("startup retry diagnostics UI", () => {
  it("formats live countdowns cleanly", () => {
    expect(formatStartupRetryDescription({
      message: "Magnitude couldn't download its inference engine (TLS certificate error from github.com).",
      retryAtMillis: 15_000,
    }, 5_100)).toBe("Magnitude couldn't download its inference engine (TLS certificate error from github.com). Retrying in 10 s.")

    expect(formatStartupRetryDescription({
      message: "Still retrying.",
      retryAtMillis: 5_000,
    }, 5_500)).toBe("Still retrying. Retrying now…")
  })

  it("renders MagnitudeStartupRetrying notice instead of an opaque skeleton", () => {
    const html = renderToStaticMarkup(
      <MagnitudeStartupRetrying
        retry={{
          message: "Magnitude couldn't download its inference engine (TLS certificate error (UNABLE_TO_GET_ISSUER_CERT_LOCALLY) from github.com).",
          retryAtMillis: Date.now() + 25_000,
        }}
        onOpenStatus={() => {}}
      />,
    )
    expect(html).toContain("Magnitude is having trouble starting")
    expect(html).toContain("UNABLE_TO_GET_ISSUER_CERT_LOCALLY")
    expect(html).toContain("See status")
  })

  it("renders startupAlert inside first-run onboarding when service startup is retrying", () => {
    const html = renderToStaticMarkup(
      <OnboardingSurface
        machine={null}
        preparation={preparationLabels.map((label, index) => ({
          label,
          detail: null,
          fraction: null,
          state: index === 0 ? "active" : "pending",
        }))}
        startupAlert={
          <ErrorNotice
            severity="warning"
            title="Magnitude is having trouble starting"
            description="Proxy authentication required (HTTP 407). Retrying in 15 s."
          />
        }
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
    expect(html).toContain("Magnitude is having trouble starting")
    expect(html).toContain("Proxy authentication required (HTTP 407)")
  })
})

it("preserves raw startup diagnostics and localizes timing", () => {
  const ko: UiTranslator = (source, params) => translateUi("ko", source, params)
  const message = "TLS error: {path} / ENOENT"
  expect(formatStartupRetryDescription({ message, retryAtMillis: 12_000 }, 5_100, ko))
    .toBe(message + " 7초 후 다시 시도합니다.")
  expect(formatStartupRetryDescription({ message, retryAtMillis: 0 }, 1, ko))
    .toBe(message + " 지금 다시 시도 중…")
})
