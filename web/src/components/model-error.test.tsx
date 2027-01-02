import { translateUi, sharedUiText, type UiTranslator } from "../i18n/draft"
import { describeMemoryShortage, modelDownloadFailureMessage } from "@magnitudedev/client-common"
import { renderToStaticMarkup } from "react-dom/server"
import { describe, expect, it } from "vitest"
import { MemoryShortageModelInstanceFailureSchema, LocalModelMutationFailed } from "@magnitudedev/sdk"
import { Option, Schema } from "effect"
import { ModelLoadFailureIndicator, ModelLoadNotice, modelLoadNotice, downloadNotice, modelCommandNotice, modelRemovalNotice } from "./model-error"
import { ErrorNotice, NoticeAction } from "./error-notice"

const shortage = (value: unknown) => Schema.decodeUnknownSync(MemoryShortageModelInstanceFailureSchema)({
  _tag: "MemoryShortage", code: "memory_shortage", message: "PRIVATE worker diagnostics 32358673408 bytes", retryable: true,
  shortage: value,
})
const memory = shortage({ _tag: "Blocked", requiredBytes: 32358673408, availableBytes: 26869900903 })
describe("desktop failure presentation", () => {
  it("states a blocked load in one sentence with the required memory rounded upward", () => {
    const html = renderToStaticMarkup(<ModelLoadNotice failure={memory} />)
    expect(html).toContain("Not enough memory right now")
    expect(html).toContain("This model needs 32.4 GB and 26.9 GB is available.")
    expect(html).not.toMatch(/PRIVATE|bytes|32358673408|title=|<details/)
    expect(html.match(/role="alert"/g)).toHaveLength(1)
  })
  it("names GPU VRAM and hints about other GPU apps when a GPU memory shortage occurs", () => {
    const vram = shortage({
      _tag: "Blocked",
      requiredBytes: 12_701_536_596,
      availableBytes: 10_595_991_552,
      domain: "gpu_memory",
    })
    const html = renderToStaticMarkup(<ModelLoadNotice failure={vram} />)
    expect(html).toContain("Not enough GPU memory right now")
    expect(html).toContain("This model needs 12.8 GB of GPU memory (VRAM) and 10.6 GB is available. Close other apps or services using the GPU, or choose a smaller model.")
    expect(html).not.toMatch(/PRIVATE|bytes|12701536596/)
  })
  it("marks a failed row with a labelled amber indicator instead of an alert", () => {
    const html = renderToStaticMarkup(<ModelLoadFailureIndicator failure={memory} />)
    expect(html).toContain('aria-label="Not enough memory right now"')
    expect(html).toContain("text-orange-500")
    expect(html).not.toMatch(/role="alert"|PRIVATE|bytes|32358673408/)
  })
  it("explains a load refused because the model does not fit, without retry advice", () => {
    const rejection = new LocalModelMutationFailed({ code: "model_does_not_fit", message: "PRIVATE", retryable: false })
    const notice = modelCommandNotice({ operation: "load", rejection: Option.some(rejection) })
    expect(notice.title).toBe("This model doesn’t fit this computer")
    expect(JSON.stringify(notice)).not.toMatch(/PRIVATE|Try loading/)
  })
  it("does not expose diagnostics from unknown load, download, or command failures", () => {
    const html = renderToStaticMarkup(<ModelLoadNotice failure={{ code: "worker_lost", message: "PRIVATE stack trace", retryable: true }} />)
    expect(html).toContain("This model couldn’t start")
    expect(html).not.toContain("PRIVATE")
    expect(JSON.stringify(downloadNotice({ _tag: "Internal", message: "PRIVATE" }))).not.toContain("PRIVATE")
    expect(downloadNotice({ _tag: "SourceAccessRefused", message: "This model is not available in your region." }))
      .toEqual({ title: "This model isn’t available", description: "This model is not available in your region." })
    const rejection = new LocalModelMutationFailed({ code: "unknown", message: "PRIVATE", retryable: false })
    expect(JSON.stringify(modelCommandNotice({ operation: "remove", rejection: Option.some(rejection) }))).not.toContain("PRIVATE")
  })
  it("explains retained files and an interrupted load without inventing remediation", () => {
    expect(modelRemovalNotice({ code: "model_removal_retained_external", message: "PRIVATE", retryable: false }).description).toContain("Hide it from Magnitude instead")
    expect(modelRemovalNotice({ code: "model_removal_retained_shared", message: "PRIVATE", retryable: false }).description).toContain("Another model")
    expect(modelCommandNotice({ operation: "load", rejection: Option.some(new LocalModelMutationFailed({ code: "model_instance_stopped", message: "PRIVATE", retryable: true })) })).toMatchObject({ severity: "info", title: "Loading was stopped" })
  })
  it("keeps disk space separate from RAM and preserves button semantics for text actions", () => {
    expect(downloadNotice({ _tag: "InsufficientDiskSpace", requiredBytes: 10_000_000_000, availableBytes: 1_600_000_000 }).description).toContain("8.4 GB on the drive")
    const html = renderToStaticMarkup(<ErrorNotice title="Couldn’t load" actions={<NoticeAction disabled onClick={() => {}}>Load again</NoticeAction>} />)
    expect(html).toContain("<button")
    expect(html).toContain('disabled=""')
    expect(html).toContain("focus-visible:")
    expect(html).not.toContain('href=')
    expect(html).not.toContain("truncate")
  })
  it("words drafter, hide, and unhide failures without service text", () => {
    const rejection = Option.some(new LocalModelMutationFailed({ code: "unknown", message: "PRIVATE", retryable: true }))
    expect(modelCommandNotice({ operation: "drafter", rejection }).title).toBe("The drafter wasn’t changed")
    expect(modelCommandNotice({ operation: "hide", rejection }).title).toBe("Couldn’t hide this model")
    expect(modelCommandNotice({ operation: "unhide", rejection }).title).toBe("Couldn’t show this model again")
    for (const operation of ["drafter", "hide", "unhide"] as const) expect(JSON.stringify(modelCommandNotice({ operation, rejection }))).not.toContain("PRIVATE")
  })
  it("explains non-retryable load rejections without retry advice or service text", () => {
    const nonRetryable = modelCommandNotice({ operation: "load", rejection: Option.some(new LocalModelMutationFailed({ code: "load_preview_failed", message: "PRIVATE", retryable: false })) })
    expect(nonRetryable.title).toBe("This model couldn’t load")
    expect(JSON.stringify(nonRetryable)).not.toMatch(/PRIVATE|Try loading/)
  })
})

describe("Korean first-party model notices", () => {
  const korean: UiTranslator = (source, params) => translateUi("ko", source, params)
  it("preserves rounded quantities and localizes memory shortage without diagnostics", () => {
    const notice = modelLoadNotice(memory, korean)
    expect(notice.title).toBe("현재 메모리 부족")
    expect(notice.description).toContain("32.4 GB")
    expect(notice.description).toContain("26.9 GB")
    expect(notice.description).not.toMatch(/PRIVATE|\{required\}|\{available\}/)
    expect(describeMemoryShortage(memory.shortage, sharedUiText(korean))).toBe(notice.description)
  })
  it("preserves raw external diagnostics even if they match known messages", () => {
    const message = "Download interrupted"
    expect(downloadNotice({ _tag: "SourceAccessRefused", message }, korean).description).toBe(message)
    expect(modelDownloadFailureMessage({ _tag: "Internal", message }, sharedUiText(korean))).toBe(message)
    expect(modelDownloadFailureMessage({ _tag: "InsufficientDiskSpace", requiredBytes: 10_000_000_000, availableBytes: 1_600_000_000 }, sharedUiText(korean))).toContain("8.4 GB")
  })
  it("passes the locale through the removal branch", () => {
    const rejection = new LocalModelMutationFailed({ code: "model_removal_retained_external", message: "PRIVATE", retryable: false })
    expect(modelCommandNotice({ operation: "remove", rejection: Option.some(rejection) }, korean).title).toBe("다른 앱에서 관리하는 모델")
  })
})
