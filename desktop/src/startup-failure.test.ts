import { knownNativeText, makeNativeLocale } from "./native-i18n"
import { Cause, Effect } from "effect"
import { describe, expect, it, vi } from "vitest"
import { ApplicationControlFailed, ApplicationOwnershipFailed, serveApplicationControl } from "@magnitudedev/daemon-management/desktop-native"
import { RUNNING_FROM_DISK_IMAGE, RunningFromDiskImage, STARTUP_FAILED, runsFromDiskImage, startupFailureDetail } from "./startup-failure"

describe("the startup error dialog", () => {
  it("gives a control or ownership failure that isn't an unusable data folder the general advice, not its raw error", () => {
    expect(startupFailureDetail(Cause.fail(new ApplicationControlFailed({ message: "Error: listen EACCES: permission denied /data/application.sock" })), false)).toBe(STARTUP_FAILED)
    expect(startupFailureDetail(Cause.fail(new ApplicationOwnershipFailed({ message: "The existing application directory could not be resolved." })), false)).toBe(STARTUP_FAILED)
  })

  it("tells an app opened from its disk image to move to Applications", () => {
    expect(runsFromDiskImage("/Volumes/Magnitude/Magnitude.app/Contents/MacOS/Magnitude")).toBe(true)
    expect(runsFromDiskImage("/private/var/folders/x/T/AppTranslocation/1234/d/Magnitude.app/Contents/MacOS/Magnitude")).toBe(true)
    expect(runsFromDiskImage("/Applications/Magnitude.app/Contents/MacOS/Magnitude")).toBe(false)
    expect(startupFailureDetail(Cause.fail(new ApplicationOwnershipFailed({ message: "lease" })), true)).toBe(RUNNING_FROM_DISK_IMAGE)
    expect(startupFailureDetail(Cause.fail(new RunningFromDiskImage()), false)).toBe(RUNNING_FROM_DISK_IMAGE)
    expect(startupFailureDetail(Cause.fail(new RunningFromDiskImage()), true)).toBe(RUNNING_FROM_DISK_IMAGE)
  })

  it.skipIf(process.platform === "win32")("names a data folder too deep for the control socket", async () => {
    const path = `/${"deep/".repeat(30)}application.sock`
    const failure = await Effect.runPromise(serveApplicationControl(path, {
      snapshot: Effect.die("unused"), dispatch: () => Effect.void, login: () => Effect.die("unused"), update: () => Effect.die("unused"),
    }).pipe(Effect.flip, Effect.scoped))
    const detail = startupFailureDetail(Cause.fail(failure), false)
    expect(detail).toContain(path)
    expect(detail).not.toBe(STARTUP_FAILED)
  })
})

describe("localized startup advice", () => {
  it("localizes only known startup guidance and preserves raw folder diagnostics", () => {
    expect(knownNativeText("ko", STARTUP_FAILED)).toContain("다운로드한 모델")
    expect(knownNativeText("ko", RUNNING_FROM_DISK_IMAGE)).toContain("응용 프로그램 폴더")
    expect(knownNativeText("en", STARTUP_FAILED)).toBe(STARTUP_FAILED)
    const raw = "Access denied: C:\\test\\models"
    expect(knownNativeText("ko", raw)).toBe(raw)
  })
})

describe("native fatal update dialog locale", () => {
  const title = "Magnitude could not install the update"
  const content = "The update remains pending. Open Magnitude and try again."
  const koreanTitle = "Magnitude가 업데이트를 설치할 수 없음"
  const koreanContent = "업데이트가 대기 중입니다. Magnitude를 열고 다시 시도하세요."

  it.each([
    { system: ["ko-KR"], selected: "en" as const, expected: [title, content] },
    { system: ["en-US"], selected: "ko" as const, expected: [koreanTitle, koreanContent] },
  ])("uses the renderer-selected $selected locale for a post-runtime update failure", ({ system, selected, expected }) => {
    const readSystem = vi.fn(() => system)
    const locale = makeNativeLocale(readSystem)
    const show = vi.fn()
    locale.set(selected)
    locale.showErrorBox(show, title, content)
    expect(show).toHaveBeenCalledExactlyOnceWith(...expected)
    expect(readSystem).not.toHaveBeenCalled()
  })

  it.each([
    { system: ["ko-KR"], expected: [koreanTitle, koreanContent] },
    { system: ["en-US"], expected: [title, content] },
  ])("falls back to the system language before the renderer supplies a locale", ({ system, expected }) => {
    const readSystem = vi.fn(() => system)
    const locale = makeNativeLocale(readSystem)
    const show = vi.fn()
    locale.showErrorBox(show, title, content)
    expect(show).toHaveBeenCalledExactlyOnceWith(...expected)
    expect(readSystem).toHaveBeenCalledTimes(1)
  })

  it("tracks later user selections and preserves raw error details", () => {
    const locale = makeNativeLocale(() => ["en-US"])
    const show = vi.fn()
    locale.set("ko")
    expect(locale.get()).toBe("ko")
    const raw = "Access denied: C:\\test\\models"
    locale.showErrorBox(show, title, raw)
    expect(show).toHaveBeenLastCalledWith(koreanTitle, raw)
    locale.set("en")
    expect(locale.get()).toBe("en")
    locale.showErrorBox(show, title, content)
    expect(show).toHaveBeenLastCalledWith(title, content)
  })
})
