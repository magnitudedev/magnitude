import { knownNativeText } from "./native-i18n"
import { Cause, Effect } from "effect"
import { describe, expect, it } from "vitest"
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
