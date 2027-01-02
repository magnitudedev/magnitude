import { translateUi, type UiTranslator } from "../i18n/draft"
import { renderToStaticMarkup } from "react-dom/server"
import { Cause, Option } from "effect"
import { describe, expect, it } from "vitest"
import { Result } from "@effect-atom/atom-react"
import {
  SidebarUpdatePill,
  automaticUpdates,
  buildVersionChoices,
  sidebarUpdate,
  updateAlertDescription,
  UpdatePill,
  versionSwitchInstruction,
  type SidebarUpdate,
  type UpdateTransfer,
} from "./application-update"

const noop = () => {}
const render = (update: SidebarUpdate) => renderToStaticMarkup(<UpdatePill update={update} busy={false} onDownload={noop} onRestart={noop} onOpenSettings={noop} />)

describe("sidebar update", () => {
  it("offers nothing while up to date, checking fails, or updates can't happen here", () => {
    const quiet: Array<UpdateTransfer | undefined> = [undefined, { _tag: "Idle" }, { _tag: "Cancelling" }, { _tag: "Failed", message: "offline" }, { _tag: "Unavailable", kind: "NotInThisBuild", message: "dev build" }, { _tag: "Closed" }]
    for (const transfer of quiet) {
      expect(sidebarUpdate(transfer)).toEqual({ _tag: "None" })
      expect(render(sidebarUpdate(transfer))).toBe("")
    }
  })

  it("offers a download, and sends a version that failed here to Settings for the explanation", () => {
    expect(sidebarUpdate({ _tag: "Available", version: "0.2.0", bytes: 100, failed: Option.none() })).toEqual({ _tag: "Available", version: "0.2.0", previouslyFailed: false })
    expect(sidebarUpdate({ _tag: "Available", version: "0.2.0", bytes: 100, failed: Option.some("verify") })).toEqual({ _tag: "Available", version: "0.2.0", previouslyFailed: true })
    expect(render({ _tag: "Available", version: "0.2.0", previouslyFailed: false })).toContain("Update available")
    expect(render({ _tag: "Available", version: "0.2.0", previouslyFailed: false })).toContain("Click to download 0.2.0")
    expect(render({ _tag: "Available", version: "0.2.0", previouslyFailed: true })).toContain("Needs attention")
  })

  it("hides channel availability notices while pinned, while keeping active explicit transfers visible", () => {
    expect(sidebarUpdate({ _tag: "Available", version: "0.3.20", bytes: 100, failed: Option.none() }, true)).toEqual({ _tag: "None" })
    expect(sidebarUpdate({ _tag: "ImageAvailable", version: "0.3.20", image: "magnitudedev/magnitude" }, true)).toEqual({ _tag: "None" })
    expect(sidebarUpdate({ _tag: "Downloading", version: "0.3.16", completed: 50, total: 100, explicit: true }, true)).toEqual({ _tag: "Downloading", version: "0.3.16", fraction: Option.some(0.5) })
    expect(sidebarUpdate({ _tag: "Ready", version: "0.3.16", explicit: true }, true)).toEqual({ _tag: "Ready", version: "0.3.16", retry: false })
  })

  it("shows download progress without an action", () => {
    expect(sidebarUpdate({ _tag: "Downloading", version: "0.2.0", completed: 25, total: 100 })).toEqual({ _tag: "Downloading", version: "0.2.0", fraction: Option.some(0.25) })
    expect(sidebarUpdate({ _tag: "Downloading", version: "0.2.0", completed: 0, total: 0 })).toEqual({ _tag: "Downloading", version: "0.2.0", fraction: Option.none() })
    expect(sidebarUpdate({ _tag: "Staging", version: "0.2.0" })).toEqual({ _tag: "Preparing", version: "0.2.0" })
    expect(render({ _tag: "Preparing", version: "0.2.0" })).toContain("Preparing update")
    const html = render({ _tag: "Downloading", version: "0.2.0", fraction: Option.some(0.25) })
    expect(html).toContain("25%")
    expect(html).not.toContain("<button")
  })

  it("asks to restart once prepared, and to retry after an installation failed", () => {
    expect(sidebarUpdate({ _tag: "Ready", version: "0.2.0" })).toEqual({ _tag: "Ready", version: "0.2.0", retry: false })
    expect(sidebarUpdate({ _tag: "InstallationFailed", version: "0.2.0", message: "x" })).toEqual({ _tag: "Ready", version: "0.2.0", retry: true })
    expect(render({ _tag: "Ready", version: "0.2.0", retry: false })).toContain("Update 0.2.0 ready")
    expect(render({ _tag: "Ready", version: "0.2.0", retry: true })).toContain("0.2.0 didn’t install")
  })

  it("points a container's new image to Settings", () => {
    expect(sidebarUpdate({ _tag: "ImageAvailable", version: "0.2.0", image: "magnitude:0.2.0" })).toEqual({ _tag: "ImageAvailable", version: "0.2.0" })
    expect(render({ _tag: "ImageAvailable", version: "0.2.0" })).toContain("Update available")
  })

  it("hides loopback-only native update actions in remote browser sessions while keeping container image notices", () => {
    expect(sidebarUpdate({ _tag: "Available", version: "0.2.0", bytes: 100, failed: Option.none() }, false, true)).toEqual({ _tag: "None" })
    expect(sidebarUpdate({ _tag: "Ready", version: "0.2.0" }, false, true)).toEqual({ _tag: "None" })
    expect(sidebarUpdate({ _tag: "Downloading", version: "0.2.0", completed: 50, total: 100 }, false, true)).toEqual({ _tag: "None" })
    expect(sidebarUpdate({ _tag: "ImageAvailable", version: "0.2.0", image: "magnitude:0.2.0" }, false, true)).toEqual({ _tag: "ImageAvailable", version: "0.2.0" })
  })

  it("disables its action while a request is pending", () => {
    const html = renderToStaticMarkup(<UpdatePill update={{ _tag: "Ready", version: "0.2.0", retry: false }} busy onDownload={noop} onRestart={noop} onOpenSettings={noop} />)
    expect(html).toMatch(/<button[^>]*disabled=""/)
  })

  it("leaves the boot skeleton's sidebar, which renders before any client exists, without an update row", () => {
    expect(renderToStaticMarkup(<SidebarUpdatePill />)).toBe("")
  })
})

describe("automatic updates preference", () => {
  const state = (
    transfer: UpdateTransfer,
    preference: { readonly _tag: "Known"; readonly autoDownload: boolean; readonly pinnedVersion?: Option.Option<string> } | { readonly _tag: "Unavailable"; readonly message: string },
  ) =>
    Result.success({
      transfer,
      check: { _tag: "Idle" as const },
      preference: preference._tag === "Known" ? { ...preference, pinnedVersion: preference.pinnedVersion ?? Option.none() } : preference,
      previousVersion: Option.none<string>(),
      availableVersions: Option.some({ _tag: "Idle" as const }),
      downgradeMode: Option.some("InPlace" as const),
    })

  it("says a build without updates doesn't update itself, with its reason, rather than calling it a failure to read", () => {
    const reason = "Application update recovery is unavailable in this build."
    expect(automaticUpdates(state({ _tag: "Unavailable", kind: "NotInThisBuild", message: reason }, { _tag: "Unavailable", message: reason }))).toEqual({ _tag: "NotInThisBuild", reason })
  })

  it("says update setup failed, with its reason, rather than calling the build one without updates", () => {
    const reason = "The Windows update publisher is missing."
    expect(automaticUpdates(state({ _tag: "Unavailable", kind: "SetupFailed", message: reason }, { _tag: "Unavailable", message: reason }))).toEqual({ _tag: "SetupFailed", reason })
  })

  it("is a failure only when the preference can't be read beside working updates, or the owner can't be asked", () => {
    expect(automaticUpdates(state({ _tag: "Idle" }, { _tag: "Unavailable", message: "EACCES" }))).toEqual({ _tag: "ReadFailed" })
    expect(automaticUpdates(Result.failure(Cause.fail("unreachable")))).toEqual({ _tag: "ReadFailed" })
  })

  it("is known when read (including pinnedVersion), and reading until the owner answers", () => {
    expect(automaticUpdates(state({ _tag: "Idle" }, { _tag: "Known", autoDownload: true }))).toEqual({ _tag: "Known", autoDownload: true, pinnedVersion: Option.none() })
    expect(automaticUpdates(state({ _tag: "Idle" }, { _tag: "Known", autoDownload: true, pinnedVersion: Option.some("0.3.16") }))).toEqual({ _tag: "Known", autoDownload: true, pinnedVersion: Option.some("0.3.16") })
    expect(automaticUpdates(Result.initial())).toEqual({ _tag: "Reading" })
  })
})

describe("version selector helpers", () => {
  it("lists Latest first, tags current and previous, and deduplicates newest-first", () => {
    expect(buildVersionChoices({
      remoteVersions: ["0.3.17", "0.3.19", "0.3.18"],
      currentVersion: "0.3.19",
      previousVersion: Option.some("0.3.18"),
      pinnedVersion: Option.some("0.3.16"),
    })).toEqual([
      { value: "latest", label: "Latest" },
      { value: "0.3.19", label: "0.3.19 (current)" },
      { value: "0.3.18", label: "0.3.18 (previous)" },
      { value: "0.3.17", label: "0.3.17" },
      { value: "0.3.16", label: "0.3.16" },
    ])
  })

  it("returns copyable commands only when switching cannot happen in-place", () => {
    expect(Option.isNone(versionSwitchInstruction(Option.some("InPlace"), "0.3.19", "0.3.16"))).toBe(true)
    expect(Option.isNone(versionSwitchInstruction(Option.some("LinuxTerminal"), "0.3.19", "0.3.20"))).toBe(true)
    const linuxDowngrade = versionSwitchInstruction(Option.some("LinuxTerminal"), "0.3.19", "0.3.16")
    expect(Option.isSome(linuxDowngrade) && linuxDowngrade.value.command).toBe("magnitude update install 0.3.16")
    const dockerSwitch = versionSwitchInstruction(Option.some("Docker"), "0.3.19", "0.3.16")
    expect(Option.isSome(dockerSwitch) && dockerSwitch.value.command).toBe("docker pull magnitudedev/magnitude:0.3.16")
  })
})

describe("update alert description", () => {
  const snapshot = (
    transfer: UpdateTransfer,
    check: { readonly _tag: "Idle" } | { readonly _tag: "Failed"; readonly message: string } = { _tag: "Idle" },
  ) => ({
    transfer,
    check,
    preference: { _tag: "Known" as const, autoDownload: true, pinnedVersion: Option.none<string>() },
    previousVersion: Option.none<string>(),
    availableVersions: Option.some({ _tag: "Idle" as const }),
    downgradeMode: Option.some("InPlace" as const),
  })

  it("surfaces actionable InstallationFailed messages alongside retry and discard guidance", () => {
    const description = updateAlertDescription(snapshot({
      _tag: "InstallationFailed",
      version: "0.3.46",
      message: "Could not update Magnitude because the installation folder contains unexpected or modified files.",
    }))
    expect(description).toBe(
      "Could not update Magnitude because the installation folder contains unexpected or modified files. Retry it, or discard its download.",
    )
  })

  it("falls back cleanly when InstallationFailed has an empty message or when Ready has an action error", () => {
    expect(updateAlertDescription(snapshot({ _tag: "InstallationFailed", version: "0.3.46", message: "   " }))).toBe(
      "The prepared update is still available. Retry it, or discard its download.",
    )
    expect(updateAlertDescription(snapshot({ _tag: "Ready", version: "0.3.46" }))).toBe(
      "The prepared update is still available. Retry it, or discard its download.",
    )
  })

  it("surfaces check and transfer failure messages", () => {
    expect(updateAlertDescription(snapshot({ _tag: "Idle" }, { _tag: "Failed", message: "Registry unreachable." }))).toBe(
      "Registry unreachable.",
    )
    expect(updateAlertDescription(snapshot({ _tag: "Failed", message: "Download interrupted." }))).toBe(
      "Download interrupted.",
    )
    expect(updateAlertDescription(snapshot({ _tag: "Idle" }))).toBe("Check your connection before trying again.")
  })
})

describe("Korean version choices and instructions", () => {
  const ko: UiTranslator = (source, params) => translateUi("ko", source, params)
  it("translates only presentation and preserves version IDs and shell commands", () => {
    const choices = buildVersionChoices({
      remoteVersions: ["0.3.19", "0.3.18"],
      currentVersion: "0.3.19",
      previousVersion: Option.some("0.3.18"),
      pinnedVersion: Option.none<string>(),
    }, ko)
    expect(choices).toEqual([
      {value: "latest", label: "최신 버전"},
      {value: "0.3.19", label: "0.3.19 (현재)"},
      {value: "0.3.18", label: "0.3.18 (이전)"},
    ])
    const linux = Option.getOrThrow(versionSwitchInstruction(Option.some("LinuxTerminal"), "0.3.19", "0.3.16", ko))
    expect(linux.command).toBe("magnitude update install 0.3.16")
    expect(linux.hint).toContain("sudo")
    expect(linux.label).toBe("설치 명령 복사")
    const docker = Option.getOrThrow(versionSwitchInstruction(Option.some("Docker"), "0.3.19", "0.3.16", ko))
    expect(docker.command).toBe("docker pull magnitudedev/magnitude:0.3.16")
    expect(docker.label).toBe("가져오기 명령 복사")
  })
})
