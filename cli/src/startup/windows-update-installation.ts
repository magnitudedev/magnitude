import { BunContext } from "@effect/platform-bun"
import { acquireUpdateInstallationLease, appendWindowsUpdateLog, completeWindowsUpdateHandoff, nativeHostLayer, nativeWindowsProcessObserverLayer,
  relaunchWindowsAfterUpdate, WindowsProcessObserver, WindowsUpdateHandoffRequest, windowsPrivateFilePermissions } from "@magnitudedev/daemon-management/desktop-native"
import { Effect, Option } from "effect"
import { win32 } from "node:path"
import { readUpdateHandoff, UpdateHandoffChannelFailed } from "./update-handoff-channel"

export const runWindowsUpdateHandoff = () => Effect.runPromise(Effect.gen(function* () {
  const channel = yield* readUpdateHandoff(process.stdin, WindowsUpdateHandoffRequest)
  const request = channel.request
  if (process.platform !== "win32" || win32.resolve(process.execPath) !== win32.join(request.helperDirectory, "magnitude.exe")) {
    return yield* new UpdateHandoffChannelFailed()
  }
  yield* appendWindowsUpdateLog(request.dataDirectory, `helper started version=${request.release.version} ownerPid=${request.ownerPid ?? "none"} app="${request.applicationPath}"`)
  const addon = win32.join(request.helperDirectory, "desktop-host.node")
  const completed = yield* Effect.scoped(Effect.gen(function* () {
    yield* acquireUpdateInstallationLease(request.stateDirectory)
    // Open the owner process handle before acknowledging readiness so PID reuse cannot occur
    // and we can wait for actual OS process exit after Electron closes the stdin pipe.
    const owner = request.ownerPid === undefined
      ? Option.none()
      : yield* WindowsProcessObserver.pipe(
          Effect.flatMap(observer => observer.observe(request.ownerPid!)),
          Effect.orElseSucceed(() => Option.none()),
        )
    yield* Effect.async<void, UpdateHandoffChannelFailed>(resume => {
      process.stdout.write("ready\n", error => resume(error ? new UpdateHandoffChannelFailed() : Effect.void))
    })
    yield* channel.awaitOwnerExit
    if (Option.isSome(owner)) {
      const exited = yield* owner.value.awaitExit.pipe(Effect.as(true), Effect.timeout("15 seconds"), Effect.orElseSucceed(() => false))
      yield* appendWindowsUpdateLog(request.dataDirectory, `owner exit wait finished exited=${exited} ownerPid=${request.ownerPid}`)
    }
    return yield* completeWindowsUpdateHandoff(request).pipe(Effect.exit)
  })).pipe(Effect.provide([nativeHostLayer(addon), nativeWindowsProcessObserverLayer(addon), windowsPrivateFilePermissions(addon)]))
  // A recording failure still relaunches the old app, which reconciles the retained Attempted record.
  yield* appendWindowsUpdateLog(request.dataDirectory, `relaunching application continuation=${request.continuation._tag}`)
  yield* relaunchWindowsAfterUpdate(request)
  yield* completed
}).pipe(Effect.provide(BunContext.layer), Effect.catchAll(() => Effect.sync(() => { process.exitCode = 1 }))))
