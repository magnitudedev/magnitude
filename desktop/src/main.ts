import { resolveUiLocale, type UiLocale } from "@magnitudedev/client-common/application/contracts"
import { knownNativeText, nativeText } from "./native-i18n"
import { windowChrome, windowsTitleBarOverlay } from "./window-chrome"
import { raiseWindow } from "./window-raise"
import { absorbStandaloneInstallation, makeMacCliRegistration } from "@magnitudedev/daemon-management/desktop-native"
import { ApplicationUpdateControlFailed } from "@magnitudedev/sdk/desktop-host"
import { makeRendererRecovery } from "./renderer-recovery"
import { makeHostActions } from "./host-actions"
import { UpdateSetupRefused, updateSetupReason } from "./update-setup"
import { RunningFromDiskImage, runsFromDiskImage, startupFailureDetail } from "./startup-failure"
import { makeQuitFailureDecider, nativeQuitFailureDecision, waitForDesktopQuit, type DesktopQuitIntent } from "./quit-failure"
import { buildApplicationMenu, buildContextMenu } from "./application-menu"
import { buildTrayMenu, MODEL_STATUS_ITEM } from "./tray-menu"
import { loadMacTray } from "./tray-status"
import { initializeLoginStartup, makeLoginStartup, WINDOWS_APPLICATION_ID } from "./login-startup"
import { ApplicationUpdateFailed, ApplicationUpdateSource, makeApplicationUpdate, unavailableApplicationUpdate, readLinuxUpdateMetadata, makeUpdateIdentity, makeUpdateSchedule, makeLinuxUpdateSource, makeWindowsUpdateSource, hostedUpdateSource, startMacForegroundInstallation, macStartupUpdateOperation, MAC_INSTALL_PREPARED_UPDATE_ARG } from "@magnitudedev/daemon-management/application-update"
import { PreparedUpdateInstaller, reconcilePreparedUpdate, recordStartupFailure, installPreparedUpdate, UpdateHardwareSource, updateHardwareFromService, type UpdateInstallationIntent } from "@magnitudedev/daemon-management/application-update"
import { isNewerVersion } from "@magnitudedev/release"
import { LINUX_DESKTOP_EXECUTABLE_PATH } from "@magnitudedev/release/executables"
import { ReleaseTarget, UpdateClientMetadata } from "@magnitudedev/release/hosted-update"
import { makeAppearancePreferences, makeUiZoomPreferences, makeUpdatePreferences, UpdatePreferences } from "@magnitudedev/daemon-management/desktop-native"
import { readUpdateConfiguration, isUpdateAcceptanceBuild } from "./update-config"
import { makeTrayOwnerLayer, NativeTrayFactory, NativeTrayFailed, TrayOwner, type TrayMenu } from "./tray-owner"
import { CommandExecutor, FetchHttpClient } from "@effect/platform"
import { NodeContext } from "@effect/platform-node"
import { NodeSqliteDriverLayer } from "@magnitudedev/storage/sqlite/node"
import { slate } from "@magnitudedev/client-common"
import { DESKTOP_APP_ORIGIN, handleAppProtocol, resolveRendererDir } from "./app-protocol"
import { developmentRelaunchExitCode, rendererServedByDevServer } from "./development-relaunch"
import { relaunchLinuxPackage } from "./linux-relaunch"
import { app, BrowserWindow, clipboard, dialog, ipcMain, Menu, nativeImage, nativeTheme, net, Notification, powerMonitor, session, shell, Tray } from "electron"
import { join, resolve, dirname } from "node:path"
import { homedir, tmpdir } from "node:os"
import { isPathInsideDirectory } from "@magnitudedev/storage"
import { fileURLToPath } from "node:url"
import { Cause, Context, Deferred, Duration, Effect, Either, Exit, Fiber, Layer, Option, Queue, Ref, Runtime, Schema, Schedule, Scope, Stream, SubscriptionRef } from "effect"
import { RpcServer } from "@effect/rpc"
import {
  acquireApplicationOwner, applicationStateDirectory, firstNonEmptyCaseInsensitive, isUpdateInstallationActive, NativeHost, nativeHostLayer,
  redactProxyUrl, resolveApplicationProfile, applicationNativeHostPath, makeApplicationService, resolveServiceProxyEnvironment, type ApplicationRuntime, type OwnerAgent, ownerDone, ownerResult,
  serveApplicationControl, serveWindowsApplicationControl, type ApplicationControlOptions,
  LinuxTrayHost, linuxTrayHostLayer,
  unixPrivateFilePermissions, windowsPrivateFilePermissions, recoverWindowsUpdateDirectory,
  nativeWindowsInstallerVerifier,
  adoptLinuxInstallationLease, acquireMacApplicationInstallationLease, macReadOnlyLogMessage, macReadOnlyUpdateMessage, nativeMacUpdateAdmission, type MacInstallationLeaseStatus,
  acquireApplicationMaintenance, acquireUpdateInstallationLease, MacApplicationInstallation, PreparedUpdateStore, makePreparedUpdateStore, NativeMacApplicationInstallation,
  recordResidentModelsBestEffort, resumeResidentModels,
} from "@magnitudedev/daemon-management/desktop-native"
import { ProcessGroupController } from "@magnitudedev/utils/process-groups"
import { ProcessGroupControllerLive } from "@magnitudedev/utils/process-groups/native"
import { nativeWindowsPrivatePipesLayer, WindowsPipeName } from "@magnitudedev/utils/windows-native"
import { DEFAULT_UI_ZOOM, snapUiZoom, stepUiZoom, type ApplicationSnapshot, type OwnedServiceState, type UiZoom } from "@magnitudedev/sdk/desktop-host"
import { HostError, InferenceHostRpcs, ModelTrayPresentation, type HostNotice, type Page } from "./desktop-rpc"
import type { QuitFailureDecision } from "@magnitudedev/client-common/application/contracts"
import { makeElectronRpcServerLayer } from "./electron-rpc"
import { chooseOpenPath } from "./open-dialog"
import { showDesktopNotification } from "./notification"
import { resolveHarnessEnvironment } from "@magnitudedev/harness-connections"
import { guardedCommandLayer } from "@magnitudedev/utils/guarded-command"
import { MAGNITUDE_VERSION } from "@magnitudedev/version"
import { desktopLogLayer } from "./desktop-log"
import { configureElectronProxy, electronNetFetch } from "./proxy"

app.setName("Magnitude")
if (process.platform === "win32") app.setAppUserModelId(WINDOWS_APPLICATION_ID)
// Never keep a working-directory handle inside the Windows installation tree: Start Menu
// shortcuts and Explorer launches set cwd=$INSTDIR, which any detached child (browser,
// editor, crashpad) would inherit without FILE_SHARE_DELETE and block upgrades/uninstall.
if (process.platform === "win32" && app.isPackaged) {
  try {
    if (isPathInsideDirectory(process.cwd(), dirname(process.execPath), "win32")) {
      process.chdir(tmpdir())
    }
  } catch { /* best-effort */ }
}
const here = dirname(fileURLToPath(import.meta.url))
const root = resolve(here, "../../..")
// Electron records the login AppleEvent just before ready. Only read launch intent after that.
const launchedInBackground = () => process.argv.includes("--background") || (process.platform === "darwin" && app.isPackaged && app.getLoginItemSettings({ type: "mainAppService" }).wasOpenedAtLogin)
if (process.platform === "darwin" && !app.isPackaged) app.setActivationPolicy("accessory")
const installPreparedUpdateOnly = process.platform === "darwin" && app.isPackaged && process.argv.includes(MAC_INSTALL_PREPARED_UPDATE_ARG)
const applicationRuntime: ApplicationRuntime = app.isPackaged
  ? { _tag: "Installed", resourcesDirectory: process.resourcesPath, layout: "Desktop" }
  : { _tag: "Development", repository: root }
const profile = resolveApplicationProfile({ runtime: applicationRuntime, home: homedir(), platform: process.platform,
  acceptance: isUpdateAcceptanceBuild, environment: process.env })
const { isolated: isolatedProfile, dataDirectory: dataDir, port, endpoint } = profile
const stateOverride = process.env.MAGNITUDE_DESKTOP_STATE_DIR
// Chromium can create its profile before native ownership is acquired. Keep it outside the
// protected Windows ownership leaf, which only native acquisition may create.
app.setPath("userData", join(dataDir, "electron"))
app.setPath("sessionData", join(dataDir, "electron"))
const addonPath = applicationNativeHostPath(applicationRuntime, process.platform, process.arch)
let exiting = false
let canPresentErrors = process.platform !== "win32"
let systemShutdownRequested = false
let earlyQuitIntent: DesktopQuitIntent | undefined
let restartPreparedUpdate: ((intent: UpdateInstallationIntent) => Effect.Effect<"Started" | "Deferred", ApplicationUpdateFailed>) | undefined
let startupMacUpdate = false
let macUpdateOperation: "Install" | "Recover" = "Install"
let startupUpdateDeferred = false
let reopenAfterUpdate = false
// Quit before the main runtime starts.
let requestQuit: (intent?: DesktopQuitIntent) => void = (intent = "Quit") => {
  earlyQuitIntent = earlyQuitIntent === "Terminate" ? "Terminate" : intent
}
app.on("before-quit", event => { if (!exiting) { event.preventDefault(); requestQuit("Quit") } })
// OS-requested termination must retire the owned service before Electron exits, never blocked by UI dialogs.
if (process.platform !== "win32") process.on("SIGTERM", () => requestQuit("Terminate"))
// Accessory (LSUIElement) apps can open standalone native dialogs behind Finder with no Dock/Cmd+Tab entry.
const focusMacStandaloneDialog = (promote: () => void = () => app.setActivationPolicy("regular")) => {
  if (process.platform !== "darwin") return
  promote()
  app.focus({ steal: true })
}
const showFatalErrorBox = (title: string, content: string) => {
  focusMacStandaloneDialog()
  const locale = resolveUiLocale(app.getPreferredSystemLanguages())
  dialog.showErrorBox(knownNativeText(locale, title), knownNativeText(locale, content))
}
app.on("window-all-closed", () => {})
const program = Effect.scoped(Effect.gen(function* () {
  const native = yield* NativeHost
  if (process.platform === "linux" && app.isPackaged) yield* adoptLinuxInstallationLease(addonPath)
  if (process.platform === "win32") {
    yield* native.requireInteractiveDesktop
    canPresentErrors = true
  }
  const stateDir = yield* applicationStateDirectory({ platform: process.platform, dataDirectory: dataDir, override: Option.fromNullable(stateOverride) })
  yield* Effect.promise(() => app.whenReady())
  let uiLocale: UiLocale = resolveUiLocale(app.getPreferredSystemLanguages())
  let rebuildApplicationMenu: () => void = () => {}
  const background = launchedInBackground()
  yield* Effect.sync(() => handleAppProtocol(resolveRendererDir(here)))
  const owner = yield* acquireApplicationOwner(stateDir, { _tag: "Desktop", intent: background ? "EnsureRunning" : "ShowWindow" })
  if (owner._tag === "Forwarded") { exiting = true; app.quit(); return }
  if (yield* isUpdateInstallationActive(stateDir)) return "Quit" as const
  const harnessEnvironment = yield* resolveHarnessEnvironment().pipe(Effect.provide(guardedCommandLayer(join(dirname(addonPath), "magnitude-command"))), Effect.forkScoped)
  if (app.isPackaged && !isolatedProfile) yield* absorbStandaloneInstallation({ home: homedir(), platform: process.platform }).pipe(Effect.provide(NodeContext.layer))
  let macInstallationLease: MacInstallationLeaseStatus = { _tag: "Writable" }
  if (process.platform === "darwin" && app.isPackaged) {
    if (runsFromDiskImage(app.getPath("exe"))) return yield* new RunningFromDiskImage()
    const bundle = dirname(dirname(dirname(process.execPath)))
    startupUpdateDeferred = yield* Effect.gen(function* () {
      const installation = yield* MacApplicationInstallation
      return yield* installation.isInstalling(bundle)
    }).pipe(Effect.provide(NativeMacApplicationInstallation))
    macInstallationLease = yield* acquireMacApplicationInstallationLease(bundle).pipe(
      Effect.provide(nativeMacUpdateAdmission(addonPath)),
      Effect.catchTag("MacUpdateAdmissionFailed", () =>
        Effect.succeed<MacInstallationLeaseStatus>({ _tag: "ReadOnly", reason: "AdmissionUnavailable" }),
      ),
    )
    if (macInstallationLease._tag === "ReadOnly") {
      yield* Effect.logWarning(macReadOnlyLogMessage(macInstallationLease.reason))
    }
  }
  const preferenceWrites = yield* Effect.makeSemaphore(1)
  const appearance = yield* makeAppearancePreferences(dataDir).pipe(Effect.provide(NodeContext.layer))
  const initialAppearance = yield* appearance.read.pipe(Effect.catchAll(error =>
    Effect.logWarning(error.message).pipe(Effect.as("system" as const))))
  nativeTheme.themeSource = initialAppearance
  const uiZoom = yield* makeUiZoomPreferences(dataDir).pipe(Effect.provide(NodeContext.layer))
  const initialUiZoom = yield* uiZoom.read.pipe(Effect.catchAll(error =>
    Effect.logWarning(error.message).pipe(Effect.as(DEFAULT_UI_ZOOM))))
  const currentZoom = yield* SubscriptionRef.make<UiZoom>(initialUiZoom)
  // A system shutdown can end our process before asynchronous cleanup finishes.
  // Never veto it; native lifetime containment remains the hard fallback.
  if (process.platform !== "win32") {
    const shutdown = () => { systemShutdownRequested = true; requestQuit("Terminate") }
    powerMonitor.on("shutdown", shutdown)
    yield* Effect.addFinalizer(() => Effect.sync(() => powerMonitor.removeListener("shutdown", shutdown)))
  }
  const loginStartup = yield* makeLoginStartup(isolatedProfile)
  yield* initializeLoginStartup(loginStartup, stateDir, isolatedProfile).pipe(Effect.provide(NodeContext.layer), Effect.catchAll(error => Effect.logWarning(error.message)))
  const rendererRecovery = yield* makeRendererRecovery
  const hostActions = yield* makeHostActions
  const quit = yield* Queue.sliding<DesktopQuitIntent>(1)
  const state = yield* Ref.make<OwnedServiceState | null>(null)
  const unavailableModel = (label: string): typeof ModelTrayPresentation.Type => ({ label, status: Option.none(), canStop: false })
  const model = yield* Ref.make(unavailableModel("Model status unavailable"))
  const runtime = yield* Effect.runtime<never>()
  const run = (effect: Effect.Effect<unknown>) => { Runtime.runFork(runtime)(effect) }
  let terminateLatched = earlyQuitIntent === "Terminate"
  const enqueueQuit = (intent: DesktopQuitIntent) => {
    if (intent === "Terminate") terminateLatched = true
    return Queue.offer(quit, terminateLatched ? "Terminate" : intent).pipe(Effect.asVoid)
  }
  requestQuit = (intent = "Quit") => run(enqueueQuit(intent))
  if (earlyQuitIntent !== undefined) yield* enqueueQuit(earlyQuitIntent)
  // Resolve login-shell and OS/Keychain/WinHTTP proxy settings in the background so tray, control socket,
  // and window initialization never stall behind a slow shell rc file or WPAD lookup.
  const windowsProxyResolver = process.platform === "win32" && native.resolveWindowsSystemProxy
    ? (probeHttpUrl: string, probeHttpsUrl: string) => native.resolveWindowsSystemProxy!(probeHttpUrl, probeHttpsUrl).pipe(
        Effect.map(Option.getOrUndefined),
        Effect.orElseSucceed(() => undefined),
      )
    : undefined
  const resolveDesktopProxy = Effect.gen(function* () {
    const resolvedShellEnvironment = yield* Fiber.join(harnessEnvironment)
    const proxyResolution = yield* resolveServiceProxyEnvironment({
      environment: process.env,
      fallbackEnvironment: resolvedShellEnvironment,
      platform: process.platform,
      allowKeychain: true,
      ...(windowsProxyResolver ? { resolveWindowsSystemProxy: windowsProxyResolver } : {}),
    })
    const httpProxy = firstNonEmptyCaseInsensitive(proxyResolution.environment, "HTTP_PROXY")
    const httpsProxy = firstNonEmptyCaseInsensitive(proxyResolution.environment, "HTTPS_PROXY")
    const allProxy = firstNonEmptyCaseInsensitive(proxyResolution.environment, "ALL_PROXY")
    const noProxy = firstNonEmptyCaseInsensitive(proxyResolution.environment, "NO_PROXY")
    yield* Effect.logInfo("Resolved outbound proxy environment").pipe(Effect.annotateLogs({
      source: proxyResolution.source,
      ...(httpProxy ? { httpProxy: redactProxyUrl(httpProxy) } : {}),
      ...(httpsProxy ? { httpsProxy: redactProxyUrl(httpsProxy) } : {}),
      ...(allProxy ? { allProxy: redactProxyUrl(allProxy) } : {}),
      ...(noProxy ? { noProxy } : {}),
    }))
    return proxyResolution
  })
  let resolveProxyConfigured!: () => void
  const proxyConfigured = new Promise<void>(resolve => { resolveProxyConfigured = resolve })
  const proxyReady = yield* resolveDesktopProxy.pipe(
    Effect.tap(proxyResolution => configureElectronProxy({ session: session.defaultSession, app, resolution: proxyResolution })),
    Effect.ensuring(Effect.sync(resolveProxyConfigured)),
    Effect.forkScoped,
  )
  const netFetch = electronNetFetch(net)
  const updateFetch = Layer.succeed(FetchHttpClient.Fetch, (async (input: RequestInfo | URL, init?: RequestInit) => {
    await proxyConfigured
    return netFetch(input, init)
  }) as typeof globalThis.fetch)
  const updateConfiguration = yield* readUpdateConfiguration.pipe(Effect.option)
  let startupFailure: Effect.Effect<void> = Effect.void
  const updates = Option.isNone(updateConfiguration) ? unavailableApplicationUpdate("SetupFailed", "Application update configuration is invalid.")
    : isolatedProfile && !updateConfiguration.value.acceptance ? unavailableApplicationUpdate("NotInThisBuild", "Application updates are available in the installed Magnitude app.")
    : !app.isPackaged ? unavailableApplicationUpdate("NotInThisBuild", "Application update recovery is unavailable in this build.")
    : macInstallationLease._tag === "ReadOnly" ? unavailableApplicationUpdate("NotInThisBuild", macReadOnlyUpdateMessage(macInstallationLease.reason))
    : yield* Effect.gen(function* () {
      const privateFiles = (process.platform === "win32" ? windowsPrivateFilePermissions(addonPath) : unixPrivateFilePermissions).pipe(Layer.provideMerge(NodeContext.layer))
      if (process.platform === "win32") {
        const retired = yield* recoverWindowsUpdateDirectory(addonPath, dataDir).pipe(Effect.provide(NodeContext.layer))
        if (retired) yield* Effect.logWarning("An older update cache was preserved separately. Download the update again.")
      }
      const identity = yield* makeUpdateIdentity(dataDir).pipe(Effect.provide(privateFiles))
      const preferences = yield* makeUpdatePreferences(dataDir).pipe(Effect.provide(NodeContext.layer))
      const { trustedPublishers, origin } = updateConfiguration.value
      const metadata = process.platform === "linux"
        ? yield* readLinuxUpdateMetadata(process.resourcesPath, "Desktop", app.getVersion(), process.getSystemVersion(), "desktop").pipe(Effect.provide(NodeContext.layer))
        : yield* Schema.decodeUnknown(UpdateClientMetadata)({ version: app.getVersion(), owner: "desktop", os: process.platform === "win32" ? "windows" : "darwin",
            os_version: process.getSystemVersion(), arch: process.arch, package: process.platform === "win32" ? "windows-exe" : "mac-zip" })
      const target = yield* Schema.decodeUnknown(ReleaseTarget)({ os: metadata.os, arch: metadata.arch, package: metadata.package })
      const store = yield* makePreparedUpdateStore({ dataDirectory: dataDir, target, trustedPublishers }).pipe(Effect.provide(privateFiles))
      startupFailure = recordStartupFailure(app.getVersion(), Duration.hours(1)).pipe(Effect.provideService(PreparedUpdateStore, store), Effect.ignore)
      const options = { origin, metadata, sign: identity.sign, trustedPublishers,
        userAgent: `Magnitude/${app.getVersion()} ${process.arch} Electron/${process.versions.electron} ${metadata.os}/${process.getSystemVersion()}`,
        dataDirectory: dataDir, stateDirectory: stateDir }
      const platform = yield* Effect.gen(function* () {
        if (process.platform === "linux") return yield* makeLinuxUpdateSource(options)
        if (process.platform === "win32") {
          const publisher = updateConfiguration.value.windowsPublisher
          if (Option.isNone(publisher)) return yield* new UpdateSetupRefused({ reason: "The Windows update publisher is missing." })
          return yield* makeWindowsUpdateSource({ ...options, applicationPath: process.execPath,
            cliPath: join(process.resourcesPath, "magnitude.exe"), addonPath }).pipe(
              Effect.provide([nativeWindowsInstallerVerifier(addonPath, publisher.value), privateFiles]))
        }
        return { source: yield* hostedUpdateSource(options, (archive, release, stageOptions) => store.prepare(archive, release, metadata.version, stageOptions).pipe(
          Effect.mapError(error => new ApplicationUpdateFailed({ message: error.message })))), installer: undefined }
      }).pipe(Effect.provideService(PreparedUpdateStore, store),
        Effect.provideService(UpdateHardwareSource, { current: Ref.get(state).pipe(Effect.map(current => current ? updateHardwareFromService(current) : Option.none())) }),
        Effect.provide(updateFetch),
        Effect.provide(NodeContext.layer))
      restartPreparedUpdate = platform.installer ? intent => installPreparedUpdate(intent).pipe(
        Effect.provideService(PreparedUpdateStore, store), Effect.provideService(PreparedUpdateInstaller, platform.installer!)) : undefined
      const saved = yield* store.read
      if (startupUpdateDeferred) {
        // A previously admitted native installer may still be completing its relaunch.
        const alreadyApplied = Option.isSome(saved) && (saved.value.explicit
          ? saved.value.release.version === app.getVersion()
          : !isNewerVersion(saved.value.release.version, app.getVersion()))
        if (alreadyApplied) startupUpdateDeferred = false
        else return unavailableApplicationUpdate("Installing", "An application update is being installed.")
      }
      if (process.platform === "darwin" && earlyQuitIntent === undefined) {
        const operation = yield* macStartupUpdateOperation(dirname(dirname(process.resourcesPath))).pipe(
          Effect.provideService(PreparedUpdateStore, store), Effect.provide(NodeContext.layer))
        if (Option.isSome(operation)) {
          startupMacUpdate = true
          macUpdateOperation = operation.value
          reopenAfterUpdate = !background
          return unavailableApplicationUpdate("Installing", "Completing the prepared application update.")
        }
      }
      // A downloaded update waits for Restart; launch never installs it.
      const pending = yield* reconcilePreparedUpdate(app.getVersion()).pipe(Effect.provideService(PreparedUpdateStore, store))
      return yield* makeApplicationUpdate(pending, {
        currentVersion: app.getVersion(),
        downgradeMode: process.platform === "linux" ? "LinuxTerminal" : "InPlace",
      }).pipe(
        Effect.provideService(ApplicationUpdateSource, platform.source), Effect.provideService(PreparedUpdateStore, store), Effect.provideService(UpdatePreferences, preferences))
    }).pipe(
      Effect.catchTag("WindowsUpdateDirectoryFailed", error => Effect.succeed(unavailableApplicationUpdate("SetupFailed", error.message))),
      Effect.catchAll(error => Effect.logWarning("Application update setup failed", error).pipe(Effect.as(unavailableApplicationUpdate("SetupFailed", updateSetupReason(error))))),
    )
  if (startupUpdateDeferred) return "Quit" as const
  if (startupMacUpdate) return "InstallMacUpdate" as const
  // Update checks start once the service settles, so a new version reports `applied` only after it
  // starts; one whose service fails before Ready records `failed`/`startup` first, as a server does.
  const serviceSettled = yield* Deferred.make<void>()
  const updateSchedule = yield* makeUpdateSchedule(updates.check, Deferred.await(serviceSettled))
  const resumeUpdates = () => run(updateSchedule.resume)
  powerMonitor.on("resume", resumeUpdates)
  yield* Effect.addFinalizer(() => Effect.sync(() => powerMonitor.removeListener("resume", resumeUpdates)))

  const macTray = yield* loadMacTray(app.isPackaged
    ? join(process.resourcesPath, "tray-status.node")
    : join(root, `desktop/dist/native/${process.platform}-${process.arch}/tray-status.node`))
  const nativeTray = Layer.succeed(NativeTrayFactory, { create: Effect.acquireRelease(Effect.try({ try: () => {
    // A monochrome template works in either macOS menu-bar appearance.
    const iconDirectory = app.isPackaged ? process.resourcesPath : join(root, "assets/brand")
    const icon = nativeImage.createFromPath(join(iconDirectory, process.platform === "win32" ? "tray-white.ico" : "trayTemplate@2x.png"))
    if (process.platform === "darwin") icon.setTemplateImage(true)
    const result = new Tray(icon)
    result.setToolTip("Magnitude")
    let syncTheme = () => {}
    if (process.platform === "win32") {
      const blackIcon = nativeImage.createFromPath(join(iconDirectory, "tray-black.ico"))
      syncTheme = () => result.setImage(nativeTheme.shouldUseDarkColorsForSystemIntegratedUI ? icon : blackIcon)
      syncTheme()
      nativeTheme.on("updated", syncTheme)
      result.on("click", () => run(show()))
      result.on("double-click", () => run(show()))
    }
    // With the live model row the tray pops its menu up itself: Electron keeps running
    // JavaScript during a menu it pops up, so the row updates while the menu is open.
    let shown: { readonly template: TrayMenu, readonly menu: Menu } | undefined
    if (Option.isSome(macTray)) {
      const popUp = () => {
        if (!shown) return
        const index = shown.template.findIndex(item => item.id === MODEL_STATUS_ITEM)
        if (index >= 0) macTray.value.expect(index)
        result.popUpContextMenu(shown.menu)
      }
      result.on("click", popUp)
      result.on("right-click", popUp)
    }
    const setMenu = (template: TrayMenu) => {
      const menu = Menu.buildFromTemplate([...template])
      if (Option.isSome(macTray)) shown = { template, menu }
      else result.setContextMenu(menu)
    }
    return { tray: result, syncTheme, setMenu }
  }, catch: () => new NativeTrayFailed({ message: "Magnitude could not register its tray icon." }) }), value => Effect.sync(() => {
    nativeTheme.removeListener("updated", value.syncTheme)
    value.tray.destroy()
  })).pipe(
    Effect.map(({ setMenu }) => ({ setMenu: (menu: TrayMenu) => Effect.try({
      try: () => setMenu(menu),
      catch: () => new NativeTrayFailed({ message: "Magnitude could not update its tray menu." }),
    }) })),
  ) })
  let window: BrowserWindow | undefined
  const applyWindowZoom = (target: BrowserWindow | undefined, zoom: UiZoom) => {
    if (!target || target.isDestroyed()) return
    target.webContents.setZoomFactor(zoom)
    if (process.platform === "win32") {
      target.setTitleBarOverlay(windowsTitleBarOverlay(nativeTheme.shouldUseDarkColors, zoom))
    }
  }
  const persistUiZoom = (compute: (current: UiZoom) => UiZoom, skipIfUnchanged = false): Effect.Effect<UiZoom, HostError> =>
    preferenceWrites.withPermits(1)(Effect.gen(function* () {
      const current = yield* SubscriptionRef.get(currentZoom)
      const next = snapUiZoom(compute(current))
      if (skipIfUnchanged && next === current) return current
      yield* uiZoom.write(next).pipe(
        Effect.tapError(Effect.logError),
        Effect.mapError(error => new HostError({ message: error.message })),
      )
      yield* SubscriptionRef.set(currentZoom, next)
      yield* Effect.sync(() => applyWindowZoom(window, next))
      return next
    }))
  const windowShown = () => window !== undefined && !window.isDestroyed() && window.isVisible()
  let wantsWindow = !background
  const setMacDockVisible = (visible: boolean) => {
    if (process.platform !== "darwin") return
    if (Option.isSome(macTray)) macTray.value.setMainWindowOpen(visible)
    else app.setActivationPolicy(visible ? "regular" : "accessory")
  }
  const setMainWindowOpen = (open: boolean) => {
    wantsWindow = open
    setMacDockVisible(open)
  }
  let standaloneDialogs = 0
  const withStandaloneDialog = <A, E>(showDialog: Effect.Effect<A, E>): Effect.Effect<A, E> =>
    Effect.acquireUseRelease(
      Effect.sync(() => {
        standaloneDialogs += 1
        focusMacStandaloneDialog(() => setMacDockVisible(true))
      }),
      () => showDialog,
      () => Effect.sync(() => {
        standaloneDialogs -= 1
        if (standaloneDialogs === 0 && !wantsWindow) setMainWindowOpen(false)
      }),
    )
  /** Errors raised while the window is shown appear in the app; native dialogs only when there is no window. */
  const showNotice = (notice: HostNotice) => windowShown()
    ? hostActions.publish({ _tag: "ShowNotice", notice })
    : withStandaloneDialog(Effect.sync(() => dialog.showErrorBox(notice.title, notice.description)))
  const rendererLossEpoch = yield* SubscriptionRef.make(0)
  const noteRendererUnavailable = () => run(SubscriptionRef.update(rendererLossEpoch, epoch => epoch + 1))
  const quitFailureDecider = yield* makeQuitFailureDecider({
    canUseInApp: Effect.gen(function* () {
      if (!windowShown()) return false
      if (!(yield* hostActions.hasSubscriber)) return false
      return yield* rendererRecovery.isOperational
    }),
    armRendererUnavailable: SubscriptionRef.get(rendererLossEpoch).pipe(
      Effect.map(startEpoch =>
        Effect.raceFirst(
          hostActions.awaitNoSubscribers,
          rendererLossEpoch.changes.pipe(
            Stream.filter(epoch => epoch !== startEpoch),
            Stream.runHead,
            Effect.asVoid,
          ),
        ),
      ),
    ),
    showInApp: hostActions.publish({ _tag: "QuitFailed" }),
    raiseWindow: Effect.sync(() => {
      if (window && !window.isDestroyed()) raiseWindow(window, app, process.platform)
    }),
    showNativeDialog: withStandaloneDialog(nativeQuitFailureDecision(options => dialog.showMessageBox(options), () => uiLocale)),
  })
  let createWindow!: () => BrowserWindow
  const loadRenderer = (target: BrowserWindow | undefined = window) => {
    if (!target || target.isDestroyed()) return Effect.void
    return Effect.tryPromise(() => process.env.ELECTRON_RENDERER_URL
      ? target.loadURL(process.env.ELECTRON_RENDERER_URL)
      : target.loadURL(`${DESKTOP_APP_ORIGIN}/index.html`)).pipe(
        Effect.catchAll(error => rendererRecovery.loadFailed.pipe(Effect.zipRight(Effect.logError("Renderer load failed", error)))),
      )
  }
  const recreateWindow = () => Effect.sync(() => {
    const previous = window
    window = undefined
    if (previous && !previous.isDestroyed()) previous.destroy()
    window = createWindow()
    return window
  })
  const show = (page?: Page) => Ref.get(state).pipe(Effect.flatMap(current => current?._tag === "Stopping" || current?._tag === "Stopped" ? Effect.void : Effect.gen(function* () {
    if (page !== undefined) yield* hostActions.request(page)
    setMainWindowOpen(true)
    const target = window
    if (!target) return
    const action = yield* rendererRecovery.open
    if (action === "RecreateWindow" || target.isDestroyed()) {
      yield* Effect.logWarning("Recreating desktop window for recovery").pipe(Effect.annotateLogs({ action }))
      const fresh = yield* recreateWindow()
      yield* Effect.sync(() => raiseWindow(fresh, app, process.platform))
      yield* loadRenderer(fresh)
    } else {
      yield* Effect.sync(() => raiseWindow(target, app, process.platform))
      if (action === "Reload") {
        yield* Effect.logWarning("Reloading desktop renderer for recovery")
        yield* loadRenderer(target)
      }
    }
    // Raising the retained window must preserve the renderer's current page.
    if (page !== undefined) yield* hostActions.navigate(page)
  })))
  const tray = Context.get(yield* Layer.build(makeTrayOwnerLayer({ waitForHost: process.platform === "linux" }).pipe(Layer.provide(nativeTray))), TrayOwner)
  const refreshTray = Effect.gen(function* () {
    const current = yield* Ref.get(state)
    const presentation = yield* Ref.get(model)
    const update = yield* updates.state
    yield* tray.setMenu(buildTrayMenu({ service: current?._tag ?? "Unknown", model: presentation, updateReady: (update.transfer._tag === "Ready" || update.transfer._tag === "InstallationFailed") }, {
      open: page => run(show(page)),
      stopModel: () => run(hostActions.publish({ _tag: "StopModel" })),
      quit: () => requestQuit("Quit"),
      restartUpdate: () => run(updates.prepareInstall.pipe(
        Effect.flatMap(outcome => outcome === "Restart" ? enqueueQuit("RestartUpdate") : Effect.void),
        Effect.catchAll(() => Effect.void),
      )),
    }, uiLocale))
    if (Option.isSome(macTray) && Option.isSome(presentation.status)) macTray.value.present({ ...presentation.status.value, phase: knownNativeText(uiLocale, presentation.status.value.phase) })
  })
  yield* refreshTray
  yield* updates.changes.pipe(Stream.map(value => (value.transfer._tag === "Ready" || value.transfer._tag === "InstallationFailed")), Stream.changes,
    Stream.runForEach(() => refreshTray), Effect.forkScoped)
  if (process.platform === "linux") {
    const trayHost = Context.get(yield* Layer.build(linuxTrayHostLayer()), LinuxTrayHost)
    yield* trayHost.changes.pipe(Stream.runForEach(tray.observeHost), Effect.forkScoped)
  }
  const loginStartupObservation = Stream.repeatEffectWithSchedule(loginStartup.read.pipe(
    Effect.map(state => state._tag === "Unavailable" ? { ...state, message: isolatedProfile || !app.isPackaged ? "Launch at login isn’t available in this development or test build. Install Magnitude to enable it." : "Launch at login needs attention. Check Magnitude in your system startup settings." } : state),
    Effect.tapError(Effect.logError),
    Effect.catchAll(() => Effect.succeed({ _tag: "Unavailable" as const, message: "Couldn’t check launch at login. Check Magnitude in your system startup settings." }))), Schedule.spaced("2 seconds"))
  /** Requests from any client, relayed by ACN; replies precede restarts and quits. */
  const ownerAgent: OwnerAgent = {
    state: Stream.zipLatest(updates.changes, loginStartupObservation.pipe(Stream.changesWith((a, b) => a._tag === b._tag))).pipe(Stream.map(([update, login]) => ({
      owner: "Desktop" as const,
      capabilities: ["Updates" as const, "LaunchAtLogin" as const, "RestartService" as const, "Quit" as const],
      updates: Option.some(update),
      loginStartup: Option.some(login),
    }))),
    handle: request => {
      switch (request._tag) {
        case "CheckUpdate": return ownerResult(updateSchedule.check)
        case "DownloadUpdate": return ownerResult(updates.download)
        case "DiscardUpdate": return ownerResult(updates.discard)
        case "InstallUpdate": return updates.prepareInstall.pipe(Effect.match({
          onSuccess: outcome => ownerDone(outcome === "Restart" ? enqueueQuit("RestartUpdate") : Effect.void),
          onFailure: error => ({ reply: { _tag: "Failed" as const, message: error.message }, afterReply: Effect.void }),
        }))
        case "InstallVersion": return ownerResult(preferenceWrites.withPermits(1)(updates.installVersion(request.version)))
        case "SetAutoDownload": return ownerResult(preferenceWrites.withPermits(1)(updates.setAutoDownload(request.enabled)))
        case "SetUpdatePin": return ownerResult(preferenceWrites.withPermits(1)(updates.setPinnedVersion(request.version)))
        case "RefreshUpdateState": return ownerResult(updates.refresh)
        case "SetLoginStartup": return ownerResult(loginStartup.set(request.enabled))
        case "RestartService": return Effect.succeed(ownerDone(enqueueQuit("Relaunch")))
        case "Quit": return Effect.succeed(ownerDone(enqueueQuit("Quit")))
      }
    },
  }
  const spawnCount = yield* Ref.make(0)
  const service = yield* makeApplicationService({ owner: ownerAgent, output: "DiagnosticTail", admission: "Supervised", runtime: applicationRuntime, profile,
    takeOverPort: !profile.isolated, stateDirectory: stateDir, home: homedir(), environment: process.env,
    resolveEnvironment: Ref.getAndUpdate(spawnCount, n => n + 1).pipe(
      Effect.flatMap(attempt => attempt === 0
        ? Fiber.join(proxyReady).pipe(Effect.map(resolution => resolution.environment))
        : resolveDesktopProxy.pipe(Effect.map(resolution => resolution.environment))),
    ) }).pipe(Effect.provide([NodeSqliteDriverLayer, NodeContext.layer]))
  const snapshot = Effect.all({ service: service.state, tray: tray.state }).pipe(Effect.map(value => ({ version: 1 as const, pid: process.pid, endpoint, service: value.service, owner: { _tag: "Desktop" as const, tray: value.tray } })))
  const snapshots = Stream.zipLatest(service.changes, tray.changes).pipe(Stream.map(([service, tray]) => ({ version: 1 as const, pid: process.pid, endpoint, service, owner: { _tag: "Desktop" as const, tray } })))
  const lastLoggedStatus = yield* Ref.make<string>("")
  yield* service.changes.pipe(Stream.runForEach(current => Effect.gen(function* () {
    yield* Ref.set(state, current)
    yield* refreshTray
    const summary = current._tag === "Starting"
      ? Option.match(
          Option.flatMap(current.health, h => h.state._tag === "Starting" ? h.state.retry : Option.none()),
          { onNone: () => "", onSome: retry => `retrying:${retry.message}` },
        )
      : current._tag === "Failed" || current._tag === "CleanupFailed"
        ? `${current._tag}:${current.message}`
        : current._tag === "Ready"
          ? "Ready"
          : ""
    if (summary !== "" && (yield* Ref.getAndSet(lastLoggedStatus, summary)) !== summary) {
      if (summary === "Ready") yield* Effect.logInfo("Magnitude service is ready")
      else if (summary.startsWith("retrying:")) yield* Effect.logWarning(`Magnitude service startup retrying: ${summary.slice("retrying:".length)}`)
      else yield* Effect.logError(`Magnitude service entered ${summary}`)
    }
  })), Effect.forkScoped)
  const scope = yield* Effect.scope
  yield* service.changes.pipe(Stream.filter(current => current._tag === "Ready" || current._tag === "Failed"), Stream.take(1),
    Stream.runForEach(current => (current._tag === "Failed" ? startupFailure : Effect.void).pipe(
      Effect.zipRight(current._tag === "Ready"
        ? resumeResidentModels(endpoint, stateDir, line => Effect.logInfo(line), {
            reasons: ["Headless", "Update", "Restart"],
          }).pipe(Effect.provide(NodeContext.layer), Effect.forkIn(scope))
        : Effect.void),
      Effect.zipRight(Deferred.succeed(serviceSettled, undefined)),
    )),
    Effect.forkScoped)
  const control: ApplicationControlOptions = { snapshot, update: (action, targetVersion = Option.none()) => Effect.gen(function* () {
    let restart = false
    if (action === "check") yield* updateSchedule.check
    if (action === "download") yield* updates.download
    if (action === "discard") yield* updates.discard
    if (action === "pin") yield* preferenceWrites.withPermits(1)(updates.setPinnedVersion(Option.some(Option.getOrElse(targetVersion, () => app.getVersion()))))
    if (action === "unpin") yield* preferenceWrites.withPermits(1)(updates.setPinnedVersion(Option.none()))
    if (action === "install") {
      if (Option.isSome(targetVersion)) {
        const currentState = yield* updates.state
        if ((currentState.transfer._tag === "Ready" || currentState.transfer._tag === "InstallationFailed")
          && currentState.transfer.version === targetVersion.value) {
          yield* updates.requireReady
          restart = true
        } else {
          yield* preferenceWrites.withPermits(1)(updates.installVersion(targetVersion.value))
        }
      } else {
        const outcome = yield* updates.prepareInstall
        restart = outcome === "Restart"
      }
    }
    return {
      state: yield* updates.state,
      ...(action === "install" ? { restarting: restart } : {}),
      afterReply: restart ? enqueueQuit("RestartUpdate") : Effect.void,
    }
  }).pipe(Effect.mapError(error => new ApplicationUpdateControlFailed({ message: error.message }))), login: action => action === "read" ? loginStartup.read : loginStartup.set(action === "enable"), dispatch: intent => intent === "Quit" ? enqueueQuit("Quit") : intent === "ShowWindow" ? show() : intent === "Retry" ? service.retry : Effect.void }
  if (process.platform === "win32") {
    const name = yield* Schema.decodeUnknown(WindowsPipeName)(owner.socketPath)
    yield* serveWindowsApplicationControl(name, control).pipe(Effect.provide(nativeWindowsPrivatePipesLayer(addonPath)))
  } else yield* serveApplicationControl(owner.socketPath, control)
  const connectionError = (error: { readonly message: string }) => new HostError({ message: error.message })
  const handlers = InferenceHostRpcs.toLayer({
    Observe: () => snapshots,
    Actions: () => hostActions.subscribe,
    PresentModel: value => Ref.set(model, value).pipe(Effect.zipRight(refreshTray), Effect.as({})),
    SetUiLocale: ({ locale }) => preferenceWrites.withPermits(1)(Effect.sync(() => { uiLocale = locale; rebuildApplicationMenu() }).pipe(Effect.zipRight(refreshTray), Effect.as({}))),
    GetAppearance: () => appearance.read.pipe(Effect.tapError(() => Effect.sync(() => { nativeTheme.themeSource = "system" })),
      Effect.mapError(connectionError), Effect.tap(preference =>
      Effect.sync(() => { nativeTheme.themeSource = preference }))),
    SetAppearance: ({ preference }) => preferenceWrites.withPermits(1)(appearance.write(preference)).pipe(Effect.tapError(Effect.logError), Effect.mapError(connectionError),
      Effect.tap(() => Effect.sync(() => { nativeTheme.themeSource = preference })), Effect.as({})),
    GetUiZoom: () => uiZoom.read.pipe(
      Effect.tapError(() => SubscriptionRef.set(currentZoom, DEFAULT_UI_ZOOM).pipe(
        Effect.zipRight(Effect.sync(() => applyWindowZoom(window, DEFAULT_UI_ZOOM))),
      )),
      Effect.mapError(connectionError),
      Effect.tap(zoom => SubscriptionRef.set(currentZoom, zoom).pipe(
        Effect.zipRight(Effect.sync(() => applyWindowZoom(window, zoom))),
      )),
    ),
    SetUiZoom: ({ zoom }) => persistUiZoom(() => zoom),
    WatchUiZoom: () => currentZoom.changes.pipe(Stream.changes),
    Retry: () => service.retry.pipe(Effect.as({})),
    ResolveQuitFailure: ({ decision }) => quitFailureDecider.resolve(decision).pipe(Effect.as({})),
    ChooseOpenPath: chooseOpenPath(options => dialog.showOpenDialog(window!, options)),
    ShowNotification: showDesktopNotification({
      isSupported: () => Notification.isSupported(),
      create: options => new Notification(options),
      onClick: () => run(show("chat")),
    }),
  })
  yield* RpcServer.layer(InferenceHostRpcs).pipe(Layer.provide(handlers), Layer.provide(makeElectronRpcServerLayer(ipcMain)), Layer.build)
  const childProcessGone = (_event: Electron.Event, details: Electron.Details) => {
    if (exiting) return
    run(Effect.gen(function* () {
      yield* Effect.logError("Child process gone").pipe(Effect.annotateLogs({
        type: details.type,
        reason: details.reason,
        exitCode: details.exitCode,
      }))
      if (details.type === "GPU") yield* rendererRecovery.gpuGone
    }))
  }
  app.on("child-process-gone", childProcessGone)
  yield* Effect.addFinalizer(() => Effect.sync(() => app.removeListener("child-process-gone", childProcessGone)))
  createWindow = () => {
    const initialWindowZoom = Runtime.runSync(runtime)(SubscriptionRef.get(currentZoom))
    const value = new BrowserWindow({ ...windowChrome(process.platform, nativeTheme.shouldUseDarkColors, initialWindowZoom), width: 1120, height: 800, minWidth: 800, minHeight: 600, show: false, title: "Magnitude", icon: app.isPackaged ? join(process.resourcesPath, "application-icon.png") : join(root, "assets/brand/application-icon.png"), backgroundColor: nativeTheme.shouldUseDarkColors ? slate[925] : slate[50], webPreferences: { preload: join(here, "../preload/preload.mjs"), contextIsolation: true, nodeIntegration: false, sandbox: false, backgroundThrottling: false } })
    value.webContents.setZoomFactor(initialWindowZoom)
    const isCurrentWindow = () => window === value
    const syncWindowAppearance = () => {
      value.setBackgroundColor(nativeTheme.shouldUseDarkColors ? slate[925] : slate[50])
      if (process.platform === "win32") {
        value.setTitleBarOverlay(windowsTitleBarOverlay(nativeTheme.shouldUseDarkColors, Runtime.runSync(runtime)(SubscriptionRef.get(currentZoom))))
      }
    }
    nativeTheme.on("updated", syncWindowAppearance)
    value.once("closed", () => {
      nativeTheme.removeListener("updated", syncWindowAppearance)
      if (!exiting && isCurrentWindow()) noteRendererUnavailable()
    })
    value.on("hide", () => {
      if (!exiting && isCurrentWindow()) noteRendererUnavailable()
    })
    value.on("close", event => {
      if (exiting) return
      event.preventDefault()
      value.hide()
      setMainWindowOpen(false)
      if (isCurrentWindow()) noteRendererUnavailable()
    })
    value.on("unresponsive", () => {
      if (exiting) return
      run(Effect.gen(function* () {
        yield* Effect.logWarning("Desktop window became unresponsive")
        if (!isCurrentWindow()) return
        yield* rendererRecovery.unresponsive
        yield* SubscriptionRef.update(rendererLossEpoch, epoch => epoch + 1)
      }))
    })
    value.on("responsive", () => {
      if (exiting) return
      run(Effect.gen(function* () {
        yield* Effect.logWarning("Desktop window became responsive")
        if (!isCurrentWindow()) return
        yield* rendererRecovery.responsive
      }))
    })
    value.webContents.on("render-process-gone", (_event, details) => run(Effect.gen(function* () {
      yield* Effect.logError("Renderer process gone").pipe(Effect.annotateLogs({
        reason: details.reason,
        exitCode: details.exitCode,
      }))
      if (!isCurrentWindow()) return
      yield* SubscriptionRef.update(rendererLossEpoch, epoch => epoch + 1)
      yield* Ref.set(model, unavailableModel("Model status unavailable"))
      const current = yield* Ref.get(state)
      if (exiting || current?._tag === "Stopping" || current?._tag === "Stopped") return
      const retry = yield* rendererRecovery.crashed
      if (!retry) yield* Ref.set(model, unavailableModel("Window unavailable · Open Magnitude to retry"))
      yield* refreshTray
      if (retry) yield* loadRenderer(value)
    })))
    value.webContents.on("did-fail-load", (_event, errorCode, errorDescription, validatedURL, isMainFrame) => {
      if (!isMainFrame || errorCode === -3 || exiting) return
      run(Effect.gen(function* () {
        yield* Effect.logError("Renderer failed to load").pipe(Effect.annotateLogs({
          errorCode,
          errorDescription,
          validatedURL,
        }))
        if (!isCurrentWindow()) return
        yield* rendererRecovery.loadFailed
        yield* SubscriptionRef.update(rendererLossEpoch, epoch => epoch + 1)
        yield* Ref.set(model, unavailableModel("Window unavailable · Open Magnitude to retry"))
        yield* refreshTray
      }))
    })
    value.webContents.on("did-finish-load", () => {
      if (!isCurrentWindow() || exiting) return
      applyWindowZoom(value, Runtime.runSync(runtime)(SubscriptionRef.get(currentZoom)))
      run(rendererRecovery.responsive)
    })
    value.webContents.session.webRequest.onHeadersReceived((details, callback) => callback({ responseHeaders: {
      ...details.responseHeaders,
      "Content-Security-Policy": [`default-src 'self'; script-src 'self' 'wasm-unsafe-eval'${app.isPackaged ? "" : " 'unsafe-inline'"}; worker-src 'self' blob:; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob: https:; font-src 'self' data:; connect-src 'self' http://127.0.0.1:* ws://127.0.0.1:* http://localhost:* ws://localhost:*`],
    } }))
    value.webContents.on("will-navigate", event => event.preventDefault())
    value.webContents.on("context-menu", (_event, params) => {
      const template = buildContextMenu({
        ...params,
        hasClipboardImage: params.isEditable && !params.editFlags.canPaste
          && clipboard.availableFormats().some(format => format.startsWith("image/")),
      }, {
        replaceMisspelling: word => value.webContents.replaceMisspelling(word),
        addToDictionary: word => value.webContents.session.addWordToSpellCheckerDictionary(word),
        copyText: text => clipboard.writeText(text),
      }, uiLocale)
      if (template.length > 0) Menu.buildFromTemplate(template).popup({ window: value })
    })
    // Links open in the browser: web pages (a model source, a page a chat links to, a server on localhost) and
    // email addresses. Any other scheme could start another program, so it is not opened.
    value.webContents.setWindowOpenHandler(({ url }) => {
      if (/^(https?:\/\/|mailto:)/i.test(url)) run(Effect.tryPromise(() => shell.openExternal(url)).pipe(
        // Only the origin (the scheme for mailto, which has none): the rest of a link can carry tokens or an email address.
        Effect.tapError(error => {
          const link = URL.parse(url)
          return Effect.logWarning("Could not open link", String(error.cause)).pipe(
            Effect.annotateLogs({ origin: link?.origin === "null" ? link.protocol : link?.origin }))
        }),
        Effect.catchAll(() => showNotice({ title: nativeText(uiLocale, "Could not open the link"), description: nativeText(uiLocale, "Open your browser and try the link again.") })),
      ))
      return { action: "deny" }
    })
    value.webContents.on("console-message", event => {
      if (event.level === "warning") {
        run(Effect.logWarning("Renderer console warning").pipe(Effect.annotateLogs({
          message: event.message,
          sourceId: event.sourceId,
          lineNumber: event.lineNumber,
        })))
      } else if (event.level === "error") {
        run(Effect.logError("Renderer console error").pipe(Effect.annotateLogs({
          message: event.message,
          sourceId: event.sourceId,
          lineNumber: event.lineNumber,
        })))
      }
    })
    value.webContents.on("preload-error", (_event, preloadPath, error) => {
      run(Effect.logError("Renderer preload error", error).pipe(Effect.annotateLogs({ preloadPath })))
    })
    return value
  }
  window = createWindow()
  yield* Effect.addFinalizer(() => Effect.sync(() => {
    if (window && !window.isDestroyed()) window.destroy()
    window = undefined
  }))
  const cliLink = process.platform === "darwin" && app.isPackaged && !isolatedProfile && app.isInApplicationsFolder()
    ? yield* Fiber.join(harnessEnvironment).pipe(
      Effect.flatMap(environment => makeMacCliRegistration({ home: homedir(), resourcesDirectory: process.resourcesPath, environment })),
      Effect.provide(NodeContext.layer),
      Effect.forkScoped,
    ) : undefined
  const cliResult = <A, E>(operation: Effect.Effect<A, E>) => operation.pipe(
    Effect.tapError(Effect.logError),
    Effect.catchAll(() => showNotice({ title: nativeText(uiLocale, "Couldn’t install the command-line tool"), description: nativeText(uiLocale, "Magnitude couldn’t register its terminal command. Check that your application is installed in a writable location.") })),
  )
  rebuildApplicationMenu = () => Menu.setApplicationMenu(Menu.buildFromTemplate(buildApplicationMenu(process.platform, {
    open: page => run(show(page)), quit: () => requestQuit("Quit"),
    zoom: {
      in: () => run(persistUiZoom(z => stepUiZoom(z, "in"), true).pipe(Effect.ignore)),
      out: () => run(persistUiZoom(z => stepUiZoom(z, "out"), true).pipe(Effect.ignore)),
      reset: () => run(persistUiZoom(() => DEFAULT_UI_ZOOM).pipe(Effect.ignore)),
    },
    ...(cliLink ? { commandLine: {
      install: () => run(cliResult(Fiber.join(cliLink).pipe(Effect.flatMap(link => link.install)))),
      remove: () => run(cliResult(Fiber.join(cliLink).pipe(Effect.flatMap(link => link.remove)))),
    } } : {}),
  }, uiLocale)))
  rebuildApplicationMenu()
  yield* loadRenderer()
  // Initial activation belongs to launch intent. Subsequent Dock activation is an explicit Open.
  const activate = () => run(show())
  app.on("activate", activate)
  yield* Effect.addFinalizer(() => Effect.sync(() => app.removeListener("activate", activate)))
  if (wantsWindow) yield* show()
  if (cliLink && wantsWindow && !startupUpdateDeferred) yield* Fiber.join(cliLink).pipe(
    Effect.flatMap(link => link.install),
    Effect.catchAll(error => Effect.logWarning("Could not install the magnitude command", error.message)),
    Effect.forkScoped,
  )
  const intent = yield* waitForDesktopQuit(quit, {
    beforeShutdown: intent => Effect.gen(function* () {
      reopenAfterUpdate = BrowserWindow.getAllWindows().some(window => window.isVisible())
      if (!systemShutdownRequested && intent !== "Terminate" && (yield* service.state)._tag === "Ready") {
        const reason = intent === "Quit" ? "Desktop" : intent === "RestartUpdate" ? "Update" : "Restart"
        yield* recordResidentModelsBestEffort(endpoint, stateDir, reason).pipe(Effect.provide(NodeContext.layer))
      }
    }),
    shutdown: service.shutdown,
    closeUpdates: updates.close,
    isSystemShutdown: () => systemShutdownRequested,
    decide: quitFailureDecider.decide,
    onRepeatQuit: quitFailureDecider.onRepeatQuit,
    forceQuit: () => { exiting = true; app.exit(1) },
  })
  if (systemShutdownRequested || intent === "Quit" || intent === "Terminate") return "Quit" as const
  if (intent === "RestartUpdate" && process.platform === "darwin") return "InstallMacUpdate" as const
  if (intent === "Relaunch" || !restartPreparedUpdate) return "Relaunch" as const
  const installation = yield* restartPreparedUpdate({ continuation: { _tag: "Desktop", showWindow: reopenAfterUpdate }, allowAuthorizationPrompt: true }).pipe(Effect.either)
  if (installation._tag === "Left") yield* Effect.logError(installation.left.message)
  return installation._tag === "Right" && installation.right === "Started" ? "RestartUpdate" as const : "Relaunch" as const
})).pipe(Effect.provide(nativeHostLayer(addonPath)), Effect.provideService(ProcessGroupController, ProcessGroupControllerLive))
if (installPreparedUpdateOnly) {
  app.dock?.hide()
  const install = Effect.scoped(Effect.gen(function* () {
    const stateDirectory = yield* applicationStateDirectory({ platform: process.platform, dataDirectory: dataDir, override: Option.fromNullable(stateOverride) })
    yield* acquireApplicationMaintenance(stateDirectory)
    yield* acquireUpdateInstallationLease(stateDirectory)
    const architecture = yield* Schema.decodeUnknown(Schema.Literal("arm64", "x64"))(process.arch)
    return yield* startMacForegroundInstallation({ resources: process.resourcesPath, stateDirectory, dataDirectory: dataDir,
      version: app.getVersion(), architecture, operation: "Install", continuation: { _tag: "None" } })
  })).pipe(Effect.provide([NodeContext.layer, nativeHostLayer(addonPath)]))
  void Effect.runPromiseExit(install).then(result => {
    if (Exit.isFailure(result)) console.error(Cause.pretty(result.cause))
    app.exit(Exit.isFailure(result) ? 1 : 0)
  })
} else {
Effect.runPromiseExit(program.pipe(
  Effect.tapErrorCause(cause => Effect.logFatal("Magnitude stopped unexpectedly", cause)),
  Effect.provide(desktopLogLayer(dataDir)),
)).then(Exit.match({
  onSuccess: intent => {
    exiting = true
    if (intent === "Relaunch") {
      // The renderer dev server dies with this process; its supervising script performs the relaunch.
      if (rendererServedByDevServer(process.env)) { app.exit(developmentRelaunchExitCode({ showWindow: reopenAfterUpdate })); return }
      // `args` replaces the argument list, so keep the original ones (the app directory in development).
      const args = [...process.argv.slice(1).filter(argument => argument !== "--background"), ...(reopenAfterUpdate ? [] : ["--background"])]
      // The packaged Linux app must start through its launcher, which passes the installation admission it adopts,
      // and without Electron's relauncher, whose no-new-privileges flag leaves Chromium without a sandbox.
      if (process.platform === "linux" && app.isPackaged) relaunchLinuxPackage(LINUX_DESKTOP_EXECUTABLE_PATH, args)
      else app.relaunch({ args })
    }
    if (intent === "InstallMacUpdate") {
      const install = Effect.scoped(Effect.gen(function* () {
        const stateDirectory = yield* applicationStateDirectory({ platform: process.platform, dataDirectory: dataDir, override: Option.fromNullable(stateOverride) })
        yield* acquireApplicationMaintenance(stateDirectory)
        yield* acquireUpdateInstallationLease(stateDirectory)
        const architecture = yield* Schema.decodeUnknown(Schema.Literal("arm64", "x64"))(process.arch)
        return yield* startMacForegroundInstallation({ resources: process.resourcesPath, stateDirectory, dataDirectory: dataDir,
          version: app.getVersion(), architecture, operation: macUpdateOperation, continuation: { _tag: "Desktop", showWindow: reopenAfterUpdate } })
      })).pipe(Effect.provide([NodeContext.layer, nativeHostLayer(addonPath)]))
      void Effect.runPromiseExit(install).then(result => {
        if (Exit.isFailure(result)) {
          console.error(Cause.pretty(result.cause))
          if (reopenAfterUpdate) showFatalErrorBox("Magnitude could not install the update", "The update remains pending. Open Magnitude and try again.")
        }
        app.quit()
      })
      return
    }
    app.quit()
  },
  onFailure: cause => {
    const message = Cause.pretty(cause)
    console.error(message)
    if (!canPresentErrors) { exiting = true; app.exit(1); return }
    const detail = startupFailureDetail(cause, process.platform === "darwin" && app.isPackaged && runsFromDiskImage(app.getPath("exe")))
    void app.whenReady().then(() => {
      if (!launchedInBackground() && !systemShutdownRequested) showFatalErrorBox("Magnitude couldn’t continue", detail)
      exiting = true
      app.exit(1)
    })
  },
}))
}
