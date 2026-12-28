export * from "./index"
export { makeMacCliRegistration } from "./mac-cli-registration"
export { installStandaloneCliPath, STANDALONE_CLI_DIRECTORY } from "./standalone-cli-path"
export { adoptLinuxInstallationLease, acquireLinuxInstallationLease, linuxInstallationLockHeldByOthers } from "./linux-installation-lease"
export { WindowsInstallerVerifier, nativeWindowsInstallerVerifier } from "./windows-update-signature"
export { MacBundleVerifier, MacBundleVerificationFailed, MacBundleExpectation, nativeMacBundleVerifier } from "./mac-update-validation"
export { PrivateFilePermissions, unixPrivateFilePermissions, windowsPrivateFilePermissions } from "./private-files"
export * from "./owned-service"
export * from "./owned-child"
export * from "./application-control"
export { serveWindowsApplicationControl } from "./windows-control"
export * from "./application-owner"
export { runHeadlessApplication, HeadlessApplicationFailed, type HeadlessStop } from "./headless-application"
export { readLinuxInstallationKind, isDockerInstallation } from "./installation-kind"
export { holdContainerData, ContainerDataInUse, ContainerDataLockUnsafe } from "./container-data-lock"

export * from "./application-client"
export * from "./application-host"
export { observeMacApplicationInstallation, MacApplicationInstallation, NativeMacApplicationInstallation, MacInstallationObservationFailed } from "./mac-update-installation"
export * from "./application-state-directory"

export * from "./login-startup"
export { LinuxTrayHost, linuxTrayHostLayer, type TrayHostState } from "./tray-host"

export { makeWindowsOwnedChildSpawner } from "./windows-owned-child"
export { requireServicePort, takeOverServicePort, portServedByOtherMagnitude, servicePortBound, servicePortLingering } from "./service-port"
export * from "./serving-turn"
export { installLinuxApplicationUpdate, guardLinuxInstallerParent, parseLinuxUpdateInstallation } from "./linux-update-maintenance"
export { LinuxPackageUpdate, linuxPackageUpdateExitCode, linuxUpdateFailureReason } from "./linux-update-package"
export { relaunchLinuxAfterUpdate, LinuxUpdateHandoffRequest, startLinuxUpdateHandoff, completeLinuxUpdateHandoff } from "./linux-update-handoff"
export {
  relaunchWindowsAfterUpdate,
  WindowsUpdateHandoffRequest,
  startWindowsUpdateHandoff,
  completeWindowsUpdateHandoff,
  appendWindowsUpdateLog,
  readLastWindowsInstallerDetail,
  WINDOWS_INSTALLER_EXIT_ACCESS_DENIED,
  WINDOWS_INSTALLER_EXIT_INVALID_INSTALLATION,
  WINDOWS_INSTALLER_EXIT_FILES_IN_USE,
  WINDOWS_INSTALLER_EXIT_UNSUPPORTED_ARCH,
  WINDOWS_INSTALLER_EXIT_PATH_CONFLICT,
  WINDOWS_INSTALLER_EXIT_DISK_FULL,
  windowsInstallerFailureMessage,
} from "./windows-update-handoff"
export { WindowsProcessObserver, nativeWindowsProcessObserverLayer } from "./windows-process-observer"
export { PreparedUpdate, UpdateInstallation, UnattendedHold, PreparedUpdateStore, PreparedUpdateFailed, makePreparedUpdateStore, recordPreparedUpdateFailure } from "./prepared-update"
export { acquireUpdateInstallationLease, isUpdateInstallationActive } from "./update-installation-lease"
export { UpdatePreferences, UpdatePreferencesFailed, makeUpdatePreferences } from "./update-preferences"


export { previousInstallationUpgrade } from "./previous-installation-live"

export { AppearancePreferences, AppearancePreferencesFailed, makeAppearancePreferences } from "./appearance-preferences"
export { UiZoomPreferences, UiZoomPreferencesFailed, makeUiZoomPreferences } from "./ui-zoom-preferences"

export { recoverWindowsUpdateDirectory, WindowsUpdateDirectoryFailed } from "./windows-update-directory"
export {
  DEFAULT_WINDOWS_FS_RETRY_DELAYS,
  fsErrorCode,
  isWindowsFsLockError,
  retryWindowsFsEffect,
  type WindowsFsOperation,
} from "./windows-fs"

export { ApplicationRuntime, InstallationLayout, standaloneInstallationRoot, ApplicationProfile, ApplicationRuntimeUnavailable, resolveInstalledApplicationRuntime, resolveApplicationProfile, applicationNativeHostPath, applicationServiceCommand, makeApplicationService } from "./application-bootstrap"
export {
  PROXY_ENV_KEYS,
  LOOPBACK_NO_PROXY_ENTRIES,
  envValuesCaseInsensitive,
  firstNonEmptyCaseInsensitive,
  hasProxyEnvironment,
  normalizeNoProxyEntry,
  mergeNoProxy,
  ensureLoopbackNoProxy,
  mergeProxyEnvironment,
  formatProxyUrl,
  redactProxyUrl,
  extractProxyCredentials,
  selectProxyForUrl,
  macOpenProxyEnvArguments,
  parseScutilProxy,
  decodeSecurityBlob,
  parseSecurityInternetPassword,
  parseWindowsProxyServer,
  parseWinHttpPacProxyList,
  parseWindowsProxyBypass,
  parseWindowsSystemProxy,
  resolveServiceProxyEnvironment,
  type ProcessEnvironment,
  type ProxyResolutionSource,
  type ProxyEnvironmentResolution,
  type MacSystemProxyEndpoint,
  type MacSystemProxyConfig,
  type WindowsSystemProxySnapshot,
  type WindowsSystemProxyConfig,
  type WindowsSystemProxyResolver,
  type KeychainInternetPassword,
  type ProxyCredentialEntry,
  type ProxyCommandOutput,
  type ProxyCommandRunner,
} from "./proxy-environment"
export { makeUnixProcessContinuation, ForegroundContinuationFailed } from "./unix-continuation"

export {
  acquireMacApplicationInstallationLease,
  nativeMacUpdateAdmission,
  MacUpdateAdmissionFailed,
  MacUpdateInstallationBusy,
  macReadOnlyUpdateMessage,
  macReadOnlyLogMessage,
  type MacInstallationLeaseStatus,
  type MacInstallationReadOnlyReason,
} from "./mac-update-lease"
export type { OwnerAgent } from "./owned-service"
export { ownerDone, ownerResult, ownerUnsupported } from "./owner-agent"
export * from "./legacy-server"
export { TerminalCommand, TerminalCommandFailed, nodeTerminalCommand } from "./terminal-command"
export * from "./standalone-absorption"
export {
  ResumptionReasonSchema,
  recordResidentModels,
  recordResidentModelsBestEffort,
  resumeResidentModels,
  type ResumptionReason,
  type RecordResidentModelsOptions,
  type ResumeResidentModelsOptions,
} from "./model-resumption"
