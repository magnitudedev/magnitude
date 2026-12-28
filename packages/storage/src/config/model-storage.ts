import * as FileSystem from '@effect/platform/FileSystem'
import { Effect, Option } from 'effect'
import { isAbsolute, join, normalize, posix, win32 } from 'node:path'

/** Where downloaded models live when `modelsDirectory` is not configured. */
export const defaultModelStoreRoot = (dataDir: string): string => join(dataDir, 'models')

export type ModelStoreSource = 'Default' | 'Configured'

export interface ModelStoreSelection {
  readonly path: string
  readonly source: ModelStoreSource
  readonly warning: Option.Option<string>
}

export interface ModelStoreLocation extends ModelStoreSelection {
  readonly root: string
}

const stripTrailingSeparators = (value: string, root: string, sep: string): string => {
  let result = value
  while (result.length > root.length && (result.endsWith(sep) || result.endsWith('/'))) {
    result = result.slice(0, -1)
  }
  return result
}

const stripWindowsExtendedPrefix = (value: string): string =>
  value.startsWith('\\\\?\\') ? value.slice(4) : value

/**
 * Whether `candidate` is equal to or nested inside `directory`.
 * Uses Windows case-insensitive path semantics on win32 and POSIX semantics elsewhere.
 */
export const isPathInsideDirectory = (
  candidate: string,
  directory: string,
  platform: NodeJS.Platform = process.platform,
): boolean => {
  const pathOps = platform === 'win32' ? win32 : posix
  const rawCandidate = platform === 'win32' ? stripWindowsExtendedPrefix(candidate.trim()) : candidate.trim()
  const rawDirectory = platform === 'win32' ? stripWindowsExtendedPrefix(directory.trim()) : directory.trim()
  if (rawCandidate.length === 0 || rawDirectory.length === 0) return false
  if (!pathOps.isAbsolute(rawCandidate) || !pathOps.isAbsolute(rawDirectory)) return false
  const normCandidate = pathOps.normalize(rawCandidate)
  const normDirectory = pathOps.normalize(rawDirectory)
  const candRoot = pathOps.parse(normCandidate).root
  const dirRoot = pathOps.parse(normDirectory).root
  const cleanCandidate = stripTrailingSeparators(normCandidate, candRoot, pathOps.sep)
  const cleanDirectory = stripTrailingSeparators(normDirectory, dirRoot, pathOps.sep)
  const left = platform === 'win32' ? cleanCandidate.toLowerCase() : cleanCandidate
  const right = platform === 'win32' ? cleanDirectory.toLowerCase() : cleanDirectory
  if (left === right) return true
  const prefix = right.endsWith(pathOps.sep) ? right : `${right}${pathOps.sep}`
  return left.startsWith(prefix)
}

/**
 * Infers the managed Magnitude application installation directory from an installed executable path
 * (Desktop app on Windows/macOS/Linux, or standalone CLI root). Returns `None` in development builds.
 */
export const resolveInstallationDirectory = (
  executablePath: string = process.execPath,
  platform: NodeJS.Platform = process.platform,
): Option.Option<string> => {
  const pathOps = platform === 'win32' ? win32 : posix
  const trimmed = platform === 'win32' ? stripWindowsExtendedPrefix(executablePath.trim()) : executablePath.trim()
  if (trimmed.length === 0 || !pathOps.isAbsolute(trimmed)) return Option.none()
  const normalized = pathOps.normalize(trimmed)
  const dir = pathOps.dirname(normalized)
  const base = pathOps.basename(normalized)
  const lowerBase = base.toLowerCase()

  if (platform === 'darwin') {
    const marker = '.app/'
    const idx = normalized.indexOf(marker)
    if (idx > 0) return Option.some(normalized.slice(0, idx + 4))
    return Option.none()
  }

  if (platform === 'win32') {
    if (lowerBase === 'magnitude.exe') {
      const parentName = pathOps.basename(dir).toLowerCase()
      if (parentName === 'resources') return Option.some(pathOps.dirname(dir))
      return Option.some(dir)
    }
    if (lowerBase === 'magnitude-service.exe') {
      const parentName = pathOps.basename(dir).toLowerCase()
      if (parentName === 'resources') return Option.some(pathOps.dirname(dir))
      const grandParent = pathOps.dirname(dir)
      if (pathOps.basename(grandParent).toLowerCase() === 'cli') return Option.some(grandParent)
    }
    return Option.none()
  }

  // Linux desktop or standalone CLI
  if (base === 'magnitude-service' || base === 'magnitude') {
    if (pathOps.basename(dir) === 'resources') return Option.some(pathOps.dirname(dir))
    const grandParent = pathOps.dirname(dir)
    if (pathOps.basename(grandParent) === 'cli') return Option.some(grandParent)
  }
  return Option.none()
}

/** Suggests a sibling folder outside `installationDirectory` when a user picks a path inside it. */
export const suggestSafeModelStorePath = (
  installationDirectory: string,
  platform: NodeJS.Platform = process.platform,
): string => {
  const pathOps = platform === 'win32' ? win32 : posix
  const normalized = pathOps.normalize(installationDirectory)
  const parent = pathOps.dirname(normalized)
  return pathOps.join(parent, 'MagnitudeModels')
}

export const modelStoreInsideInstallationMessage = (
  installationDirectory: string,
  platform: NodeJS.Platform = process.platform,
): string =>
  `Model storage cannot be inside the Magnitude installation folder (${installationDirectory}) because application updates replace that folder. Choose a separate folder instead (for example, ${suggestSafeModelStorePath(installationDirectory, platform)}).`

export const modelStoreInsideInstallationWarning = (
  storePath: string,
  installationDirectory: string,
  platform: NodeJS.Platform = process.platform,
): Option.Option<string> =>
  isPathInsideDirectory(storePath, installationDirectory, platform)
    ? Option.some(
        `Your model storage folder (${storePath}) is inside the Magnitude installation folder (${installationDirectory}), which blocks application updates. Move your models to a separate folder (for example, ${suggestSafeModelStorePath(installationDirectory, platform)}) and update this setting.`,
      )
    : Option.none()

/**
 * Pure selection of the store path. A configured value must be absolute; anything else falls
 * back to the default with a warning so a bad edit never prevents the service from starting.
 */
export const selectModelStorePath = (
  dataDir: string,
  configured: Option.Option<string>,
): ModelStoreSelection => {
  const fallback = defaultModelStoreRoot(dataDir)
  if (Option.isNone(configured)) return { path: fallback, source: 'Default', warning: Option.none() }
  const value = configured.value.trim()
  if (value.length === 0 || !isAbsolute(value)) {
    return {
      path: fallback,
      source: 'Default',
      warning: Option.some(`Ignoring modelsDirectory "${configured.value}": it must be an absolute path. Using ${fallback}.`),
    }
  }
  return { path: normalize(value), source: 'Configured', warning: Option.none() }
}

/**
 * Resolves the selected path to what the engine should open. The engine refuses a store root
 * that is itself a symbolic link, so the link is followed here once, at startup. A path that
 * does not exist yet is kept as-is; the engine creates it. A path that exists but is not a
 * directory falls back to the default.
 */
export const resolveModelStoreLocation = (
  dataDir: string,
  configured: Option.Option<string>,
): Effect.Effect<ModelStoreLocation, never, FileSystem.FileSystem> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    const realDirectory = (path: string) =>
      fs.realPath(path).pipe(
        Effect.flatMap(real => fs.stat(real).pipe(Effect.map(info => (info.type === 'Directory' ? Option.some(real) : Option.none())))),
        Effect.catchTag('SystemError', error => (error.reason === 'NotFound' ? Effect.succeed(Option.some(path)) : Effect.fail(error))),
        Effect.catchAll(() => Effect.succeed(Option.some(path))),
      )
    const selection = selectModelStorePath(dataDir, configured)
    const resolved = yield* realDirectory(selection.path)
    if (Option.isSome(resolved)) return { ...selection, root: resolved.value }
    const fallback = defaultModelStoreRoot(dataDir)
    const fallbackRoot = yield* realDirectory(fallback)
    return {
      path: fallback,
      source: 'Default',
      warning: Option.some(`Ignoring modelsDirectory "${selection.path}": it exists but is not a directory. Using ${fallback}.`),
      root: Option.getOrElse(fallbackRoot, () => fallback),
    }
  })

/** Whether this process can create the folder and write files in it, which the engine needs at startup. */
export const canWriteModelStore = (path: string): Effect.Effect<boolean, never, FileSystem.FileSystem> =>
  Effect.gen(function* () {
    const fs = yield* FileSystem.FileSystem
    yield* fs.makeDirectory(path, { recursive: true })
    const probe = join(path, `.magnitude-write-check-${process.pid}`)
    yield* fs.writeFileString(probe, '')
    yield* fs.remove(probe)
  }).pipe(Effect.as(true), Effect.orElseSucceed(() => false))

/**
 * The location the engine is started with. A configured folder this process cannot write to
 * falls back to the default with a warning, so a bad choice never stops the service from starting.
 * An already-configured folder inside the installation directory stays usable so existing models
 * do not vanish, while surfacing an actionable warning to move it before the next update.
 */
export const resolveUsableModelStoreLocation = (
  dataDir: string,
  configured: Option.Option<string>,
  installationDirectory: Option.Option<string> = resolveInstallationDirectory(),
  platform: NodeJS.Platform = process.platform,
): Effect.Effect<ModelStoreLocation, never, FileSystem.FileSystem> =>
  Effect.gen(function* () {
    const location = yield* resolveModelStoreLocation(dataDir, configured)
    if (location.source === 'Default') return location
    if (!(yield* canWriteModelStore(location.root))) {
      const fallback = yield* resolveModelStoreLocation(dataDir, Option.none())
      return {
        ...fallback,
        warning: Option.some(`Ignoring modelsDirectory "${location.path}": Magnitude can't write to it. Using ${fallback.path}.`),
      }
    }
    if (Option.isSome(installationDirectory)) {
      const installWarning = Option.orElse(
        modelStoreInsideInstallationWarning(location.path, installationDirectory.value, platform),
        () => modelStoreInsideInstallationWarning(location.root, installationDirectory.value, platform),
      )
      if (Option.isSome(installWarning)) {
        return { ...location, warning: installWarning }
      }
    }
    return location
  })
