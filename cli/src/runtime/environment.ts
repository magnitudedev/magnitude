import { Option } from "effect"
import { CLI_VERSION } from "../version"

const isDevelopmentVersion = (version: string): boolean => version.includes("+dev.") || version === "0.0.0"

export const isDevelopmentBuild = (): boolean =>
  /\.tsx?$/.test(import.meta.url)
  || (process.argv[1]?.endsWith(".tsx") ?? false)
  || isDevelopmentVersion(CLI_VERSION)

/**
 * The package manager that owns this installation's files, when a packager built it to be
 * managed by one. A packager bakes it in with
 * `--define 'process.env.MAGNITUDE_UPDATES_MANAGED_BY="Homebrew"'`, so launching Magnitude
 * outside the package manager cannot re-enable self-updates.
 */
export const updatesManagedBy = (): Option.Option<string> =>
  Option.fromNullable(process.env.MAGNITUDE_UPDATES_MANAGED_BY).pipe(
    Option.map(manager => manager.trim()),
    Option.filter(manager => manager.length > 0),
  )

/** What an installation whose files a package manager owns says instead of updating itself. */
export const managedUpdatesMessage = (manager: string): string =>
  `This Magnitude installation is managed by ${manager}: update it with ${manager}.`
