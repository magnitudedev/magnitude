import { win32 } from "node:path"

/** Windows' loader needs extended paths even when the filesystem accepted the installation. */
export const installationNativePath = (path: string, platform: NodeJS.Platform = process.platform): string =>
  platform === "win32" ? win32.toNamespacedPath(path) : path

const windowsPathEntries = (
  environment: Readonly<Record<string, string | undefined>>,
): { readonly keys: readonly string[]; readonly value: string | undefined } => {
  const keys: string[] = []
  let value: string | undefined
  for (const [key, entry] of Object.entries(environment)) {
    if (key.toLowerCase() === "path") {
      keys.push(key)
      if (entry !== undefined) value = entry
    }
  }
  return {
    keys: keys.length > 0 ? keys : ["PATH"],
    value,
  }
}

export const installationLoaderEnvironment = (
  runtime: string,
  platform: NodeJS.Platform = process.platform,
  inherited: Readonly<Record<string, string | undefined>> = process.env,
): Readonly<Record<string, string>> => {
  if (platform === "win32") {
    const nativeRuntime = installationNativePath(runtime, platform)
    const { keys, value } = windowsPathEntries(inherited)
    const updated = value ? `${nativeRuntime};${value}` : nativeRuntime
    // Reuse the inherited Path key casing(s) so `{ ...process.env, ...override }` does not emit
    // a second `PATH` key behind Windows' existing `Path` entry.
    return Object.fromEntries(keys.map((key) => [key, updated]))
  }
  return platform === "darwin"
    ? { DYLD_LIBRARY_PATH: "" }
    : { LD_LIBRARY_PATH: "" }
}
