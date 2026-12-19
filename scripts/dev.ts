import { existsSync, readdirSync, statSync } from "node:fs"
import { dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { buildLocalInference } from "../inference/scripts/build-local"

const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..")

const run = async (
  command: string[],
  env: Record<string, string | undefined> = process.env,
): Promise<number> => {
  const child = Bun.spawn(command, {
    cwd: PROJECT_ROOT,
    env,
    stdin: "inherit",
    stdout: "inherit",
    stderr: "inherit",
  })
  const interrupt = () => child.kill("SIGINT")
  const terminate = () => child.kill("SIGTERM")
  process.once("SIGINT", interrupt)
  process.once("SIGTERM", terminate)
  try {
    return await child.exited
  } finally {
    process.off("SIGINT", interrupt)
    process.off("SIGTERM", terminate)
  }
}

/** Outputs built by `packages/daemon-management/scripts/build-native.ts` for the current host. */
export const nativeHostArtifacts = (
  projectRoot: string,
  platform: NodeJS.Platform = process.platform,
  arch: string = process.arch,
): readonly string[] => {
  const directory = resolve(projectRoot, "packages/daemon-management/dist/native", `${platform}-${arch}`)
  const names = platform === "win32"
    ? ["desktop-host.node", "magnitude-launcher.exe"]
    : platform === "darwin"
      ? ["desktop-host.node", "magnitude-command", "magnitude-extract"]
      : ["desktop-host.node", "magnitude-command"]
  return names.map((name) => resolve(directory, name))
}

const newestMtimeMs = (path: string): number => {
  if (!existsSync(path)) return 0
  const info = statSync(path)
  if (!info.isDirectory()) return info.mtimeMs
  let newest = 0
  for (const entry of readdirSync(path, { withFileTypes: true })) {
    const child = newestMtimeMs(resolve(path, entry.name))
    if (child > newest) newest = child
  }
  return newest
}

/** Whether the local daemon-management native host is missing or older than its C sources or build script. */
export const nativeHostNeedsBuild = (
  projectRoot: string,
  platform: NodeJS.Platform = process.platform,
  arch: string = process.arch,
): boolean => {
  const outputs = nativeHostArtifacts(projectRoot, platform, arch)
  let oldestOutput = Number.POSITIVE_INFINITY
  for (const output of outputs) {
    if (!existsSync(output)) return true
    const mtime = statSync(output).mtimeMs
    if (mtime < oldestOutput) oldestOutput = mtime
  }
  const latestSource = Math.max(
    newestMtimeMs(resolve(projectRoot, "packages/daemon-management/native")),
    newestMtimeMs(resolve(projectRoot, "packages/daemon-management/scripts/build-native.ts")),
  )
  return latestSource > oldestOutput
}

const main = async () => {
  const versionExit = await run([
    "bun",
    "run",
    "dev:version",
  ])
  if (versionExit !== 0) process.exit(versionExit)

  if (nativeHostNeedsBuild(PROJECT_ROOT)) {
    const nativeExit = await run([
      "bun",
      resolve(PROJECT_ROOT, "packages/daemon-management/scripts/build-native.ts"),
    ])
    if (nativeExit !== 0) process.exit(nativeExit)
  }

  const explicit = process.env.MAGNITUDE_ICN_PATH?.trim()
  let icnPath: string
  if (explicit) {
    icnPath = resolve(explicit)
    console.log(`[dev] Using ICN: ${icnPath}`)
  } else {
    const built = await buildLocalInference()
    icnPath = built.installationPath
    console.log(`[dev] Using ICN: ${icnPath}`)
  }

  const clientExit = await run(
    ["bun", "run", "cli/src/index.ts", ...process.argv.slice(2)],
    {
      ...process.env,
      MAGNITUDE_ICN_PATH: icnPath,
    },
  )
  process.exit(clientExit)
}

if (import.meta.main) {
  await main()
}
