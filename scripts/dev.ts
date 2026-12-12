import { dirname, resolve } from "node:path"
import { fileURLToPath } from "node:url"
import { buildLocalInference } from "../inference/scripts/build-local"

const PROJECT_ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..")
const cliArguments = process.argv.slice(2)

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

const versionExit = await run([
  "bun",
  "run",
  "dev:version",
])
if (versionExit !== 0) process.exit(versionExit)

if (cliArguments.length === 1 && cliArguments[0] === "serve") {
  const nativeExit = await run(["bun", "packages/daemon-management/scripts/build-native.ts"])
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
  ["bun", "run", "cli/src/index.ts", ...cliArguments],
  {
    ...process.env,
    MAGNITUDE_ICN_PATH: icnPath,
  },
)
process.exit(clientExit)
