import * as Command from "@effect/platform/Command"
import { Effect, Schema } from "effect"
import { accessSync, constants, lstatSync, statSync } from "node:fs"
import { delimiter, extname, resolve } from "node:path"
import { envVar } from "./shell-env"

export class HarnessCommandUnsupported extends Schema.TaggedError<HarnessCommandUnsupported>()("HarnessCommandUnsupported", {
  message: Schema.String,
}) {}

const DEFAULT_PATHEXT = ".COM;.EXE;.BAT;.CMD"
// Windows MSIX App Execution Aliases (IO_REPARSE_TAG_APPEXECLINK under WindowsApps) reject
// target-following stat/access with ERROR_CANT_ACCESS_FILE (mapped to EACCES/EINVAL/etc.),
// while lstatSync inspects the alias entry itself.
const WINDOWS_REPARSE_STAT_ERRORS = new Set(["EACCES", "EPERM", "EINVAL", "ENOSYS", "UNKNOWN"])

export interface ExecutableFs {
  readonly accessSync: (path: string, mode?: number) => void
  readonly statSync: (path: string) => { isFile(): boolean }
  readonly lstatSync: (path: string) => { isFile(): boolean; isSymbolicLink(): boolean }
}

const defaultFs: ExecutableFs = { accessSync, statSync, lstatSync }

/**
 * Whether `candidate` is an existing file runnable on `platform` without invoking it.
 */
export const isExecutableFile = (
  candidate: string,
  platform: NodeJS.Platform = process.platform,
  io: ExecutableFs = defaultFs,
): boolean => {
  try {
    io.accessSync(candidate, platform === "win32" ? constants.F_OK : constants.X_OK)
    return io.statSync(candidate).isFile()
  } catch (error) {
    const code = (error as NodeJS.ErrnoException | undefined)?.code
    if (platform === "win32" && code !== undefined && WINDOWS_REPARSE_STAT_ERRORS.has(code)) {
      try {
        const entry = io.lstatSync(candidate)
        return entry.isFile() || entry.isSymbolicLink()
      } catch {
        return false
      }
    }
    return false
  }
}

/**
 * Resolve an installed executable without invoking a shell or starting the harness.
 * Windows only launches files with a PATHEXT extension, so an extensionless sibling
 * such as npm's POSIX shim is never a Windows installation.
 */
export const findExecutable = (
  name: string,
  searchPath: string,
  platform: NodeJS.Platform = process.platform,
  pathext: string | undefined = envVar(process.env, "PATHEXT", platform),
): string | undefined => {
  const windows = platform === "win32"
  const suffixes = windows
    ? [...(extname(name) === "" ? [] : [""]), ...(pathext ?? DEFAULT_PATHEXT).split(";").filter(Boolean)]
    : [""]
  for (const directory of searchPath.split(windows ? ";" : delimiter).filter(Boolean)) {
    for (const suffix of suffixes) {
      const candidate = resolve(directory, `${name}${suffix}`)
      if (isExecutableFile(candidate, platform)) return candidate
    }
  }
  return undefined
}

const isWindowsBatch = (executable: string) => /\.(?:cmd|bat)$/i.test(executable)

/**
 * Build the command that runs a detected harness executable. Windows batch files
 * (such as npm's `.cmd` shims) can only run through `cmd.exe`, which receives one
 * quoted command line; tokens cmd.exe would reinterpret inside quotes are rejected.
 */
export const harnessCommand = (
  executable: string,
  args: ReadonlyArray<string>,
  platform: NodeJS.Platform = process.platform,
): Effect.Effect<Command.Command, HarnessCommandUnsupported> => {
  if (platform !== "win32" || !isWindowsBatch(executable)) return Effect.succeed(Command.make(executable, ...args))
  const tokens = [executable, ...args]
  const unsafe = tokens.find((token) => /["%\r\n]/.test(token))
  if (unsafe !== undefined) {
    return Effect.fail(new HarnessCommandUnsupported({ message: `Cannot run ${executable} through cmd.exe with the argument ${JSON.stringify(unsafe)}.` }))
  }
  const line = tokens.map((token) => /^[\w.:\\/=@+-]+$/.test(token) ? token : `"${token}"`).join(" ")
  return Effect.succeed(Command.make(line).pipe(Command.runInShell(true)))
}
