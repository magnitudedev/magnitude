import { existsSync } from "node:fs"
import { basename } from "node:path"
import type { ShellInfo } from "./tool"

// One shell per machine, resolved once and named in the tool description (spec 7.3, cowork 4).
// Unix: $SHELL, else zsh on macOS, else bash, else sh, never fish or nu. Windows: pwsh, else
// Windows PowerShell.

const onPath = (name: string) => (process.env.PATH ?? "").split(process.platform === "win32" ? ";" : ":")
  .map((directory) => `${directory}/${name}`)
  .find((candidate) => existsSync(candidate))

const unixArgs = (executable: string) => basename(executable) === "zsh" ? ["+o", "nomatch", "-c"] : ["-c"]

const selectShell = (): ShellInfo => {
  if (process.platform === "win32") {
    const pwsh = onPath("pwsh.exe")
    const executable = pwsh ?? "powershell.exe"
    return { name: pwsh === undefined ? "Windows PowerShell" : "PowerShell", executable, args: ["-NoLogo", "-NoProfile", "-NonInteractive", "-Command"], windows: true }
  }
  const fromEnv = process.env.SHELL
  const acceptable = fromEnv !== undefined && existsSync(fromEnv) && !["fish", "nu"].includes(basename(fromEnv))
  const executable = acceptable
    ? fromEnv
    : process.platform === "darwin" && existsSync("/bin/zsh")
    ? "/bin/zsh"
    : onPath("bash") ?? "/bin/sh"
  return { name: basename(executable), executable, args: unixArgs(executable), windows: false }
}

let selected: ShellInfo | undefined

export const machineShell = (): ShellInfo => {
  selected ??= selectShell()
  return selected
}
