import { spawn } from "node:child_process"

/**
 * Electron's relauncher starts the new application with PR_SET_NO_NEW_PRIVS, which stops the setuid
 * `chrome-sandbox` from gaining root. Where unprivileged user namespaces are also restricted, as on
 * Ubuntu 24.04, Chromium then has no usable sandbox and aborts at startup. The packaged Linux app
 * instead hands its relaunch to a detached shell that waits for this process to exit and then starts
 * the installed launcher, exactly as a menu launch does.
 *
 * The shell waits for its standard input to end: a pipe this process never writes to and the kernel
 * closes when it exits. A pid would not do, as another process can take it over before the shell looks.
 */
export const linuxRelaunchCommand = (launcher: string, args: readonly string[]) => ({
  command: "/bin/sh",
  args: ["-c", 'while read -r _; do :; done; exec "$0" "$@" </dev/null', launcher, ...args],
})

export const relaunchLinuxPackage = (launcher: string, args: readonly string[]) => {
  const { command, args: commandArgs } = linuxRelaunchCommand(launcher, args)
  spawn(command, commandArgs, { detached: true, stdio: ["pipe", "ignore", "ignore"] }).unref()
}
