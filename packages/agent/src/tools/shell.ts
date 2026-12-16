import { spawn, type ChildProcess } from "node:child_process"
import { createWriteStream } from "node:fs"
import { StringDecoder } from "node:string_decoder"
import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Duration, Effect, Option, Runtime, Schema } from "effect"
import { SHELL_DEFAULT_TIMEOUT_MS, SHELL_MAX_TIMEOUT_MS } from "../policy"
import { cutText } from "./output"
import { resolvePath } from "./paths"
import { redrawsHideText, terminalText } from "./text"
import { defineTool, failure, type ShellInfo, success, type ToolContext } from "./tool"
import { jobFor, type WindowsJob } from "./windows-job"

// PowerShell writes to a pipe in the console's code page, and decodes the programs it runs the same way, so
// non-ASCII text arrives garbled ("h�llo"). Every command first switches both to UTF-8.
const WINDOWS_UTF8 = "[Console]::OutputEncoding = [System.Text.UTF8Encoding]::new($false); $OutputEncoding = [Console]::OutputEncoding\n"

const KILL_GRACE = Duration.seconds(2)
const TAIL_CHARS = 4000
const REPORT_INTERVAL_MS = 250
// A process the command started in the background keeps the output pipes open after the shell exits; the call
// ends this long after the shell does, leaving that process running.
const DRAIN_AFTER_EXIT_MS = 500
// A command that floods its output (`yes`) would otherwise fill the disk with its saved copy within seconds.
const SAVED_BYTES_LIMIT = 64 * 1024 * 1024
const KEPT_CHARS = 2 * 1024 * 1024

const ShellInput = Schema.Struct({
  command: Schema.String.annotations({ description: "The command to run." }),
  workdir: Schema.optional(Schema.String).annotations({ description: "The folder to run it in. Defaults to the home folder." }),
  timeout: Schema.optional(Schema.Number.pipe(Schema.int(), Schema.positive())).annotations({ description: "Milliseconds before it is stopped. Defaults to 120000; at most 600000." }),
})

/**
 * Ends the process and everything it started: its process group on Unix, its job on Windows, even once the
 * shell itself has exited. Without a job (Windows refused one), `taskkill` ends the tree it can still find by parent.
 */
const killTree = (child: ChildProcess, signal: NodeJS.Signals, job: WindowsJob | undefined) => {
  if (child.pid === undefined) return
  if (process.platform === "win32") {
    if (job !== undefined) job.terminate()
    else if (child.exitCode === null) spawn("taskkill", ["/T", "/F", "/PID", String(child.pid)], { stdio: "ignore", windowsHide: true })
    return
  }
  try {
    process.kill(-child.pid, signal)
  } catch {
    child.kill(signal)
  }
}

/**
 * On Unix, a watcher outside the command's process group that ends the group if the service itself dies (a crash,
 * a forced quit), when no Stop can run; Windows ends the job with the service. Returns how to dismiss it.
 */
const watchForOrphan = (child: ChildProcess): (() => void) => {
  if (process.platform === "win32" || child.pid === undefined) return () => {}
  const watcher = spawn("/bin/sh", ["-c", `while kill -0 ${process.pid} 2>/dev/null; do sleep 1; done; kill -KILL -${child.pid} 2>/dev/null`], { detached: true, stdio: "ignore" })
  watcher.on("error", () => {})
  watcher.unref()
  return () => { if (watcher.exitCode === null && watcher.signalCode === null) watcher.kill("SIGKILL") }
}

interface Ran {
  readonly exitCode: Option.Option<number>
  readonly signal: Option.Option<string>
  readonly timedOut: boolean
  readonly output: string
  readonly trimmed: boolean
  readonly savedAll: boolean
  readonly durationMs: number
}

const run = (shell: ShellInfo, command: string, cwd: string, timeoutMs: number, outputFile: string, context: ToolContext) =>
  Effect.flatMap(Effect.runtime<never>(), (runtime) => Effect.async<Ran, never>((resume) => {
    const started = Date.now()
    let child: ChildProcess
    try {
      child = spawn(shell.executable, [...shell.args, shell.windows ? `${WINDOWS_UTF8}${command}` : command], {
        cwd,
        env: process.env,
        detached: !shell.windows,
        windowsHide: true,
        stdio: ["ignore", "pipe", "pipe"],
      })
    } catch (error) {
      resume(Effect.succeed({ exitCode: Option.none(), signal: Option.none(), timedOut: false, output: `${shell.name} could not be started: ${error instanceof Error ? error.message : String(error)}`, trimmed: false, savedAll: true, durationMs: 0 }))
      return
    }
    const file = createWriteStream(outputFile)
    // Output can still arrive after a Stop has closed the file (a process printing as it shuts down), and the
    // file can fail (a full disk): neither may reach the stream, whose error would otherwise go uncaught.
    let fileOpen = true
    file.on("error", () => { fileOpen = false })
    const closeFile = (then: () => void = () => {}) => {
      if (!fileOpen) return then()
      fileOpen = false
      file.end(then)
    }
    let savedBytes = 0
    const job = shell.windows && child.pid !== undefined ? jobFor(child.pid) : undefined
    const dismissWatcher = watchForOrphan(child)
    const kill = () => {
      killTree(child, "SIGTERM", job)
      setTimeout(() => {
        killTree(child, "SIGKILL", job)
        dismissWatcher()
      }, Duration.toMillis(KILL_GRACE))
    }
    let output = ""
    let trimmed = false
    let timedOut = false
    let lastReport = 0
    const report = () => {
      const now = Date.now()
      if (now - lastReport < REPORT_INTERVAL_MS) return
      lastReport = now
      Runtime.runFork(runtime)(context.reportOutput(terminalText(output.slice(-TAIL_CHARS))))
    }
    const decoders = { stdout: new StringDecoder("utf8"), stderr: new StringDecoder("utf8") }
    const collect = (decoder: StringDecoder) => (chunk: Buffer) => {
      if (fileOpen && savedBytes < SAVED_BYTES_LIMIT) file.write(chunk.subarray(0, SAVED_BYTES_LIMIT - savedBytes))
      savedBytes += chunk.length
      output += decoder.write(chunk)
      if (output.length > 2 * KEPT_CHARS) {
        output = output.slice(-KEPT_CHARS)
        trimmed = true
      }
      report()
    }
    child.stdout?.on("data", collect(decoders.stdout))
    child.stderr?.on("data", collect(decoders.stderr))
    const timer = setTimeout(() => {
      timedOut = true
      kill()
    }, timeoutMs)
    let finished = false
    let drain: ReturnType<typeof setTimeout> | undefined
    const finish = (code: number | null, signal: NodeJS.Signals | null) => {
      if (finished) return
      finished = true
      clearTimeout(timer)
      clearTimeout(drain)
      output += decoders.stdout.end() + decoders.stderr.end()
      job?.close()
      dismissWatcher()
      closeFile(() => resume(Effect.succeed({
        exitCode: Option.fromNullable(code),
        signal: Option.fromNullable(signal),
        timedOut,
        output,
        trimmed,
        savedAll: savedBytes <= SAVED_BYTES_LIMIT,
        durationMs: Date.now() - started,
      })))
    }
    child.on("error", (error) => {
      output += `\n${error.message}`
      finish(null, null)
    })
    child.on("exit", (code, signal) => {
      drain = setTimeout(() => {
        child.stdout?.destroy()
        child.stderr?.destroy()
        finish(code, signal)
      }, DRAIN_AFTER_EXIT_MS)
    })
    child.on("close", (code, signal) => finish(code, signal))
    // An interrupted call (Stop, Send now, shutdown) ends the whole process tree.
    return Effect.sync(() => {
      clearTimeout(timer)
      clearTimeout(drain)
      kill()
      closeFile()
    })
  }))

export const shellTool = defineTool({
  name: "shell",
  description: (shell) => [
    `Run a command in ${shell.name} on the user's computer (${process.platform === "win32" ? "Windows" : process.platform === "darwin" ? "macOS" : "Linux"}).`,
    ...(shell.name === "Windows PowerShell" ? ["This is Windows PowerShell 5.1, which has no && or ||: separate commands with ; and test $? or $LASTEXITCODE between them."] : []),
    `Commands run in the foreground and are stopped after the timeout (default ${SHELL_DEFAULT_TIMEOUT_MS / 1000} s).`,
    "Each command runs in a new shell, so variables, the current folder and background jobs do not carry over to the next. Set `workdir` instead of using cd. You get the end of the output, the exit code and how long it took; a long output is saved to a file you can read.",
    "Use read, write, edit, glob and grep for files instead of cat, sed, find or grep commands.",
    "Before a command that deletes, overwrites or sends something the user did not plainly ask for, say what it will do.",
  ].join(" "),
  input: ShellInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path
    const cwd = yield* resolvePath(input.workdir ?? "~", context.homeDirectory)
    const folder = yield* fs.stat(cwd).pipe(Effect.mapError(() => failure(`The folder ${cwd} does not exist.`)))
    if (folder.type !== "Directory") return yield* Effect.fail(failure(`${cwd} is a file, not a folder.`, "Set workdir to the folder that holds it."))
    const outputs = path.join(context.sessionDirectory, "outputs")
    yield* fs.makeDirectory(outputs, { recursive: true }).pipe(Effect.mapError(() => failure("The command's output could not be saved.")))
    const outputFile = path.join(outputs, `${context.callId}.txt`)
    const timeoutMs = Math.min(input.timeout ?? SHELL_DEFAULT_TIMEOUT_MS, SHELL_MAX_TIMEOUT_MS)
    const ran = yield* run(context.shell, input.command, cwd, timeoutMs, outputFile, context)
    const cut = cutText(terminalText(ran.output).replace(/\s+$/, ""), context.limitBytes, "tail")
    const shortened = cut.cut || ran.trimmed
    // A lone carriage return redraws a line (a progress bar), but some files end their lines with it alone (an old
    // Mac CSV); when that hides text, the output as it was printed stays saved and the model is told.
    const redrawn = redrawsHideText(ran.output)
    if (!shortened && !redrawn) yield* fs.remove(outputFile).pipe(Effect.ignore)
    const took = `Took ${(ran.durationMs / 1000).toFixed(1)} s.`
    const status = ran.timedOut
      ? `[Stopped after ${(timeoutMs / 1000).toFixed(0)} s: the command timed out. ${took}]`
      : Option.isSome(ran.exitCode)
      ? `[Exit code ${ran.exitCode.value}. ${took}]`
      : Option.isSome(ran.signal)
      ? `[Ended by signal ${ran.signal.value}. ${took}]`
      : `[No exit code. ${took}]`
    const saved = ran.savedAll ? `full output saved to ${outputFile}` : `its first ${SAVED_BYTES_LIMIT / 1024 / 1024} MB are saved to ${outputFile}`
    const marker = shortened
      ? `\n[Output cut: showing the last ${cut.shownLines} ${ran.trimmed ? "lines" : `of ${cut.totalLines} lines`}; ${saved}]`
      : redrawn
      ? `\n[Lines separated by lone carriage returns are shown as the last of them; the output as printed is saved to ${outputFile}]`
      : ""
    const body = cut.text.length > 0 ? `${cut.text}\n` : ""
    return success(`${body}${status}${marker}`, {
      _tag: "shell",
      command: input.command,
      workdir: cwd,
      exitCode: ran.exitCode,
      durationMs: ran.durationMs,
      timedOut: ran.timedOut,
      output: Option.some(cut.text),
    }, shortened || redrawn ? { cut: { path: outputFile, shownLines: cut.shownLines, totalLines: cut.totalLines } } : {})
  }),
})
