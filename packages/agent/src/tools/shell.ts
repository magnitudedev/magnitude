import { spawn, type ChildProcess } from "node:child_process"
import { createWriteStream, unlink } from "node:fs"
import { StringDecoder } from "node:string_decoder"
import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Duration, Effect, Option, Runtime, Schema } from "effect"
import type { ContentBlock, StoredFile } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { generateBlobId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { blobFilePath, blobsDirectory } from "../blobs"
import {
  SHELL_DEFAULT_TIMEOUT_SECONDS,
  SHELL_MAX_TIMEOUT_MS,
  SHELL_MAX_TIMEOUT_SECONDS,
  SHELL_MIN_TIMEOUT_SECONDS,
} from "../policy"
import { cutText } from "./output"
import { resolvePath } from "./paths"
import { redrawsHideText, terminalText } from "./text"
import { defineTool, failure, type ShellInfo, success, textBlock, type ToolContext } from "./tool"
import { jobFor, type WindowsJob } from "./windows-job"

// PowerShell writes to a pipe in the console's code page, and decodes the programs it runs the same way, so
// non-ASCII text arrives garbled ("hllo"). Every command first switches both to UTF-8.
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
  workdir: Schema.optional(Schema.String).annotations({ description: "The directory to run it in. Defaults to the working directory (CWD)." }),
  timeoutSeconds: Schema.optional(
    Schema.Number.pipe(Schema.int(), Schema.between(SHELL_MIN_TIMEOUT_SECONDS, SHELL_MAX_TIMEOUT_SECONDS)),
  ).annotations({
    description: `Seconds before the command is stopped. Defaults to ${SHELL_DEFAULT_TIMEOUT_SECONDS}; at most ${SHELL_MAX_TIMEOUT_SECONDS}.`,
  }),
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
  readonly actualWrittenBytes: number
  readonly hitByteLimit: boolean
  readonly shortWrite: boolean
  readonly drainedBeforeEof: boolean
  readonly writeFailed: boolean
  readonly durationMs: number
}

const run = (shell: ShellInfo, command: string, cwd: string, timeoutMs: number, tmpFile: string, context: ToolContext) =>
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
      resume(Effect.succeed({
        exitCode: Option.none(),
        signal: Option.none(),
        timedOut: false,
        output: `${shell.name} could not be started: ${error instanceof Error ? error.message : String(error)}`,
        trimmed: false,
        actualWrittenBytes: 0,
        hitByteLimit: false,
        shortWrite: false,
        drainedBeforeEof: false,
        writeFailed: true,
        durationMs: 0,
      }))
      return
    }
    const file = createWriteStream(tmpFile)
    // Output can still arrive after a Stop has closed the file, and disk writes can fail:
    // track exact queued/written bytes and error state so `StoredFile` never misreports capture completeness.
    let fileOpen = true
    let writeFailed = false
    let queuedWriteBytes = 0
    let hitByteLimit = false
    let drainedBeforeEof = false

    file.on("error", () => {
      fileOpen = false
      writeFailed = true
    })
    const closeFile = (then: () => void = () => {}) => {
      if (!fileOpen) return then()
      fileOpen = false
      file.end(then)
    }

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
      if (fileOpen && !writeFailed) {
        const room = SAVED_BYTES_LIMIT - queuedWriteBytes
        if (room > 0) {
          const slice = chunk.length <= room ? chunk : chunk.subarray(0, room)
          if (slice.length < chunk.length) hitByteLimit = true
          queuedWriteBytes += slice.length
          file.write(slice)
        } else {
          hitByteLimit = true
        }
      }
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
      closeFile(() => {
        const actualWrittenBytes = writeFailed ? 0 : file.bytesWritten
        const shortWrite = !writeFailed && actualWrittenBytes < queuedWriteBytes
        resume(Effect.succeed({
          exitCode: Option.fromNullable(code),
          signal: Option.fromNullable(signal),
          timedOut,
          output,
          trimmed,
          actualWrittenBytes,
          hitByteLimit,
          shortWrite,
          drainedBeforeEof,
          writeFailed,
          durationMs: Date.now() - started,
        }))
      })
    }
    child.on("error", (error) => {
      output += `\n${error.message}`
      finish(null, null)
    })
    child.on("exit", (code, signal) => {
      drain = setTimeout(() => {
        drainedBeforeEof = true
        child.stdout?.destroy()
        child.stderr?.destroy()
        finish(code, signal)
      }, DRAIN_AFTER_EXIT_MS)
    })
    child.on("close", (code, signal) => finish(code, signal))
    // An interrupted call (Stop, Send now, shutdown) ends the whole process tree and cleans up temp output.
    return Effect.sync(() => {
      clearTimeout(timer)
      clearTimeout(drain)
      kill()
      closeFile(() => unlink(tmpFile, () => {}))
    })
  }))

export const shellTool = defineTool({
  name: "shell",
  readOnly: false,
  description: (shell) => [
    `Run a command in ${shell.name} on the user's computer (${process.platform === "win32" ? "Windows" : process.platform === "darwin" ? "macOS" : "Linux"}).`,
    ...(shell.name === "Windows PowerShell" ? ["This is Windows PowerShell 5.1, which has no && or ||: separate commands with ; and test $? or $LASTEXITCODE between them."] : []),
    `Commands run in the foreground and are stopped after the timeout (default ${SHELL_DEFAULT_TIMEOUT_SECONDS} s).`,
    "Each command runs in a new shell, so variables, the current folder and background jobs do not carry over to the next. Set `workdir` instead of using cd. You get the end of the output, the exit code and how long it took; a long output is saved to a file you can read.",
    "Use read, write, edit, glob and grep for files instead of cat, sed, find or grep commands.",
    "Before a command that deletes, overwrites or sends something the user did not plainly ask for, say what it will do.",
  ].join(" "),
  input: ShellInput,
  execute: (input, context) => Effect.gen(function* () {
    const fs = yield* FileSystem
    const path = yield* Path
    const cwd = yield* resolvePath(input.workdir ?? context.workingDirectory, context.workingDirectory, context.homeDirectory)
    const folder = yield* fs.stat(cwd).pipe(Effect.mapError(() => failure(`The folder ${cwd} does not exist.`)))
    if (folder.type !== "Directory") return yield* Effect.fail(failure(`${cwd} is a file, not a folder.`))

    const blobsDir = blobsDirectory(path, context.sessionDirectory)
    yield* fs.makeDirectory(blobsDir, { recursive: true }).pipe(Effect.mapError(() => failure("The command's output could not be saved.")))
    const blobId = yield* generateBlobId
    const finalFile = blobFilePath(path, context.sessionDirectory, blobId)
    const tmpFile = `${finalFile}.tmp`

    const timeoutMs = Math.min((input.timeoutSeconds ?? SHELL_DEFAULT_TIMEOUT_SECONDS) * 1000, SHELL_MAX_TIMEOUT_MS)
    const ran = yield* run(context.shell, input.command, cwd, timeoutMs, tmpFile, context)
    const cleaned = terminalText(ran.output).replace(/\s+$/, "")
    const cut = cutText(cleaned, context.limitBytes, "tail")
    const shortened = cut.cut || ran.trimmed
    const redrawn = redrawsHideText(ran.output)
    const captureIncomplete = ran.hitByteLimit || ran.shortWrite || ran.drainedBeforeEof
    const wantBlob = (shortened || redrawn || captureIncomplete) && !ran.writeFailed && ran.actualWrittenBytes > 0

    let saved: Option.Option<StoredFile> = Option.none()
    if (wantBlob) {
      const renamed = yield* fs.rename(tmpFile, finalFile).pipe(
        Effect.as(true),
        Effect.catchAll(() => fs.remove(tmpFile).pipe(Effect.ignore, Effect.as(false))),
      )
      if (renamed) {
        saved = Option.some({
          id: blobId,
          mediaType: "text/plain",
          bytes: ran.actualWrittenBytes,
          name: Option.none(),
          width: Option.none(),
          height: Option.none(),
          durationMs: Option.none(),
          truncated: captureIncomplete ? Option.some(true) : Option.none(),
        })
      }
    } else {
      yield* fs.remove(tmpFile).pipe(Effect.ignore)
    }

    const content: ReadonlyArray<ContentBlock> =
      cut.text.length > 0 || Option.isSome(saved) || shortened
        ? [textBlock(cut.text, { saved: Option.getOrUndefined(saved), truncated: shortened })]
        : []

    return success(
      content,
      {
        _tag: "command",
        workdir: Option.some(cwd),
        exitCode: ran.exitCode,
        signal: ran.signal,
        durationMs: Math.max(0, Math.round(ran.durationMs)),
        timedOut: ran.timedOut,
        timeoutMs: Option.some(timeoutMs),
      },
      { keep: "tail" },
    )
  }),
})
