import { tmpdir } from "node:os"
import { isPathInsideDirectory, resolveInstallationDirectory } from "@magnitudedev/storage"
import { Command, Options } from "@effect/cli"
import * as PlatformCommand from "@effect/platform/Command"
import { BunContext, BunRuntime } from "@effect/platform-bun"
import { FetchHttpClient } from "@effect/platform"
import { Cause, Console, Data, Effect, Exit, Layer, Option } from "effect"
import { AcnRestartRequired, launchAcnServer } from "./server"
import { installOwnerGuard, makeAcnOwnerControl } from "./owned-control"
import { ACN_REVISION, ACN_VERSION } from "./version"
import { resolveRgPath } from "@magnitudedev/ripgrep"
import { defaultDataDir } from "./data-dir"
import { ACN_EXECUTABLE_NAME } from "@magnitudedev/release/executables"

// Never retain a Windows cwd handle inside the replaceable installation directory.
if (process.platform === "win32") {
  const installDir = resolveInstallationDirectory(process.execPath, "win32")
  if (Option.isSome(installDir)) {
    try {
      if (isPathInsideDirectory(process.cwd(), installDir.value, "win32")) {
        process.chdir(tmpdir())
      }
    } catch { /* best-effort */ }
  }
}

const debug = Options.boolean("debug")
const port = Options.integer("port").pipe(Options.optional)
const dataDir = Options.text("data-dir").pipe(Options.withDefault(defaultDataDir()))

const launchServer = (options: {
  readonly port: Option.Option<number>
  readonly debug: boolean
  readonly dataDir: string
}) => Effect.scoped(Effect.gen(function* () {
  yield* installOwnerGuard
  const owner = yield* makeAcnOwnerControl
  yield* launchAcnServer({
    debug: options.debug,
    dataDir: options.dataDir,
    ...(Option.isSome(options.port) ? { port: options.port.value } : {}),
  }, owner)
}))

const serve = Command.make("serve", { port, debug, dataDir }, launchServer).pipe(
  Command.withDescription("Start the ACN server"),
)

const server = Command.make("server", { port, debug, dataDir }, launchServer).pipe(
  Command.withDescription("Alias for serve"),
)

const version = Command.make("version", {}, () => Console.log(ACN_VERSION)).pipe(
  Command.withDescription("Print the ACN version"),
)

const coordinationRevision = Command.make(
  "coordination-revision",
  {},
  () => Console.log(String(ACN_REVISION)),
).pipe(Command.withDescription("Print the embedded scalar ACN coordination revision"))

class RipgrepVerificationError extends Data.TaggedError("RipgrepVerificationError")<{
  readonly cause: unknown
  readonly message: string
}> {}

const toRipgrepVerificationError = (cause: unknown): RipgrepVerificationError =>
  cause instanceof RipgrepVerificationError
    ? cause
    : new RipgrepVerificationError({
        cause,
        message: cause instanceof Error ? cause.message : String(cause),
      })

const resolveRipgrepPath = Effect.tryPromise({
  try: () => resolveRgPath(),
  catch: toRipgrepVerificationError,
})

const verifyRipgrep = Effect.gen(function* () {
  const rgPath = yield* resolveRipgrepPath
  const stdout = yield* PlatformCommand.make(rgPath, "--version").pipe(
    PlatformCommand.string,
    Effect.mapError(toRipgrepVerificationError),
  )
  return { rgPath, version: stdout.split("\n")[0]?.trim() ?? "" }
})

const doctor = Command.make("doctor", {}, () =>
  verifyRipgrep.pipe(
    Effect.flatMap(({ rgPath, version }) => Console.log(`ripgrep: ${version}\npath: ${rgPath}`)),
  ),
).pipe(Command.withDescription("Verify packaged ACN runtime dependencies"))

const acn = Command.make(ACN_EXECUTABLE_NAME, { port, debug, dataDir }, launchServer).pipe(
  Command.withDescription("Magnitude Agent Control Node"),
  Command.withSubcommands([serve, server, version, coordinationRevision, doctor]),
)

const cli = Command.run(acn, {
  name: "Magnitude ACN",
  version: ACN_VERSION,
})

/** A restart request was logged when ACN stopped, so exiting for it adds no second report. */
const reportFailure = (cause: Cause.Cause<unknown>) => Option.match(Cause.failureOption(cause), {
  onSome: failure => failure instanceof AcnRestartRequired ? Effect.void : Effect.logError(cause),
  onNone: () => Cause.isInterruptedOnly(cause) ? Effect.void : Effect.logError(cause),
})

const program = cli(process.argv).pipe(
  Effect.tapErrorCause(reportFailure),
  Effect.provide(Layer.merge(BunContext.layer, FetchHttpClient.layer)),
)
BunRuntime.runMain(program, {
  disableErrorReporting: true,
  // `NodeRuntime.runMain` omits `process.exit(0)` when shutdown finishes via the
  // owned-control `Shutdown` message (`receivedSignal === false`), leaving Linux
  // Bun's event loop wedged on residual HTTP/server handles until SIGKILL. All
  // Effect scopes and finalizers have already completed before `teardown` runs.
  teardown: (exit, onExit) => {
    const code = Exit.isFailure(exit) && !Cause.isInterruptedOnly(exit.cause) ? 1 : 0
    onExit(code)
    process.exit(code)
  },
})
