import { Effect, Option, Schedule, Schema } from "effect"
import type { ApplicationSnapshot } from "@magnitudedev/sdk/desktop-host"
import { desktopApplication } from "../server/application"
import { runCommand } from "./output"

class ServeStopFailed extends Schema.TaggedError<ServeStopFailed>()("ServeStopFailed", { message: Schema.String }) {}

/** Why this owner cannot be stopped by `magnitude serve stop`, if it cannot. */
export const serveStopRefusal = (owner: ApplicationSnapshot["owner"]): string | undefined => {
  if (owner._tag === "Desktop") return "Magnitude Desktop is running the server. Quit the desktop app to stop it."
  if (owner.service === true) return "Magnitude server is managed by a system service. Stop it through that service manager."
  return undefined
}

export const stopServe = Effect.gen(function* () {
  const observed = yield* desktopApplication.observe.pipe(
    Effect.map(Option.some),
    Effect.catchTags({
      ApplicationControlUnavailable: () => Effect.succeed(Option.none<ApplicationSnapshot>()),
      ApplicationControlClosed: () => Effect.succeed(Option.none<ApplicationSnapshot>()),
    }),
  )
  if (Option.isNone(observed)) return "Magnitude server is not running."
  const refusal = serveStopRefusal(observed.value.owner)
  if (refusal !== undefined) return yield* new ServeStopFailed({ message: refusal })
  yield* desktopApplication.quit.pipe(
    Effect.asVoid,
    Effect.catchTags({
      ApplicationControlClosed: () => Effect.void,
      ApplicationControlUnavailable: () => Effect.void,
    }),
  )
  yield* desktopApplication.observe.pipe(
    Effect.map(() => false),
    Effect.catchTags({
      ApplicationControlClosed: () => Effect.succeed(true),
      ApplicationControlUnavailable: () => Effect.succeed(true),
    }),
    Effect.repeat({ while: (stopped) => !stopped, schedule: Schedule.spaced("100 millis") }),
    Effect.timeoutFail({
      duration: "60 seconds",
      onTimeout: () => new ServeStopFailed({ message: "Magnitude server has not finished stopping. Check `magnitude status`." }),
    }),
  )
  return "Magnitude server stopped."
})

export const runServeStop = () => runCommand({
  effect: stopServe,
  render: (message) => `${message}\n`,
})
