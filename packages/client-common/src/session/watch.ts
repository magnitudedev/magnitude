import { Effect, Option } from "effect"
import { SessionView, type SessionWatchEvent } from "@magnitudedev/sdk"
import { applyDecodedPatch, compilePatchMap } from "@magnitudedev/utils/patch"

/** A watched session as its watch last described it: its view, or its removal. */
export type WatchedSession =
  | { readonly _tag: "open"; readonly view: SessionView }
  | { readonly _tag: "removed" }

const compiled = compilePatchMap(SessionView)

const outOfOrder = (what: string): never => {
  throw new Error(`A session watch ${what}.`)
}

/**
 * Applies one watch event: a state replaces the view, a patch batch applies in one step, reusing
 * every unchanged object so memoized UI re-renders only what changed.
 */
export const applySessionWatch = (previous: Option.Option<WatchedSession>, event: SessionWatchEvent): WatchedSession => {
  switch (event._tag) {
    case "state":
      if (Option.exists(previous, (watched) => watched._tag === "removed")) return outOfOrder("continued after the session's removal")
      return { _tag: "open", view: event.view }
    case "patch": {
      const current = Option.getOrElse(previous, () => outOfOrder("began without its state"))
      if (current._tag === "removed") return outOfOrder("continued after the session's removal")
      const view = Effect.runSync(applyDecodedPatch(current.view as never, event.ops as never, compiled as never)) as SessionView
      return { _tag: "open", view }
    }
    case "removed":
      return { _tag: "removed" }
  }
}
