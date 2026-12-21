import { type Atom, Registry, Result } from "@effect-atom/atom-react"
import { Cause, Effect, type Exit, Option, Stream } from "effect"
import { InvalidSessionRequest, type SendMessagePayload, type SessionConfig, type SessionConfigAck } from "@magnitudedev/sdk"
import { sessionConfigSave, type WatchedSession } from "@magnitudedev/client-common"
import { errorText } from "./shared"

type MutationResult = Result.Result<SessionConfigAck, unknown>

export const configConflict = (result: Result.Result<unknown, unknown>) => {
  const error = Result.isFailure(result) ? Option.getOrUndefined(Cause.failureOption(result.cause)) : undefined
  return error instanceof InvalidSessionRequest && error.reason === "config_changed" ? error : undefined
}
export const acknowledged = (state: MutationResult) =>
  Result.isSuccess(state) ? state.value : configConflict(state)?.currentConfig

const waitFor = <A>(registry: Registry.Registry, atom: Atom.Atom<A>, ready: (state: A) => boolean) =>
  Effect.runPromise(Registry.toStream(registry, atom).pipe(Stream.filter(ready), Stream.runHead, Effect.flatten))

/** One user action, one message ID. A stale send only retries after the watch
 * delivers newer preferences. Reuse the original content and never write permissions. */
export async function sendWithLatestConfig({ registry, watch, lastSend, payload, send, resolve }: {
  registry: Registry.Registry
  watch: Atom.Atom<{ readonly result: Result.Result<WatchedSession, unknown> }>
  lastSend: MutationResult
  payload: SendMessagePayload
  send: (message: SendMessagePayload) => Promise<Exit.Exit<SessionConfigAck, unknown>>
  resolve: (config: SessionConfig) => Pick<SendMessagePayload, "model" | "reasoningEffort" | "settings">
}) {
  // Accept the click while an edit is saving, but wait for its acknowledgement before dispatch.
  const save = sessionConfigSave(payload.sessionId)
  let saved = registry.get(save)
  if (saved.waiting) {
    saved = await waitFor(registry, save, state => !state.waiting)
    if (Result.isFailure(saved) && !configConflict(saved)) throw new Error(errorText(saved) ?? "Could not save chat settings.")
  }
  let revision = payload.expectedRevision
  for (const state of [saved, lastSend]) {
    const ack = acknowledged(state)
    if (ack?.sessionId === payload.sessionId) revision = Math.max(revision, ack.revision)
  }

  let message = payload
  let conflict = false
  for (;;) {
    if (revision > message.expectedRevision) {
      const { result } = await waitFor(registry, watch, ({ result }) =>
        Result.isFailure(result) || (Result.isSuccess(result) && (result.value._tag === "removed" || result.value.view.config.revision >= revision)))
      if (!Result.isSuccess(result) || result.value._tag === "removed") throw new Error(errorText(result) ?? "This conversation is no longer available.")
      const config = result.value.view.config
      message = { ...payload, ...resolve(config), mode: config.mode, expectedRevision: config.revision }
    }
    const result = Result.fromExit(await send(message))
    if (Result.isSuccess(result)) return conflict && message.mode !== payload.mode ? message.mode : undefined
    const ack = configConflict(result)?.currentConfig
    if (ack?.sessionId !== payload.sessionId || ack.revision <= message.expectedRevision) throw new Error(errorText(result) ?? "Could not send message.")
    conflict = true
    revision = ack.revision
  }
}
