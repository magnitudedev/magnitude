import { Registry, Result } from "@effect-atom/atom-react"
import { Client, Group } from "@magnitudedev/effect-query"
import { SessionId } from "@magnitudedev/sdk"
import { Deferred, Effect } from "effect"
import { expect, it } from "vitest"
import { Session } from "../operations/session"
import { fakeAcnImplementationsLayer } from "../state/fake-acn-implementations"
import { sessionConfigSave } from "./config"

it("keeps concurrent config saves and failures with their sessions across navigation", async () => {
  const a = SessionId.make("a")
  const b = SessionId.make("b")
  const delayed = Effect.runSync(Deferred.make<never, Error>())
  const client = Client.make(Group.make({ Session }), fakeAcnImplementationsLayer((_, input) =>
    (input as { sessionId: SessionId }).sessionId === a
      ? Deferred.await(delayed)
      : Effect.succeed({ sessionId: b, revision: 2 })))
  const registry = Registry.make()
  const change = { mutation: client.Session.SetSessionConfig, expectedRevision: 1,
    change: { field: "mode", mode: "read_only" } } as const
  try {
    const leave = registry.mount(sessionConfigSave(a))
    registry.set(sessionConfigSave(a), change)
    expect(registry.get(sessionConfigSave(a)).waiting).toBe(true)
    leave()
    expect(registry.get(sessionConfigSave(null)).waiting).toBe(false)
    expect(registry.get(sessionConfigSave(b)).waiting).toBe(false)
    registry.set(sessionConfigSave(b), change)
    const result = (id: SessionId) => Registry.getResult(registry, sessionConfigSave(id), { suspendOnWaiting: true })
    expect(await Effect.runPromise(result(b))).toEqual({ sessionId: b, revision: 2 })
    expect(registry.get(sessionConfigSave(a)).waiting).toBe(true)
    const error = new Error("A failed")
    Effect.runSync(Deferred.fail(delayed, error))
    expect(await Effect.runPromise(Effect.flip(result(a)))).toBe(error)
    expect(Result.isSuccess(registry.get(sessionConfigSave(b)))).toBe(true)
    expect(Result.isInitial(registry.get(sessionConfigSave(null)))).toBe(true)
  } finally {
    registry.dispose()
  }
})
