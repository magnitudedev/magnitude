import { mkdir, mkdtemp, readdir, rm, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Deferred, Duration, Effect, Either, Fiber, Layer, Option, Ref, Schema, Stream } from "effect"
import { Database } from "bun:sqlite"
import { describe, expect, it, vi } from "vitest"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import { MessageId, SessionId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { SessionView as SessionViewSchema, type SessionView } from "@magnitudedev/acn-protocol/schemas/transcript"
import { GlobalStorage, makeGlobalStorage, SessionStoreLive } from "@magnitudedev/storage"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { applyDecodedPatch, compilePatchMap } from "@magnitudedev/utils/patch"
import type { OfferedSkill } from "../src/services"
import * as Commands from "../src/commands"
import { TurnWorker } from "../src/worker"
import { readTool } from "../src/tools/read"
import { AgentInference, AgentSkills, InferenceFailed, InferenceObserver, SessionListObserver, Sessions, SessionsLive } from "../src"

// Stop, Send now and withdrawal against a model whose stream can hang mid-step, so commands land
// while a step is genuinely running.

const model = ServingModelId.make("test-model")
const chunk = (delta: Record<string, unknown>, finish?: string) => Schema.decodeUnknownSync(Native.ChatCompletionChunk)({
  id: "c", object: "chat.completion.chunk", created: 0, model: "test-model",
  choices: [{ index: 0, delta, ...(finish === undefined ? {} : { finish_reason: finish }) }],
  ...(finish === undefined ? {} : { timings: { cache_n: 0, prompt_n: 10, prompt_ms: 1, predicted_n: 5, predicted_ms: 1, sampler_ms: 0, parser_ms: 0, prompt_per_second: 1, prompt_per_token_ms: 1, predicted_per_second: 1, predicted_per_token_ms: 1, time_to_first_token_ms: 1 } }),
})
const served = (id: string, contextLength: number, supportedParameters: ReadonlyArray<string> = ["tools"]) => ({
  id, object: "model", created: 0, owned_by: "local", name: id, description: "",
  context_length: contextLength, supported_parameters: [...supportedParameters],
  architecture: { input_modalities: ["text"], output_modalities: ["text"] },
  top_provider: { context_length: contextLength, is_moderated: false, max_completion_tokens: 4096 },
})
const bigModel = ServingModelId.make("big-model")
const plainModel = ServingModelId.make("plain-model")
const modelsWith = (contextLength: number) => Schema.decodeUnknownSync(Native.OpenAiModelsResponse)({
  object: "list",
  data: [served("test-model", contextLength), served("big-model", 262144), served("plain-model", contextLength, [])],
})
const settings = { temperature: Option.none(), maxOutputTokens: Option.none(), topP: Option.none(), topK: Option.none(), minP: Option.none(), repetitionPenalty: Option.none(), presencePenalty: Option.none(), frequencyPenalty: Option.none(), seed: Option.none(), stop: [] }

type Script = { readonly chunks: ReadonlyArray<Native.ChatCompletionChunk>; readonly hang: boolean; readonly failWhen?: Deferred.Deferred<void>; readonly failure?: InferenceFailed["error"] }
const hangs = (text: string): Script => ({ chunks: [chunk({ content: text })], hang: true })
const answers = (text: string): Script => ({ chunks: [chunk({ content: text }), chunk({}, "stop")], hang: false })
const refused = Effect.runSync(Effect.tap(Deferred.make<void>(), (gate) => Deferred.succeed(gate, undefined)))
const tooLong: Script = { chunks: [], hang: false, failWhen: refused, failure: { type: "context_exceeded", message: "Too long.", retryable: false } }

const harness = async (scripts: ReadonlyArray<Script>, contextLength = 32768, skills: readonly OfferedSkill[] = [], existingRoot?: string) => {
  const servedState = { contextLength, beforeModels: Effect.void as Effect.Effect<void> }
  const root = existingRoot ?? await mkdtemp(join(tmpdir(), "magnitude-agent-control-"))
  const requests = Ref.unsafeMake<ReadonlyArray<Native.ChatCompletionRequest>>([])
  let call = 0
  const inference = AgentInference.of({
    models: Effect.suspend(() => Effect.zipRight(servedState.beforeModels, Effect.sync(() => modelsWith(servedState.contextLength)))),
    generate: (request) => Stream.unwrap(Effect.map(Ref.update(requests, (all) => [...all, request]), () => {
      const script = scripts[Math.min(call, scripts.length - 1)]!
      call += 1
      const stream = Stream.fromIterable(script.chunks)
      if (script.failWhen !== undefined) {
        return Stream.concat(
          stream,
          Stream.unwrap(
            Effect.as(
              Deferred.await(script.failWhen),
              Stream.fail(new InferenceFailed({ error: script.failure ?? { type: "invalid_request", message: "Refused.", retryable: false } })),
            ),
          ),
        )
      }
      return script.hang ? Stream.concat(stream, Stream.never) : stream
    })),
  })
  const layer = SessionsLive.pipe(Layer.provide(Layer.mergeAll(
    SessionStoreLive.pipe(Layer.provide(Layer.mergeAll(Layer.succeed(GlobalStorage, makeGlobalStorage({ root })), BunSqliteDriverLayer, BunContext.layer))),
    Layer.succeed(AgentInference, inference),
    Layer.succeed(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
    Layer.succeed(SessionListObserver, { changed: Effect.void }),
    Layer.succeed(AgentSkills, { offered: Effect.succeed(skills) }),
    BunContext.layer,
  )))
  return { layer, requests, root, served: servedState }
}

const sessionId = SessionId.make("control")
const compiled = compilePatchMap(SessionViewSchema)

/** Waits until the watched view satisfies the predicate, and returns it. */
const until = (predicate: (view: SessionView) => boolean, within: Duration.DurationInput = "10 seconds") => Effect.flatMap(Sessions, (sessions) =>
  sessions.watch(sessionId).pipe(
    Stream.mapAccumEffect(Option.none<SessionView>(), (state, event) => Effect.gen(function* () {
      const next = event._tag === "state" ? event.view : event._tag === "patch"
        ? (yield* applyDecodedPatch(Option.getOrThrow(state) as never, event.ops as never, compiled as never)) as SessionView
        : Option.getOrThrow(state)
      return [Option.some(next), next] as const
    })),
    Stream.filter(predicate),
    Stream.take(1),
    Stream.runHead,
    Effect.map(Option.getOrThrow),
    Effect.timeout(within),
  ))

const send = (messageId: string, text: string, on = model, mode: "full" | "read_only" = "full") => Effect.flatMap(Sessions, (sessions) => sessions.send({
  sessionId, messageId: MessageId.make(messageId), text, uploads: [], savedBlobs: [], mentions: [],
  model: on, mode, cwd: Option.none(), reasoningEffort: Option.none(), settings,
}))

const streaming = (view: SessionView) => view.live.text.join("").length > 0 || view.transcript.entries.some((entry) => entry._tag === "step" && entry.parts.length > 0)

const partText = (parts: ReadonlyArray<{ readonly _tag: string; readonly text?: string }>) =>
  parts.filter((p) => p._tag === "text").map((p) => p.text ?? "").join("")

describe("session permissions", () => {
  const config = (mode: "full" | "read_only") => ({ model: Option.some(model), mode, cwd: Option.some(expect.any(String)), reasoningEffort: Option.none<string>() })
  const database = (root: string) => new Database(join(makeGlobalStorage({ root }).paths.sessionsRoot, sessionId, "events.sqlite"), { readonly: true })
  const idle = (messages: number) => until(view => !view.session.running && view.session.messageCount === messages)

  it("persists idle selections without adding events or changing recency, and preserves them across rename and reopen", async () => {
    const { layer, root } = await harness([answers("Hello")])
    const saved = { ...config("read_only"), model: Option.some(bigModel), reasoningEffort: Option.some("high") }
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const sessions = yield* Sessions
      yield* send("m1", "First")
      const first = yield* idle(1)
      expect(first.config).toEqual(config("full"))
      const db = database(root)
      try {
        const snapshot = () => db.query("SELECT updated_at, (SELECT count(*) FROM events) AS count FROM meta").get()
        const before = snapshot()
        yield* sessions.setConfig({ sessionId, change: { field: "mode", mode: "read_only" } })
        yield* sessions.setConfig({ sessionId, change: { field: "model", model: bigModel, reasoningEffort: saved.reasoningEffort } })
        yield* until(v => Option.contains(v.context.limit, 262144))
        expect((yield* idle(1)).config).toEqual(saved)
        expect(snapshot()).toEqual(before)
        yield* sessions.rename(sessionId, first.session.title, "Renamed")
        expect(db.query("SELECT json_extract(config, '$.mode') AS mode FROM meta").get()).toEqual({ mode: "read_only" })
      } finally {
        db.close()
      }
    }).pipe(Effect.provide(layer))))
    const reopened = await Effect.runPromise(until(v => Option.contains(v.context.limit, 262144)).pipe(Effect.provide(layer)))
    expect(reopened.config).toEqual(saved)
    expect(reopened.model).toEqual(Option.some(model))
    expect(reopened.session.title).toBe("Renamed")
  })

  it.each([["full", "read_only"], ["read_only", "full"]] as const)("checks step and dispatch permissions across %s → %s", async (initial, nextMode) => {
    const folder = await mkdtemp(join(tmpdir(), "magnitude-read-only-"))
    const path = join(folder, "file.txt")
    await writeFile(path, "original")
    await writeFile(join(folder, "SKILL.md"), "Read the notes.")
    const calls = [
      ["read", { path }],
      ["write", { path: join(folder, "created.txt"), content: "created" }],
      ["edit", { path, oldString: "original", newString: "changed" }],
      ["shell", { command: "echo unexpected" }],
      ["read", { path }],
      ["glob", { pattern: "*.txt", path: folder }],
      ["grep", { pattern: "original", path: folder }],
      ["skill", { name: "notes" }],
      ["missing", {}],
    ].map(([name, input], index) => ({ index, id: `call-${index}`, type: "function", function: { name, arguments: JSON.stringify(input) } }))
    const { layer, root, requests } = await harness([
      { chunks: [chunk({ tool_calls: calls }), chunk({}, "tool_calls")], hang: false }, answers("Done"),
    ], 32768, [{ name: "notes", description: "Read notes", path: folder }])
    const reading = await Effect.runPromise(Deferred.make<void>())
    const resume = await Effect.runPromise(Deferred.make<void>())
    const execute = readTool.execute
    const spy = vi.spyOn(readTool, "execute").mockImplementationOnce((input, context) =>
      Deferred.succeed(reading, undefined).pipe(Effect.zipRight(Deferred.await(resume)), Effect.zipRight(execute(input, context))))
    try {
      const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const sessions = yield* Sessions
        yield* send("m1", "Check files", model, initial)
        yield* Deferred.await(reading).pipe(Effect.timeout("3 seconds"))
        yield* sessions.setConfig({ sessionId, change: { field: "mode", mode: nextMode } })
        yield* Deferred.succeed(resume, undefined)
        return yield* idle(1)
      }).pipe(Effect.provide(layer))))
      const step = view.transcript.entries.find(entry => entry._tag === "step")
      if (step?._tag !== "step") throw new Error("no step")
      const outcomes = step.toolCalls.map(call => Option.getOrThrow(call.end).outcome)
      expect(outcomes.map(outcome => outcome._tag)).toEqual(["completed", "failed", "failed", "failed", "completed", "completed", "completed", "completed", "failed"])
      expect(outcomes.at(-1)).toMatchObject({ message: "There is no tool named missing." })
      for (const [index, name] of ["write", "edit", "shell"].entries()) {
        expect(outcomes[index + 1]).toEqual({ _tag: "failed", message: `Read-only mode was enabled: ${name} was not allowed.`, content: Option.none(), details: Option.none() })
      }
      expect((await readdir(folder)).sort()).toEqual(["SKILL.md", "file.txt"])
      expect(await Bun.file(path).text()).toBe("original")
      const db = database(root)
      try {
        expect(db.query("SELECT json_extract(data, '$.mode') AS mode FROM events WHERE type = 'step_started' ORDER BY position").all())
          .toEqual([{ mode: initial }, { mode: nextMode }])
      } finally { db.close() }
      const [first, next] = Effect.runSync(Ref.get(requests))
      expect(next!.tools).toEqual(first!.tools)
      expect(JSON.stringify(next!.messages.slice(0, first!.messages.length))).toBe(JSON.stringify(first!.messages))
      expect(next!.messages.at(-1)?.role).toBe("tool")
      expect(JSON.stringify(next!.messages.at(-1))).toContain(nextMode === "full" ? "Read-only mode is now disabled" : "Read-only mode is now enabled")
    } finally { spy.mockRestore() }
  })

  it.each([false, true])("upgrades v1 once and preserves permissions (config present: %s)", async (withConfig) => {
    const { layer, root } = await harness([answers("Hello")])
    await Effect.runPromise(Effect.zipRight(send("m1", "Hello"), idle(1)).pipe(Effect.provide(layer)))
    const db = new Database(join(makeGlobalStorage({ root }).paths.sessionsRoot, sessionId, "events.sqlite"))
    try {
      db.run("PRAGMA user_version=1")
      db.run("ALTER TABLE meta DROP COLUMN reply_id")
      if (withConfig) db.run("UPDATE meta SET config = ?", [JSON.stringify({ mode: "read_only" })])
      else db.run("ALTER TABLE meta DROP COLUMN config")
      db.run("UPDATE events SET data=json_set(json_remove(data, '$.mode'), '$.params.reasoningEffort', 'high') WHERE type='step_started'")
      const reopened = await Effect.runPromise(idle(1).pipe(Effect.provide(layer)))
      expect(reopened.config.mode).toBe(withConfig ? "read_only" : "full")
      expect(reopened.config.reasoningEffort).toEqual(Option.some("high"))
      expect(db.query("PRAGMA user_version").get()).toEqual({ user_version: 2 })
      expect(db.query("SELECT json_extract(data, '$.mode') AS mode FROM events WHERE type='step_started'").get()).toEqual({ mode: "full" })
    } finally { db.close() }
  })

  it.each([
    [{ mode: "plan" }, "newer_version"],
    [{ mode: "full", future: true }, "newer_version"],
    [{}, "unreadable"],
  ] as const)("refuses unsupported or incomplete config %j without rewriting it", async (stored, reason) => {
    const { layer, root } = await harness([answers("Hello")])
    await Effect.runPromise(Effect.zipRight(send("m1", "Hello"), idle(1)).pipe(Effect.provide(layer)))
    const db = new Database(join(makeGlobalStorage({ root }).paths.sessionsRoot, sessionId, "events.sqlite"))
    try {
      const raw = JSON.stringify(stored)
      db.run("UPDATE meta SET config = ?", [raw])
      const error = await Effect.runPromise(Effect.flip(send("m2", "Hello")).pipe(Effect.provide(layer)))
      expect(error).toMatchObject({ reason })
      expect(db.query("SELECT config FROM meta").get()).toEqual({ config: raw })
    } finally { db.close() }
  })

  const pauseLookup = (served: { beforeModels: Effect.Effect<void> }, at: number) => Effect.gen(function* () {
    const entered = yield* Deferred.make<void>()
    const release = yield* Deferred.make<void>()
    let calls = 0
    served.beforeModels = Effect.suspend(() => ++calls === at
      ? Effect.zipRight(Deferred.succeed(entered, undefined), Deferred.await(release))
      : Effect.void)
    return { entered: Deferred.await(entered).pipe(Effect.timeout("3 seconds")), release: Deferred.succeed(release, undefined) }
  })

  it("keeps a picker edit separate from an accepted step and ignores a late context lookup", async () => {
    const { layer, served, requests } = await harness([answers("Hello")])
    await Effect.runPromise(Effect.gen(function* () {
      const sessions = yield* Sessions
      const pause = yield* pauseLookup(served, 2)
      yield* send("m1", "First")
      yield* pause.entered
      const select = (nextModel: ServingModelId) => sessions.setConfig({
        sessionId, change: { field: "model", model: nextModel, reasoningEffort: Option.none() },
      })
      yield* select(bigModel)
      yield* until(v => Option.contains(v.context.limit, 262144))
      yield* pause.release
      expect((yield* idle(1)).context.limit).toEqual(Option.some(262144))
      expect((yield* Ref.get(requests))[0]!.model).toEqual(Option.some(model))

      const slow = yield* pauseLookup(served, 1)
      yield* select(model)
      yield* slow.entered
      yield* select(bigModel)
      yield* until(v => Option.contains(v.context.limit, 262144))
      yield* slow.release
      yield* Effect.yieldNow()
      expect((yield* idle(1)).context.limit).toEqual(Option.some(262144))
    }).pipe(Effect.provide(layer)))
  })

  it("tolerates legacy revision in meta.config and strips it cleanly on write", async () => {
    const { layer, root } = await harness([answers("Hello")])
    await Effect.runPromise(Effect.zipRight(send("m1", "Hello"), idle(1)).pipe(Effect.provide(layer)))
    const db = new Database(join(makeGlobalStorage({ root }).paths.sessionsRoot, sessionId, "events.sqlite"))
    try {
      db.run("UPDATE meta SET config=json_set(config, '$.revision', 7, '$.mode', 'read_only')")
      const reopened = await Effect.runPromise(idle(1).pipe(Effect.provide(layer)))
      expect(reopened.config.mode).toBe("read_only")
      await Effect.runPromise(Effect.flatMap(Sessions, s => s.setConfig({ sessionId, change: { field: "reasoningEffort", reasoningEffort: "high" } })).pipe(Effect.provide(layer)))
      expect(db.query("SELECT json_extract(config, '$.revision') AS rev, json_extract(config, '$.mode') AS mode FROM meta").get()).toEqual({ rev: null, mode: "read_only" })
    } finally { db.close() }
  })

  it("never lets a slow send overwrite read_only permissions on an existing session", async () => {
    const { layer, served } = await harness([answers("Hello")])
    await Effect.runPromise(Effect.gen(function* () {
      const sessions = yield* Sessions
      yield* send("m1", "Hello")
      yield* idle(1)
      const pause = yield* pauseLookup(served, 1)
      const delayed = yield* Effect.fork(send("m2", "Slow", bigModel, "full"))
      yield* pause.entered
      yield* sessions.setConfig({ sessionId, change: { field: "mode", mode: "read_only" } })
      yield* pause.release
      yield* Fiber.join(delayed)
      const latest = yield* idle(2)
      expect(latest.config.mode).toBe("read_only")
      expect(latest.config.model).toEqual(Option.some(bigModel))
    }).pipe(Effect.provide(layer)))
  })

  it("recovers when a steer interrupts the step config lookup", async () => {
    const { layer, served, requests } = await harness([answers("Done")])
    // Normally Send now wakes backoff here. Force the lane interruption at this boundary.
    const steer = vi.spyOn(Commands, "sendNow").mockReturnValueOnce(() => Effect.succeed({
      events: [], interrupts: [TurnWorker], result: Either.right("interrupted" as const),
    }))
    try {
      await Effect.runPromise(Effect.gen(function* () {
        const sessions = yield* Sessions
        const pause = yield* pauseLookup(served, 2)
        yield* send("m1", "First")
        yield* pause.entered
        yield* send("m2", "Second", bigModel)
        yield* sessions.sendNow(sessionId, MessageId.make("m2"))
        const view = yield* idle(2)
        expect(view.transcript.pending).toHaveLength(0)
        const calls = yield* Ref.get(requests)
        expect(calls).toHaveLength(1)
        expect(calls[0]!.model).toEqual(Option.some(bigModel))
      }).pipe(Effect.provide(layer)))
    } finally {
      steer.mockRestore()
    }
  })

  it.each([false, true])("uses the latest pending send across a deferred step lookup (withdrawn: %s)", async withdrawn => {
    const { layer, served, requests } = await harness([answers("Hello")])
    await Effect.runPromise(Effect.gen(function* () {
      const sessions = yield* Sessions
      const pause = yield* pauseLookup(served, 2)
      yield* send("m1", "First")
      yield* pause.entered
      yield* send("m2", "Second", bigModel)
      if (withdrawn) yield* sessions.withdraw(sessionId, MessageId.make("m2"))
      yield* pause.release
      const view = yield* until(v => !v.session.running)
      expect(view.config.model).toEqual(Option.some(bigModel))
      expect((yield* Ref.get(requests))[0]!.model).toEqual(Option.some(withdrawn ? model : bigModel))
    }).pipe(Effect.provide(layer)))
  })

  it("deduplicates accepted sends and keeps single-field config updates isolated", async () => {
    const { layer } = await harness([answers("Done")])
    await Effect.runPromise(Effect.gen(function* () {
      const sessions = yield* Sessions
      yield* send("m1", "Hello", model, "read_only")
      yield* idle(1)
      yield* sessions.setConfig({ sessionId, change: { field: "reasoningEffort", reasoningEffort: "high" } })
      yield* send("m1", "Hello", bigModel, "full")
      const after = yield* idle(1)
      expect(after.config.mode).toBe("read_only")
      expect(after.config.reasoningEffort).toEqual(Option.some("high"))
    }).pipe(Effect.provide(layer)))
  })

  it("seeds the first send and replays mode transitions once at their original boundaries", async () => {
    const { layer, requests } = await harness([answers("Done")])
    const turn = (n: number, mode: "full" | "read_only") => Effect.runPromise(Effect.gen(function* () {
      const sessions = yield* Sessions
      if (n === 3) yield* sessions.setConfig({ sessionId, change: { field: "mode", mode } })
      yield* sessions.send({ sessionId, messageId: MessageId.make(`m${n}`), text: `Message ${n}`, uploads: [], savedBlobs: [], mentions: [],
        model, mode, cwd: Option.none(), reasoningEffort: Option.none(), settings })
      expect((yield* idle(n)).config).toEqual(config(mode))
    }).pipe(Effect.provide(layer)))
    await turn(1, "read_only")
    await turn(2, "read_only")
    await turn(3, "full")
    const all = Effect.runSync(Ref.get(requests))
    expect(all).toHaveLength(3)
    for (const [index, request] of all.entries()) {
      expect(JSON.stringify(request.messages).match(/Read-only mode is now enabled/g)).toHaveLength(1)
      expect(request.tools).toEqual(all[0]!.tools)
      if (index > 0) {
        const prefix = all[index - 1]!.messages
        expect(JSON.stringify(request.messages.slice(0, prefix.length))).toEqual(JSON.stringify(prefix))
      }
    }
    expect(JSON.stringify(all[2]!.messages.at(-1))).toContain("Read-only mode is now disabled")
  })
})

describe("turn control", () => {
  it("uses the capabilities the loaded model is served with, without showing a model switch", async () => {
    const { layer, served: servedState } = await harness([answers("One."), answers("Two.")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "First")
      const first = yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "step"))
      servedState.contextLength = 16384
      yield* send("m2", "Second")
      const second = yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
      return { first, second }
    }).pipe(Effect.provide(layer))))
    expect(view.first.context.limit).toEqual(Option.some(32768))
    expect(view.second.context.limit).toEqual(Option.some(16384))
    expect(view.second.transcript.entries.some((entry) => entry._tag === "model_switched")).toBe(false)
  })

  it("identifies the finished reply in the sidebar without returning the transcript", async () => {
    const { layer } = await harness([answers("Done.")])
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Hi")
      const view = yield* until(v => !v.session.running && v.transcript.entries.some(entry => entry._tag === "step"))
      const step = view.transcript.entries.at(-1)
      const sessions = yield* Sessions
      const summary = (yield* sessions.list(0, 1)).sessions[0]!
      expect(summary.replyId).toBeDefined()
      expect(summary.replyId).toBe(step?._tag === "step" && step.turnId)
    }).pipe(Effect.provide(layer))))
    const cold = await Effect.runPromise(Effect.flatMap(Sessions, sessions => sessions.list(0, 1)).pipe(Effect.provide(layer)))
    expect(cold.sessions[0]!.replyId).toBeDefined()
  })

  it("stops a running step by turnId, keeps its partial output, and returns pending messages", async () => {
    const { layer, requests } = await harness([hangs("Working on it"), answers("Done.")])
    const result = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Start something long")
      const active = yield* until(streaming)
      const turnId = Option.getOrThrow(active.activeTurnId)
      yield* send("m2", "Also do this")
      yield* until((v) => v.transcript.pending.length === 1)
      const returned = yield* Effect.flatMap(Sessions, (sessions) => sessions.stop(sessionId, turnId))
      const stopped = yield* until((view) => !view.session.running && view.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "stopped"))
      expect((yield* (yield* Sessions).list(0, 1)).sessions[0]?.replyId).toBeUndefined()
      return { returned, stopped }
    }).pipe(Effect.provide(layer))))
    expect(result.returned.map((message) => partText(message.parts))).toEqual(["Also do this"])
    expect(result.stopped.transcript.pending).toHaveLength(0)
    const step = result.stopped.transcript.entries.find((entry) => entry._tag === "step")
    expect(step?._tag === "step" && Option.exists(step.end, (end) => end.outcome._tag === "interrupted")).toBe(true)
    expect(Effect.runSync(Ref.get(requests))).toHaveLength(1)
  })

  it("Send now ends the running step with steered outcome and delivers the message in the next one", async () => {
    const { layer, requests } = await harness([hangs("Reading lots of files"), answers("Okay, switching to that.")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Read every file")
      yield* until(streaming)
      yield* send("m2", "Actually, stop and summarize")
      yield* until((current) => current.transcript.pending.length === 1)
      yield* Effect.flatMap(Sessions, (sessions) => sessions.sendNow(sessionId, MessageId.make("m2")))
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    const steps = view.transcript.entries.filter((entry) => entry._tag === "step")
    expect(steps[0]?._tag === "step" && Option.exists(steps[0].end, (end) => end.outcome._tag === "steered")).toBe(true)
    expect(view.transcript.entries.filter((entry) => entry._tag === "user").map((entry) => entry._tag === "user" ? partText(entry.parts) : "")).toEqual(["Read every file", "Actually, stop and summarize"])
    const second = Effect.runSync(Ref.get(requests))[1]!
    const contentOf = (content: unknown) => typeof content === "string" ? content : Option.isOption(content) ? String(Option.getOrElse(content, () => "")) : ""
    const texts = (second.messages as ReadonlyArray<{ role: string; content: unknown }>).map((message) => `${message.role}:${contentOf(message.content)}`)
    expect(texts).toContain("assistant:Reading lots of files")
    expect(texts.at(-1)).toBe("user:Actually, stop and summarize")
  })

  it("Send now during retry backoff cancels sleep and starts the next step immediately without bogus step_ended", async () => {
    const failOnce = Effect.runSync(Deferred.make<void>())
    Effect.runSync(Deferred.succeed(failOnce, undefined))
    const transient: Script = { chunks: [], hang: false, failWhen: failOnce, failure: { type: "server", message: "transient", retryable: true } }
    const { layer, requests } = await harness([transient, answers("Recovered immediately.")])
    const started = Date.now()
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "First try")
      // Wait until retry backoff is active (live.retryAt is Some)
      yield* until((current) => Option.isSome(current.live.retryAt))
      yield* send("m2", "Hurry up")
      yield* until((current) => current.transcript.pending.length === 1)
      yield* Effect.flatMap(Sessions, (sessions) => sessions.sendNow(sessionId, MessageId.make("m2")))
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    expect(Date.now() - started).toBeLessThan(2000)
    const steps = view.transcript.entries.filter((entry) => entry._tag === "step")
    expect(steps).toHaveLength(2)
    expect(steps[0]?._tag === "step" && Option.exists(steps[0].end, (e) => e.outcome._tag === "failed")).toBe(true)
    expect(steps[1]?._tag === "step" && Option.exists(steps[1].end, (e) => e.outcome._tag === "completed")).toBe(true)
    expect(JSON.stringify(Effect.runSync(Ref.get(requests))[1]!.messages)).toContain("Hurry up")
  })

  it("answers a message sent during a turn that then fails, in a new turn", async () => {
    const failing = Effect.runSync(Deferred.make<void>())
    const { layer, requests } = await harness([{ chunks: [chunk({ content: "Starting" })], hang: false, failWhen: failing }, answers("Here is the other thing.")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Do the first thing")
      yield* until(streaming)
      yield* send("m2", "And the other thing")
      yield* until((current) => current.transcript.pending.length === 1)
      yield* Deferred.succeed(failing, undefined)
      return yield* until((current) => !current.session.running && current.transcript.pending.length === 0 && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    const steps = view.transcript.entries.filter((entry) => entry._tag === "step")
    expect(steps[0]?._tag === "step" && Option.exists(steps[0].end, (end) => end.outcome._tag === "failed")).toBe(true)
    expect(steps[1]?._tag === "step" && steps[1].turnId !== steps[0]?.turnId).toBe(true)
    expect(JSON.stringify(Effect.runSync(Ref.get(requests))[1]!.messages.at(-1))).toContain("And the other thing")
  })

  it("ends a turn with compaction_failed when the engine refuses a first message as too long (no fake second step)", async () => {
    const { layer, requests } = await harness([tooLong])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "A very long first message")
      return yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "compaction_failed"))
    }).pipe(Effect.provide(layer))))
    expect(Effect.runSync(Ref.get(requests))).toHaveLength(1)
    expect(view.transcript.entries.filter((entry) => entry._tag === "step")).toHaveLength(1)
  })

  it("tries the next message once after a first message that was too long, instead of failing turns forever", async () => {
    const { layer } = await harness([tooLong])
    const failures = (view: SessionView) => view.transcript.entries.filter((entry) => entry._tag === "notice" && entry.kind === "compaction_failed").length
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "A very long first message")
      yield* until((current) => !current.session.running && failures(current) === 1)
      yield* send("m2", "hi")
      return yield* until((current) => !current.session.running && failures(current) > 1)
    }).pipe(Effect.provide(layer))))
    expect(failures(view)).toBe(2)
    expect(view.transcript.pending).toHaveLength(0)
    expect(view.transcript.entries.filter((entry) => entry._tag === "step")).toHaveLength(2)
  })

  it("answers after a first message that was too long once the model has room for it", async () => {
    const { layer, requests } = await harness([tooLong, answers("Plenty of room now.")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "A very long first message")
      yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "notice"))
      yield* send("m2", "And now?", bigModel)
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    const steps = view.transcript.entries.filter((entry) => entry._tag === "step")
    expect(steps[1]?._tag === "step" && Option.exists(steps[1].end, (end) => end.outcome._tag === "completed")).toBe(true)
    // Transcript retains the failed first message + notice while the prompt window drops the unaccepted oversized message.
    expect(view.transcript.entries.some((entry) => entry._tag === "user" && partText(entry.parts) === "A very long first message")).toBe(true)
    expect(view.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "compaction_failed")).toBe(true)
    const secondMessages = JSON.stringify(Effect.runSync(Ref.get(requests))[1]!.messages)
    expect(secondMessages).toContain("And now?")
    expect(secondMessages).not.toContain("A very long first message")
  })

  it("recovers on the same model after an oversized first message fails compaction, without duplicate overflow calls", async () => {
    const oversized = `OVERSIZED_FIRST_${"z".repeat(4000)}`
    const { layer, requests } = await harness([tooLong, answers("Recovered on same model.")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", oversized, model)
      yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "compaction_failed"))
      expect((yield* Ref.get(requests))).toHaveLength(1)
      yield* send("m2", "Short follow-up", model)
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    const all = Effect.runSync(Ref.get(requests))
    expect(all).toHaveLength(2)
    const secondMessages = JSON.stringify(all[1]!.messages)
    expect(secondMessages).toContain("Short follow-up")
    expect(secondMessages).not.toContain("OVERSIZED_FIRST_")
    expect(view.transcript.entries.some((entry) => entry._tag === "user" && partText(entry.parts).includes("OVERSIZED_FIRST_"))).toBe(true)
    expect(view.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "compaction_failed")).toBe(true)
  })

  it("rolls back only the unaccepted oversized message after compacting prior history, preserving the summary", async () => {
    // Exceed compactionTailTokens(32768) (~4681 tokens) so forced compaction summarizes both m0 and a0 into summary(through: a0).
    const oversized = `OVERSIZED_SECOND_${"q".repeat(16_000)}`
    const { layer, requests, root } = await harness([
      answers("Reply to m0."),
      tooLong,
      answers("Compact summary of m0 and a0."),
      tooLong,
      answers("Recovered with summary intact."),
    ])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m0", "Initial message m0")
      yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 1)
      yield* send("m1", oversized)
      yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "compaction_failed"))
      yield* send("m2", "Short m2 after failure")
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 4)
    }).pipe(Effect.provide(layer))))
    const all = Effect.runSync(Ref.get(requests))
    expect(all).toHaveLength(5)
    const m2Messages = JSON.stringify(all[4]!.messages)
    expect(m2Messages).toContain("Compact summary of m0 and a0.")
    expect(m2Messages).toContain("Short m2 after failure")
    expect(m2Messages).not.toContain("OVERSIZED_SECOND_")
    expect(m2Messages).not.toContain("Initial message m0")
    expect(view.transcript.entries.some((entry) => entry._tag === "user" && partText(entry.parts).includes("OVERSIZED_SECOND_"))).toBe(true)

    // Session reload from events.sqlite folds identically (summary preserved, oversized m1 excluded).
    const reloaded = await harness([answers("After reload.")], 32768, [], root)
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m3", "After reload question")
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 5)
    }).pipe(Effect.provide(reloaded.layer))))
    const reloadedCalls = Effect.runSync(Ref.get(reloaded.requests))
    expect(reloadedCalls).toHaveLength(1)
    const reloadedMessages = JSON.stringify(reloadedCalls[0]!.messages)
    expect(reloadedMessages).toContain("Compact summary of m0 and a0.")
    expect(reloadedMessages).toContain("After reload question")
    expect(reloadedMessages).not.toContain("OVERSIZED_SECOND_")
  })

  it("does not roll back a turn's user message after assistant progress, and skips zero-reduction compaction retries", async () => {
    const folder = await mkdtemp(join(tmpdir(), "magnitude-agent-progress-"))
    const filePath = join(folder, "note.txt")
    await writeFile(filePath, "small file content")
    const readCall = { index: 0, id: "r0", type: "function", function: { name: "read", arguments: JSON.stringify({ path: filePath }) } }
    // Call 0: step 1 emits tool call -> assistant progress committed.
    // Call 1: step 2 fails context_exceeded -> forced compaction of m1.
    // Call 2: compaction fails context_exceeded; m1 is tiny so half-budget fitForSummary produces zero reduction -> skips doomed retry!
    // Call 3: follow-up m2 sees m1 + assistant progress still intact.
    const { layer, requests } = await harness([
      { chunks: [chunk({ content: "Reading note", tool_calls: [readCall] }), chunk({}, "tool_calls")], hang: false },
      tooLong,
      tooLong,
      answers("Kept m1 and progress."),
    ])
    try {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        yield* send("m1", "KEEP_THIS_PROGRESS_PROMPT")
        yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "compaction_failed"))
        // Exactly 3 calls (step 1 + step 2 overflow + 1 compaction attempt; zero-reduction retry skipped).
        expect((yield* Ref.get(requests))).toHaveLength(3)
        yield* send("m2", "Continue after progress")
        return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 3)
      }).pipe(Effect.provide(layer))))
      const all = Effect.runSync(Ref.get(requests))
      expect(all).toHaveLength(4)
      const nextMessages = JSON.stringify(all[3]!.messages)
      expect(nextMessages).toContain("KEEP_THIS_PROGRESS_PROMPT")
      expect(nextMessages).toContain("Reading note")
      expect(nextMessages).toContain("Continue after progress")
    } finally {
      await rm(folder, { recursive: true, force: true })
    }
  })

  it("withdraws a pending message back to the composer", async () => {
    const { layer } = await harness([hangs("Busy")])
    const result = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "First")
      const active = yield* until(streaming)
      const turnId = Option.getOrThrow(active.activeTurnId)
      yield* send("m2", "Second thought")
      yield* until((view) => view.transcript.pending.length === 1)
      const withdrawn = yield* Effect.flatMap(Sessions, (sessions) => sessions.withdraw(sessionId, MessageId.make("m2")))
      const view = yield* until((current) => current.transcript.pending.length === 0)
      const again = yield* Effect.flatMap(Sessions, (sessions) => sessions.withdraw(sessionId, MessageId.make("m2")))
      yield* Effect.flatMap(Sessions, (sessions) => sessions.stop(sessionId, turnId))
      return { withdrawn, again, view }
    }).pipe(Effect.provide(layer))))
    expect(partText(result.withdrawn.parts)).toBe("Second thought")
    expect(result.again).toEqual(result.withdrawn)
    expect(result.view.transcript.pending).toHaveLength(0)
  })

  it("a repeated Stop(turnId) returns the frozen withdrawn set and leaves a later turn running", async () => {
    const { layer } = await harness([hangs("First"), hangs("Second")])
    const result = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const stop = (id: TurnId) => Effect.flatMap(Sessions, (sessions) => sessions.stop(sessionId, id))
      yield* send("m1", "Start")
      const firstActive = yield* until(streaming)
      const turn1 = Option.getOrThrow(firstActive.activeTurnId)
      yield* send("m2", "Also this")
      yield* until((v) => v.transcript.pending.length === 1)
      const first = yield* stop(turn1)
      yield* until((view) => !view.session.running)
      yield* send("m3", "Start again")
      const secondActive = yield* until((view) => view.session.running && view.live.text.join("").includes("Second"))
      const turn2 = Option.getOrThrow(secondActive.activeTurnId)
      const repeated = yield* stop(turn1)
      yield* Effect.sleep("200 millis")
      const running = yield* until((view) => view.session.running)
      yield* stop(turn2)
      return { first, repeated, running }
    }).pipe(Effect.provide(layer))))
    expect(result.first.map((message) => partText(message.parts))).toEqual(["Also this"])
    expect(result.repeated).toEqual(result.first)
    expect(result.running.session.running).toBe(true)
  })

  it("pauses a turn after 100 tool calls and continues in a new turn when the user writes", async () => {
    const empty = await mkdtemp(join(tmpdir(), "magnitude-agent-empty-"))
    const globs = { chunks: [chunk({ tool_calls: [{ index: 0, id: "g", type: "function", function: { name: "glob", arguments: JSON.stringify({ pattern: "*.nothing", path: empty }) } }] }), chunk({}, "tool_calls")], hang: false }
    const { layer, requests } = await harness([globs])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Keep searching.")
      yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "tool_limit"), "25 seconds")
      yield* send("m2", "Go on.")
      return yield* until((current) => current.transcript.entries.filter((entry) => entry._tag === "user").length === 2 && current.transcript.entries.filter((entry) => entry._tag === "step").length > 100, "25 seconds")
    }).pipe(Effect.provide(layer))))
    const steps = view.transcript.entries.filter((entry) => entry._tag === "step")
    expect(steps.slice(0, 100).every((entry) => entry._tag === "step" && entry.toolCalls.length === 1)).toBe(true)
    expect(view.transcript.entries.findIndex((entry) => entry._tag === "notice" && entry.kind === "tool_limit")).toBeGreaterThan(view.transcript.entries.findIndex((entry) => entry === steps[99]))
    expect(Effect.runSync(Ref.get(requests)).length).toBeGreaterThan(100)
  }, 30_000)

  it("keeps a step that reads many large files within the context, so it can still be summarized", async () => {
    const contextLength = 40_000
    const folder = await mkdtemp(join(tmpdir(), "magnitude-agent-files-"))
    const files = await Promise.all(Array.from({ length: 12 }, async (_, index) => {
      const path = join(folder, `part${index}.txt`)
      await Bun.write(path, Array.from({ length: 400 }, (_, line) => `line ${line} of file ${index} with some words to fill it out`).join("\n"))
      return path
    }))
    const calls = files.map((path, index) => ({ index, id: `call-${index}`, type: "function", function: { name: "read", arguments: JSON.stringify({ path }) } }))
    const { layer, requests } = await harness([{ chunks: [chunk({ tool_calls: calls }), chunk({}, "tool_calls")], hang: false }, answers("Read them all.")], contextLength)
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Read all twelve files.")
      yield* until((view) => !view.session.running && view.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    const all = Effect.runSync(Ref.get(requests))
    const followUp = JSON.stringify(all[1]!.messages)
    expect(followUp.length / 3).toBeLessThan(contextLength)
    expect(followUp).toContain("Output truncated; full output saved at")
  })

  it("stops a step in its first of three calls: that call stopped, the others not run, the step interrupted", async () => {
    const shell = (index: number, command: string) => ({ index, id: `s${index}`, type: "function", function: { name: "shell", arguments: JSON.stringify({ command }) } })
    const calls = { chunks: [chunk({ tool_calls: [shell(0, "sleep 20"), shell(1, "echo b"), shell(2, "echo c")] }), chunk({}, "tool_calls")], hang: false }
    const { layer, requests } = await harness([calls, answers("unused")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Run these")
      const active = yield* until((current) => current.transcript.entries.some((entry) => entry._tag === "step" && entry.toolCalls.some((call) => Option.isSome(call.started))))
      const turnId = Option.getOrThrow(active.activeTurnId)
      yield* Effect.flatMap(Sessions, (sessions) => sessions.stop(sessionId, turnId))
      return yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "step" && Option.isSome(entry.end)))
    }).pipe(Effect.provide(layer))))
    const step = view.transcript.entries.find((entry) => entry._tag === "step")
    if (step?._tag !== "step") throw new Error("no step")
    expect(step.toolCalls.map((call) => [Option.isSome(call.started), Option.map(call.end, (end) => end.outcome._tag)])).toEqual([
      [true, Option.some("interrupted")],
      [false, Option.some("interrupted")],
      [false, Option.some("interrupted")],
    ])
    expect(Option.exists(step.end, (end) => end.outcome._tag === "interrupted")).toBe(true)
    expect(Effect.runSync(Ref.get(requests))).toHaveLength(1)
  })

  it("stops generation after a complete call: that call is kept as not run, the one still arriving is dropped", async () => {
    const complete = { index: 0, id: "s0", type: "function", function: { name: "shell", arguments: JSON.stringify({ command: "echo a" }) } }
    const partial = { index: 1, id: "s1", type: "function", function: { name: "shell", arguments: "{\"comm" } }
    const generating = { chunks: [chunk({ content: "Running two" }), chunk({ tool_calls: [complete] }), chunk({ tool_calls: [partial] })], hang: true }
    const { layer, requests } = await harness([generating, answers("Fine.")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Run two commands")
      const active = yield* until(streaming)
      const turnId = Option.getOrThrow(active.activeTurnId)
      yield* Effect.sleep("200 millis")
      yield* Effect.flatMap(Sessions, (sessions) => sessions.stop(sessionId, turnId))
      yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "step" && Option.isSome(entry.end)))
      yield* send("m2", "Go on")
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    const step = view.transcript.entries.find((entry) => entry._tag === "step")
    if (step?._tag !== "step") throw new Error("no step")
    expect(step.toolCalls.map((call) => [Option.isSome(call.started), Option.map(call.end, (end) => end.outcome._tag)])).toEqual([[false, Option.some("interrupted")]])
    const next = JSON.stringify(Effect.runSync(Ref.get(requests))[1]!.messages)
    expect(next).toContain("echo a")
    expect(next).toContain("[Not run: interrupted before it started.]")
    expect(next).not.toContain("comm\\\"")
  })

  it("Send now during a call stops it, skips the rest, and delivers the message in the next step", async () => {
    const shell = (index: number, command: string) => ({ index, id: `s${index}`, type: "function", function: { name: "shell", arguments: JSON.stringify({ command }) } })
    const calls = { chunks: [chunk({ tool_calls: [shell(0, "sleep 20"), shell(1, "echo b")] }), chunk({}, "tool_calls")], hang: false }
    const { layer, requests } = await harness([calls, answers("Switching.")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Run these")
      yield* until((current) => current.transcript.entries.some((entry) => entry._tag === "step" && entry.toolCalls.some((call) => Option.isSome(call.started))))
      yield* send("m2", "Never mind")
      yield* until((current) => current.transcript.pending.length === 1)
      yield* Effect.flatMap(Sessions, (sessions) => sessions.sendNow(sessionId, MessageId.make("m2")))
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    const first = view.transcript.entries.find((entry) => entry._tag === "step")
    if (first?._tag !== "step") throw new Error("no step")
    expect(first.toolCalls.map((call) => [Option.isSome(call.started), Option.map(call.end, (end) => end.outcome._tag)])).toEqual([
      [true, Option.some("interrupted")],
      [false, Option.some("interrupted")],
    ])
    expect(Option.exists(first.end, (end) => end.outcome._tag === "steered")).toBe(true)
    const second = JSON.stringify(Effect.runSync(Ref.get(requests))[1]!.messages)
    expect(second).toContain("[Stopped before it finished.]")
    expect(second).toContain("Never mind")
  })

  it("runs a step's calls in order and ends the step after the last", async () => {
    const shell = (index: number, command: string) => ({ index, id: `s${index}`, type: "function", function: { name: "shell", arguments: JSON.stringify({ command }) } })
    const calls = { chunks: [chunk({ tool_calls: [shell(0, "echo one"), shell(1, "echo two")] }), chunk({}, "tool_calls")], hang: false }
    const { layer, requests } = await harness([calls, answers("Both ran.")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Run both")
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
    }).pipe(Effect.provide(layer))))
    const first = view.transcript.entries.find((entry) => entry._tag === "step")
    if (first?._tag !== "step") throw new Error("no step")
    expect(first.toolCalls.map((call) => Option.exists(call.end, (end) => end.outcome._tag === "completed"))).toEqual([true, true])
    expect(Option.exists(first.end, (end) => end.outcome._tag === "completed")).toBe(true)
    const followUp = JSON.stringify(Effect.runSync(Ref.get(requests))[1]!.messages)
    expect(followUp.indexOf("one")).toBeLessThan(followUp.indexOf("two"))
  })

  it("summarizes before the next step when one step's tool results carry the conversation past the limit", async () => {
    const contextLength = 200_000
    const folder = await mkdtemp(join(tmpdir(), "magnitude-agent-crossing-"))
    const files = await Promise.all(Array.from({ length: 12 }, async (_, index) => {
      const path = join(folder, `chunk${index}.txt`)
      await Bun.write(path, Array.from({ length: 1000 }, (_, line) => `chunk ${index} line ${line} with words to make it long enough`).join("\n"))
      return path
    }))
    const calls = files.map((path, index) => ({ index, id: `c${index}`, type: "function", function: { name: "read", arguments: JSON.stringify({ path }) } }))
    const { layer, requests } = await harness([answers("Hello."), { chunks: [chunk({ tool_calls: calls }), chunk({}, "tool_calls")], hang: false }, answers("SUMMARY: read twelve chunks."), answers("Done reading.")], contextLength)
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Hi")
      yield* until((view) => !view.session.running && view.transcript.entries.some((entry) => entry._tag === "step"))
      yield* send("m2", "Read all twelve chunks.")
      yield* until((view) => !view.session.running && view.transcript.entries.some((entry) => entry._tag === "compaction" && Option.isSome(entry.end)), "20 seconds")
    }).pipe(Effect.provide(layer))))
    const all = Effect.runSync(Ref.get(requests))
    expect(JSON.stringify(all[2]!.messages.at(-1))).toContain("Write a summary")
    expect(JSON.stringify(all[3]!.messages)).toContain("SUMMARY: read twelve chunks.")
  })

  it("drops a summary decided at the end of a turn when the next turn switches to a model with room for it", async () => {
    const { layer, requests } = await harness([answers("First answer."), answers("A long answer. ".repeat(1000)), answers("Plenty of room now.")], 4000)
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "First question")
      yield* until((current) => !current.session.running && current.transcript.entries.length >= 2)
      yield* send("m2", "Explain at length")
      yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
      yield* send("m3", "And now?", bigModel)
      return yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 3)
    }).pipe(Effect.provide(layer))))
    expect(view.transcript.entries.some((entry) => entry._tag === "compaction")).toBe(false)
    expect(Effect.runSync(Ref.get(requests))).toHaveLength(3)
  })

  it("compacts a conversation that outgrew the context, keeping the newest messages verbatim and excluding the retained tail from the summary request", async () => {
    const TAIL_UNIQUE = "RETAINED_TAIL_UNIQUE_TOKEN_7741"
    const { layer, requests } = await harness([
      answers("First answer."),
      answers(`Second answer with ${TAIL_UNIQUE}.`),
      answers("SUMMARY: the user asked earlier things."),
      answers("Third answer."),
    ], 4000)
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "First question " + "with older background ".repeat(400))
      yield* until((current) => !current.session.running && current.transcript.entries.length >= 2)
      yield* send("m2", `Second question before ${TAIL_UNIQUE}`)
      yield* until((current) => !current.session.running && current.transcript.entries.length >= 4)
      yield* send("m3", "Third question " + "with a lot of detail ".repeat(800))
      return yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "compaction" && Option.isSome(entry.end)) && current.transcript.entries.filter((entry) => entry._tag === "step").length === 3)
    }).pipe(Effect.provide(layer))))
    const compaction = view.transcript.entries.find((entry) => entry._tag === "compaction")
    expect(compaction?._tag === "compaction" && Option.exists(compaction.end, (end) => end.outcome._tag === "completed")).toBe(true)
    const all = Effect.runSync(Ref.get(requests))
    expect(all).toHaveLength(4)
    const summaryJson = JSON.stringify(all[2]!.messages)
    // Summary request preserves the prefix of the earlier conversation up to `through`, NEVER includes the retained tail!
    expect(summaryJson).toContain("First question")
    expect(summaryJson).not.toContain(TAIL_UNIQUE)
    expect(JSON.stringify(all[2]!.messages.at(-1))).toContain("Write a summary")
    // Post-compaction request contains the summary AND the retained tail exactly once (not duplicated!).
    const lastJson = JSON.stringify(all[3]!.messages)
    expect(lastJson).toContain("SUMMARY: the user asked earlier things.")
    expect(lastJson.split(TAIL_UNIQUE).length - 1).toBe(2) // once in m2 user message, once in s2 assistant reply — NOT in summary!
    expect(lastJson).toContain("Third question")
  })

  it("never strands a turn running when a pending message is withdrawn at the step-end boundary (Finding 4)", async () => {
    const releaseFinish = Deferred.unsafeMake<void>(undefined as never)
    const root = await mkdtemp(join(tmpdir(), "magnitude-agent-withdraw-race-"))
    const inference = AgentInference.of({
      models: Effect.sync(() => modelsWith(32768)),
      generate: () => Stream.concat(
        Stream.fromIterable([chunk({ content: "Finishing..." })]),
        Stream.unwrap(Effect.as(Deferred.await(releaseFinish), Stream.fromIterable([chunk({}, "stop")]))),
      ),
    })
    const layer = SessionsLive.pipe(Layer.provide(Layer.mergeAll(
      SessionStoreLive.pipe(Layer.provide(Layer.mergeAll(Layer.succeed(GlobalStorage, makeGlobalStorage({ root })), BunSqliteDriverLayer, BunContext.layer))),
      Layer.succeed(AgentInference, inference),
      Layer.succeed(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
      Layer.succeed(SessionListObserver, { changed: Effect.void }),
      Layer.succeed(AgentSkills, { offered: Effect.succeed([]) }),
      BunContext.layer,
    )))

    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Start work")
      yield* until((current) => current.session.running && current.transcript.entries.some((e) => e._tag === "step"))
      // Queue m2 while step 1 is streaming.
      yield* send("m2", "Queued message to withdraw right at finish")
      yield* until((current) => current.transcript.pending.some((p) => p.id === MessageId.make("m2")))
      // Race withdrawal and step completion simultaneously!
      yield* Effect.all([
        Deferred.succeed(releaseFinish, undefined),
        Effect.flatMap(Sessions, (sessions) => sessions.withdraw(sessionId, MessageId.make("m2"))),
      ], { concurrency: "unbounded" })
      // Regardless of ordering, the turn MUST settle to idle (never stranded running with no scheduled step).
      return yield* until((current) => !current.session.running, "5 seconds")
    }).pipe(Effect.provide(layer))))
    expect(view.session.running).toBe(false)
    expect(view.transcript.pending).toHaveLength(0)
  })

  it("cleans orphan .tmp files on idle session open and gives only the accepted concurrent retry ownership of blobs and settings (Finding 5)", async () => {
    const { layer, requests, root } = await harness([answers("Done.")], 32768)
    const dupId = MessageId.make("dup-msg-1")
    const uploadA = { type: "raw_text_file" as const, data: Buffer.from("PAYLOAD_A").toString("base64"), filename: "a.txt" }
    const uploadB = { type: "raw_text_file" as const, data: Buffer.from("PAYLOAD_B").toString("base64"), filename: "b.txt" }

    // 1. Seed an orphan `.tmp` file in an idle session's `blobs/` directory BEFORE opening it!
    const blobsDir = join(root, "sessions", sessionId, "blobs")
    await mkdir(blobsDir, { recursive: true })
    await writeFile(join(blobsDir, "crashed-idle-upload.tmp"), "partial")

    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const sessions = yield* Sessions
      // 2. Fire two concurrent retries with the SAME messageId, different uploads, and different models!
      yield* Effect.all([
        sessions.send({
          sessionId,
          messageId: dupId,
          text: "hello A",
          uploads: [uploadA],
          savedBlobs: [],
          mentions: [],
          model,
          mode: "full", cwd: Option.none(), reasoningEffort: Option.none(),
          settings,
        }),
        sessions.send({
          sessionId,
          messageId: dupId,
          text: "hello B",
          uploads: [uploadB],
          savedBlobs: [],
          mentions: [],
          model: bigModel,
          mode: "full", cwd: Option.none(), reasoningEffort: Option.none(),
          settings,
        }),
      ], { concurrency: "unbounded" })
      return yield* until((current) => !current.session.running && current.transcript.entries.some((e) => e._tag === "step" && Option.isSome(e.end)))
    }).pipe(Effect.provide(layer))))

    // Exactly ONE user message persisted.
    const users = view.transcript.entries.filter((e) => e._tag === "user")
    expect(users).toHaveLength(1)
    const acceptedUser = users[0]!
    expect(acceptedUser._tag).toBe("user")
    const referencedBlobIds = acceptedUser._tag === "user"
      ? acceptedUser.parts.flatMap((p) => (p._tag === "file" ? [p.file.id] : []))
      : []
    expect(referencedBlobIds).toHaveLength(1)

    // `blobs/` contains ZERO `.tmp` files AND ONLY the single blob referenced by the accepted send (losing retry's blob removed!).
    const onDisk = await readdir(blobsDir)
    expect(onDisk).toEqual(referencedBlobIds)

    // The step's model matches whichever send actually won acceptance!
    const acceptedWasA = acceptedUser._tag === "user" && acceptedUser.parts.some((p) => p._tag === "text" && p.text.includes("hello A"))
    const sentReq = Effect.runSync(Ref.get(requests))[0]!
    expect(Option.getOrUndefined(sentReq.model)).toBe(acceptedWasA ? model : bigModel)
  })

  it("falls back cleanly to plain chat without tools when the model does not support tool calling", async () => {
    const { layer, requests } = await harness([answers("Hello without tools!")])
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      yield* send("m1", "Say hi", plainModel)
      return yield* until((current) => !current.session.running && current.transcript.entries.some((entry) => entry._tag === "step"))
    }).pipe(Effect.provide(layer))))
    const step = view.transcript.entries.find((entry) => entry._tag === "step")
    expect(step?._tag === "step" && Option.exists(step.end, (end) => end.outcome._tag === "completed")).toBe(true)
    const sent = Effect.runSync(Ref.get(requests))[0]!
    expect(Option.isNone(sent.tools)).toBe(true)
    expect(JSON.stringify(sent.messages[0])).toContain("You are Magnitude, a helpful assistant")
  })

  it("lets an idle queued follow-up surviving a service restart be withdrawn, edited, and resent with its attachment", async () => {
    const firstRun = await harness([hangs("Still replying...")])
    const upload = { type: "raw_text_file" as const, data: Buffer.from("attached note").toString("base64"), filename: "note.txt" }

    // 1. Send a message, queue a follow-up while replying, then shut down the service before the follow-up starts.
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const sessions = yield* Sessions
      yield* send("m1", "First message")
      yield* until(streaming)
      yield* sessions.send({
        sessionId,
        messageId: MessageId.make("m2"),
        text: "Queued before restart",
        uploads: [upload],
        savedBlobs: [],
        mentions: [],
        model,
        mode: "full",
        cwd: Option.none(),
        reasoningEffort: Option.none(),
        settings,
      })
      yield* until((current) => current.transcript.pending.length === 1)
    }).pipe(Effect.provide(firstRun.layer))))

    // 2. Restart the service against the same persisted session root and reopen the chat while idle.
    const restarted = await harness([answers("Handled edited follow-up.")], 32768, [], firstRun.root)
    const outcome = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const sessions = yield* Sessions
      const reopened = yield* until((current) => !current.session.running && current.transcript.pending.length === 1)
      expect(reopened.transcript.entries.some((entry) => entry._tag === "notice" && entry.kind === "closed")).toBe(true)

      // 3. Withdraw the surviving queued message while idle, verify idempotency and empty queue.
      const withdrawn = yield* sessions.withdraw(sessionId, MessageId.make("m2"))
      const withdrawnAgain = yield* sessions.withdraw(sessionId, MessageId.make("m2"))
      const afterWithdraw = yield* until((current) => !current.session.running && current.transcript.pending.length === 0)

      // 4. Edit and resend reusing the withdrawn message's saved blob.
      const savedBlobs = withdrawn.parts.flatMap((part) => (part._tag === "file" ? [part.file.id] : []))
      expect(savedBlobs).toHaveLength(1)
      yield* sessions.send({
        sessionId,
        messageId: MessageId.make("m3"),
        text: "Edited follow-up after restart",
        uploads: [],
        savedBlobs,
        mentions: [],
        model,
        mode: "full",
        cwd: Option.none(),
        reasoningEffort: Option.none(),
        settings,
      })
      const finished = yield* until((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length === 2)
      return { withdrawn, withdrawnAgain, afterWithdraw, finished }
    }).pipe(Effect.provide(restarted.layer))))

    expect(partText(outcome.withdrawn.parts)).toBe("Queued before restart")
    expect(outcome.withdrawnAgain).toEqual(outcome.withdrawn)
    expect(outcome.afterWithdraw.session.running).toBe(false)
    expect(outcome.afterWithdraw.transcript.pending).toHaveLength(0)
    expect(outcome.finished.transcript.pending).toHaveLength(0)
    const sentAfterRestart = Effect.runSync(Ref.get(restarted.requests))
    expect(sentAfterRestart).toHaveLength(1)
    const serialized = JSON.stringify(sentAfterRestart[0]!.messages)
    expect(serialized).toContain("Edited follow-up after restart")
    expect(serialized).toContain("attached note")
    expect(serialized).not.toContain("Queued before restart")
  })

  it("closeAll stops active turns and releases their inference activity holds immediately", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-agent-closeall-"))
    let activeHolds = 0
    const held = Effect.runSync(Deferred.make<void>())
    const inference = AgentInference.of({
      models: Effect.sync(() => modelsWith(32768)),
      generate: () => Stream.unwrap(Effect.as(Effect.never, Stream.empty)),
    })
    const layer = SessionsLive.pipe(Layer.provide(Layer.mergeAll(
      SessionStoreLive.pipe(Layer.provide(Layer.mergeAll(Layer.succeed(GlobalStorage, makeGlobalStorage({ root })), BunSqliteDriverLayer, BunContext.layer))),
      Layer.succeed(AgentInference, inference),
      Layer.succeed(InferenceObserver, {
        hold: Effect.acquireRelease(
          Effect.sync(() => { activeHolds += 1 }).pipe(Effect.zipRight(Deferred.succeed(held, undefined))),
          () => Effect.sync(() => { activeHolds -= 1 }),
        ).pipe(Effect.asVoid),
        record: () => Effect.void,
      }),
      Layer.succeed(SessionListObserver, { changed: Effect.void }),
      Layer.succeed(AgentSkills, { offered: Effect.succeed([]) }),
      BunContext.layer,
    )))

    try {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const sessions = yield* Sessions
        yield* send("m1", "Start a slow turn")
        yield* Deferred.await(held)
        expect(activeHolds).toBe(1)
        yield* sessions.closeAll
        expect(activeHolds).toBe(0)
      }).pipe(Effect.provide(layer))))
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })
})
