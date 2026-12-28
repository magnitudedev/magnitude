import { mkdir, mkdtemp, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Chunk, Effect, Layer, Option, Ref, Schema, Stream } from "effect"
import { describe, expect, it } from "vitest"
import * as Native from "@magnitudedev/icn-protocol/schemas"
import { MessageId, SessionId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import type { SessionView } from "@magnitudedev/acn-protocol/schemas/transcript"
import { GlobalStorage, makeGlobalStorage, SessionStoreLive } from "@magnitudedev/storage"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { applyDecodedPatch, compilePatchMap } from "@magnitudedev/utils/patch"
import { SessionView as SessionViewSchema } from "@magnitudedev/acn-protocol/schemas/transcript"
import { AgentInference, AgentSkills, InferenceObserver, SessionListObserver, Sessions, SessionsLive } from "../src"
import { answer, callTool, converse, type Message, textOf } from "./fixtures/session"

const model = ServingModelId.make("test-model")

const chunk = (delta: Record<string, unknown>, finish?: string, timings = false) => Schema.decodeUnknownSync(Native.ChatCompletionChunk)({
  id: "c", object: "chat.completion.chunk", created: 0, model: "test-model",
  choices: [{ index: 0, delta, ...(finish === undefined ? {} : { finish_reason: finish }) }],
  ...(timings ? { timings: { cache_n: 0, prompt_n: 10, prompt_ms: 1, predicted_n: 5, predicted_ms: 1, sampler_ms: 0, parser_ms: 0, prompt_per_second: 1, prompt_per_token_ms: 1, predicted_per_second: 1, predicted_per_token_ms: 1, time_to_first_token_ms: 1 } } : {}),
})

const models = Schema.decodeUnknownSync(Native.OpenAiModelsResponse)({
  object: "list",
  data: [{
    id: "test-model", object: "model", created: 0, owned_by: "local", name: "Test", description: "",
    context_length: 32768, supported_parameters: ["tools", "tool_choice"],
    architecture: { input_modalities: ["text"], output_modalities: ["text"] },
    top_provider: { context_length: 32768, is_moderated: false, max_completion_tokens: 4096 },
  }],
})

const scripted = (scripts: ReadonlyArray<ReadonlyArray<Native.ChatCompletionChunk>>, requests: Ref.Ref<ReadonlyArray<Native.ChatCompletionRequest>>) => {
  let call = 0
  return AgentInference.of({
    models: Effect.succeed(models),
    generate: (request) => Stream.unwrap(Effect.map(Ref.update(requests, (all) => [...all, request]), () => {
      const script = scripts[Math.min(call, scripts.length - 1)]!
      call += 1
      return Stream.fromIterable(script)
    })),
  })
}

const settings = { temperature: Option.none(), maxOutputTokens: Option.none(), topP: Option.none(), topK: Option.none(), minP: Option.none(), repetitionPenalty: Option.none(), presencePenalty: Option.none(), frequencyPenalty: Option.none(), seed: Option.none(), stop: [] }

describe("agent loop", () => {
  it("runs a tool call, feeds its result back, and goes idle after the answer", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-agent-"))
    const file = join(root, "notes.txt")
    await writeFile(file, "alpha\nbeta\ngamma\n")
    const requests = Ref.unsafeMake<ReadonlyArray<Native.ChatCompletionRequest>>([])
    const inference = scripted([
      [
        chunk({ role: "assistant", content: "Let me look." }),
        chunk({ tool_calls: [{ index: 0, id: "e1", type: "function", function: { name: "read", arguments: "" } }] }),
        chunk({ tool_calls: [{ index: 0, function: { arguments: JSON.stringify({ path: file }) } }] }),
        chunk({}, "tool_calls", true),
      ],
      [chunk({ content: "The file has three lines." }), chunk({}, "stop", true)],
    ], requests)
    const layer = SessionsLive.pipe(Layer.provide(Layer.mergeAll(
      SessionStoreLive.pipe(Layer.provide(Layer.mergeAll(Layer.succeed(GlobalStorage, makeGlobalStorage({ root })), BunSqliteDriverLayer, BunContext.layer))),
      Layer.succeed(AgentInference, inference),
      Layer.succeed(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
      Layer.succeed(SessionListObserver, { changed: Effect.void }),
      Layer.succeed(AgentSkills, { offered: Effect.succeed([]) }),
      BunContext.layer,
    )))
    const sessionId = SessionId.make("s1")
    const view = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const sessions = yield* Sessions
      yield* sessions.send({
        sessionId, messageId: MessageId.make("m1"), text: "What is in notes.txt?", uploads: [], savedBlobs: [], mentions: [],
        model, mode: "full", cwd: Option.none(), reasoningEffort: Option.none(), settings,
      })
      const compiled = compilePatchMap(SessionViewSchema)
      const events = sessions.watch(sessionId)
      const folded = yield* events.pipe(
        Stream.mapAccumEffect(Option.none<SessionView>(), (state, event) => Effect.gen(function* () {
          const next = event._tag === "state" ? event.view : event._tag === "patch" ? yield* applyDecodedPatch(Option.getOrThrow(state) as never, event.ops as never, compiled as never) : Option.getOrThrow(state)
          return [Option.some(next as SessionView), next as SessionView] as const
        })),
        Stream.takeUntil((current) => !current.session.running && current.transcript.entries.filter((entry) => entry._tag === "step").length >= 2),
        Stream.runCollect,
        Effect.timeout("10 seconds"),
      )
      return Chunk.toReadonlyArray(folded).at(-1)!
    }).pipe(Effect.provide(layer))))

    const steps = view.transcript.entries.filter((entry) => entry._tag === "step")
    expect(view.transcript.entries[0]?._tag).toBe("user")
    expect(steps).toHaveLength(2)
    const first = steps[0]!
    expect(first._tag === "step" && first.toolCalls[0]?.name).toBe("read")
    const call = first._tag === "step" ? first.toolCalls[0]! : undefined
    expect(Option.isSome(call!.end) && call!.end.value.outcome._tag).toBe("completed")
    const second = steps[1]!
    expect(second._tag === "step" && second.parts.map((part) => part.text).join("")).toBe("The file has three lines.")
    expect(view.session.running).toBe(false)
    expect(view.session.title).toBe("What is in notes.txt?")

    const all = Ref.get(requests).pipe(Effect.runSync)
    expect(all).toHaveLength(2)
    const toolMessage = (all[1]!.messages as ReadonlyArray<{ role: string; content: unknown }>).find((message) => message.role === "tool")
    expect(String(toolMessage?.content)).toContain("2: beta")
  })

  it("leads a model through every line of a file too long for one result once, past a line that is itself too long", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-agent-"))
    const file = join(root, "journal.txt")
    const lines = Array.from({ length: 400 }, (_, index) => index === 199 ? `giant ${"x".repeat(20_000)}` : `entry ${index + 1} ${"y".repeat(index % 120)}`)
    await writeFile(file, `${lines.join("\n")}\n`)
    const results = (request: Native.ChatCompletionRequest) => (request.messages as ReadonlyArray<Message>).filter((message) => message.role === "tool").map(textOf)
    const requests = await converse({
      root,
      turns: [{ text: "Read all of journal.txt.", requests: 6 }],
      scripts: [
        callTool("read-1", "read", { path: file }),
        (request) => {
          const next = /Continue reading with offset: (\d+)\]$/.exec(results(request).at(-1) ?? "")
          return next === null ? answer("Done.") : callTool(`read-${next[1]}`, "read", { path: file, offset: Number(next[1]) })
        },
      ],
    })
    const shown = results(requests.at(-1)!)
    // The lines each result shows whole, and the ones its header says it shows.
    const whole = shown.map((result) => result.split("\n").flatMap((line) => {
      const number = Number(/^(\d+): /.exec(line)?.[1])
      return line === `${number}: ${lines[number - 1]}` ? [number] : []
    }))
    const stated = shown.map((result) => /\(lines (\d+)-(\d+) of 400\)/.exec(result)!.slice(1).map(Number))
    const giant = stated.findIndex(([start]) => start === 200)
    expect(whole.flat()).toEqual(lines.flatMap((_, index) => index === 199 ? [] : [index + 1]))
    expect(shown[giant]).toContain("\n200: giant xxx")
    expect(stated).toEqual(whole.map((numbers, index) => index === giant ? [200, 200] : [numbers[0], numbers.at(-1)]))
  }, 10_000)

  it("counts the entries of a folder listing that was cut among those left out", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-agent-"))
    const folder = join(root, "photos")
    await mkdir(folder)
    for (let index = 0; index < 120; index++) await writeFile(join(folder, `${String(index).padStart(3, "0")}-${"n".repeat(150)}.jpg`), "")
    const requests = await converse({
      root,
      turns: [{ text: "What is in photos?", requests: 2 }],
      scripts: [callTool("read-1", "read", { path: folder }), answer("Photos.")],
    })
    const listing = textOf((requests[1]!.messages as ReadonlyArray<Message>).find((message) => message.role === "tool")!)
    const whole = listing.split("\n").filter((line) => /^\d{3}-n+\.jpg$/.test(line)).length
    const more = Number(/\[(\d+) more entries;/.exec(listing)?.[1])
    expect(whole).toBeLessThan(100)
    expect(more).toBe(120 - whole)
  })
})
