import { mkdtemp, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { DateTime, Effect, Layer, Option, Ref, Stream, SubscriptionRef } from "effect"
import { describe, expect, it } from "vitest"
import type { AgentEvent, GenerationParams } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { BlobId, CompactionId, MessageId, SessionId, StepId, ToolCallId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import * as Commands from "../src/commands"
import { AgentInference } from "../src/inference"
import { buildRequest } from "../src/request"
import { AgentEngineDefinition } from "../src/service"
import { AgentSkills, CurrentSession, type EphemeralSkillsState, InferenceObserver, type StepConfig, type StepReportRef } from "../src/services"
import type { WindowEntry, WindowState } from "../src/projections/window"

const stubRuntimeLayer = (dir: string) => Layer.mergeAll(
  BunContext.layer,
  Layer.succeed(AgentInference, {
    models: Effect.die("unused"),
    generate: () => Stream.die("unused"),
  }),
  Layer.succeed(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
  Layer.succeed(AgentSkills, { offered: Effect.succeed([]) }),
  Layer.effect(CurrentSession, Effect.gen(function* () {
    return {
      id: SessionId.make("s"),
      directory: dir,
      config: yield* Ref.make<Option.Option<StepConfig>>(Option.none()),
      skills: yield* Ref.make<Option.Option<EphemeralSkillsState>>(Option.none()),
      stepReport: yield* Ref.make<Option.Option<StepReportRef>>(Option.none()),
      contextLimit: yield* SubscriptionRef.make<Option.Option<number>>(Option.none()),
      backoff: { wake: Effect.void, wait: () => Effect.void },
    }
  })),
)

const emptyParams: GenerationParams = {
  reasoningEffort: Option.none(),
  temperature: Option.none(),
  maxOutputTokens: Option.none(),
  topP: Option.none(),
  topK: Option.none(),
  minP: Option.none(),
  repetitionPenalty: Option.none(),
  presencePenalty: Option.none(),
  frequencyPenalty: Option.none(),
  seed: Option.none(),
  stop: Option.none(),
}

const baseWindow = (entries: ReadonlyArray<WindowEntry>): WindowState => ({
  entries,
  pending: [],
  step: Option.none(),
  openCalls: [],
  summary: Option.none(),
  promptTokens: Option.none(),
  tokensSinceReport: 0,
  stepResultTokens: 0,
  note: Option.none(),
  forcedCompaction: false,
  summarizing: Option.none(),
})

describe("request.ts deterministic rendering invariants", () => {
  it("ALWAYS suppresses 'full output saved' wording whenever saved.truncated === true (even when inline text was not cut)", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-req-"))
    const toolEntry: WindowEntry = {
      _tag: "tool",
      stepId: StepId.make("s1"),
      callId: ToolCallId.make("c1"),
      name: "shell",
      input: JSON.stringify({ command: "sleep 20 & echo hi" }),
      started: true,
      outcome: {
        _tag: "completed",
        content: [
          {
            _tag: "text",
            text: "hi",
            saved: Option.some({
              id: BlobId.make("blob1"),
              mediaType: "text/plain",
              bytes: 3,
              name: Option.none(),
              width: Option.none(),
              height: Option.none(),
              durationMs: Option.none(),
              truncated: Option.some(true),
            }),
            truncated: Option.none(),
          },
        ],
        details: Option.some({
          _tag: "command",
          workdir: Option.some(root),
          exitCode: Option.some(0),
          signal: Option.none(),
          durationMs: 120,
          timedOut: false,
        }),
      },
    }
    const req = await Effect.runPromise(
      buildRequest({
        host: { homeDirectory: root, os: "macOS", shell: "zsh", date: "2026-12-16" },
        toolsJson: "[]",
        model: ServingModelId.make("m"),
        capabilities: { vision: true, tools: true, reasoning: false, contextLength: Option.some(32768) },
        params: emptyParams,
        window: baseWindow([toolEntry]),
        sessionDirectory: root,
        extra: [],
        tools: true,
      }).pipe(Effect.provide(BunContext.layer)),
    )
    const rendered = JSON.stringify(req.messages)
    expect(rendered.toLowerCase()).toContain("partial output saved at")
    expect(rendered).toContain(join(root, "blobs", "blob1"))
    expect(rendered.toLowerCase()).not.toContain("full output saved")
  })

  it("NEVER silently re-reads a host path when a file_mention has snapshot: None", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-noread-"))
    const secret = join(root, "secret.txt")
    await writeFile(secret, "TOP_SECRET_LIVE_DISK_CONTENT")
    const userEntry: WindowEntry = {
      _tag: "user",
      messageId: MessageId.make("m1"),
      parts: [
        { _tag: "text", text: "Check " },
        { _tag: "file_mention", path: secret, range: Option.none(), snapshot: Option.none() },
      ],
    }
    const req = await Effect.runPromise(
      buildRequest({
        host: { homeDirectory: root, os: "macOS", shell: "zsh", date: "2026-12-16" },
        toolsJson: "[]",
        model: ServingModelId.make("m"),
        capabilities: { vision: false, tools: true, reasoning: false, contextLength: Option.some(32768) },
        params: emptyParams,
        window: baseWindow([userEntry]),
        sessionDirectory: root,
        extra: [],
        tools: true,
      }).pipe(Effect.provide(BunContext.layer)),
    )
    const rendered = JSON.stringify(req.messages)
    expect(rendered).toContain(secret)
    expect(rendered).not.toContain("TOP_SECRET_LIVE_DISK_CONTENT")
  })
})

describe("crash recovery invariants", () => {
  it("closes open compaction, tool call, and step EVEN WHEN Turn is already idle (crash right after StopTurn)", async () => {
    const t = DateTime.unsafeMake(1700000000000)
    // Simulate: turn started, compaction started, step started, tool call started, THEN StopTurn committed turn_ended BEFORE TurnWorker settled open children.
    const persisted: AgentEvent[] = [
      { _tag: "session_started", time: t },
      { _tag: "message_sent", time: t, messageId: MessageId.make("m1"), parts: [{ _tag: "text", text: "go" }] },
      { _tag: "turn_started", time: t, turnId: TurnId.make("t1") },
      { _tag: "compaction_started", time: t, compactionId: CompactionId.make("cmp1") },
      { _tag: "step_started", time: t, stepId: StepId.make("s1"), turnId: TurnId.make("t1"), model: ServingModelId.make("m"), params: emptyParams },
      { _tag: "step_tool_call", time: t, stepId: StepId.make("s1"), callId: ToolCallId.make("c1"), name: "shell", input: "{}" },
      { _tag: "tool_call_started", time: t, callId: ToolCallId.make("c1") },
      { _tag: "turn_ended", time: t, turnId: TurnId.make("t1"), outcome: { _tag: "interrupted", by: "user" } },
    ]
    const committed: AgentEvent[] = []
    await Effect.runPromise(
      Effect.scoped(
        AgentEngineDefinition.open({
          store: {
            read: Stream.fromIterable(persisted),
            commit: (events) => Effect.sync(() => { committed.push(...events) }),
          },
          recover: Commands.recover,
        }),
      ).pipe(Effect.provide(stubRuntimeLayer(tmpdir()))),
    )
    expect(committed.map((e) => e._tag)).toEqual(["compaction_ended", "tool_call_ended", "step_ended"])
    expect(committed.every((e) => "outcome" in e && e.outcome._tag === "interrupted")).toBe(true)
  })

  it("closes an open turn with shutdown WITHOUT withdrawing pending messages", async () => {
    const t = DateTime.unsafeMake(1700000000000)
    const persisted: AgentEvent[] = [
      { _tag: "session_started", time: t },
      { _tag: "message_sent", time: t, messageId: MessageId.make("m1"), parts: [{ _tag: "text", text: "first" }] },
      { _tag: "turn_started", time: t, turnId: TurnId.make("t1") },
      { _tag: "step_started", time: t, stepId: StepId.make("s1"), turnId: TurnId.make("t1"), model: ServingModelId.make("m"), params: emptyParams },
      { _tag: "message_sent", time: t, messageId: MessageId.make("m2"), parts: [{ _tag: "text", text: "queued before crash" }] },
    ]
    const committed: AgentEvent[] = []
    await Effect.runPromise(
      Effect.scoped(
        AgentEngineDefinition.open({
          store: {
            read: Stream.fromIterable(persisted),
            commit: (events) => Effect.sync(() => { committed.push(...events) }),
          },
          recover: Commands.recover,
        }),
      ).pipe(Effect.provide(stubRuntimeLayer(tmpdir()))),
    )
    expect(committed.map((e) => e._tag)).toEqual(["step_ended", "turn_ended"])
    expect(committed.some((e) => e._tag === "message_withdrawn")).toBe(false)
    const turnEnded = committed[1]!
    expect(turnEnded._tag === "turn_ended" && turnEnded.outcome._tag === "interrupted" && turnEnded.outcome.by).toBe("shutdown")
  })
})
