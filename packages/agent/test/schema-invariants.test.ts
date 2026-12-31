import { emptySessionConfig } from "@magnitudedev/acn-protocol/schemas/transcript"
import { mkdir, mkdtemp, readFile, writeFile } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { DateTime, Effect, Either, Layer, Option, Ref, Schema, Stream, SubscriptionRef } from "effect"
import { describe, expect, it } from "vitest"
import { AgentEvent, type GenerationParams } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { BlobId, CompactionId, MessageId, SessionId, StepId, ToolCallId, TurnId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import * as Commands from "../src/commands"
import { AgentInference } from "../src/inference"
import { buildRequest } from "../src/request"
import { AgentEngineDefinition } from "../src/service"
import { AgentSkills, CurrentSession, type EphemeralSkillsState, InferenceObserver, type StepConfig, type StepReportRef } from "../src/services"
import { visibleLogicalUnits, sliceForCompaction, validateCompactionThrough, type WindowEntry, type WindowState } from "../src/projections/window"
import { machineShell, type ToolContext } from "../src/tools"
import { editTool } from "../src/tools/edit"
import { boundToolOutput } from "../src/tools/output"
import { readTool } from "../src/tools/read"
import { skillTool } from "../src/tools/skill"
import { writeTool } from "../src/tools/write"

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
      preferences: yield* SubscriptionRef.make(emptySessionConfig),
      config: yield* Ref.make<Option.Option<StepConfig>>(Option.none()),
      skills: yield* Ref.make<Option.Option<EphemeralSkillsState>>(Option.none()),
      stepReport: yield* Ref.make<Option.Option<StepReportRef>>(Option.none()),
      stepLimit: yield* Ref.make<Option.Option<number>>(Option.none()),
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
  mode: "full",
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
  activeTurn: Option.none(),
})

describe("request.ts deterministic rendering invariants", () => {
  it("carries permissions across compaction only when the transition was trimmed", async () => {
    const assistant = (id: string): WindowEntry => ({
      _tag: "assistant", stepId: StepId.make(id), model: ServingModelId.make("m"), reasoning: "", text: id, toolCalls: [],
    })
    const entries: WindowEntry[] = [assistant("first"), { _tag: "mode", mode: "read_only" }, assistant("second"), assistant("third")]
    const render = (id: string, tail: WindowEntry[] = [], tools = true) => {
      const window: WindowState = {
        ...baseWindow([...entries, ...tail]), mode: tail.length ? "full" : "read_only",
        summary: Option.some({
          through: { _tag: "step", stepId: StepId.make(id) },
          content: [{ _tag: "text", text: "Summary", saved: Option.none(), truncated: Option.none() }],
        }),
      }
      return Effect.runPromise(buildRequest({
        host: { workingDirectory: "/home", os: "macOS", shell: "zsh", date: "2026-12-16" },
        toolsJson: "[]", model: ServingModelId.make("m"),
        capabilities: { vision: true, tools, reasoning: false, contextLength: Option.some(32768) },
        params: emptyParams, window, sessionDirectory: "/home", extra: [], tools,
      }).pipe(Effect.provide(BunContext.layer)))
    }
    expect(visibleLogicalUnits(baseWindow(entries))[1]!.entries).toEqual(entries.slice(1, 3))
    for (const id of ["first", "second"]) {
      expect(JSON.stringify((await render(id, [], false)).messages)).not.toContain("Read-only mode")
    }
    const retained = await render("first")
    expect(JSON.stringify(retained.messages).match(/Read-only mode is/g)).toHaveLength(1)
    expect(JSON.stringify(retained.messages[3])).toContain("Read-only mode is now enabled")
    const cut = await render("second")
    expect(JSON.stringify(cut.messages[2])).toContain("Summary")
    expect(JSON.stringify(cut.messages[3])).toContain("Read-only mode is enabled")
    expect(JSON.stringify(cut.messages).match(/Read-only mode is/g)).toHaveLength(1)
    const later = await render("second", [{ _tag: "mode", mode: "full" }, assistant("fourth")])
    expect(later.messages.slice(0, cut.messages.length)).toEqual(cut.messages)
    expect(JSON.stringify(later.messages.at(-2))).toContain("Read-only mode is now disabled")
    const again = await render("fourth", [{ _tag: "mode", mode: "full" }, assistant("fourth")])
    expect(JSON.stringify(again.messages)).not.toContain("Read-only mode")
  })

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
          timeoutMs: Option.some(120_000),
        }),
      },
    }
    const req = await Effect.runPromise(
      buildRequest({
        host: { workingDirectory: root, os: "macOS", shell: "zsh", date: "2026-12-16" },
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

  it("includes the applied timeout limit in timed-out shell status lines and falls back when timeoutMs is absent", async () => {
    const renderTimedOut = (durationMs: number, timeoutMs: Option.Option<number>) =>
      Effect.runPromise(
        buildRequest({
          host: { workingDirectory: "/home", os: "macOS", shell: "zsh", date: "2026-12-28" },
          toolsJson: "[]",
          model: ServingModelId.make("m"),
          capabilities: { vision: false, tools: true, reasoning: false, contextLength: Option.some(32768) },
          params: emptyParams,
          window: baseWindow([{
            _tag: "tool",
            stepId: StepId.make("s1"),
            callId: ToolCallId.make("c1"),
            name: "shell",
            input: JSON.stringify({ command: "sleep 300" }),
            started: true,
            outcome: {
              _tag: "completed",
              content: [],
              details: Option.some({
                _tag: "command",
                workdir: Option.some("/home"),
                exitCode: Option.none(),
                signal: Option.none(),
                durationMs,
                timedOut: true,
                timeoutMs,
              }),
            },
          }]),
          sessionDirectory: "/home",
          extra: [],
          tools: true,
        }).pipe(Effect.provide(BunContext.layer)),
      )

    const secondsReq = await renderTimedOut(120_100, Option.some(120_000))
    expect(secondsReq.messages.at(-1)?.content).toEqual(Option.some("[Stopped: timed out after 120 s limit. Took 120.1 s.]"))

    const fractionalReq = await renderTimedOut(1_550, Option.some(1_500))
    expect(fractionalReq.messages.at(-1)?.content).toEqual(Option.some("[Stopped: timed out after 1.5 s limit. Took 1.6 s.]"))

    const subSecondLegacyReq = await renderTimedOut(185, Option.some(180))
    expect(subSecondLegacyReq.messages.at(-1)?.content).toEqual(Option.some("[Stopped: timed out after 180 ms limit. Took 0.2 s.]"))

    const legacyNoneReq = await renderTimedOut(120_100, Option.none())
    expect(legacyNoneReq.messages.at(-1)?.content).toEqual(Option.some("[Stopped: the command timed out. Took 120.1 s.]"))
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
        host: { workingDirectory: root, os: "macOS", shell: "zsh", date: "2026-12-16" },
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
      { _tag: "turn_started", time: t, turnId: TurnId.make("t1"), maxToolCalls: Option.none() },
      { _tag: "compaction_started", time: t, compactionId: CompactionId.make("cmp1") },
      { _tag: "step_started", mode: "full", time: t, stepId: StepId.make("s1"), turnId: TurnId.make("t1"), model: ServingModelId.make("m"), params: emptyParams },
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
      { _tag: "turn_started", time: t, turnId: TurnId.make("t1"), maxToolCalls: Option.none() },
      { _tag: "step_started", mode: "full", time: t, stepId: StepId.make("s1"), turnId: TurnId.make("t1"), model: ServingModelId.make("m"), params: emptyParams },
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

describe("Finding 2 & 3 encoded-row and compaction-boundary invariants", () => {
  const encodeEvent = Schema.encodeSync(AgentEvent)
  const toolCtx = (root: string, skills: ToolContext["skills"] = [], limitBytes = 64 * 1024): ToolContext => ({
    callId: ToolCallId.make("c1"),
    workingDirectory: root,
    homeDirectory: root,
    sessionDirectory: root,
    limitBytes,
    shell: machineShell(),
    skills,
    saveImage: () => Effect.die("unused"),
    reportOutput: () => Effect.void,
  })

  it("persists zero generated guidance or duplicate content for clipped skill, failed read, verbatim write, and exact vs fuzzy edit", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-encoded-"))
    const t = DateTime.unsafeMake(1700000000000)

    // 1. Clipped skill: raw instructions truncated via boundToolOutput + saved to blobs/, zero baked framing prose.
    const skillDir = join(root, "skills", "long-skill")
    await mkdir(skillDir, { recursive: true })
    const longBody = "Follow rule A.\n" + "Detail line.\n".repeat(400)
    await writeFile(join(skillDir, "SKILL.md"), `---\nname: long-skill\ndescription: Long\n---\n\n${longBody}`)
    await writeFile(join(skillDir, "ref.md"), "ref")
    const skillRes = await Effect.runPromise(
      skillTool.execute({ name: "long-skill" }, toolCtx(root, [{ name: "long-skill", description: "Long", path: skillDir }])).pipe(Effect.provide(BunContext.layer)),
    )
    const { content: boundedSkill } = await Effect.runPromise(
      boundToolOutput(skillRes.content, { sessionDirectory: root, limitBytes: 512, keep: "head" }).pipe(Effect.provide(BunContext.layer)),
    )
    const skillEncoded = JSON.stringify(encodeEvent({
      _tag: "tool_call_ended",
      time: t,
      callId: ToolCallId.make("c-skill"),
      outcome: { _tag: "completed", content: boundedSkill, details: skillRes.details },
    }))
    expect(skillEncoded).not.toContain("Skill: long-skill")
    expect(skillEncoded).not.toContain("SKILL.md truncated")
    expect(skillEncoded).not.toContain("[Other files")
    expect(skillEncoded).toContain("\"truncated\":true")
    const savedId = boundedSkill[0]!._tag === "text" ? Option.getOrThrow(boundedSkill[0]!.saved).id : ""
    expect(await readFile(join(root, "blobs", savedId), "utf8")).toBe(longBody.trim())

    // 2. Failed read: factual message only, no baked next-step advice.
    const failedRead = await Effect.runPromise(
      Effect.either(readTool.execute({ path: join(root, "missing.txt") }, toolCtx(root))).pipe(Effect.provide(BunContext.layer)),
    )
    expect(Either.isLeft(failedRead)).toBe(true)
    if (Either.isLeft(failedRead)) {
      const encoded = JSON.stringify(encodeEvent({
        _tag: "tool_call_ended",
        time: t,
        callId: ToolCallId.make("c-read"),
        outcome: {
          _tag: "failed",
          message: failedRead.left.message,
          content: Option.fromNullable(failedRead.left.content),
          details: Option.fromNullable(failedRead.left.details),
        },
      }))
      expect(encoded).not.toContain("Search for it with glob")
      expect(encoded).not.toContain("Use shell")
    }

    // 3. Verbatim write: no duplicated content in `after`.
    const filePath = join(root, "hello.txt")
    const writeRes = await Effect.runPromise(
      writeTool.execute({ path: filePath, content: "alpha\nbeta\ngamma\n" }, toolCtx(root)).pipe(Effect.provide(BunContext.layer)),
    )
    const writeEncoded = JSON.stringify(encodeEvent({
      _tag: "tool_call_ended",
      time: t,
      callId: ToolCallId.make("c-write"),
      outcome: { _tag: "completed", content: writeRes.content, details: writeRes.details },
    }))
    expect(writeEncoded).not.toContain("alpha\\nbeta")
    expect(writeEncoded).not.toContain("\"after\"")

    // 4. Exact edit: omits redundant `before` and `after` (derived from call.input); fuzzy edit stores only differing `before`.
    const exactRes = await Effect.runPromise(
      editTool.execute({ path: filePath, oldString: "beta", newString: "BETA" }, toolCtx(root)).pipe(Effect.provide(BunContext.layer)),
    )
    const exactEncoded = JSON.stringify(encodeEvent({
      _tag: "tool_call_ended",
      time: t,
      callId: ToolCallId.make("c-edit-exact"),
      outcome: { _tag: "completed", content: exactRes.content, details: exactRes.details },
    }))
    expect(exactEncoded).not.toContain("\"before\"")
    expect(exactEncoded).not.toContain("\"after\"")

    await writeFile(filePath, "It\u2019s ready.\n")
    const fuzzyRes = await Effect.runPromise(
      editTool.execute({ path: filePath, oldString: "It's ready.", newString: "Done." }, toolCtx(root)).pipe(Effect.provide(BunContext.layer)),
    )
    const fuzzyEncoded = JSON.stringify(encodeEvent({
      _tag: "tool_call_ended",
      time: t,
      callId: ToolCallId.make("c-edit-fuzzy"),
      outcome: { _tag: "completed", content: fuzzyRes.content, details: fuzzyRes.details },
    }))
    expect(fuzzyEncoded).toContain("\"before\":\"It\u2019s ready.\"")
    expect(fuzzyEncoded).not.toContain("\"after\"")
  })

  it("rejects open, missing, or regressing compaction boundaries and slices summary window strictly at through", () => {
    const m1 = MessageId.make("m1")
    const s1 = StepId.make("s1")
    const m2 = MessageId.make("m2")
    const openStep = StepId.make("s-open")
    const entries: WindowEntry[] = [
      { _tag: "user", messageId: m1, parts: [{ _tag: "text", text: "first" }] },
      { _tag: "assistant", stepId: s1, model: ServingModelId.make("m"), text: "reply1", reasoning: "", toolCalls: [] },
      { _tag: "user", messageId: m2, parts: [{ _tag: "text", text: "RETAINED_TAIL_TOKEN" }] },
    ]
    const state: WindowState = {
      ...baseWindow(entries),
      step: Option.some({ stepId: openStep, model: ServingModelId.make("m"), text: "", reasoning: "", toolCalls: [] }),
    }
    // Open step is rejected.
    expect(Option.isNone(validateCompactionThrough(state, { _tag: "step", stepId: openStep }))).toBe(true)
    // Missing ID is rejected.
    expect(Option.isNone(validateCompactionThrough(state, { _tag: "message", messageId: MessageId.make("nope") }))).toBe(true)
    // Valid boundary through s1 slices strictly before m2 (retained tail excluded!).
    const sliced = sliceForCompaction(state, { _tag: "step", stepId: s1 })
    expect(Option.isSome(sliced)).toBe(true)
    expect(JSON.stringify(Option.getOrThrow(sliced).entries)).not.toContain("RETAINED_TAIL_TOKEN")
    expect(JSON.stringify(Option.getOrThrow(sliced).entries)).toContain("reply1")

    // Already compacted through s1 -> regressing to m1 or repeating s1 is rejected!
    const compacted: WindowState = {
      ...state,
      summary: Option.some({
        through: { _tag: "step", stepId: s1 },
        content: [{ _tag: "text", text: "sum", saved: Option.none(), truncated: Option.none() }],
      }),
    }
    expect(Option.isNone(validateCompactionThrough(compacted, { _tag: "message", messageId: m1 }))).toBe(true)
    expect(Option.isNone(validateCompactionThrough(compacted, { _tag: "step", stepId: s1 }))).toBe(true)
    // Advancing to m2 is accepted.
    expect(Option.isSome(validateCompactionThrough(compacted, { _tag: "message", messageId: m2 }))).toBe(true)
  })
})
