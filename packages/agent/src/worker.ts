import { homedir, release } from "node:os"
import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Cause, Clock, DateTime, Duration, Effect, Either, Option, ParseResult, Ref, Schema, SubscriptionRef } from "effect"
import type { EventSettlementError, ProjectionReader, WorkerInterruption, WorkerTransact } from "@magnitudedev/event-engine"
import type {
  AgentEvent,
  AgentMode,
  ContentBlock,
  GenerationParams,
  StepOutcome,
  ToolCallOutcome,
  TurnOutcome,
} from "@magnitudedev/acn-protocol/schemas/agent-event"
import {
  generateCompactionId,
  generateStepId,
  generateToolCallId,
  generateTurnId,
  type StepId,
  type TurnId,
} from "@magnitudedev/acn-protocol/schemas/identifier"
import type { ToolDetails } from "@magnitudedev/acn-protocol/schemas/tool-display"
import { DEFAULT_MAX_TOOL_CALLS_PER_TURN } from "@magnitudedev/acn-protocol/schemas/transcript"
import { type SessionStoreError } from "@magnitudedev/storage"
import { observedCapabilities, type AgentModelCapabilities } from "./capabilities"
import { ActivityAmbient, AgentEngine, DeliveryNeeded, StepRequested, ToolCallReady } from "./engine"
import { saveImage } from "./images"
import { type AssembledCall, callModel, type CallHooks, type Report } from "./model-call"
import {
  COMPACTION_RATIO,
  compactionTailTokens,
  exceedsContext,
  MAX_CONSECUTIVE_FAILURES,
  MIN_RESULT_BYTES,
  outputLimitBytes,
  retryable,
  stepResultBudgetBytes,
  summaryBudgetTokens,
  tokensOfChars,
} from "./policy"
import {
  buildSystemPrompt,
  COMPACTION_INSTRUCTION,
  EMPTY_AGENT_PROMPT_SETTINGS,
  environmentMessage,
  type HostContext,
  skillsDiffNote,
} from "./prompt"
import { Session } from "./projections/session"
import { Step, unendedCalls, type StepCall } from "./projections/step"
import { runningTurn, toolCallLimitHit, Turn } from "./projections/turn"
import {
  estimatedPromptTokens,
  fitForSummary,
  selectCompactionThrough,
  sliceForCompaction,
  summaryWindowTokens,
  validateCompactionThrough,
  visibleEntries,
  Window,
  type WindowState,
} from "./projections/window"
import { buildRequest } from "./request"
import {
  AgentSettings,
  AgentSkills,
  CurrentSession,
  type EphemeralSkillsState,
  type OfferedSkill,
  type StepConfig,
} from "./services"
import { machineShell, renderToolDefinitions, textBlock, toolNamed, toolNames } from "./tools"
import { boundToolOutput } from "./tools/output"

// The turn worker: one lane per session so work runs in order and Stop / SendNow interrupts
// whichever part runs. Freezes live ambients (`HostContext`, `AgentModelCapabilities`, `AgentSkills`,
// tool schemas) at the start of every model call, runs centralized `boundToolOutput` over every tool
// call outcome, and explicitly emits `turn_ended` on completion or failure.

type Emit = (event: AgentEvent) => Effect.Effect<void, EventSettlementError | SessionStoreError>
type Transact = WorkerTransact<AgentEvent, EventSettlementError | SessionStoreError>
type Restore = <A, E, R>(effect: Effect.Effect<A, E, R>) => Effect.Effect<A, E, R>

const now = Effect.map(Clock.currentTimeMillis, (millis) => DateTime.unsafeMake(millis))

const resolvePromptSettings = Effect.flatMap(Effect.serviceOption(AgentSettings), (settings) =>
  Option.isSome(settings) ? settings.value.prompt : Effect.succeed(EMPTY_AGENT_PROMPT_SETTINGS),
)

const liveHostContext = (workingDirectory: string, systemPrompt: string, includeTools: boolean) => {
  const shell = machineShell()
  const host: HostContext = {
    workingDirectory,
    os: `${process.platform === "darwin" ? "macOS" : process.platform === "win32" ? "Windows" : "Linux"} (${release()})`,
    shell: shell.name,
    date: new Date().toISOString().slice(0, 10),
  }
  const toolsJson = renderToolDefinitions(shell)
  const prefixTokens = tokensOfChars(systemPrompt.length + (includeTools ? toolsJson.length : 0) + environmentMessage(host).length)
  return { shell, host, toolsJson, prefixTokens }
}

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

const defaultCapabilities: AgentModelCapabilities = {
  vision: false,
  tools: true,
  reasoning: false,
  contextLength: Option.none(),
}

const compactionEpoch = (window: WindowState): string =>
  Option.match(window.summary, {
    onNone: () => "none",
    onSome: ({ through }) => through._tag === "step" ? `step:${through.stepId}` : `message:${through.messageId}`,
  })

const sameSkills = (left: ReadonlyArray<OfferedSkill>, right: ReadonlyArray<OfferedSkill>) =>
  left.length === right.length && left.every((skill, index) => {
    const other = right[index]!
    return skill.name === other.name && skill.description === other.description && skill.path === other.path
  })

/**
 * Updates the ephemeral in-memory skills state for the upcoming step/compaction:
 * - On cold open or right after compaction (`epoch` changed): snapshots currently installed skills
 *   into `baseline` with empty `diffs` (zero stale ghost skills).
 * - If skills changed mid-session: appends a tiny step-boundary diff note at the current visible
 *   entry count without modifying `baseline` (preserving 100% KV prefix cache).
 */
const freezeEphemeralSkills = (
  current: CurrentSession,
  window: WindowState,
  contextLength: number | undefined,
): Effect.Effect<EphemeralSkillsState, never, AgentSkills> =>
  Effect.gen(function* () {
    const offered = yield* Effect.flatMap(AgentSkills, (skills) => skills.offered)
    const epoch = compactionEpoch(window)
    const prev = yield* Ref.get(current.skills)
    if (Option.isNone(prev) || prev.value.epoch !== epoch) {
      const fresh: EphemeralSkillsState = { epoch, baseline: offered, current: offered, diffs: [] }
      yield* Ref.set(current.skills, Option.some(fresh))
      return fresh
    }
    if (sameSkills(prev.value.current, offered)) return prev.value
    const note = skillsDiffNote(prev.value.current, offered, contextLength)
    const next: EphemeralSkillsState = {
      ...prev.value,
      current: offered,
      diffs: note === undefined
        ? prev.value.diffs
        : [...prev.value.diffs, { atEntryCount: visibleEntries(window).length, text: note }],
    }
    yield* Ref.set(current.skills, Option.some(next))
    return next
  })

/** Resolves and freezes the step's `{ model, params, capabilities }` from live config/session/inference. */
const resolveStepConfig = (
  current: CurrentSession,
  read: ProjectionReader,
  restore: Restore,
) =>
  Effect.gen(function* () {
    const stored = yield* Ref.get(current.config)
    const session = yield* read.get(Session)
    const model = Option.orElse(Option.map(stored, (c) => c.model), () => session.model)
    if (Option.isNone(model)) return Option.none<{ snapshot: Option.Option<StepConfig>; config: StepConfig }>()
    const params = Option.getOrElse(
      Option.orElse(Option.map(stored, (c) => c.params), () => session.params),
      () => emptyParams,
    )
    const knownCapabilities = Option.getOrElse(Option.map(stored, (c) => c.capabilities), () => defaultCapabilities)
    const observed = yield* restore(observedCapabilities(model.value))
    const capabilities = Option.getOrElse(observed, () => knownCapabilities)
    const config: StepConfig = { model: model.value, params, capabilities }
    return Option.some({ snapshot: stored, config })
  })

/** Formats a decode failure of a tool's input for the model: which parameter, and what was expected. */
const invalidInput = (name: string, error: ParseResult.ParseError | Error) =>
  error instanceof ParseResult.ParseError
    ? `Invalid input for ${name}: ${ParseResult.TreeFormatter.formatErrorSync(error)}`
    : `Invalid input for ${name}: the arguments are not valid JSON (${error.message}).`

const stepEndedEvent = (time: DateTime.Utc, stepId: StepId, outcome: StepOutcome, report: Option.Option<Report>): AgentEvent => ({
  _tag: "step_ended",
  time,
  stepId,
  outcome,
  usage: Option.map(report, (r) => r.usage),
  timings: Option.map(report, (r) => r.timings),
})

/** Atomically emits `turn_ended` under the acceptance lock only if `turnId` is still running. */
const endTurnIfRunning = (transact: Transact, turnId: TurnId, outcome: TurnOutcome) =>
  transact(({ read }) =>
    Effect.gen(function* () {
      const turn = runningTurn(yield* read.get(Turn))
      if (Option.isNone(turn) || turn.value.turnId !== turnId) {
        return { events: [], result: undefined }
      }
      return {
        events: [{ _tag: "turn_ended", time: yield* now, turnId, outcome }],
        result: undefined,
      }
    }),
  )

const takeStepReport = (current: CurrentSession, stepId: StepId): Effect.Effect<Option.Option<Report>> =>
  Effect.map(Ref.getAndSet(current.stepReport, Option.none()), (stored) =>
    Option.flatMap(stored, (value) =>
      value.stepId === stepId ? Option.some({ usage: value.usage, timings: value.timings }) : Option.none(),
    ),
  )

type InterruptKind = "shutdown" | "stop" | "steer"

/**
 * Classifies a worker interruption with zero `event-engine` changes:
 * - `Closed` -> `"shutdown"`
 * - `Interrupted` + `Turn === idle` (`StopTurn` committed `turn_ended` before interrupting) -> `"stop"`
 * - `Interrupted` + `Turn === running` (`SendNow` committed `{ events: [], interrupts: [TurnWorker] }`) -> `"steer"`
 * - `Removed` or no interruption -> `Option.none()`
 */
const classifyInterruption = (
  read: ProjectionReader,
  interruption: Effect.Effect<Option.Option<WorkerInterruption>>,
): Effect.Effect<Option.Option<InterruptKind>, EventSettlementError> =>
  Effect.flatMap(interruption, (received) =>
    Option.match(received, {
      onNone: () => Effect.succeed(Option.none<InterruptKind>()),
      onSome: (value) => {
        switch (value._tag) {
          case "Removed":
            return Effect.succeed(Option.none<InterruptKind>())
          case "Closed":
            return Effect.succeed(Option.some<InterruptKind>("shutdown"))
          case "Interrupted":
            return Effect.map(read.get(Turn), (turnState) =>
              Option.some<InterruptKind>(Option.isSome(runningTurn(turnState)) ? "steer" : "stop"),
            )
        }
      },
    }),
  )

/** Atomically ends an interrupted open step: closes every unended call, closes the step (`steered` vs `interrupted`), and on `shutdown` closes the turn. */
const endInterruptedStep = (
  current: CurrentSession,
  transact: Transact,
  stepId: StepId,
  turnId: TurnId,
  kind: InterruptKind,
) =>
  Effect.gen(function* () {
    const report = yield* takeStepReport(current, stepId)
    yield* transact(({ read }) =>
      Effect.gen(function* () {
        const step = yield* read.get(Step)
        const turn = runningTurn(yield* read.get(Turn))
        const time = yield* now
        const events: AgentEvent[] = []
        if (Option.isSome(step.step) && step.step.value.stepId === stepId) {
          for (const call of unendedCalls(step)) {
            events.push({
              _tag: "tool_call_ended",
              time,
              callId: call.callId,
              outcome: { _tag: "interrupted", content: Option.none(), details: Option.none() },
            })
          }
          const outcome: StepOutcome = kind === "steer" ? { _tag: "steered" } : { _tag: "interrupted" }
          events.push(stepEndedEvent(time, stepId, outcome, report))
        }
        if (kind === "shutdown" && Option.isSome(turn) && turn.value.turnId === turnId) {
          events.push({ _tag: "turn_ended", time, turnId, outcome: { _tag: "interrupted", by: "shutdown" } })
        }
        return { events, result: undefined }
      }),
    )
  })

const finishInterruptedStep = <E>(
  current: CurrentSession,
  read: ProjectionReader,
  transact: Transact,
  stepId: StepId,
  turnId: TurnId,
  interruption: Effect.Effect<Option.Option<WorkerInterruption>>,
  cause: Cause.Cause<E>,
) =>
  Effect.flatMap(classifyInterruption(read, interruption), Option.match({
    onNone: () => Cause.isInterruptedOnly(cause) ? Effect.void : Effect.die(Cause.squash(cause)),
    onSome: (kind) => endInterruptedStep(current, transact, stepId, turnId, kind),
  }))

const silent: CallHooks<never> = {
  phase: () => Effect.void,
  delta: () => Effect.void,
  toolInput: () => Effect.void,
  report: () => Effect.void,
  flush: () => Effect.void,
  interrupted: () => Effect.void,
}

/**
 * A read's range as the lines its bounded result still holds. A line shown only in part is read again from its start,
 * unless it is the only one: reading again from a line too long for a result would never get past it.
 */
const boundRange = (details: ToolDetails, wholeLines: number): ToolDetails =>
  details._tag !== "file_read" ? details : {
    ...details,
    endLine: Option.zipWith(details.startLine, details.endLine, (start, end) => Math.min(end, start + Math.max(1, wholeLines) - 1)),
  }

/** Applies the centralized `boundToolOutput` capper across every tool outcome variant. */
const boundOutcome = (
  outcome: ToolCallOutcome,
  sessionDirectory: string,
  limitBytes: number,
  keep: "head" | "tail",
): Effect.Effect<ToolCallOutcome, never, FileSystem | Path> => {
  switch (outcome._tag) {
    case "completed":
      return Effect.map(
        boundToolOutput(outcome.content, { sessionDirectory, limitBytes, keep }),
        ({ content, wholeLines }): ToolCallOutcome => ({
          ...outcome,
          content,
          details: Option.map(outcome.details, (details) => boundRange(details, wholeLines)),
        }),
      )
    case "failed":
      return Option.match(outcome.content, {
        onNone: () => Effect.succeed(outcome),
        onSome: (blocks) =>
          Effect.map(
            boundToolOutput(blocks, { sessionDirectory, limitBytes, keep }),
            ({ content }): ToolCallOutcome => ({ ...outcome, content: Option.some(content) }),
          ),
      })
    case "interrupted":
      return Option.match(outcome.content, {
        onNone: () => Effect.succeed(outcome),
        onSome: (blocks) =>
          Effect.map(
            boundToolOutput(blocks, { sessionDirectory, limitBytes, keep }),
            ({ content }): ToolCallOutcome => ({ ...outcome, content: Option.some(content) }),
          ),
      })
  }
}

/** Runs a tool call to its bounded `ToolCallOutcome`: invalid input, unknown tool, and defects become structured `failed` outcomes. */
const executeTool = (
  call: StepCall,
  stepMode: AgentMode,
  workingDirectory: string,
  homeDirectory: string,
  skills: ReadonlyArray<OfferedSkill>,
  limitBytes: number,
  reportOutput: (tail: string) => Effect.Effect<void>,
  restore: Restore,
) =>
  Effect.gen(function* () {
    const current = yield* CurrentSession
    const fileSystem = yield* FileSystem
    const paths = yield* Path
    const tool = toolNamed(call.name)
    if (tool === undefined) {
      return yield* boundOutcome(
        {
          _tag: "failed",
          message: `There is no tool named ${call.name}.`,
          content: Option.some([textBlock(`The tools are ${toolNames()}.`)]),
          details: Option.none(),
        },
        current.directory,
        limitBytes,
        "head",
      )
    }
    const parsed = Either.try({
      try: () => JSON.parse(call.input.length === 0 ? "{}" : call.input) as unknown,
      catch: (error) => error as Error,
    })
    if (Either.isLeft(parsed)) {
      return yield* boundOutcome(
        {
          _tag: "failed",
          message: "Invalid tool input",
          content: Option.some([textBlock(invalidInput(call.name, parsed.left))]),
          details: Option.none(),
        },
        current.directory,
        limitBytes,
        "head",
      )
    }
    const input = yield* Schema.decodeUnknown(tool.input)(parsed.right).pipe(Effect.either)
    if (Either.isLeft(input)) {
      return yield* boundOutcome(
        {
          _tag: "failed",
          message: "Invalid tool input",
          content: Option.some([textBlock(invalidInput(call.name, input.left))]),
          details: Option.none(),
        },
        current.directory,
        limitBytes,
        "head",
      )
    }
    // A later grant cannot authorize a call the model generated under read-only.
    // Revocation applies up to dispatch; it cannot cancel an already-running command.
    if (!tool.readOnly && (stepMode !== "full" || (yield* SubscriptionRef.get(current.preferences)).mode !== "full")) {
      return {
        _tag: "failed", message: `Read-only mode was enabled: ${call.name} was not allowed.`,
        content: Option.none(), details: Option.none(),
      } satisfies ToolCallOutcome
    }
    const ran = yield* restore(tool.execute(input.right, {
      callId: call.callId,
      workingDirectory,
      homeDirectory,
      sessionDirectory: current.directory,
      limitBytes,
      shell: machineShell(),
      skills,
      saveImage: (image) => saveImage(current.directory, image).pipe(
        Effect.provideService(FileSystem, fileSystem),
        Effect.provideService(Path, paths),
      ),
      reportOutput,
    })).pipe(Effect.either)

    if (Either.isLeft(ran)) {
      const error = ran.left
      return yield* boundOutcome(
        {
          _tag: "failed",
          message: error.message,
          content: Option.fromNullable(error.content),
          details: Option.fromNullable(error.details),
        },
        current.directory,
        limitBytes,
        "head",
      )
    }
    return yield* boundOutcome(
      {
        _tag: "completed",
        content: ran.right.content,
        details: ran.right.details,
      },
      current.directory,
      limitBytes,
      ran.right.keep ?? "head",
    )
  }).pipe(Effect.catchAllDefect((defect) =>
    Effect.succeed<ToolCallOutcome>({
      _tag: "failed",
      message: "The tool failed unexpectedly",
      content: Option.some([textBlock(`${call.name} failed unexpectedly: ${defect instanceof Error ? defect.message : String(defect)}`)]),
      details: Option.none(),
    }),
  ))

/** Runs one compaction attempt before the next step when soft-due or forced by `context_exceeded`. */
const runCompaction = (args: {
  readonly current: CurrentSession
  readonly config: StepConfig
  readonly host: HostContext
  readonly toolsJson: string
  readonly systemPrompt: string
  readonly prefixTokens: number
  readonly forced: boolean
  readonly turnId: TurnId
  readonly read: ProjectionReader
  readonly emit: Emit
  readonly transact: Transact
  readonly update: (ambient: typeof ActivityAmbient, value: Option.Option<any>) => Effect.Effect<void, EventSettlementError | SessionStoreError>
  readonly interruption: Effect.Effect<Option.Option<WorkerInterruption>>
  readonly restore: Restore
}) =>
  Effect.gen(function* () {
    const window = yield* args.read.get(Window)
    const keepTail = compactionTailTokens(Option.getOrUndefined(args.config.capabilities.contextLength))
    const through = selectCompactionThrough(window, keepTail)
    const summaryWindow = Option.flatMap(through, (boundary) => sliceForCompaction(window, boundary))
    if (Option.isNone(through) || Option.isNone(summaryWindow)) {
      if (args.forced) {
        yield* endTurnIfRunning(args.transact, args.turnId, { _tag: "failed", reason: "compaction_failed" })
        return "stop_turn" as const
      }
      return "continue" as const
    }

    const compactionId = yield* generateCompactionId
    yield* args.emit({ _tag: "compaction_started", time: yield* now, compactionId })
    yield* args.update(ActivityAmbient, Option.some({ _tag: "compacting", active: true, phase: Option.none() }))

    const skills = yield* freezeEphemeralSkills(
      args.current,
      summaryWindow.value,
      Option.getOrUndefined(args.config.capabilities.contextLength),
    )
    const summaryBudget = Option.match(args.config.capabilities.contextLength, {
      onNone: () => Number.POSITIVE_INFINITY,
      onSome: (limit) => summaryBudgetTokens(limit, args.prefixTokens),
    })

    // Slice strictly at `through` BEFORE building the summary request so retained tail entries are never summarized.
    const summarize = (windowForSummary: WindowState) => Effect.gen(function* () {
      const request = yield* buildRequest({
        host: args.host,
        toolsJson: args.toolsJson,
        systemPrompt: args.systemPrompt,
        model: args.config.model,
        capabilities: args.config.capabilities,
        params: { ...args.config.params, reasoningEffort: Option.none() },
        window: windowForSummary,
        skills,
        sessionDirectory: args.current.directory,
        extra: [{ role: "user", content: COMPACTION_INSTRUCTION }],
        tools: true,
      })
      const progress: CallHooks<never> = {
        ...silent,
        phase: (phase) => args.update(ActivityAmbient, Option.some({ _tag: "compacting", active: true, phase: Option.some(phase) })).pipe(Effect.ignore),
      }
      return yield* callModel(request, { id: `compaction:${compactionId}`, model: args.config.model }, progress)
    })

    const initialWindow = fitForSummary(summaryWindow.value, summaryBudget)
    let outcome = yield* args.restore(summarize(initialWindow)).pipe(Effect.exit)
    if (outcome._tag === "Success" && (outcome.value._tag === "failed" || outcome.value.result.text.trim().length === 0)) {
      const tooLong = outcome.value._tag === "failed" && exceedsContext(outcome.value.failure)
      if (tooLong) {
        const reducedWindow = fitForSummary(summaryWindow.value, summaryBudget / 2)
        if (summaryWindowTokens(reducedWindow) < summaryWindowTokens(initialWindow)) {
          outcome = yield* args.restore(summarize(reducedWindow)).pipe(Effect.exit)
        }
      } else {
        outcome = yield* args.restore(summarize(initialWindow)).pipe(Effect.exit)
      }
    }

    yield* args.update(ActivityAmbient, Option.some({ _tag: "compacting", active: false, phase: Option.none() }))

    if (outcome._tag === "Failure") {
      if (Cause.isInterruptedOnly(outcome.cause)) {
        const kind = yield* classifyInterruption(args.read, args.interruption)
        yield* args.transact(({ read }) =>
          Effect.gen(function* () {
            const time = yield* now
            const turn = runningTurn(yield* read.get(Turn))
            const events: AgentEvent[] = [{
              _tag: "compaction_ended",
              time,
              compactionId,
              outcome: { _tag: "interrupted" },
              usage: Option.none(),
              timings: Option.none(),
            }]
            if (Option.contains(kind, "shutdown") && Option.isSome(turn) && turn.value.turnId === args.turnId) {
              events.push({ _tag: "turn_ended", time, turnId: args.turnId, outcome: { _tag: "interrupted", by: "shutdown" } })
            }
            return { events, result: undefined }
          }),
        )
        return "stop_turn" as const
      }
      return yield* args.transact(({ read }) =>
        Effect.gen(function* () {
          const time = yield* now
          const turn = runningTurn(yield* read.get(Turn))
          const events: AgentEvent[] = [{
            _tag: "compaction_ended",
            time,
            compactionId,
            outcome: {
              _tag: "failed",
              failure: {
                type: "invalid_request",
                message: "The summary request could not be built.",
                retryable: false,
              },
            },
            usage: Option.none(),
            timings: Option.none(),
          }]
          if (args.forced && Option.isSome(turn) && turn.value.turnId === args.turnId) {
            events.push({ _tag: "turn_ended", time, turnId: args.turnId, outcome: { _tag: "failed", reason: "compaction_failed" } })
          }
          return { events, result: args.forced ? ("stop_turn" as const) : ("continue" as const) }
        }),
      )
    }

    const report = outcome.value.result.report
    const summaryText = outcome.value.result.text.trim()
    if (outcome.value._tag === "failed" || summaryText.length === 0) {
      const failure = outcome.value._tag === "failed"
        ? outcome.value.failure
        : { type: "invalid_response" as const, message: "The model returned an empty summary.", retryable: true }
      return yield* args.transact(({ read }) =>
        Effect.gen(function* () {
          const time = yield* now
          const turn = runningTurn(yield* read.get(Turn))
          const events: AgentEvent[] = [{
            _tag: "compaction_ended",
            time,
            compactionId,
            outcome: { _tag: "failed", failure },
            usage: Option.map(report, (r) => r.usage),
            timings: Option.map(report, (r) => r.timings),
          }]
          if (args.forced && Option.isSome(turn) && turn.value.turnId === args.turnId) {
            events.push({ _tag: "turn_ended", time, turnId: args.turnId, outcome: { _tag: "failed", reason: "compaction_failed" } })
          }
          return { events, result: args.forced ? ("stop_turn" as const) : ("continue" as const) }
        }),
      )
    }

    const summaryBlocks: readonly [ContentBlock, ...ContentBlock[]] = [textBlock(summaryText)]
    // Validate `through` against the live Window under the acceptance lock BEFORE committing `compaction_ended`.
    return yield* args.transact(({ read }) =>
      Effect.gen(function* () {
        const time = yield* now
        const [liveWindow, turnState] = yield* Effect.all([read.get(Window), read.get(Turn)])
        const valid = validateCompactionThrough(liveWindow, through.value)
        if (Option.isNone(valid)) {
          const events: AgentEvent[] = [{
            _tag: "compaction_ended",
            time,
            compactionId,
            outcome: {
              _tag: "failed",
              failure: {
                type: "invalid_request",
                message: "The compaction boundary is no longer valid.",
                retryable: false,
              },
            },
            usage: Option.map(report, (r) => r.usage),
            timings: Option.map(report, (r) => r.timings),
          }]
          const running = runningTurn(turnState)
          if (args.forced && Option.isSome(running) && running.value.turnId === args.turnId) {
            events.push({ _tag: "turn_ended", time, turnId: args.turnId, outcome: { _tag: "failed", reason: "compaction_failed" } })
          }
          return { events, result: args.forced ? ("stop_turn" as const) : ("continue" as const) }
        }
        return {
          events: [{
            _tag: "compaction_ended",
            time,
            compactionId,
            outcome: { _tag: "completed", through: through.value, summary: summaryBlocks },
            usage: Option.map(report, (r) => r.usage),
            timings: Option.map(report, (r) => r.timings),
          }],
          result: "continue" as const,
        }
      }),
    )
  })

export const TurnWorker = AgentEngine.Worker.define({
  name: "TurnWorker",
  reads: [Session, Turn, Step, Window],
  handlers: (on) => [
    // Messages sent while a turn ended by itself are answered in a new turn (atomic under acceptance lock).
    on.signal(DeliveryNeeded, ({ transact }) =>
      Effect.gen(function* () {
        const settings = yield* Effect.serviceOption(AgentSettings)
        const maxToolCalls = Option.isSome(settings)
          ? yield* settings.value.maxToolCallsPerTurn
          : DEFAULT_MAX_TOOL_CALLS_PER_TURN
        yield* transact(({ read }) =>
          Effect.gen(function* () {
            const state = yield* read.get(Turn)
            if (Option.isSome(runningTurn(state)) || state.pending.length === 0) {
              return { events: [], result: undefined }
            }
            return {
              events: [{
                _tag: "turn_started",
                time: yield* now,
                turnId: yield* generateTurnId,
                maxToolCalls: Option.some(maxToolCalls),
              }],
              result: undefined,
            }
          }),
        )
      }),
    ),

    // Runs optional retry backoff, optional pre-step compaction, and the step's model call.
    on.signal(StepRequested, ({ signal, read, emit, transact, update, interruption }) => Effect.uninterruptibleMask((restore) => Effect.gen(function* () {
      const { turnId, delayMs } = signal.payload
      const initialTurn = runningTurn(yield* read.get(Turn))
      if (Option.isNone(initialTurn) || initialTurn.value.turnId !== turnId || Option.isSome(initialTurn.value.step)) return

      const current = yield* CurrentSession

      // 1. Retry backoff sleep: `SendNow` wakes `current.backoff` immediately without interrupting the fiber or emitting a bogus `step_ended`.
      if (delayMs > 0) {
        yield* update(ActivityAmbient, Option.some({ _tag: "retry", at: (yield* Clock.currentTimeMillis) + delayMs }))
        const waited = yield* restore(current.backoff.wait(delayMs)).pipe(Effect.exit)
        if (waited._tag === "Failure") {
          const kind = yield* classifyInterruption(read, interruption)
          if (Option.contains(kind, "shutdown")) {
            yield* endTurnIfRunning(transact, turnId, { _tag: "interrupted", by: "shutdown" })
          }
          return
        }
      }

      // Do not consume pending messages with a model resolved before their acceptance.
      const prepared = yield* Effect.gen(function* () {
        let steered = false
        while (true) {
          // After a steer the fiber stays interrupted. Keep subsequent lookups masked,
          // including retries when another send replaces the snapshot.
          const resolved = yield* resolveStepConfig(current, read, steered ? effect => effect : restore).pipe(Effect.exit)
          if (resolved._tag === "Failure") {
            const kind = yield* classifyInterruption(read, interruption)
            if (Option.contains(kind, "shutdown")) {
              yield* endTurnIfRunning(transact, turnId, { _tag: "interrupted", by: "shutdown" })
            }
            if (!steered && Option.contains(kind, "steer")) {
              steered = true
              continue
            }
            return
          }
          if (Option.isNone(resolved.value)) return
          const { snapshot, config } = resolved.value.value
          if ((yield* Ref.get(current.config)) !== snapshot) continue
          // Verify turn is still running after the async capabilities fetch.
          const stillTurn = runningTurn(yield* read.get(Turn))
          if (Option.isNone(stillTurn) || stillTurn.value.turnId !== turnId || Option.isSome(stillTurn.value.step)) return

          const workingDirectory = Option.getOrElse((yield* SubscriptionRef.get(current.preferences)).cwd, () => homedir())
          const promptSettings = yield* resolvePromptSettings
          const systemPrompt = buildSystemPrompt({ tools: config.capabilities.tools, ...promptSettings })
          const { host, toolsJson, prefixTokens } = liveHostContext(workingDirectory, systemPrompt, config.capabilities.tools)

          // 3. Check soft or forced compaction before starting the step.
          const windowBefore = yield* read.get(Window)
          const softDue = Option.exists(
            config.capabilities.contextLength,
            (limit) => estimatedPromptTokens(windowBefore, prefixTokens) > limit * COMPACTION_RATIO,
          )
          if (windowBefore.forcedCompaction || softDue) {
            const decision = yield* runCompaction({
              current,
              config,
              host,
              toolsJson,
              systemPrompt,
              prefixTokens,
              forced: windowBefore.forcedCompaction,
              turnId,
              read,
              emit,
              transact,
              update,
              interruption,
              restore,
            })
            if (decision === "stop_turn") return
          }

          // Verify turn is still running right before emitting `step_started` (atomic under acceptance lock).
          const stepId: StepId = yield* generateStepId
          yield* Ref.set(current.stepReport, Option.none())
          const started = yield* transact(({ read: txRead }) =>
            Effect.gen(function* () {
              const preStepTurn = runningTurn(yield* txRead.get(Turn))
              if (Option.isNone(preStepTurn) || preStepTurn.value.turnId !== turnId || Option.isSome(preStepTurn.value.step)) {
                return { events: [], result: "stop" as const }
              }
              if ((yield* Ref.get(current.config)) !== snapshot) return { events: [], result: "retry" as const }
              yield* Ref.set(current.stepLimit, config.capabilities.contextLength)
              return {
                events: [{ _tag: "step_started", time: yield* now, stepId, turnId, model: config.model, params: config.params,
                  mode: (yield* SubscriptionRef.get(current.preferences)).mode }],
                result: "started" as const,
              }
            }),
          )
          if (started === "stop") return
          if (started === "retry") continue
          return { config, stepId, host, toolsJson, systemPrompt, prefixTokens }
        }
      })
      if (!prepared) return
      const { config, stepId, host, toolsJson, systemPrompt } = prepared

      const recordCalls = (calls: ReadonlyArray<AssembledCall>) =>
        Effect.forEach(
          calls,
          (call) =>
            Effect.flatMap(Effect.all({ time: now, callId: generateToolCallId }), ({ time, callId }) =>
              emit({ _tag: "step_tool_call", time, stepId, callId, name: call.name, input: call.input }),
            ),
          { discard: true },
        )

      const hooks: CallHooks<EventSettlementError | SessionStoreError> = {
        phase: (phase) => update(ActivityAmbient, Option.some({ _tag: "phase", stepId, phase })),
        delta: (part, delta, at) => update(ActivityAmbient, Option.some({ _tag: "output", stepId, part, delta, at })),
        toolInput: (name, delta) => update(ActivityAmbient, Option.some({ _tag: "tool_input", stepId, name, delta })),
        report: (report) =>
          Effect.zipRight(
            Ref.set(current.stepReport, Option.some({ stepId, usage: report.usage, timings: report.timings })),
            update(ActivityAmbient, Option.some({ _tag: "report", stepId, ...report })),
          ),
        flush: (group) =>
          emit({
            _tag: "step_output",
            time: DateTime.unsafeMake(group.started),
            stepId,
            part: group.part,
            text: group.text,
            durationMs: group.durationMs > 0 ? Option.some(group.durationMs) : Option.none(),
          }),
        interrupted: recordCalls,
      }

      const step = Effect.gen(function* () {
        const windowForStep = yield* read.get(Window)
        const skills = yield* freezeEphemeralSkills(
          current,
          windowForStep,
          Option.getOrUndefined(config.capabilities.contextLength),
        )
        const built = yield* buildRequest({
          host,
          toolsJson,
          systemPrompt,
          model: config.model,
          capabilities: config.capabilities,
          params: config.params,
          window: windowForStep,
          skills,
          sessionDirectory: current.directory,
          extra: [],
          tools: true,
        }).pipe(Effect.either)
        if (Either.isLeft(built)) {
          yield* transact(({ read: txRead }) =>
            Effect.gen(function* () {
              const time = yield* now
              const turn = runningTurn(yield* txRead.get(Turn))
              const events: AgentEvent[] = [
                stepEndedEvent(
                  time,
                  stepId,
                  {
                    _tag: "failed",
                    failure: {
                      type: "invalid_request",
                      message: "This request could not be built for the model.",
                      retryable: false,
                    },
                  },
                  Option.none(),
                ),
              ]
              if (Option.isSome(turn) && turn.value.turnId === turnId) {
                events.push({ _tag: "turn_ended", time, turnId, outcome: { _tag: "failed", reason: "step_failed" } })
              }
              return { events, result: undefined }
            }),
          )
          return
        }

        const outcome = yield* restore(callModel(built.right, { id: `step:${stepId}`, model: config.model }, hooks))
        if (outcome._tag === "failed") {
          yield* transact(({ read: txRead }) =>
            Effect.gen(function* () {
              const time = yield* now
              const turn = runningTurn(yield* txRead.get(Turn))
              const nextFailures = Option.match(turn, { onNone: () => MAX_CONSECUTIVE_FAILURES, onSome: (t) => t.failures + 1 })
              const willRetry = retryable(outcome.failure) && nextFailures < MAX_CONSECUTIVE_FAILURES
              const events: AgentEvent[] = [
                stepEndedEvent(time, stepId, { _tag: "failed", failure: outcome.failure }, outcome.result.report),
              ]
              if (!willRetry && Option.isSome(turn) && turn.value.turnId === turnId) {
                events.push({ _tag: "turn_ended", time, turnId, outcome: { _tag: "failed", reason: "step_failed" } })
              }
              return { events, result: undefined }
            }),
          )
          return
        }

        const { result } = outcome
        if (result.calls.length === 0) {
          // Decide continuation vs terminal `turn_ended` atomically with `step_ended` under the acceptance lock,
          // so a concurrent `WithdrawMessage` can never strand a turn running with no scheduled next step.
          yield* transact(({ read: txRead }) =>
            Effect.gen(function* () {
              const time = yield* now
              const turnState = yield* txRead.get(Turn)
              const running = runningTurn(turnState)
              const limitHit = Option.flatMap(running, toolCallLimitHit)
              const hasPending = turnState.pending.length > 0
              const events: AgentEvent[] = [
                stepEndedEvent(
                  time,
                  stepId,
                  { _tag: "completed", finishReason: Option.getOrElse(result.finishReason, () => "stop") },
                  result.report,
                ),
              ]
              if (Option.isSome(running) && running.value.turnId === turnId) {
                if (Option.isSome(limitHit)) {
                  events.push({
                    _tag: "turn_ended",
                    time,
                    turnId,
                    outcome: { _tag: "completed", limit: Option.some("tool_calls"), toolCallLimit: limitHit },
                  })
                } else if (!hasPending) {
                  events.push({
                    _tag: "turn_ended",
                    time,
                    turnId,
                    outcome: { _tag: "completed", limit: Option.none(), toolCallLimit: Option.none() },
                  })
                }
              }
              return { events, result: undefined }
            }),
          )
          return
        }

        yield* recordCalls(result.calls)
      })

      yield* step.pipe(
        Effect.catchAllCause((cause) =>
          Cause.isInterrupted(cause)
            ? finishInterruptedStep(current, read, transact, stepId, turnId, interruption, cause)
            : Effect.failCause(cause),
        ),
      )
    }))),

    // Runs one recorded tool call; the last call's end ends the step (and ends the turn if tool-call cap hit) atomically.
    on.signal(ToolCallReady, ({ signal, read, emit, transact, update, interruption }) => Effect.uninterruptibleMask((restore) => Effect.gen(function* () {
      const { stepId, callId } = signal.payload
      const runningStep = Option.filter((yield* read.get(Step)).step, (step) => step.stepId === stepId)
      const call = Option.flatMap(runningStep, (step) => Option.fromNullable(step.calls.find((candidate) => candidate.callId === callId && !candidate.ended)))
      if (Option.isNone(call)) return

      const current = yield* CurrentSession
      const turn = runningTurn(yield* read.get(Turn))
      const turnId = Option.match(turn, { onNone: () => undefined, onSome: (t) => t.turnId })

      const before = yield* classifyInterruption(read, interruption)
      if (Option.isSome(before)) {
        if (turnId !== undefined) {
          yield* endInterruptedStep(current, transact, stepId, turnId, before.value)
        } else {
          // Turn already ended via StopTurn; still close unended calls and step atomically.
          const report = yield* takeStepReport(current, stepId)
          yield* transact(({ read: txRead }) =>
            Effect.gen(function* () {
              const step = yield* txRead.get(Step)
              const time = yield* now
              const events: AgentEvent[] = []
              if (Option.isSome(step.step) && step.step.value.stepId === stepId) {
                for (const pendingCall of unendedCalls(step)) {
                  events.push({
                    _tag: "tool_call_ended",
                    time,
                    callId: pendingCall.callId,
                    outcome: { _tag: "interrupted", content: Option.none(), details: Option.none() },
                  })
                }
                events.push(stepEndedEvent(time, stepId, { _tag: "interrupted" }, report))
              }
              return { events, result: undefined }
            }),
          )
        }
        return
      }
      if (turnId === undefined) return

      const workingDirectory = Option.getOrElse((yield* SubscriptionRef.get(current.preferences)).cwd, () => homedir())
      const promptSettings = yield* resolvePromptSettings
      const systemPrompt = buildSystemPrompt({ tools: true, ...promptSettings })
      const { prefixTokens } = liveHostContext(workingDirectory, systemPrompt, true)
      const skills = yield* Effect.flatMap(AgentSkills, (s) => s.offered)
      const limit = Option.getOrUndefined(yield* Ref.get(current.stepLimit))

      const run = Effect.gen(function* () {
        yield* emit({ _tag: "tool_call_started", time: yield* now, callId })
        const limitBytes = Math.max(
          MIN_RESULT_BYTES,
          Math.min(outputLimitBytes(limit), stepResultBudgetBytes(limit, estimatedPromptTokens(yield* read.get(Window), prefixTokens))),
        )
        const reportOutput = (tail: string) => update(ActivityAmbient, Option.some({ _tag: "tool_output", callId, tail })).pipe(Effect.ignore)
        const executed = yield* executeTool(call.value, (yield* read.get(Window)).mode, workingDirectory, homedir(), skills, limitBytes, reportOutput, restore)

        const report = yield* Ref.get(current.stepReport)
        const stepReport = Option.flatMap(report, (value) =>
          value.stepId === stepId ? Option.some({ usage: value.usage, timings: value.timings }) : Option.none(),
        )
        const closedStep = yield* transact(({ read: txRead }) =>
          Effect.gen(function* () {
            const time = yield* now
            const [stepState, turnState] = yield* Effect.all([txRead.get(Step), txRead.get(Turn)])
            const remaining = unendedCalls(stepState).filter((candidate) => candidate.callId !== callId)
            const events: AgentEvent[] = [
              { _tag: "tool_call_ended", time, callId, outcome: executed },
            ]
            if (remaining.length === 0 && Option.isSome(stepState.step) && stepState.step.value.stepId === stepId) {
              const running = runningTurn(turnState)
              const limitHit = Option.flatMap(running, toolCallLimitHit)
              events.push(stepEndedEvent(time, stepId, { _tag: "completed", finishReason: "tool_calls" }, stepReport))
              if (Option.isSome(limitHit) && Option.isSome(running) && running.value.turnId === turnId) {
                events.push({
                  _tag: "turn_ended",
                  time,
                  turnId,
                  outcome: { _tag: "completed", limit: Option.some("tool_calls"), toolCallLimit: limitHit },
                })
              }
              return { events, result: true }
            }
            return { events, result: false }
          }),
        )
        if (closedStep) {
          yield* Ref.set(current.stepReport, Option.none())
        }
      })

      yield* run.pipe(
        Effect.catchAllCause((cause) =>
          Cause.isInterrupted(cause)
            ? finishInterruptedStep(current, read, transact, stepId, turnId, interruption, cause)
            : Effect.failCause(cause),
        ),
      )
    }))),
  ],
})
