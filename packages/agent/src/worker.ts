import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Cause, Clock, DateTime, Duration, Effect, Either, Option, ParseResult, Schema } from "effect"
import type { EventSettlementError, ProjectionReader, WorkerInterruption } from "@magnitudedev/event-engine"
import type { AgentEvent, OfferedSkill, ToolCallOutcome } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { generateCompactionId, generateStepId, generateToolCallId, generateTurnId, type StepId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { type SessionStoreError } from "@magnitudedev/storage"
import { ActivityAmbient, AgentEngine, CompactionNeeded, DeliveryNeeded, StepRequested, ToolCallReady } from "./engine"
import { observedCapabilities, sameCapabilities } from "./capabilities"
import { saveImage } from "./images"
import { type AssembledCall, callModel, type CallHooks, type Report } from "./model-call"
import { compactionTailTokens, exceedsContext, HARNESS_LINES_BYTES, MIN_RESULT_BYTES, outputLimitBytes, stepResultBudgetBytes, summaryBudgetTokens } from "./policy"
import { COMPACTION_INSTRUCTION } from "./prompt"
import { Session, skillsChange } from "./projections/session"
import { Step, unendedCalls, type StepCall } from "./projections/step"
import { runningTurn, Turn } from "./projections/turn"
import { entryTokens, estimatedPromptTokens, fitForSummary, visibleEntries, Window } from "./projections/window"
import { buildRequest } from "./request"
import { AgentSkills, CurrentSession } from "./services"
import { machineShell, toolNamed, toolNames } from "./tools"
import { capResult } from "./tools/output"

// The turn worker, one lane per session (spec 4.3), so its work runs in order and Stop or Send now
// interrupts whichever part runs. It acts on the projections' decisions: Window's `CompactionNeeded`
// summarizes the conversation; Turn's `StepRequested` waits out a retry's backoff and runs the model
// call, recording its output and tool calls; Step's `ToolCallReady` runs one call, and the step ends
// after its last call. Turn then decides whether another step follows.

type By = "user" | "steer" | "shutdown"
type Emit = (event: AgentEvent) => Effect.Effect<void, EventSettlementError | SessionStoreError>
type StepOutcome = Extract<AgentEvent, { _tag: "step_ended" }>["outcome"]
type Restore = <A, E, R>(effect: Effect.Effect<A, E, R>) => Effect.Effect<A, E, R>

const now = Effect.map(Clock.currentTimeMillis, (millis) => DateTime.unsafeMake(millis))

const stoppedText = (by: By, started: boolean) => {
  if (!started) return by === "shutdown" ? "[Not run: Magnitude closed before it started.]" : by === "steer" ? "[Not run: the user sent a new message first.]" : "[Not run: the user stopped the turn.]"
  return by === "shutdown" ? "[Stopped: Magnitude closed before it finished.]" : by === "steer" ? "[Stopped: the user sent a new message before it finished.]" : "[Stopped by the user before it finished.]"
}

const interruptedBy = (interruption: WorkerInterruption, steered: boolean): Option.Option<By> => {
  switch (interruption._tag) {
    case "Interrupted":
      return Option.some(steered ? "steer" : "user")
    case "Closed":
      return Option.some("shutdown")
    case "Removed":
      return Option.none()
  }
}

/** Formats a decode failure of a tool's input for the model: which parameter, and what was expected. */
const invalidInput = (name: string, error: ParseResult.ParseError | Error) =>
  error instanceof ParseResult.ParseError
    ? `Invalid input for ${name}: ${ParseResult.TreeFormatter.formatErrorSync(error)}`
    : `Invalid input for ${name}: the arguments are not valid JSON (${error.message}).`

const endStep = (emit: Emit, stepId: StepId, outcome: StepOutcome, report: Option.Option<Report>) =>
  Effect.flatMap(now, (time) => emit({
    _tag: "step_ended",
    time,
    stepId,
    outcome,
    usage: Option.map(report, (r) => r.usage),
    timings: Option.map(report, (r) => r.timings),
  }))

/** Why this handler was interrupted, with Send now told apart from Stop by the turn's state; none if it was not. */
const interruptionOf = (read: ProjectionReader, interruption: Effect.Effect<Option.Option<WorkerInterruption>>) =>
  Effect.flatMap(interruption, (received) => Option.match(received, {
    onNone: () => Effect.succeed(Option.none<By>()),
    onSome: (value) => Effect.map(read.get(Turn), (state) => interruptedBy(value, Option.exists(runningTurn(state), (turn) => turn.steered))),
  }))

/** Ends an interrupted step: every recorded call without an end gets a result saying why, then the step ends. */
const endInterrupted = (read: ProjectionReader, emit: Emit, stepId: StepId, by: By) => Effect.gen(function* () {
  const step = yield* read.get(Step)
  for (const call of unendedCalls(step)) {
    yield* emit({
      _tag: "tool_call_ended",
      time: yield* now,
      callId: call.callId,
      outcome: { _tag: "interrupted", modelText: stoppedText(by, call.started), by, started: call.started },
    })
  }
  yield* endStep(emit, stepId, { _tag: "interrupted", by }, Option.flatMap(step.step, (running) => running.report))
})

/** Records how interrupted work ended, or passes on a cause that is not an interruption. */
const finishInterrupted = <E>(read: ProjectionReader, emit: Emit, stepId: StepId, interruption: Effect.Effect<Option.Option<WorkerInterruption>>, cause: Cause.Cause<E>) =>
  Effect.flatMap(interruptionOf(read, interruption), Option.match({
    onNone: () => Cause.isInterruptedOnly(cause) ? Effect.void : Effect.die(Cause.squash(cause)),
    onSome: (by) => endInterrupted(read, emit, stepId, by),
  }))

const silent: CallHooks<never> = {
  phase: () => Effect.void,
  delta: () => Effect.void,
  toolInput: () => Effect.void,
  report: () => Effect.void,
  flush: () => Effect.void,
  interrupted: () => Effect.void,
}

/** Applies the backstop to an outcome's model text: each tool cuts its own output, and this catches one that did not. */
const capped = (outcome: ToolCallOutcome, limitBytes: number): ToolCallOutcome => ({ ...outcome, modelText: capResult(outcome.modelText, limitBytes) })

/** Records the skills the agent may start when they differ from those last offered, so the turn about to start sees them. */
const offerSkills = (read: ProjectionReader, emit: Emit) => Effect.gen(function* () {
  const offered = yield* Effect.flatMap(AgentSkills, (skills) => skills.offered)
  const changes = skillsChange(yield* read.get(Session), offered, yield* now)
  yield* Effect.forEach(changes, emit)
})

/** Runs a tool call to its outcome: invalid input, an unknown tool and a defect are results the model reads. */
const execute = (call: StepCall, homeDirectory: string, skills: ReadonlyArray<OfferedSkill>, limitBytes: number, reportOutput: (tail: string) => Effect.Effect<void>, restore: Restore) => Effect.gen(function* () {
  const tool = toolNamed(call.name)
  if (tool === undefined) {
    return { _tag: "error", message: `There is no tool named ${call.name}.`, modelText: `There is no tool named ${call.name}. The tools are ${toolNames()}.` } as ToolCallOutcome
  }
  const current = yield* CurrentSession
  const fileSystem = yield* FileSystem
  const paths = yield* Path
  const parsed = Either.try({ try: () => JSON.parse(call.input.length === 0 ? "{}" : call.input) as unknown, catch: (error) => error as Error })
  if (Either.isLeft(parsed)) return { _tag: "error", message: "Invalid tool input", modelText: invalidInput(call.name, parsed.left) } as ToolCallOutcome
  const input = yield* Schema.decodeUnknown(tool.input)(parsed.right).pipe(Effect.either)
  if (Either.isLeft(input)) return { _tag: "error", message: "Invalid tool input", modelText: invalidInput(call.name, input.left) } as ToolCallOutcome
  const ran = yield* restore(tool.execute(input.right, {
    callId: call.callId,
    homeDirectory,
    sessionDirectory: current.directory,
    limitBytes,
    shell: machineShell(),
    skills,
    saveImage: (image) => saveImage(current.directory, image).pipe(Effect.provideService(FileSystem, fileSystem), Effect.provideService(Path, paths)),
    reportOutput,
  })).pipe(Effect.either)
  return Either.match(ran, {
    onLeft: (error): ToolCallOutcome => ({ _tag: "error", message: error.message, modelText: error.modelText }),
    onRight: (value): ToolCallOutcome => ({ _tag: "success", modelText: value.modelText, images: value.images, display: value.display, cut: value.cut }),
  })
}).pipe(Effect.catchAllDefect((defect) => Effect.succeed<ToolCallOutcome>({
  _tag: "error",
  message: "The tool failed unexpectedly",
  modelText: `${call.name} failed unexpectedly: ${defect instanceof Error ? defect.message : String(defect)}`,
})))

export const TurnWorker = AgentEngine.Worker.define({
  name: "TurnWorker",
  reads: [Session, Turn, Step, Window],
  handlers: (on) => [
    // Summarizes the conversation while a turn waits for it. A summary asked for while idle is left for
    // the next turn, whose start asks again.
    on.signal(CompactionNeeded, ({ read, emit, update }) => Effect.uninterruptibleMask((restore) => Effect.gen(function* () {
      const turn = runningTurn(yield* read.get(Turn))
      const window = yield* read.get(Window)
      if (Option.isNone(turn) || !turn.value.awaitingCompaction || window.compaction === "none") return
      const session = yield* read.get(Session)
      if (Option.isNone(session.context) || Option.isNone(session.model) || Option.isNone(session.capabilities)) return
      const context = session.context.value
      const model = session.model.value
      const capabilities = session.capabilities.value
      const current = yield* CurrentSession
      const compactionId = yield* generateCompactionId
      yield* emit({ _tag: "compaction_started", time: yield* now, compactionId })
      yield* update(ActivityAmbient, Option.some({ _tag: "compacting", active: true, phase: Option.none() }))
      const entries = visibleEntries(window)
      const offset = window.entries.length - entries.length
      let tail = 0
      let boundary = entries.length
      const keep = compactionTailTokens(Option.getOrUndefined(window.limit))
      while (boundary > 1 && tail + entryTokens(entries[boundary - 1]!) <= keep) {
        boundary -= 1
        tail += entryTokens(entries[boundary]!)
      }
      while (boundary < entries.length && entries[boundary]!._tag === "tool") boundary += 1
      const summaryBudget = Option.match(window.limit, { onNone: () => Number.POSITIVE_INFINITY, onSome: (limit) => summaryBudgetTokens(limit, window.prefixTokens) })
      const summarize = (budget: number) => Effect.gen(function* () {
        const request = yield* buildRequest({
          context, model, capabilities, window: fitForSummary(window, budget),
          reasoningEffort: Option.none(),
          settings: turn.value.settings,
          sessionDirectory: current.directory,
          extra: [{ role: "user", content: COMPACTION_INSTRUCTION }],
          tools: true,
        })
        // The summary's progress (loading, reading the conversation) shows while it compacts; its output does not.
        const progress: CallHooks<never> = {
          ...silent,
          phase: (phase) => update(ActivityAmbient, Option.some({ _tag: "compacting", active: true, phase: Option.some(phase) })).pipe(Effect.ignore),
        }
        return yield* callModel(request, { id: `compaction:${compactionId}`, model }, progress)
      })
      // A second attempt follows a failed or empty summary; one the engine refused as too long tries half as much.
      let outcome = yield* restore(summarize(summaryBudget)).pipe(Effect.exit)
      if (outcome._tag === "Success" && (outcome.value._tag === "failed" || outcome.value.result.text.trim().length === 0)) {
        const tooLong = outcome.value._tag === "failed" && exceedsContext(outcome.value.failure)
        outcome = yield* restore(summarize(tooLong ? summaryBudget / 2 : summaryBudget)).pipe(Effect.exit)
      }
      yield* update(ActivityAmbient, Option.some({ _tag: "compacting", active: false, phase: Option.none() }))
      if (outcome._tag === "Failure") {
        yield* emit({
          _tag: "compaction_ended",
          time: yield* now,
          compactionId,
          outcome: Cause.isInterruptedOnly(outcome.cause)
            ? { _tag: "interrupted" }
            : { _tag: "failed", failure: { _tag: "rejected", message: "The summary request could not be built." } },
        })
        return
      }
      if (outcome.value._tag === "failed" || outcome.value.result.text.trim().length === 0) {
        const failure = outcome.value._tag === "failed" ? outcome.value.failure : { _tag: "protocol" as const, message: "The model returned an empty summary." }
        yield* emit({ _tag: "compaction_ended", time: yield* now, compactionId, outcome: { _tag: "failed", failure } })
        return
      }
      yield* emit({
        _tag: "compaction_ended",
        time: yield* now,
        compactionId,
        outcome: { _tag: "completed", through: offset + boundary, summary: outcome.value.result.text.trim(), usage: Option.map(outcome.value.result.report, (report) => report.usage) },
      })
    }))),

    // Runs the model call of the turn's next step and records its output and tool calls.
    // Messages sent while a turn ended by itself are answered in a new turn, as if sent once it ended.
    on.signal(DeliveryNeeded, ({ signal, read, emit }) => Effect.gen(function* () {
      const state = yield* read.get(Turn)
      const first = state.pending[0]
      if (Option.isSome(runningTurn(state)) || first === undefined) return
      yield* offerSkills(read, emit)
      yield* emit({ _tag: "turn_started", time: yield* now, turnId: yield* generateTurnId, messageId: first, reasoningEffort: signal.payload.reasoningEffort, settings: signal.payload.settings })
    })),
    on.signal(StepRequested, ({ signal, read, emit, update, interruption }) => Effect.uninterruptibleMask((restore) => Effect.gen(function* () {
      const { turnId, delayMs } = signal.payload
      const turn = runningTurn(yield* read.get(Turn))
      if (Option.isNone(turn) || turn.value.turnId !== turnId || Option.isSome(turn.value.step)) return
      const session = yield* read.get(Session)
      if (Option.isNone(session.context) || Option.isNone(session.model) || Option.isNone(session.capabilities)) return
      const context = session.context.value
      const model = session.model.value
      const current = yield* CurrentSession

      if (delayMs > 0) {
        yield* update(ActivityAmbient, Option.some({ _tag: "retry", at: (yield* Clock.currentTimeMillis) + delayMs }))
        const waited = yield* restore(Effect.sleep(Duration.millis(delayMs))).pipe(Effect.exit)
        if (waited._tag === "Failure") return
      }

      // The loaded model may differ from what was known when it was chosen (a projector missing, another
      // context allocated); what inference serves now is recorded, and this step uses it.
      const known = session.capabilities.value
      const observed = yield* restore(observedCapabilities(model)).pipe(Effect.exit)
      if (observed._tag === "Failure") return
      // A Stop during that wait has already ended the turn.
      if (!Option.exists(runningTurn(yield* read.get(Turn)), (still) => still.turnId === turnId && Option.isNone(still.step))) return
      const capabilities = Option.getOrElse(observed.value, () => known)
      if (!sameCapabilities(capabilities, known)) {
        yield* emit({ _tag: "model_selected", time: yield* now, model, capabilities, cause: "observed" })
      }

      const stepId: StepId = yield* generateStepId
      yield* emit({ _tag: "step_started", time: yield* now, stepId, turnId })
      // The engine refused this conversation as too long and it could not be summarized, so sending it again
      // can only fail; the turn ends instead.
      if ((yield* read.get(Window)).unfit) {
        yield* endStep(emit, stepId, { _tag: "failed", failure: { _tag: "rejected", message: "This conversation no longer fits in what the model can read, and it could not be summarized to make room. Start a new conversation to continue." } }, Option.none())
        return
      }

      const record = (calls: ReadonlyArray<AssembledCall>) => Effect.forEach(calls, (call) =>
        Effect.flatMap(Effect.all({ time: now, callId: generateToolCallId }), ({ time, callId }) =>
          emit({ _tag: "step_tool_call", time, stepId, callId, name: call.name, input: call.input, engineCallId: call.engineId })), { discard: true })

      // A stop during generation keeps the calls already complete, recorded so each gets a result saying it did not run.
      const hooks: CallHooks<EventSettlementError | SessionStoreError> = {
        phase: (phase) => update(ActivityAmbient, Option.some({ _tag: "phase", stepId, phase })),
        delta: (part, delta, at) => update(ActivityAmbient, Option.some({ _tag: "output", stepId, part, delta, at })),
        toolInput: (name, delta) => update(ActivityAmbient, Option.some({ _tag: "tool_input", stepId, name, delta })),
        report: (report) => update(ActivityAmbient, Option.some({ _tag: "report", stepId, ...report })),
        flush: (group) => emit({
          _tag: "step_output",
          time: DateTime.unsafeMake(group.started),
          stepId,
          part: group.part,
          deltas: group.deltas,
          at: group.at,
        }),
        interrupted: record,
      }

      const step = Effect.gen(function* () {
        const built = yield* buildRequest({
          context, model, capabilities,
          window: yield* read.get(Window),
          reasoningEffort: turn.value.reasoningEffort,
          settings: turn.value.settings,
          sessionDirectory: current.directory,
          extra: [],
          tools: true,
        }).pipe(Effect.either)
        if (Either.isLeft(built)) {
          yield* endStep(emit, stepId, { _tag: "failed", failure: { _tag: "rejected", message: "This request could not be built for the model." } }, Option.none())
          return
        }
        const outcome = yield* restore(callModel(built.right, { id: `step:${stepId}`, model }, hooks))
        if (outcome._tag === "failed") {
          yield* endStep(emit, stepId, { _tag: "failed", failure: outcome.failure }, outcome.result.report)
          return
        }
        const { result } = outcome
        if (result.calls.length === 0) {
          yield* endStep(emit, stepId, { _tag: "finished", finishReason: Option.getOrElse(result.finishReason, () => "stop") }, result.report)
          return
        }
        yield* record(result.calls)
      })

      yield* step.pipe(Effect.catchAllCause((cause) => Cause.isInterrupted(cause) ? finishInterrupted(read, emit, stepId, interruption, cause) : Effect.failCause(cause)))
    }))),

    // Runs one recorded tool call; the last call's end ends the step. A call whose turn was stopped or
    // steered before it ran is recorded as not run, with the rest of the step.
    on.signal(ToolCallReady, ({ signal, read, emit, update, interruption }) => Effect.uninterruptibleMask((restore) => Effect.gen(function* () {
      const { stepId, callId } = signal.payload
      const running = Option.filter((yield* read.get(Step)).step, (step) => step.stepId === stepId)
      const call = Option.flatMap(running, (step) => Option.fromNullable(step.calls.find((candidate) => candidate.callId === callId && !candidate.ended)))
      if (Option.isNone(call)) return
      const before = yield* interruptionOf(read, interruption)
      if (Option.isSome(before)) return yield* endInterrupted(read, emit, stepId, before.value)
      const session = yield* read.get(Session)
      if (Option.isNone(session.context) || Option.isNone(session.capabilities)) return
      const homeDirectory = session.context.value.homeDirectory
      const skills = session.skills
      const limit = Option.getOrUndefined(session.capabilities.value.contextLength)

      const run = Effect.gen(function* () {
        yield* emit({ _tag: "tool_call_started", time: yield* now, callId })
        const limitBytes = Math.max(MIN_RESULT_BYTES, Math.min(outputLimitBytes(limit), stepResultBudgetBytes(limit, estimatedPromptTokens(yield* read.get(Window)))))
        const reportOutput = (tail: string) => update(ActivityAmbient, Option.some({ _tag: "tool_output", callId, tail })).pipe(Effect.ignore)
        const executed = capped(yield* execute(call.value, homeDirectory, skills, limitBytes, reportOutput, restore), limitBytes + HARNESS_LINES_BYTES)
        yield* emit({ _tag: "tool_call_ended", time: yield* now, callId, outcome: executed })
        const after = yield* read.get(Step)
        if (unendedCalls(after).length === 0) {
          yield* endStep(emit, stepId, { _tag: "finished", finishReason: "tool_calls" }, Option.flatMap(after.step, (step) => step.report))
        }
      })

      yield* run.pipe(Effect.catchAllCause((cause) => Cause.isInterrupted(cause) ? finishInterrupted(read, emit, stepId, interruption, cause) : Effect.failCause(cause)))
    }))),
  ],
})
