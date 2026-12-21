import { renderToStaticMarkup } from "react-dom/server"
import { Atom, Registry, RegistryProvider, Result } from "@effect-atom/atom-react"
import { Effect, Exit, Option, Schema } from "effect"
import { describe, expect, it } from "vitest"
import {
  AgentClientProvider,
  idleLive,
  defaultTurnSettings,
  emptyDraft,
  sessionConfigSave,
  sessionSend,
  selectedSession,
  type AgentClient,
  type ApplicationSession,
  type WatchedSession,
} from "@magnitudedev/client-common"
import { makeSetupModel, providerModelId } from "@magnitudedev/client-common/fixtures/model"
import { DirectoryPathSchema, InvalidSessionRequest, type SessionConfigAck, InferenceModelsResponseSchema, ServingModelId, SessionId, StepId, TurnId, type LocalModelsState } from "@magnitudedev/sdk"
import { SessionProvider } from "../session"
import type { ServiceObservation } from "../service-view"
import { ChatPage } from "./chat"
import { sendWithLatestConfig } from "./chat/send"
import { chatModelsPending } from "./chat/served-models"

const inferenceModel = Schema.decodeUnknownSync(InferenceModelsResponseSchema)({
  object: "list",
  data: [
    {
      id: "qwen-test",
      name: "Qwen Test",
      description: "",
      created: 0,
      object: "model",
      owned_by: "local",
      context_length: 32768,
      architecture: { input_modalities: ["text"], output_modalities: ["text"] },
      top_provider: { context_length: 32768, max_completion_tokens: 32768 },
      supported_parameters: ["tools"],
      reasoning: null,
    },
  ],
}).data[0]!

const localState = (discoveryComplete: boolean, installed = true): LocalModelsState => ({
  preparation: {
    discovery: { complete: discoveryComplete, modelsFound: installed ? 1 : 0 },
    assessment: { complete: true, settledModels: 1, totalModels: 1 },
    measurement: { _tag: "Measured" },
  },
  unsupported: [],
  hidden: [],
  models: [makeSetupModel(installed)],
})

describe("chatModelsPending", () => {
  it("stays pending until servable models, local model discovery, and saved defaults settle", () => {
    expect(chatModelsPending({ servable: Result.initial(), local: Result.success(localState(true)), defaults: Result.success({}), models: [] })).toBe(true)
    expect(chatModelsPending({ servable: Result.success({ data: [inferenceModel] }), local: Result.initial(), defaults: Result.success({}), models: [inferenceModel] })).toBe(true)
    expect(chatModelsPending({ servable: Result.success({ data: [inferenceModel] }), local: Result.success(localState(true)), defaults: Result.initial(), models: [inferenceModel] })).toBe(true)
    expect(chatModelsPending({ servable: Result.success({ data: [] }), local: Result.success(localState(false)), defaults: Result.success({}), models: [] })).toBe(true)
  })

  it("waits when servable models are refetching after discovery found ready local models, without blanking on ordinary refresh", () => {
    expect(chatModelsPending({
      servable: Result.success({ data: [] }, { waiting: true }),
      local: Result.success(localState(true, true)),
      defaults: Result.success({}),
      models: [],
    })).toBe(true)
    expect(chatModelsPending({
      servable: Result.success({ data: [inferenceModel] }, { waiting: true }),
      local: Result.success(localState(true, true)),
      defaults: Result.success({}),
      models: [inferenceModel],
    })).toBe(false)
    expect(chatModelsPending({
      servable: Result.success({ data: [] }, { waiting: true }),
      local: Result.success(localState(true, false)),
      defaults: Result.success({}),
      models: [],
    })).toBe(false)
  })

  it("holds pending while installed models are still assessing so chat does not flash between skeleton and empty state", () => {
    const assessingModel = { ...makeSetupModel(true), servingState: { _tag: "Assessing" as const, profile: { contextLength: 32768 } } }
    const assessedModel = makeSetupModel(true)
    const assessingState: LocalModelsState = {
      ...localState(true, true),
      preparation: {
        discovery: { complete: true, modelsFound: 1 },
        assessment: { complete: false, settledModels: 0, totalModels: 1 },
        measurement: { _tag: "Measured" },
      },
      models: [assessingModel],
    }
    expect(chatModelsPending({
      servable: Result.success({ data: [] }, { waiting: false }),
      local: Result.success(assessingState),
      defaults: Result.success({}),
      models: [],
    })).toBe(true)

    const partialState: LocalModelsState = {
      ...assessingState,
      preparation: {
        discovery: { complete: true, modelsFound: 2 },
        assessment: { complete: false, settledModels: 1, totalModels: 2 },
        measurement: { _tag: "Measured" },
      },
      models: [assessingModel, assessedModel],
    }
    expect(chatModelsPending({
      servable: Result.success({ data: [inferenceModel] }, { waiting: false }),
      local: Result.success(partialState),
      defaults: Result.success({}),
      models: [inferenceModel],
      settled: false,
    })).toBe(true)
    expect(chatModelsPending({
      servable: Result.success({ data: [inferenceModel] }, { waiting: false }),
      local: Result.success(partialState),
      defaults: Result.success({}),
      models: [inferenceModel],
      settled: true,
    })).toBe(false)

    const allAssessedTwo: LocalModelsState = {
      ...localState(true, true),
      models: [assessedModel, assessedModel],
    }
    expect(chatModelsPending({
      servable: Result.success({ data: [inferenceModel] }, { waiting: true }),
      local: Result.success(allAssessedTwo),
      defaults: Result.success({}),
      models: [inferenceModel],
      settled: false,
    })).toBe(true)
    expect(chatModelsPending({
      servable: Result.success({ data: [inferenceModel] }, { waiting: true }),
      local: Result.success(allAssessedTwo),
      defaults: Result.success({}),
      models: [inferenceModel],
      settled: true,
    })).toBe(false)
  })

  it("never stays pending when a query fails or everything has settled", () => {
    expect(chatModelsPending({ servable: Result.fail("offline"), local: Result.initial(), defaults: Result.initial(), models: [] })).toBe(false)
    expect(chatModelsPending({ servable: Result.initial(), local: Result.initial(), defaults: Result.fail("offline"), models: [] })).toBe(false)
    expect(chatModelsPending({ servable: Result.success({ data: [inferenceModel] }), local: Result.fail("offline"), defaults: Result.success({}), models: [inferenceModel] })).toBe(false)
    expect(chatModelsPending({ servable: Result.success({ data: [inferenceModel] }), local: Result.success(localState(true)), defaults: Result.success({}), models: [inferenceModel] })).toBe(false)
  })
})

describe("ChatPage startup loading state", () => {
  const renderChat = ({
    observation,
    servable = Result.initial(),
    defaults = Result.initial(),
    defaultMode = Result.success("full"),
    local = Result.initial(),
    chatId = null,
    watched = Result.initial(),
    saved = Result.initial(),
    onSearchMentions,
  }: {
    observation: ServiceObservation
    servable?: Result.Result<{ readonly data: readonly (typeof inferenceModel)[] }, unknown>
    defaults?: Result.Result<Record<string, never>, unknown>
    defaultMode?: Result.Result<"full" | "read_only", unknown>
    local?: Result.Result<LocalModelsState, unknown>
    chatId?: SessionId | null
    watched?: Result.Result<WatchedSession, unknown>
    saved?: Result.Result<SessionConfigAck, unknown>
    onSearchMentions?: () => void
  }) => {
    const localModelsService = { state: Atom.make(local) }
    const client = {
      runtime: { atom: () => Atom.make(Result.success(localModelsService)) },
      Configuration: { GetDefaultChatMode: () => Atom.make({ result: defaultMode }) },
      Models: {
        ListServableModels: () => Atom.make({ result: servable }),
      },
      Files: {
        SearchMentions: () => {
          onSearchMentions?.()
          return Atom.make({ result: Result.success({ candidates: [] }) })
        },
      },
      Skills: {
        WatchSkills: () => Atom.make({ result: Result.success({ folders: [], skills: [] }) }),
      },
      Session: {
        WatchSession: () => Atom.make({ result: watched }),
        ListModelDefaults: () => Atom.make({ result: defaults }),
        SendMessage: Atom.make(Result.initial()),
        SendNow: Atom.make(Result.initial()),
        WithdrawMessage: Atom.make(Result.initial()),
        StopTurn: Atom.make(Result.initial()),
        RenameSession: Atom.make(Result.initial()),
      },
    } as unknown as AgentClient
    const session = {
      openPathDialog: Option.none(),
      navigate: () => {
        throw new Error("not expected during static render")
      },
    } as unknown as ApplicationSession
    return renderToStaticMarkup(
      <RegistryProvider initialValues={[[selectedSession, chatId], [sessionConfigSave(chatId), saved]]}>
        <AgentClientProvider tag={client}>
          <SessionProvider session={session}>
            <ChatPage observation={observation} />
          </SessionProvider>
        </AgentClientProvider>
      </RegistryProvider>
    )
  }

  it("does not search mention files on initial chat render before the user types @", () => {
    let calls = 0
    renderChat({
      observation: { service: Result.success({ _tag: "Ready" as const }), tray: Option.none(), canRetry: false },
      servable: Result.success({ data: [inferenceModel] }),
      defaults: Result.success({}),
      onSearchMentions: () => { calls++ },
    })
    expect(calls).toBe(0)
  })

  it("shows a non-interactive starting skeleton before the service is ready", () => {
    for (const service of [Result.initial(), Result.success({ _tag: "Starting" as const })]) {
      const html = renderChat({ observation: { service, tray: Option.none(), canRetry: true } })
      expect(html).toContain("Starting Magnitude…")
      expect(html).toContain('aria-busy="true"')
      expect(html).toContain('data-slot="skeleton"')
      expect(html).not.toMatch(/<(button|input|textarea|form)\b/)
    }
  })

  it("shows an error instead of a skeleton when service observation fails", () => {
    const html = renderChat({ observation: { service: Result.fail("boom"), tray: Option.none(), canRetry: true } })
    expect(html).toContain("Magnitude needs your attention")
    expect(html).not.toContain('data-slot="skeleton"')
  })

  it("shows a non-interactive loading skeleton after the service is ready until models and defaults settle", () => {
    const html = renderChat({
      observation: { service: Result.success({ _tag: "Ready" }), tray: Option.none(), canRetry: true },
      servable: Result.initial(),
      defaults: Result.initial(),
      local: Result.initial(),
    })
    expect(html).toContain("Loading chat…")
    expect(html).toContain('aria-busy="true"')
    expect(html).toContain('data-slot="skeleton"')
    expect(html).not.toMatch(/<(button|input|textarea|form)\b/)
  })

  it("does not crash when local models settle before servable models arrive", () => {
    const html = renderChat({
      observation: { service: Result.success({ _tag: "Ready" }), tray: Option.none(), canRetry: true },
      servable: Result.initial(),
      defaults: Result.success({}),
      local: Result.success(localState(true)),
    })
    expect(html).toContain("Loading chat…")
    expect(html).toContain('data-slot="skeleton"')
  })

  it("renders the interactive composer with the selected model once startup data has settled", () => {
    const html = renderChat({
      observation: { service: Result.success({ _tag: "Ready" }), tray: Option.none(), canRetry: true },
      servable: Result.success({ data: [inferenceModel] }),
      defaults: Result.success({}),
      local: Result.success(localState(true)),
    })
    expect(html).toContain("<textarea")
    expect(html).toContain("New chat")
    expect(html).toContain('aria-label="Change permissions: Full access"')
    expect(html).toContain("Qwen Test")
    expect(html).not.toContain('data-slot="skeleton"')
  })

  const existingChat = () => {
    const legacyAlias = "setup-model:gguf:q4"
    const base = makeSetupModel(true)
    const aliasedLocal: LocalModelsState = {
      ...localState(true),
      models: [{ ...base, legacyAliases: [legacyAlias] }],
    }
    const servedHf = { ...inferenceModel, id: providerModelId, name: "Setup Model" } as unknown as typeof inferenceModel
    const chatId = SessionId.make("legacy-chat")
    const watched: WatchedSession = {
      _tag: "open",
      view: {
        session: { id: chatId, title: "Old chat", cwd: DirectoryPathSchema.make("/Users/sam"), time: { created: 100, updated: 200 }, messageCount: 1, running: false },
        config: { model: Option.none(), reasoningEffort: Option.none(), mode: "read_only", cwd: Option.none(), revision: 1 },
        activeTurnId: Option.none(),
        model: Option.some(ServingModelId.make(legacyAlias)),
        context: { used: 100, limit: Option.some(32768) },
        transcript: {
          entries: [
            {
              _tag: "step",
              id: StepId.make("step-1"),
              turnId: TurnId.make("turn-1"),
              model: ServingModelId.make(legacyAlias),
              started: 100,
              parts: [{ _tag: "text", text: "Hello from the past", time: { started: 100, ended: 200 } }],
              toolCalls: [],
              end: Option.some({ time: 200, outcome: { _tag: "completed", finishReason: "stop" }, usage: Option.none(), timings: Option.none() }),
            },
          ],
          pending: [],
        },
        live: idleLive,
      },
    }
    return {
      observation: { service: Result.success({ _tag: "Ready" } as const), tray: Option.none(), canRetry: true },
      servable: Result.success({ data: [servedHf] }),
      defaults: Result.success({}),
      local: Result.success(aliasedLocal),
      chatId,
      watched: Result.success(watched),
    }
  }

  it("uses the default for new chats and keeps saved permissions on existing chats", () => {
    const props = existingChat()
    const fresh = { ...props, chatId: null }
    expect(renderChat({ ...fresh, defaultMode: Result.success("read_only") })).toContain('aria-label="Change permissions: Read only"')
    expect(renderChat({ ...fresh, defaultMode: Result.initial() })).toContain("Loading chat…")
    expect(renderChat({ ...fresh, defaultMode: Result.fail(new Error("Invalid permissions")) })).toContain('aria-label="Change permissions: Read only"')
    expect(renderChat({ ...props, defaultMode: Result.success("full") })).toContain('aria-label="Change permissions: Read only"')
  })

  it("sends in another chat or a new chat without waiting for an unrelated preferences save", async () => {
    const { chatId, watched } = existingChat()
    const registry = Registry.make({ initialValues: [[sessionConfigSave(chatId), Result.initial(true)]] })
    const watch = Atom.make({ result: watched })
    const sent: SessionId[] = []
    try {
      for (const id of [SessionId.make("other"), SessionId.make("fresh")]) {
        const payload = Effect.runSync(sessionSend(id, { ...emptyDraft, text: "Hi" }, {
          model: ServingModelId.make("qwen-test"), mode: "read_only", expectedRevision: 0,
          reasoningEffort: Option.none(), settings: defaultTurnSettings,
        }))
        await sendWithLatestConfig({
          registry, watch, payload, lastSend: Result.initial(),
          resolve: () => { throw new Error("Unexpected config change") },
          send: async message => {
            sent.push(message.sessionId)
            return Exit.succeed({ sessionId: message.sessionId, revision: 1 })
          },
        })
      }
      expect(sent).toEqual(["other", "fresh"])
      expect(registry.get(sessionConfigSave(chatId)).waiting).toBe(true)
    } finally {
      registry.dispose()
    }
  })

  it("sends once under the latest permissions after a delayed conflict, keeping the original message ID and content", async () => {
    const { chatId: sessionId, watched } = existingChat()
    const registry = Registry.make()
    const watch = Atom.keepAlive(Atom.make<{ result: Result.Result<WatchedSession, never> }>({ result: Result.initial() }))
    const payload = Effect.runSync(sessionSend(sessionId, { ...emptyDraft, text: "Read the notes" }, {
      model: ServingModelId.make("qwen-test"), mode: "full", expectedRevision: 0,
      reasoningEffort: Option.none(), settings: defaultTurnSettings,
    }))
    const currentConfig = { sessionId, revision: 1 }
    const attempts: Array<typeof payload> = []
    const sent = sendWithLatestConfig({
      registry, watch, payload, lastSend: Result.initial(),
      resolve: () => ({ model: payload.model, reasoningEffort: payload.reasoningEffort, settings: payload.settings }),
      send: async message => {
        attempts.push(message)
        return message.expectedRevision === 0
          ? Exit.fail(new InvalidSessionRequest({ reason: "config_changed", detail: Option.none(), currentConfig }))
          : Exit.succeed(currentConfig)
      },
    })
    await Promise.resolve()
    expect(attempts).toEqual([payload])
    registry.set(watch, { result: watched })
    expect(await sent).toBe("read_only")
    expect(attempts).toEqual([payload, { ...payload, expectedRevision: 1, mode: "read_only" }])
    registry.dispose()
  })

  it("gates the pickers until the watched revision catches up after a save or conflict", () => {
    const props = existingChat()
    const { chatId } = props
    const html = renderChat({ ...props, saved: Result.success({ sessionId: chatId, revision: 1 }) })
    const currentConfig = { sessionId: chatId, revision: 2 }
    for (const saved of [
      Result.success(currentConfig),
      Result.fail(new InvalidSessionRequest({ reason: "config_changed", detail: Option.none(), currentConfig })),
    ]) {
      const delayed = renderChat({ ...props, saved })
      for (const label of ["Change permissions", "Model and thinking"]) {
        const trigger = new RegExp('<button[^>]*aria-label="' + label + ':[^>]*>')
        expect(html.match(trigger)?.[0]).not.toContain("disabled")
        expect(delayed.match(trigger)?.[0]).toContain("disabled")
      }
    }
  })

  it("resolves a legacy catalog alias stored in an older chat transcript to the canonical served hf model", () => {
    const html = renderChat(existingChat())
    expect(html).toContain("Setup Model")
    expect(html).toContain("Hello from the past")
    expect(html).toContain('aria-label="Change permissions: Read only"')
    expect(html).not.toContain("setup-model:gguf:q4")
    expect(html).not.toContain("unavailable")
  })
})
