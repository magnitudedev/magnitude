/// <reference path="./assets.d.ts" />
import { inspectHarnessConnection, skillText } from "./inspection"
import { SqliteDriver } from "@magnitudedev/storage/sqlite"
import * as CommandExecutor from "@effect/platform/CommandExecutor"
import * as FileSystem from "@effect/platform/FileSystem"
import * as HttpClient from "@effect/platform/HttpClient"
import * as Path from "@effect/platform/Path"
import {
  HarnessConnectionError,
  HarnessIdSchema,
  type HarnessConnection,
  type HarnessConnectOptions,
  type HarnessDestination,
  type HarnessId,
} from "./types"
import type { HarnessConnectionStatus } from "@magnitudedev/sdk"
import {
  makeInferenceClient,
  ProviderModelIdSchema,
  ReasoningEffortSchema,
  type InferenceModel,
  type ProviderModelId,
} from "@magnitudedev/sdk"
import { makeStateDocument } from "@magnitudedev/storage"
import { Cause, DateTime, Effect, Option, Schema } from "effect"
import { ConnectionTransaction, connectionTransaction } from "./transaction"
import { withConnectionLock } from "./lock"
import { delimiter } from "node:path"
import { writeFileAtomic } from "./configuration-file"
import {
  HarnessModelSchema,
  HarnessCompanionStateSchema,
  type HarnessConnectionSpec,
  type HarnessConnector,
  type HarnessInstallation,
  type HarnessModel,
  type HarnessCompanionState,
  type HarnessRestore,
  HarnessRestoreSchema,
} from "./contract"
import { resolveHarnessConnectionPaths, type HarnessConnectionPaths } from "./paths"
import { describeHarnessSetup } from "./setup"
import { makeHarnessConnectorRegistry, type HarnessConnectorRegistry } from "./registry"
import { OPENAI_BASE_URL, readOr } from "./shared"
import { envVar } from "./shell-env"
import bundledSkill from "./magnitude-skill.md" with { type: "text" }

const skillContents = skillText(bundledSkill)

export {
  ANTHROPIC_BASE_URL,
  CODEX_PROXY_BASE_URL,
  HERMES_PROXY_BASE_URL,
  OPENAI_BASE_URL,
  anthropicLocalModelId,
  codexLocalModelId,
  hermesLocalModelId,
  removeOwnedJsonc,
  updateJsonc,
  updateYaml,
} from "./shared"
export { clineModelCatalog, clineModelRegistryEntry, clineProviderSettings } from "./connectors/cline"
export { CLAUDE_AUTH_TOKEN_PLACEHOLDER, CLAUDE_GATEWAY_DISCOVERY } from "./connectors/claude-code"
export { codexModelCatalog } from "./connectors/codex"
export { hermesProviderConfig, hermesReasoningOverrides } from "./connectors/hermes"
export { ohMyPiProviderConfig } from "./connectors/oh-my-pi"
export { openClawAgentConfig, openClawProviderConfig } from "./connectors/openclaw"
export { openCodeProviderConfig } from "./connectors/opencode"
export {
  PI_COMPANION_EXTENSION_PATH,
  PI_COMPANION_PACKAGE_IDENTITY,
  makePiCompanion,
  piPackageExtensionEnabled,
  piProviderConfig,
} from "./connectors/pi"
export { makeHarnessConnectorRegistry } from "./registry"
export { describeHarnessSetup, type HarnessSetup, type HarnessSetupTarget, type SetupPlatform } from "./setup"
export { envVar, resolveHarnessEnvironment, harnessCommandExecutor } from "./shell-env"
export * from "./types"
export { harnessConnectionPaths, resolveHarnessConnectionPaths, type HarnessConnectionPaths } from "./paths"
export type { HarnessConnectionSpec, HarnessConnector, HarnessInstallation, HarnessModel } from "./contract"

const ManifestEntrySchema = Schema.Struct({
  harness: HarnessIdSchema,
  models: Schema.optionalWith(Schema.Array(HarnessModelSchema), { default: () => [] }),
  restore: Schema.optionalWith(HarnessRestoreSchema, { as: "Option", exact: true }),
  companion: Schema.optionalWith(HarnessCompanionStateSchema, { as: "Option", exact: true }),
  skillInstalled: Schema.optionalWith(Schema.Boolean, { as: "Option", exact: true }),
  updatedAt: Schema.optionalWith(Schema.String, { default: () => "1970-01-01T00:00:00.000Z" }),
})
const ManifestSchema = Schema.Struct({
  connections: Schema.Array(ManifestEntrySchema),
})
type Manifest = typeof ManifestSchema.Type
type ManifestEntry = typeof ManifestEntrySchema.Type

const emptyManifest = (): Manifest => ({ connections: [] })

const failure = (
  operation: HarnessConnectionError["operation"],
  message: string,
  harness?: HarnessId,
) => new HarnessConnectionError({ operation, harness, message })

export const harnessExecutableSearchPath = (value = envVar(process.env, "PATH") ?? ""): string => value
  .split(delimiter)
  .filter((directory) => !directory.replaceAll("\\", "/").endsWith("/node_modules/.bin"))
  .join(delimiter)

/**
 * `canonicalModel` names the model an ID now means: a catalog model's ID for the ID its files had as a
 * found model before an upgrade, otherwise the ID itself. Sync moves a harness selection to it.
 */
export interface HarnessConnectionOptions {
  readonly canonicalModel?: (modelId: ProviderModelId) => Effect.Effect<ProviderModelId>
  readonly paths?: HarnessConnectionPaths
  readonly serviceEndpoint?: string
  readonly detect?: (connector: HarnessConnector) => Effect.Effect<Option.Option<HarnessInstallation>, never, CommandExecutor.CommandExecutor>
  readonly resolveModels?: Effect.Effect<ReadonlyArray<HarnessModel>, unknown, HttpClient.HttpClient>
  readonly now?: () => Date
  readonly registry?: HarnessConnectorRegistry
  readonly installStartup?: Effect.Effect<
    void,
    unknown,
    FileSystem.FileSystem | Path.Path | CommandExecutor.CommandExecutor
  >
}

const upsertManifest = (
  manifest: Manifest,
  harness: HarnessId,
  models: ReadonlyArray<HarnessModel>,
  restore: Option.Option<HarnessRestore>,
  companion: Option.Option<HarnessCompanionState>,
  skillInstalled: Option.Option<boolean>,
  now: () => Date,
) => ({
  connections: [
    ...manifest.connections.filter((entry) => entry.harness !== harness),
    { harness, models: [...models], restore, companion, skillInstalled, updatedAt: now().toISOString() },
  ],
}) satisfies Manifest

/** What disconnect restores: the first connection's record, with any endpoint of the user's own replaced since. */
const mergeRestore = (
  recorded: Option.Option<HarnessRestore>,
  captured: Option.Option<HarnessRestore>,
): Option.Option<HarnessRestore> => Option.match(Option.all([recorded, captured]), {
  onNone: () => Option.orElse(recorded, () => captured),
  onSome: ([first, { baseUrl, cline }]) => Option.some({
    ...first,
    ...(baseUrl === undefined ? {} : { baseUrl }),
    ...(cline === undefined ? {} : {
      cline: {
        ...cline,
        ...(cline.models === undefined && first.cline?.models !== undefined
          ? { models: first.cline.models }
          : {}),
      },
    }),
  }),
})

const entrySpec = (entry: ManifestEntry) => ({
  models: entry.models,
  restore: entry.restore,
})

const toHarnessModel = (model: InferenceModel): HarnessModel => {
  const reasoning = Option.match(Option.filter(model.reasoning, (value) => value !== null), {
    onNone: () => ({ supported: false as const, efforts: [] as const }),
    onSome: (value) => ({
      supported: true as const,
      efforts: value.supported_efforts.map((effort) => Schema.decodeSync(ReasoningEffortSchema)(effort)),
      defaultEffort: Schema.decodeSync(ReasoningEffortSchema)(value.default_effort),
    }),
  })
  return Schema.decodeSync(HarnessModelSchema)({
    id: model.id,
    name: model.name,
    description: model.description,
    contextWindow: model.context_length,
    maxOutputTokens: model.top_provider.max_completion_tokens,
    capabilities: {
      vision: model.architecture.input_modalities.includes("image"),
      tools: model.supported_parameters.includes("tools"),
      structuredOutput: model.supported_parameters.includes("structured_outputs"),
      reasoning,
    },
  })
}

const discoverMagnitudeModels = (baseUrl?: string) => Effect.gen(function* () {
  const client = yield* makeInferenceClient(baseUrl === undefined ? undefined : { baseUrl })
  const response = yield* client.listModels()
  return response.data.map(toHarnessModel)
})

const uniqueModels = (models: ReadonlyArray<HarnessModel>): ReadonlyArray<HarnessModel> => models.filter(
  (model, index) => models.findIndex((candidate) => candidate.id === model.id) === index,
)

const containsModel = (models: ReadonlyArray<HarnessModel>, modelId: ProviderModelId): boolean =>
  models.some(({ id }) => id === modelId)

export const makeHarnessConnectionService = (options: HarnessConnectionOptions = {}) => Effect.gen(function* () {
  const runtime = yield* Effect.runtime<
    FileSystem.FileSystem | Path.Path | CommandExecutor.CommandExecutor | HttpClient.HttpClient | SqliteDriver
  >()
  const paths = options.paths ?? (yield* resolveHarnessConnectionPaths())
  const registry = options.registry ?? makeHarnessConnectorRegistry(paths, options.serviceEndpoint === undefined ? {} : { serviceEndpoint: options.serviceEndpoint })
  const now = options.now ?? (() => new Date())
  const manifestState = makeStateDocument({
    path: paths.manifest,
    schema: ManifestSchema,
    initial: emptyManifest,
    equivalence: Schema.equivalence(ManifestSchema),
  })
  const readManifest = Effect.flatMap(manifestState, (state) => state.get)
  const updateManifest = (f: (manifest: Manifest) => Manifest) => Effect.gen(function* () {
    const state = yield* manifestState
    const transaction = yield* ConnectionTransaction
    return yield* transaction.commit(state.update(f))
  })
  const detect = options.detect ?? ((connector: HarnessConnector) => connector.detect(harnessExecutableSearchPath()))
  const canonicalModel = options.canonicalModel ?? Effect.succeed
  /** The selection a sync writes: the harness's current Magnitude model, when that ID now names another model. */
  const renamedSelection = (connector: HarnessConnector, models: ReadonlyArray<HarnessModel>) =>
    connector.selectedModel.pipe(
      Effect.flatMap(Option.match({
        onNone: () => Effect.succeed(Option.none<ProviderModelId>()),
        onSome: (selected) => canonicalModel(selected).pipe(Effect.map((canonical) =>
          canonical !== selected && containsModel(models, canonical) ? Option.some(canonical) : Option.none())),
      })),
      Effect.orElseSucceed(() => Option.none<ProviderModelId>()),
    )
  const resolveModels = options.resolveModels ?? discoverMagnitudeModels(options.serviceEndpoint === undefined ? undefined : `${options.serviceEndpoint}/inference/`)
  const mutationLock = yield* Effect.makeSemaphore(1)
  const provide = <A, E, R>(effect: Effect.Effect<A, E, R>) => Effect.provide(effect, runtime)

  const connectorOperation = <A, R>(
    operation: HarnessConnectionError["operation"],
    connector: HarnessConnector,
    effect: Effect.Effect<
      A,
      unknown,
      R
    >,
  ) => effect.pipe(
    Effect.mapError((error) => error instanceof HarnessConnectionError
      ? error
      : failure(operation, String(error), connector.id)),
    Effect.catchAllDefect((defect) => Effect.fail(failure(
      operation,
      defect instanceof Error ? defect.message : String(defect),
      connector.id,
    ))),
  )

  const installed = (connector: HarnessConnector) => provide(detect(connector))

  const inspectConnections = provide(Effect.gen(function* () {
    const manifest = yield* readOr(paths.manifest, '{"connections":[]}').pipe(Effect.flatMap(contents =>
      Schema.decodeUnknown(Schema.parseJson(ManifestSchema))(contents).pipe(Effect.mapError(() =>
        failure("list", `The saved connection record is invalid. Check or restore ${paths.manifest}.`)))))
    return yield* Effect.forEach(registry.ordered, (connector) => Effect.gen(function* () {
      const installation = yield* installed(connector)
      const entry = manifest.connections.find(({ harness }) => harness === connector.id)
      const inspection = yield* inspectHarnessConnection(paths, connector, entry?.models ?? [],
        (connector.skillRequired === true || entry && Option.getOrElse(entry.skillInstalled, () => false)) ? Option.some(skillContents) : Option.none(), options.serviceEndpoint)
      return {
        id: connector.id,
        name: connector.name,
        installed: Option.isSome(installation),
        version: Option.flatMapNullable(installation, ({ version }) => version),
        managed: entry !== undefined,
        inspection,
        // Only the files it has actually written: Pi, for one, writes its settings only once a model is chosen.
        configurationFiles: yield* Effect.filter(connector.configurationFiles, (file) => FileSystem.FileSystem.pipe(
          Effect.flatMap((fs) => fs.exists(file)), Effect.orElseSucceed(() => false))),
        plugin: Option.fromNullable(connector.companion).pipe(Option.map(({ description }) => ({ name: description.name, source: description.source }))),
      } satisfies HarnessConnectionStatus
    }))
  })).pipe(Effect.mapError((error) => error instanceof HarnessConnectionError ? error : failure("list", String(error))))

  const list: HarnessConnection["list"] = inspectConnections.pipe(Effect.map((rows) => rows.map((row): HarnessDestination => {
    const connector = registry.get(row.id)
    return {
      id: row.id, name: row.name,
      availability: row.installed ? "Installed" : "Not installed",
      selectable: row.installed,
      connected: row.inspection._tag === "Connected",
      ...(connector.note === undefined ? {} : { note: connector.note }),
      ...(connector.companion === undefined ? {} : { companion: connector.companion.description }),
      ...(connector.skillRequired === true ? { skillRequired: true } : {}),
    }
  }).sort((a, b) => Number(b.selectable) - Number(a.selectable))))

  const installStartup = provide(options.installStartup ?? Effect.fail(failure("startup", "Application startup registration is unavailable in this host"))).pipe(
    Effect.mapError((error) => failure("startup", String(error))),
  )

  const withMutationLock = <A, E, R>(operation: HarnessConnectionError["operation"], effect: Effect.Effect<A, E, R>) =>
    provide(mutationLock.withPermits(1)(withConnectionLock(paths.manifest, effect))).pipe(
      Effect.catchAllCause((cause) => Cause.isInterruptedOnly(cause)
        ? Effect.interrupt
        : cause._tag === "Fail" && cause.error instanceof HarnessConnectionError
          ? Effect.fail(cause.error)
          : Effect.fail(failure(operation, Cause.prettyErrors(cause).map(error => error.message).join("; ")))),
    )

  const connect = (harness: HarnessId, connectOptions: HarnessConnectOptions) => provide(connectionTransaction(Effect.gen(function* () {
    const connector = registry.get(harness)
    const installation = yield* installed(connector)
    if (Option.isNone(installation)) return yield* failure("connect", `${connector.name} is not installed`, harness)
    const models = uniqueModels(yield* resolveModels)
    if (models.length === 0) return yield* failure("connect", "No installed Magnitude models are available", harness)
    const requested = Option.isSome(connectOptions.model)
      ? Option.some(yield* canonicalModel(connectOptions.model.value))
      : Option.none<ProviderModelId>()
    if (Option.isSome(requested) && !containsModel(models, requested.value)) {
      return yield* failure("connect", `Magnitude model is not installed: ${requested.value}`, harness)
    }
    const manifest = yield* readManifest
    const existing = manifest.connections.find((entry) => entry.harness === harness)
    const previousModels = existing?.models
    const spec: HarnessConnectionSpec = {
      models,
      model: requested,
      installation: installation.value,
      ...(previousModels === undefined ? {} : { previousModels }),
    }
    const shouldInstallStartup = connectOptions.launchOnStartup === true
    const shouldInstallSkill = connector.skillRequired === true || connectOptions.installSkill === true
    const companionResult = connector.companion === undefined
      ? Option.none<{
          readonly state: HarnessCompanionState
          readonly status: "installed" | "enabled" | "already-installed"
        }>()
      : Option.some(yield* connectorOperation(
          "connect",
          connector,
          connector.companion.reconcile({
            installation: installation.value,
            previous: Option.fromNullable(existing).pipe(Option.flatMap(({ companion }) => companion)),
          }),
        ))
    if (shouldInstallStartup) yield* installStartup
    if (shouldInstallSkill) yield* installSkill(harness)
    const captured = yield* connectorOperation("connect", connector, connector.connect(spec))
    const restore = mergeRestore(existing?.restore ?? Option.none(), captured)
    const companion = Option.match(companionResult, {
      onNone: () => Option.none<HarnessCompanionState>(),
      onSome: ({ state }) => Option.some(state),
    })
    yield* updateManifest((manifest) => upsertManifest(
      manifest,
      harness,
      models,
      restore,
      companion,
      Option.some(shouldInstallSkill || (existing !== undefined && Option.getOrElse(existing.skillInstalled, () => false))),
      now,
    ))
    return {
      companion: Option.flatMap(companionResult, ({ status, state }) => connector.companion === undefined
        ? Option.none()
        : Option.some({
            ...connector.companion.description,
            source: state.source,
            status,
            activationInstructions: connector.companion.activationInstructions,
          })),
      skillInstalled: shouldInstallSkill,
      startupInstalled: shouldInstallStartup,
    }
  }).pipe(Effect.mapError((error) => error instanceof HarnessConnectionError
    ? error
    : failure("connect", String(error), harness)))))

  /** Applies each managed connection again with the current model set, moving an alias selection as it goes. */
  const syncEntries = (entries: ReadonlyArray<ManifestEntry>, models: ReadonlyArray<HarnessModel>) =>
    Effect.forEach(entries, (entry) => connectionTransaction(Effect.gen(function* () {
      const connector = registry.get(entry.harness)
      const installation = connector.id === "codex" || connector.companion !== undefined
        ? yield* installed(connector)
        : Option.some({ executable: connector.executable })
      if (Option.isNone(installation)) return yield* failure(
        "sync",
        `${connector.name} is not installed`,
        connector.id,
      )
      const spec: HarnessConnectionSpec = {
        models,
        model: yield* renamedSelection(connector, models),
        installation: installation.value,
        previousModels: entry.models,
      }
      const companionResult = connector.companion === undefined
        ? Option.none<{
            readonly state: HarnessCompanionState
          }>()
        : Option.some(yield* connectorOperation("sync", connector, connector.companion.reconcile({
            installation: installation.value,
            previous: entry.companion,
          })))
      if (connector.skillRequired === true || Option.getOrElse(entry.skillInstalled, () => false)) yield* installSkill(entry.harness)
      const captured = yield* connectorOperation("sync", connector, connector.connect(spec))
      yield* updateManifest((current) => upsertManifest(
        current,
        entry.harness,
        models,
        // A sync that only renames a selection replaces nothing of the user's.
        mergeRestore(entry.restore, Option.filter(captured, ({ baseUrl, cline }) => baseUrl !== undefined || cline !== undefined)),
        Option.match(companionResult, {
          onNone: () => Option.none(),
          onSome: ({ state }) => Option.some(state),
        }),
        entry.skillInstalled,
        now,
      ))
    })), { discard: true })

  const sync: HarnessConnection["sync"] = (harness) => provide(Effect.gen(function* () {
    const manifest = yield* readManifest
    const entries = harness === undefined
      ? manifest.connections
      : manifest.connections.filter((entry) => entry.harness === harness)
    if (harness !== undefined && entries.length === 0) {
      return yield* failure("sync", `${registry.get(harness).name} has no Magnitude harness connection`, harness)
    }
    const models = uniqueModels(yield* resolveModels)
    if (models.length === 0) return yield* failure("sync", "No installed Magnitude models are available", harness)
    yield* syncEntries(entries, models)
    return yield* list
  }).pipe(Effect.mapError((error) => error instanceof HarnessConnectionError
    ? error
    : failure("sync", String(error), harness))))

  /**
   * Syncs only the managed connections that are stale, and returns them: those whose selection names an
   * ID that now means another model, and those written with a context window a model is no longer served
   * at (this computer serves it at another context tier). Connections that are current, those the user has
   * since pointed at their own endpoint, and configuration Magnitude doesn't manage, are not touched, so
   * running it again changes nothing.
   */
  const syncStaleConnections: HarnessConnection["syncStaleConnections"] = provide(Effect.gen(function* () {
    const manifest = yield* readManifest
    if (manifest.connections.length === 0) return []
    const models = uniqueModels(yield* resolveModels)
    const windows = new Map(models.map((model) => [model.id, model.contextWindow]))
    const modelsChanged = (entry: ManifestEntry) =>
      entry.models.length !== models.length
      || entry.models.some((written) => windows.get(written.id) !== written.contextWindow)
    const managed = yield* Effect.filter(manifest.connections, (entry) =>
      Effect.orElseSucceed(registry.get(entry.harness).takenOver ?? Effect.succeed(false), () => false).pipe(
        Effect.map((takenOver) => !takenOver),
      ))
    const stale = yield* Effect.filter(managed, (entry) => modelsChanged(entry)
      ? Effect.succeed(true)
      : registry.get(entry.harness).selectedModel.pipe(
        Effect.flatMap(Option.match({
          onNone: () => Effect.succeed(false),
          onSome: (selected) => canonicalModel(selected).pipe(Effect.map((canonical) => canonical !== selected)),
        })),
        Effect.orElseSucceed(() => false),
      ))
    if (stale.length === 0) return []
    if (models.length === 0) return yield* failure("sync", "No installed Magnitude models are available")
    // Each connection syncs on its own: one harness that can't be synced never keeps the others stale.
    const outcomes = yield* Effect.forEach(stale, (entry) => syncEntries([entry], models).pipe(
      Effect.as(entry.harness),
      Effect.either,
    ))
    const synced = outcomes.flatMap((outcome) => outcome._tag === "Right" ? [outcome.right] : [])
    const failures = outcomes.flatMap((outcome) => outcome._tag === "Left" ? [outcome.left] : [])
    if (synced.length === 0 && failures.length > 0) return yield* Effect.fail(failures[0]!)
    yield* Effect.forEach(failures, (error) => Effect.logWarning(`Syncing a stale harness connection failed: ${String(error)}`), { discard: true })
    return synced
  })).pipe(Effect.mapError((error) => error instanceof HarnessConnectionError ? error : failure("sync", String(error))))

  const disconnect = (harness: HarnessId) => provide(connectionTransaction(Effect.gen(function* () {
    const manifest = yield* readManifest
    const entry = manifest.connections.find((candidate) => candidate.harness === harness)
    const connector = registry.get(harness)
    if (entry === undefined) {
      const inspection = yield* inspectHarnessConnection(paths, connector, [],
        connector.skillRequired === true ? Option.some(skillContents) : Option.none(), options.serviceEndpoint)
      if (inspection._tag === "Unavailable") return yield* failure("disconnect", inspection.reason, harness)
      if (inspection._tag !== "Connected") return
      // Existing provider configuration can predate the receipt. Explicit disconnect removes
      // that verified provider and its selection; there is no previous selection to restore.
      yield* connectorOperation("disconnect", connector, connector.disconnect({
        models: [], restore: Option.some({ model: Option.none() }),
      }))
      return
    }
    const installation = connector.companion === undefined
      ? Option.none<HarnessInstallation>()
      : yield* installed(connector)
    if (connector.companion !== undefined && Option.isNone(installation)) {
      return yield* failure("disconnect", `${connector.name} is not installed`, harness)
    }
    if (connector.companion !== undefined
        && Option.isSome(entry.companion)
        && Option.isSome(installation)) {
      yield* connectorOperation("disconnect", connector, connector.companion.disconnect({
        installation: installation.value,
        state: entry.companion.value,
      }))
    }
    yield* connectorOperation("disconnect", connector, connector.disconnect(entrySpec(entry))).pipe(
      Effect.zipRight(updateManifest((current) => ({
        connections: current.connections.filter((candidate) => candidate.harness !== harness),
      }))),
    )
  }).pipe(Effect.mapError((error) => error instanceof HarnessConnectionError
    ? error
    : failure("disconnect", String(error), harness)))))

  const installSkill: HarnessConnection["installSkill"] = (harness) => {
    const target = registry.get(harness).skillInstallationTarget
    return provide(
      writeFileAtomic(paths.skillInstallations[target].skillFile, skillContents).pipe(
        Effect.mapError((error) => failure("skill", String(error), harness)),
      ),
    )
  }

  const service = {
    list: mutationLock.withPermits(1)(list),
    connect: (harness, options) => withMutationLock("connect", connect(harness, options)),
    sync: (harness?: HarnessId) => withMutationLock("sync", sync(harness)),
    syncStaleConnections: withMutationLock("sync", syncStaleConnections),
    disconnect: (harness) => withMutationLock("disconnect", disconnect(harness)),
    installSkill,
    installStartup,
    describe: (target) => provide(Effect.gen(function* () {
      const models = uniqueModels(yield* resolveModels)
      const canonical = yield* canonicalModel(target.model)
      const model = models.find(candidate => candidate.id === canonical)
      if (model === undefined) return yield* failure("describe", `Magnitude model is not installed: ${target.model}`, target.harness)
      return describeHarnessSetup({ ...target, models, model, updatedAt: DateTime.formatIso(yield* DateTime.now) })
    })).pipe(Effect.mapError((error) => error instanceof HarnessConnectionError ? error : failure("describe", String(error), target.harness))),
  } satisfies HarnessConnection
  return { ...service, inspect: mutationLock.withPermits(1)(inspectConnections) }
})
