import { findLocalModelById, type CountryCode, type ExploreGroupId, type LocalModel, type MagnitudeClient, type ModelCatalogState, type ModelId } from "@magnitudedev/sdk"
import { Context, Effect, Option, type Scope } from "effect"
import { existingAcnConnection } from "../server/acn-connection"
import { MODEL_REFERENCE_MESSAGE, ModelCommandError, parseModelIdReference, type ModelIdReference } from "./model-references"

export type CliModelsClient = Pick<MagnitudeClient, "models" | "huggingFace"> & {
  readonly configuration?: Pick<
    MagnitudeClient["configuration"],
    "getGpuDevices" | "setGpuDevices" | "getMemoryLimits" | "setMemoryLimits"
  >
}

/** How inference commands reach the service; by default the running Magnitude service, acquired only when a command needs it. */
export class CliModelsConnection extends Context.Reference<CliModelsConnection>()("CliModelsConnection", {
  defaultValue: (): { readonly connect: Effect.Effect<CliModelsClient, unknown, Scope.Scope> } => ({
    connect: Effect.map(existingAcnConnection, ({ client }) => client),
  }),
}) {}

export const withClient = <A>(use: (client: CliModelsClient) => Effect.Effect<A, unknown>) =>
  Effect.scoped(Effect.gen(function* () {
    const { connect } = yield* CliModelsConnection
    return yield* use(yield* connect)
  }))

export const readCatalog = (client: CliModelsClient) => client.models.getCatalog({})
export const readHardware = (client: CliModelsClient) => client.models.getLocalEnvironment({})
export const readRecommendations = (client: CliModelsClient, developerCountry: Option.Option<CountryCode>) =>
  client.models.getRecommendations({ developerCountry })

/** Every local product the catalog lists: catalog models and visible custom models. */
export const catalogProducts = (catalog: ModelCatalogState): readonly LocalModel[] =>
  catalog._tag === "Initializing" ? [] : catalog.models.flatMap((entry) => entry._tag === "Local" ? [entry.product] : [])

/** Every model a command can address by ID: the visible ones and the ones the person hid. */
export const addressableModels = (catalog: ModelCatalogState): readonly LocalModel[] =>
  catalog._tag === "Initializing" ? [] : [...catalogProducts(catalog), ...catalog.hiddenLocalModels]

/** Whether a model ID names a model on this computer: offered, hidden, or one the engine can't run; unknown until local models are read. */
export const knowsModel = (client: CliModelsClient, modelId: ModelId) => Effect.flatMap(readCatalog(client), (catalog) =>
  catalog._tag === "Initializing"
    ? Effect.fail(new ModelCommandError({ message: "Local models are initializing. Try again shortly." }))
    : Effect.succeed(Option.isSome(findLocalModelById(addressableModels(catalog), modelId))
      || catalog.unsupportedLocalModels.some((model) => Option.contains(model.modelId, modelId))))

const resolveModelIdReference = (client: CliModelsClient, ref: ModelIdReference): Effect.Effect<ModelId, unknown> => {
  if (ref._tag === "Canonical") return Effect.succeed(ref.modelId)
  return readCatalog(client).pipe(Effect.flatMap((catalog) => {
    if (catalog._tag === "Initializing") {
      return Effect.fail(new ModelCommandError({ message: "Local models are initializing. Try again shortly." }))
    }
    const match = findLocalModelById(addressableModels(catalog), ref.alias)
    return Option.match(match, {
      onNone: () => Effect.fail(new ModelCommandError({ message: `Unknown model: ${ref.alias}` })),
      onSome: (model) => Effect.succeed(model.modelId),
    })
  }))
}

/** Resolves a canonical model ID or legacy `<base>:<variant>` alias against the catalog. */
export const resolveModelId = (client: CliModelsClient, input: string): Effect.Effect<ModelId, unknown> =>
  parseModelIdReference(input.trim()).pipe(Effect.flatMap((ref) => resolveModelIdReference(client, ref)))

/** Resolves an Explore group slug (`lfm3-1.7b`) to the quant chosen for this computer (or its first rung). */
export const resolveExploreGroupModelId = (
  client: CliModelsClient,
  groupId: ExploreGroupId,
): Effect.Effect<ModelId, unknown> =>
  readRecommendations(client, Option.none()).pipe(
    Effect.map(({ models }) => Option.fromNullable(models.find(({ base }) => base === groupId.toLowerCase())).pipe(
      Option.flatMap(({ chosen, rungs }) => Option.orElse(chosen, () => Option.fromNullable(rungs[0]))),
    )),
    Effect.flatMap(Option.match({
      onNone: () => Effect.fail(new ModelCommandError({ message: `${MODEL_REFERENCE_MESSAGE}: ${groupId}` })),
      onSome: Effect.succeed,
    })),
  )

/** Validates the model ID syntax before connecting to the service, then resolves legacy aliases if needed. */
export const withResolvedModelId = <A>(
  input: string,
  use: (client: CliModelsClient, modelId: ModelId) => Effect.Effect<A, unknown>,
) => parseModelIdReference(input.trim()).pipe(
  Effect.flatMap((ref) => withClient((client) =>
    resolveModelIdReference(client, ref).pipe(Effect.flatMap((modelId) => use(client, modelId))),
  )),
)
