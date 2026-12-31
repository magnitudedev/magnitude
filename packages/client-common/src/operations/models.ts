import { Effect, Schedule } from "effect";
import { Models as Rpcs } from "@magnitudedev/sdk";
import { Group, Key, Mutation, QueryClient } from "@magnitudedev/effect-query";
import { type CandidateInspectionUpdate } from "@magnitudedev/sdk";
import { mutation, query, streamQuery } from "./bind";

const GetServingUsage = query(Rpcs.getServingUsage, client => client.models.getServingUsage, {
  staleTime: 0, refresh: Schedule.spaced("5 seconds"),
});

const ListServableModels = query(
  Rpcs.listServableModels,
  (client) => client.models.listServableModels,
  { staleTime: "10 seconds" }
);

const GetCatalog = query(
  Rpcs.getCatalog,
  (client) => client.models.getCatalog,
  { staleTime: Infinity, gcTime: Infinity }
);

const GetRecommendations = query(
  Rpcs.getRecommendations,
  (client) => client.models.getRecommendations,
  { staleTime: Infinity, gcTime: Infinity }
);

const GetLocalEnvironment = query(
  Rpcs.getLocalEnvironment,
  (client) => client.models.getLocalEnvironment,
  { staleTime: Infinity, gcTime: Infinity }
);

const synchronizeCatalog = QueryClient.refetch(GetCatalog.match());

const SyncLocalModel = mutation(
  Rpcs.syncLocalModel,
  (client) => client.models.syncLocalModel,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const DownloadModelPart = mutation(
  Rpcs.downloadModelPart,
  (client) => client.models.downloadModelPart,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const CancelLocalModelSync = mutation(
  Rpcs.cancelLocalModelSync,
  (client) => client.models.cancelLocalModelSync,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const AcknowledgeLocalModelSyncFailure = mutation(
  Rpcs.acknowledgeLocalModelSyncFailure,
  (client) => client.models.acknowledgeLocalModelSyncFailure,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const RemoveLocalModel = mutation(
  Rpcs.removeLocalModel,
  (client) => client.models.removeLocalModel,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const LoadLocalModel = mutation(Rpcs.load, (client) => client.models.load, {
  scope: ({ modelId }) =>
    Mutation.MutationScope(`local-model-residency:${modelId}`),
  synchronize: () => synchronizeCatalog,
});

const StopActiveLocalModel = mutation(
  Rpcs.stop,
  (client) => client.models.stop,
  {
    scope: () => Mutation.MutationScope("active-local-model-residency"),
    synchronize: () => synchronizeCatalog,
  }
);

const StopLocalModel = mutation(Rpcs.stopModel, (client) => client.models.stopModel, {
  scope: ({ modelId }) =>
    Mutation.MutationScope(`local-model-residency:${modelId}`),
  synchronize: () => synchronizeCatalog,
});

const SearchHuggingFaceModels = query(
  Rpcs.searchHuggingFaceModels,
  (client) => client.models.searchHuggingFaceModels,
  { staleTime: "5 minutes", gcTime: "10 minutes" }
);

/**
 * A listed repository's check, kept while its commit is the one listed: a commit's files never change.
 * Keyed without `background` so idle drip prewarming and foreground Explore hit the exact same cache entry.
 */
const CheckHuggingFaceRepository = query(
  Rpcs.checkHuggingFaceRepository,
  (client) => client.models.checkHuggingFaceRepository,
  {
    staleTime: "10 minutes",
    gcTime: "15 minutes",
    key: ({ repository, commit, architecture, restricted }) =>
      Key.canonical({ repository, commit, architecture, restricted }),
  }
);

/**
 * The one candidate inspection, as it goes: the latest progress, then the inspection, which stays
 * cached so reopening the repository shows it at once.
 */
const StreamModelCandidateInspection = streamQuery(
  Rpcs.streamModelCandidateInspection,
  (client) => client.models.streamModelCandidateInspection,
  { reduce: (_, update): CandidateInspectionUpdate => update, gcTime: "5 minutes" }
);

/** The candidate inspection once it is done, kept so reopening the repository shows it at once. */
const InspectModelCandidate = query(
  Rpcs.inspectModelCandidate,
  (client) => client.models.inspectModelCandidate,
  { staleTime: "5 minutes", gcTime: "5 minutes" }
);

const ListDrafterCandidates = query(
  Rpcs.listDrafterCandidates,
  (client) => client.models.listDrafterCandidates,
  { staleTime: "1 minute" }
);

const ListContextRungs = query(
  Rpcs.listContextRungs,
  (client) => client.models.listContextRungs,
  { staleTime: "1 minute" }
);

const ListModelLocations = query(
  Rpcs.listModelLocations,
  (client) => client.models.listModelLocations,
  { staleTime: Infinity }
);

const synchronizeLocations = QueryClient.refetch(ListModelLocations.match());

const AddHuggingFaceModel = mutation(
  Rpcs.addHuggingFaceModel,
  (client) => client.models.addHuggingFaceModel,
  {
    scope: ({ repository }) => Mutation.MutationScope(`local-model-source:hf:${repository}`),
    synchronize: () => synchronizeCatalog,
  }
);

const SetModelDrafter = mutation(
  Rpcs.setModelDrafter,
  (client) => client.models.setModelDrafter,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const SetModelContext = mutation(
  Rpcs.setModelContext,
  (client) => client.models.setModelContext,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const SetModelVision = mutation(
  Rpcs.setModelVision,
  (client) => client.models.setModelVision,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const GetModelSampling = query(
  Rpcs.getModelSampling,
  (client) => client.models.getModelSampling
);

const SetModelSampling = mutation(
  Rpcs.setModelSampling,
  (client) => client.models.setModelSampling,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const HideModel = mutation(
  Rpcs.hideModel,
  (client) => client.models.hideModel,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const UnhideModel = mutation(
  Rpcs.unhideModel,
  (client) => client.models.unhideModel,
  {
    scope: ({ modelId }) => Mutation.MutationScope(`local-model:${modelId}`),
    synchronize: () => synchronizeCatalog,
  }
);

const modelLocationsScope = Mutation.MutationScope("model-locations");

const synchronizeLocationsAndCatalog = Effect.all([synchronizeLocations, synchronizeCatalog], { discard: true });

const AddModelFolder = mutation(
  Rpcs.addModelFolder,
  (client) => client.models.addModelFolder,
  { scope: () => modelLocationsScope, synchronize: () => synchronizeLocationsAndCatalog }
);

const RemoveModelFolder = mutation(
  Rpcs.removeModelFolder,
  (client) => client.models.removeModelFolder,
  { scope: () => modelLocationsScope, synchronize: () => synchronizeLocationsAndCatalog }
);

const SetModelLocationEnabled = mutation(
  Rpcs.setModelLocationEnabled,
  (client) => client.models.setModelLocationEnabled,
  { scope: () => modelLocationsScope, synchronize: () => synchronizeLocationsAndCatalog }
);

export const Models = Group.make({
  GetServingUsage,
  ListServableModels,
  GetCatalog,
  GetRecommendations,
  GetLocalEnvironment,
  SearchHuggingFaceModels,
  CheckHuggingFaceRepository,
  StreamModelCandidateInspection,
  InspectModelCandidate,
  ListDrafterCandidates,
  ListContextRungs,
  ListModelLocations,
  SyncLocalModel,
  DownloadModelPart,
  CancelLocalModelSync,
  AcknowledgeLocalModelSyncFailure,
  RemoveLocalModel,
  LoadLocalModel,
  StopActiveLocalModel,
  StopLocalModel,
  AddHuggingFaceModel,
  SetModelDrafter,
  SetModelContext,
  SetModelVision,
  GetModelSampling,
  SetModelSampling,
  HideModel,
  UnhideModel,
  AddModelFolder,
  RemoveModelFolder,
  SetModelLocationEnabled,
});
