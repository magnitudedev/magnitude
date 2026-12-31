import { Effect } from "effect";
import { Configuration as Rpcs } from "@magnitudedev/sdk";
import { Group, QueryClient } from "@magnitudedev/effect-query";
import { mutation, query } from "./bind";
import { Models } from "./models";

const GetModelStorage = query(Rpcs.getModelStorage, (client) => client.configuration.getModelStorage);
const SetModelStorage = mutation(Rpcs.setModelStorage, (client) => client.configuration.setModelStorage, {
  synchronize: () => QueryClient.invalidate(GetModelStorage.match({})),
});
const GetModelIdleTimeout = query(Rpcs.getModelIdleTimeout, (client) => client.configuration.getModelIdleTimeout);
const SetModelIdleTimeout = mutation(Rpcs.setModelIdleTimeout, (client) => client.configuration.setModelIdleTimeout, {
  synchronize: () => QueryClient.invalidate(GetModelIdleTimeout.match({})),
});
const GetGpuDevices = query(Rpcs.getGpuDevices, (client) => client.configuration.getGpuDevices);
const SetGpuDevices = mutation(Rpcs.setGpuDevices, (client) => client.configuration.setGpuDevices, {
  synchronize: () => Effect.all([
    QueryClient.invalidate(GetGpuDevices.match({})),
    QueryClient.invalidate(Models.GetLocalEnvironment.match()),
    QueryClient.invalidate(Models.GetCatalog.match()),
    QueryClient.invalidate(Models.GetRecommendations.match()),
  ], { discard: true }),
});
const GetMemoryLimits = query(Rpcs.getMemoryLimits, (client) => client.configuration.getMemoryLimits);
const SetMemoryLimits = mutation(Rpcs.setMemoryLimits, (client) => client.configuration.setMemoryLimits, {
  synchronize: () => Effect.all([
    QueryClient.invalidate(GetMemoryLimits.match({})),
    QueryClient.invalidate(Models.GetLocalEnvironment.match()),
    QueryClient.invalidate(Models.GetCatalog.match()),
    QueryClient.invalidate(Models.GetRecommendations.match()),
  ], { discard: true }),
});
const BrowseDirectories = query(Rpcs.browseDirectories, (client) => client.configuration.browseDirectories);
const GetNetworkAccess = query(Rpcs.getNetworkAccess, (client) => client.configuration.getNetworkAccess);
const SetNetworkAccess = mutation(Rpcs.setNetworkAccess, (client) => client.configuration.setNetworkAccess, {
  synchronize: () => QueryClient.invalidate(GetNetworkAccess.match({})),
});
const RegenerateNetworkApiKey = mutation(Rpcs.regenerateNetworkApiKey, (client) => client.configuration.regenerateNetworkApiKey, {
  synchronize: () => QueryClient.invalidate(GetNetworkAccess.match({})),
});
const GetServerMachine = query(Rpcs.getServerMachine, (client) => client.configuration.getServerMachine);
const GetDefaultChatMode = query(Rpcs.getDefaultChatMode, (client) => client.configuration.getDefaultChatMode);
const SetDefaultChatMode = mutation(Rpcs.setDefaultChatMode, (client) => client.configuration.setDefaultChatMode, {
  synchronize: () => QueryClient.invalidate(GetDefaultChatMode.match({})),
});
const GetMaxToolCallsPerTurn = query(Rpcs.getMaxToolCallsPerTurn, (client) => client.configuration.getMaxToolCallsPerTurn);
const SetMaxToolCallsPerTurn = mutation(Rpcs.setMaxToolCallsPerTurn, (client) => client.configuration.setMaxToolCallsPerTurn, {
  synchronize: () => QueryClient.invalidate(GetMaxToolCallsPerTurn.match({})),
});
const GetChatInstructions = query(Rpcs.getChatInstructions, (client) => client.configuration.getChatInstructions);
const SetChatInstructions = mutation(Rpcs.setChatInstructions, (client) => client.configuration.setChatInstructions, {
  synchronize: () => QueryClient.invalidate(GetChatInstructions.match({})),
});
const GetChatFontSize = query(Rpcs.getChatFontSize, (client) => client.configuration.getChatFontSize);
const SetChatFontSize = mutation(Rpcs.setChatFontSize, (client) => client.configuration.setChatFontSize, {
  synchronize: () => QueryClient.invalidate(GetChatFontSize.match({})),
});
const GetOnboarding = query(Rpcs.getOnboarding, (client) => client.configuration.getOnboarding);
const CompleteOnboarding = mutation(Rpcs.completeOnboarding, (client) => client.configuration.completeOnboarding, {
  synchronize: () => QueryClient.invalidate(GetOnboarding.match({})),
});

export const Configuration = Group.make({
  GetModelStorage,
  SetModelStorage,
  GetModelIdleTimeout,
  SetModelIdleTimeout,
  GetGpuDevices,
  SetGpuDevices,
  GetMemoryLimits,
  SetMemoryLimits,
  BrowseDirectories,
  GetNetworkAccess,
  SetNetworkAccess,
  RegenerateNetworkApiKey,
  GetServerMachine,
  GetDefaultChatMode,
  SetDefaultChatMode,
  GetMaxToolCallsPerTurn,
  SetMaxToolCallsPerTurn,
  GetChatInstructions,
  SetChatInstructions,
  GetChatFontSize,
  SetChatFontSize,
  GetOnboarding,
  CompleteOnboarding,
});
