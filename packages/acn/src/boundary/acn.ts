import { AgentInference, Sessions } from "@magnitudedev/agent";
import { ModelDefaultsStore } from "../model-defaults";
import { ServingUsage } from "../serving-usage";
import { AcnRpcGroup } from "@magnitudedev/acn-protocol";
import { homedir } from "node:os";
import { join } from "node:path";
import { Cause, Chunk, Effect, Stream } from "effect";
import { InferenceActivity } from "../inference-activity";
import { ACN_VERSION } from "../version";
import { makeHealthResponse } from "../identity";
import { AcnServiceLifecycle } from "../service-lifecycle";
import { AcnChanges } from "../changes";
import { ModelCatalog } from "../model-catalog";
import { Recommendations } from "../recommendations";
import { ModelCommands } from "../model-commands";
import { CustomModelCommands } from "../custom-model-commands";
import { LocalInferenceHardware } from "../local-inference-hardware";
import { FileMentionSearcher } from "../file-mention-searcher";
import { FileSystemManager } from "../file-system-manager";
import { ServerSettings } from "../server-settings";
import { AcnHarnessConnections } from "../harness-connections";
import { SkillCatalog } from "../skills/service";
import { AcnOwner, requestOwner, watchApplicationOwner } from "../application-owner";
import { HuggingFaceAccount } from "../hugging-face-account";

/** A file request's folder, where `~` is the home folder of the user running Magnitude. */
const homeRelative = (cwd: string) => cwd === "~" ? homedir() : cwd.startsWith("~/") ? join(homedir(), cwd.slice(2)) : cwd;

/** Exhaustive server implementation of the composed ACN boundary. */
export const AcnBoundaryLive = AcnRpcGroup.toLayer(Effect.gen(function* () {
    const lifecycle = yield* AcnServiceLifecycle;
    const sessions = yield* Sessions;
    const modelDefaults = yield* ModelDefaultsStore;
    const inference = yield* AgentInference;
    const fileSystemManager = yield* FileSystemManager;
    const fileMentionSearcher = yield* FileMentionSearcher;
    const servingUsage = yield* ServingUsage;
    const inferenceActivity = yield* InferenceActivity;
    const changes = yield* AcnChanges;
    const modelCatalog = yield* ModelCatalog;
    const recommendations = yield* Recommendations;
    const modelCommands = yield* ModelCommands;
    const customModelCommands = yield* CustomModelCommands;
    const localInferenceHardware = yield* LocalInferenceHardware;
    const serverSettings = yield* ServerSettings;
    const harnessConnections = yield* AcnHarnessConnections;
    const skills = yield* SkillCatalog;
    const owner = yield* AcnOwner;
    const huggingFace = yield* HuggingFaceAccount;
    const ownerRequest = (name: string, request: Parameters<typeof requestOwner>[0]) => observeRpcDefects(name, requestOwner(request).pipe(Effect.provideService(AcnOwner, owner)));
    // Observe programming defects without changing the Cause. Expected domain
    // failures stay typed, defects stay defects, and interruption is preserved.
    const observeRpcDefects = <A, E, R>(
      label: string,
      eff: Effect.Effect<A, E, R>
    ): Effect.Effect<A, E, R> =>
      eff.pipe(
        Effect.tapErrorCause((cause) =>
          Chunk.isEmpty(Cause.defects(cause))
            ? Effect.void
            : Effect.logFatal(`RPC defect in ${label}`).pipe(
                Effect.annotateLogs({ defect: Cause.pretty(cause) })
              )
        )
      );

    const observeRpcStreamDefects = <A, E, R>(
      label: string,
      stream: Stream.Stream<A, E, R>
    ): Stream.Stream<A, E, R> =>
      stream.pipe(
        Stream.tapErrorCause((cause) =>
          Chunk.isEmpty(Cause.defects(cause))
            ? Effect.void
            : Effect.logFatal(`RPC stream defect in ${label}`).pipe(
                Effect.annotateLogs({ defect: Cause.pretty(cause) })
              )
        )
      );

    return {
      // Sessions
      ListSessions: ({ offset, limit }) => observeRpcDefects("ListSessions", sessions.list(offset, limit)),
      SendMessage: (payload) => observeRpcDefects("SendMessage", sessions.send(payload).pipe(
        Effect.tap((cwd) => {
          const fileMentions = payload.mentions.filter((mention) => mention.attachment.type !== "mention_skill");
          if (fileMentions.length === 0) return Effect.void;
          return Effect.forEach(fileMentions, (mention) =>
            fileSystemManager.resolveHostPath(cwd, mention.attachment.path, { expandHome: true }).pipe(
              Effect.orElseSucceed(() => mention.attachment.path),
            ),
          ).pipe(
            Effect.flatMap((resolved) => serverSettings.recordMentions(resolved)),
            Effect.catchAll((error) => Effect.logWarning("Recent mentions were not recorded").pipe(Effect.annotateLogs({ error: error.message }))),
          );
        }),
        Effect.asVoid,
      )),
      SendNow: ({ sessionId, messageId }) => observeRpcDefects("SendNow", sessions.sendNow(sessionId, messageId)),
      WithdrawMessage: ({ sessionId, messageId }) => observeRpcDefects("WithdrawMessage", sessions.withdraw(sessionId, messageId)),
      StopTurn: ({ sessionId, turnId }) => observeRpcDefects("StopTurn", sessions.stop(sessionId, turnId)),
      SetSessionConfig: (payload) => observeRpcDefects("SetSessionConfig", sessions.setConfig(payload)),
      RenameSession: ({ sessionId, from, title }) => observeRpcDefects("RenameSession", sessions.rename(sessionId, from, title)),
      RemoveSession: ({ sessionId }) => observeRpcDefects("RemoveSession", sessions.remove(sessionId)),
      WatchSession: ({ sessionId }) => observeRpcStreamDefects("WatchSession", sessions.watch(sessionId)),
      ReadToolOutput: ({ sessionId, blobId, offset, limit }) => observeRpcDefects("ReadToolOutput", sessions.readToolOutput(sessionId, blobId, offset, limit)),
      ReadBlob: ({ sessionId, blobId }) => observeRpcDefects("ReadBlob", sessions.readBlob(sessionId, blobId)),
      ListModelDefaults: () => observeRpcDefects("ListModelDefaults", modelDefaults.list),
      SaveModelDefaults: ({ model, defaults }) => observeRpcDefects("SaveModelDefaults", modelDefaults.save(model, defaults)),
      ClearModelDefaults: ({ model }) => observeRpcDefects("ClearModelDefaults", modelDefaults.clear(model)),

      // Connection
      Health: () => lifecycle.state.pipe(
        Effect.map((state) => makeHealthResponse(ACN_VERSION, state)),
      ),

      // Models & Usage
      GetModelCatalog: () =>
        observeRpcDefects("GetModelCatalog", modelCatalog.state),

      GetRecommendations: ({ developerCountry }) =>
        observeRpcDefects("GetRecommendations", recommendations.get(developerCountry)),

      GetServingUsage: request => servingUsage.read(request),
      ListServableModels: () => observeRpcDefects("ListServableModels", inference.models),

      // Configuration
      GetModelStorage: () => observeRpcDefects("GetModelStorage", serverSettings.modelStorage),
      SetModelStorage: ({ path }) => observeRpcDefects("SetModelStorage", serverSettings.setModelStorage(path).pipe(Effect.as({}))),
      GetModelIdleTimeout: () => observeRpcDefects("GetModelIdleTimeout", serverSettings.modelIdleTimeout),
      SetModelIdleTimeout: ({ minutes }) => observeRpcDefects("SetModelIdleTimeout", serverSettings.setModelIdleTimeout(minutes)),
      GetGpuDevices: () => observeRpcDefects("GetGpuDevices", serverSettings.gpuDevices),
      SetGpuDevices: (change) => observeRpcDefects("SetGpuDevices", serverSettings.setGpuDevices(change)),
      GetMemoryLimits: () => observeRpcDefects("GetMemoryLimits", serverSettings.memoryLimits),
      SetMemoryLimits: (change) => observeRpcDefects("SetMemoryLimits", serverSettings.setMemoryLimits(change)),
      BrowseDirectories: ({ path }) => observeRpcDefects("BrowseDirectories", serverSettings.browseDirectories(path)),
      GetNetworkAccess: () => observeRpcDefects("GetNetworkAccess", serverSettings.networkAccess),
      SetNetworkAccess: change => observeRpcDefects("SetNetworkAccess", serverSettings.setNetworkAccess(change).pipe(Effect.as({}))),
      RegenerateNetworkApiKey: () => observeRpcDefects("RegenerateNetworkApiKey", serverSettings.regenerateNetworkApiKey.pipe(Effect.as({}))),
      GetServerMachine: () => observeRpcDefects("GetServerMachine", serverSettings.machine),
      GetDefaultChatMode: () => observeRpcDefects("GetDefaultChatMode", serverSettings.defaultChatMode),
      SetDefaultChatMode: ({ mode }) => observeRpcDefects("SetDefaultChatMode", serverSettings.setDefaultChatMode(mode).pipe(Effect.as({}))),
      GetMaxToolCallsPerTurn: () => observeRpcDefects("GetMaxToolCallsPerTurn", serverSettings.maxToolCallsPerTurn),
      SetMaxToolCallsPerTurn: ({ maxToolCallsPerTurn }) => observeRpcDefects("SetMaxToolCallsPerTurn", serverSettings.setMaxToolCallsPerTurn(maxToolCallsPerTurn)),
      GetChatInstructions: () => observeRpcDefects("GetChatInstructions", serverSettings.chatInstructions),
      SetChatInstructions: ({ instructions }) => observeRpcDefects("SetChatInstructions", serverSettings.setChatInstructions(instructions)),
      GetChatFontSize: () => observeRpcDefects("GetChatFontSize", serverSettings.chatFontSize),
      SetChatFontSize: ({ chatFontSize }) => observeRpcDefects("SetChatFontSize", serverSettings.setChatFontSize(chatFontSize)),
      GetOnboarding: () => observeRpcDefects("GetOnboarding", serverSettings.onboarding),
      CompleteOnboarding: () => observeRpcDefects("CompleteOnboarding", serverSettings.completeOnboarding.pipe(Effect.as({}))),

      // Hugging Face
      GetHuggingFaceAccount: () => observeRpcDefects("GetHuggingFaceAccount", huggingFace.account),
      StartHuggingFaceSignIn: () => observeRpcDefects("StartHuggingFaceSignIn", huggingFace.startBrowserSignIn),
      StartHuggingFaceDeviceSignIn: () => observeRpcDefects("StartHuggingFaceDeviceSignIn", huggingFace.startDeviceSignIn),
      GetHuggingFaceSignInAttempt: ({ attemptId }) => observeRpcDefects("GetHuggingFaceSignInAttempt", huggingFace.attemptOutcome(attemptId)),
      CancelHuggingFaceSignIn: ({ attemptId }) => observeRpcDefects("CancelHuggingFaceSignIn", huggingFace.cancelSignIn(attemptId).pipe(Effect.as({}))),
      SignOutOfHuggingFace: () => observeRpcDefects("SignOutOfHuggingFace", huggingFace.signOut.pipe(Effect.as({}))),

      // Harness connections
      WatchHarnessConnections: () => observeRpcStreamDefects("WatchHarnessConnections", harnessConnections.watch),
      ConnectHarness: request => observeRpcDefects("ConnectHarness", harnessConnections.connect(request)),
      SyncHarnessConnections: ({ harness }) => observeRpcDefects("SyncHarnessConnections", harnessConnections.sync(harness).pipe(Effect.as({}))),
      DisconnectHarness: ({ harness }) => observeRpcDefects("DisconnectHarness", harnessConnections.disconnect(harness).pipe(Effect.as({}))),
      DescribeHarnessSetup: request => observeRpcDefects("DescribeHarnessSetup", harnessConnections.describe(request)),

      // Skills
      WatchSkills: () => observeRpcStreamDefects("WatchSkills", skills.watch),
      AddSkillFolder: ({ path }) => observeRpcDefects("AddSkillFolder", skills.addFolder(path).pipe(Effect.as({}))),
      RemoveSkillFolder: ({ folder }) => observeRpcDefects("RemoveSkillFolder", skills.removeFolder(folder).pipe(Effect.as({}))),
      SetSkillFolderEnabled: ({ folder, enabled }) => observeRpcDefects("SetSkillFolderEnabled", skills.setFolderEnabled(folder, enabled).pipe(Effect.as({}))),
      SetSkillUse: ({ skill, use }) => observeRpcDefects("SetSkillUse", skills.setUse(skill, use).pipe(Effect.as({}))),

      // Application owner
      GetServiceActivity: () => observeRpcDefects("GetServiceActivity", inferenceActivity.count.pipe(
        Effect.map((inferenceRequests) => ({ inferenceRequests })),
      )),
      WatchApplicationOwner: () => observeRpcStreamDefects("WatchApplicationOwner", watchApplicationOwner.pipe(Stream.provideService(AcnOwner, owner))),
      CheckApplicationUpdate: () => ownerRequest("CheckApplicationUpdate", { _tag: "CheckUpdate" }),
      DownloadApplicationUpdate: () => ownerRequest("DownloadApplicationUpdate", { _tag: "DownloadUpdate" }),
      DiscardApplicationUpdate: () => ownerRequest("DiscardApplicationUpdate", { _tag: "DiscardUpdate" }),
      InstallApplicationUpdate: () => ownerRequest("InstallApplicationUpdate", { _tag: "InstallUpdate" }),
      InstallApplicationVersion: ({ version }) => ownerRequest("InstallApplicationVersion", { _tag: "InstallVersion", version }),
      SetApplicationAutoDownload: ({ enabled }) => ownerRequest("SetApplicationAutoDownload", { _tag: "SetAutoDownload", enabled }),
      SetApplicationUpdatePin: ({ version }) => ownerRequest("SetApplicationUpdatePin", { _tag: "SetUpdatePin", version }),
      RefreshApplicationUpdateState: () => ownerRequest("RefreshApplicationUpdateState", { _tag: "RefreshUpdateState" }),
      SetLaunchAtLogin: ({ enabled }) => ownerRequest("SetLaunchAtLogin", { _tag: "SetLoginStartup", enabled }),
      RestartApplication: () => ownerRequest("RestartApplication", { _tag: "RestartService" }),
      QuitApplication: () => ownerRequest("QuitApplication", { _tag: "Quit" }),
      GetLocalInferenceEnvironment: () =>
        observeRpcDefects("GetLocalInferenceEnvironment", localInferenceHardware.state),

      SyncLocalModel: ({ modelId, context, vision }) =>
        observeRpcDefects("SyncLocalModel", modelCommands.sync(modelId, context, vision)),

      DownloadModelPart: ({ modelId, part }) =>
        observeRpcDefects("DownloadModelPart", modelCommands.downloadPart(modelId, part)),

      CancelLocalModelSync: ({ modelId }) =>
        observeRpcDefects("CancelLocalModelSync", modelCommands.cancelSync(modelId)),

      AcknowledgeLocalModelSyncFailure: ({ modelId }) =>
        observeRpcDefects("AcknowledgeLocalModelSyncFailure", modelCommands.acknowledgeSyncFailure(modelId)),

      RemoveLocalModel: ({ modelId }) =>
        observeRpcDefects("RemoveLocalModel", modelCommands.remove(modelId)),

      LoadLocalModel: ({ modelId }) =>
        observeRpcDefects("LoadLocalModel", modelCommands.loadModel(modelId)),

      StopActiveLocalModel: () =>
        observeRpcDefects("StopActiveLocalModel", modelCommands.stopActiveModel),

      StopLocalModel: ({ modelId }) =>
        observeRpcDefects("StopLocalModel", modelCommands.stopModel(modelId)),

      SearchHuggingFaceModels: (request) =>
        observeRpcDefects("SearchHuggingFaceModels", customModelCommands.searchHuggingFace(request)),

      CheckHuggingFaceRepository: (request) =>
        observeRpcDefects("CheckHuggingFaceRepository", customModelCommands.checkHuggingFace(request)),

      // Like every ACN subscription, it stays open after its last update until the subscriber leaves.
      InspectModelCandidate: ({ reference }) =>
        observeRpcDefects("InspectModelCandidate", customModelCommands.inspectCandidateResult(reference)),

      StreamModelCandidateInspection: ({ reference }) =>
        observeRpcStreamDefects(
          "StreamModelCandidateInspection",
          customModelCommands.inspectCandidate(reference).pipe(Stream.concat(Stream.never)),
        ),

      ListDrafterCandidates: ({ target, other }) =>
        observeRpcDefects(
          "ListDrafterCandidates",
          customModelCommands.listDrafterCandidates(target, other),
        ),

      ListContextRungs: ({ target }) =>
        observeRpcDefects(
          "ListContextRungs",
          customModelCommands.listContextRungs(target),
        ),

      ListModelLocations: () =>
        observeRpcDefects("ListModelLocations", customModelCommands.listLocations.pipe(Effect.map((locations) => ({ locations })))),

      AddHuggingFaceModel: (request) =>
        observeRpcDefects("AddHuggingFaceModel", customModelCommands.addHuggingFaceModel(request)),

      SetModelDrafter: ({ modelId, drafter }) =>
        observeRpcDefects(
          "SetModelDrafter",
          customModelCommands.setModelDrafter(modelId, drafter),
        ),

      SetModelContext: ({ modelId, context }) =>
        observeRpcDefects(
          "SetModelContext",
          customModelCommands.setModelContext(modelId, context),
        ),

      SetModelVision: ({ modelId, vision }) =>
        observeRpcDefects(
          "SetModelVision",
          customModelCommands.setModelVision(modelId, vision),
        ),

      GetModelSampling: ({ modelId }) =>
        observeRpcDefects(
          "GetModelSampling",
          customModelCommands.getModelSampling(modelId),
        ),

      SetModelSampling: ({ modelId, sampling }) =>
        observeRpcDefects(
          "SetModelSampling",
          customModelCommands.setModelSampling(modelId, sampling),
        ),

      SetModelImageTokens: ({ modelId, imageTokens }) =>
        observeRpcDefects(
          "SetModelImageTokens",
          customModelCommands.setModelImageTokens(modelId, imageTokens),
        ),

      HideModel: ({ modelId }) =>
        observeRpcDefects("HideModel", customModelCommands.hide(modelId).pipe(Effect.as({}))),

      UnhideModel: ({ modelId }) =>
        observeRpcDefects("UnhideModel", customModelCommands.unhide(modelId).pipe(Effect.as({}))),

      AddModelFolder: ({ path }) =>
        observeRpcDefects("AddModelFolder", customModelCommands.addFolder(path).pipe(Effect.as({}))),

      RemoveModelFolder: ({ path }) =>
        observeRpcDefects("RemoveModelFolder", customModelCommands.removeFolder(path).pipe(Effect.as({}))),

      SetModelLocationEnabled: ({ kind, enabled }) =>
        observeRpcDefects("SetModelLocationEnabled", customModelCommands.setLocationEnabled(kind, enabled).pipe(Effect.as({}))),

      // Files
      ListFiles: ({ cwd, glob, limit }) =>
        observeRpcDefects(
          "ListFiles",
          fileSystemManager.normalizeDirectory(homeRelative(cwd)).pipe(
            Effect.flatMap((directory) => fileMentionSearcher.listFiles(directory, { glob, limit })),
          )
        ),

      ReadFile: ({ cwd, path, format, offset, limit }) =>
        observeRpcDefects(
          "ReadFile",
          fileSystemManager.normalizeDirectory(homeRelative(cwd)).pipe(
            Effect.flatMap((directory) => fileMentionSearcher.readFile(directory, { path, format, offset, limit })),
          )
        ),

      ListDirectory: ({ cwd, path }) =>
        observeRpcDefects(
          "ListDirectory",
          fileSystemManager.normalizeDirectory(homeRelative(cwd)).pipe(
            Effect.flatMap((directory) => fileMentionSearcher.listDirectory(directory, { path })),
          )
        ),

      WriteFile: ({ cwd, path, content, baseSha256 }) =>
        observeRpcDefects(
          "WriteFile",
          fileSystemManager.normalizeDirectory(homeRelative(cwd)).pipe(
            Effect.flatMap((directory) => fileMentionSearcher.writeFile(directory, { path, content, baseSha256 })),
          )
        ),

      CheckFileExists: ({ cwd, path }) =>
        observeRpcDefects(
          "CheckFileExists",
          fileSystemManager.normalizeDirectory(homeRelative(cwd)).pipe(
            Effect.flatMap((directory) => fileMentionSearcher.checkFileExists(directory, path)),
          )
        ),

      WatchFile: ({ cwd, path }) =>
        observeRpcStreamDefects(
          "WatchFile",
          Stream.unwrap(fileSystemManager.normalizeDirectory(homeRelative(cwd)).pipe(
            Effect.map((directory) => fileMentionSearcher.watchFile(directory, path)),
          ))
        ),

      ResolvePath: ({ cwd, path, checkExists }) =>
        observeRpcDefects(
          "ResolvePath",
          fileSystemManager.normalizeDirectory(homeRelative(cwd)).pipe(
            Effect.flatMap((directory) => fileMentionSearcher.resolvePath(directory, { path, checkExists })),
          )
        ),

      SearchMentions: ({ cwd, query, limit, visibleLimit, includeRecent }) =>
        observeRpcDefects(
          "SearchMentions",
          fileSystemManager.normalizeDirectory(homeRelative(cwd)).pipe(
            Effect.flatMap((directory) => Effect.flatMap(
              serverSettings.recentMentions.pipe(Effect.orElseSucceed(() => [] as ReadonlyArray<string>)),
              (recent) => fileMentionSearcher.searchMentions(directory, {
                query,
                limit,
                visibleLimit,
                includeRecent,
                recent,
              }),
            )),
          )
        ),

      SearchDirectories: ({ query, limit }) =>
        observeRpcDefects("SearchDirectories", fileMentionSearcher.searchDirectories({ query, limit })),

      OpenPath: ({ path }) => observeRpcDefects("OpenPath", fileSystemManager.openPath(homeRelative(path), false)),

      RevealPath: ({ path }) => observeRpcDefects("RevealPath", fileSystemManager.openPath(homeRelative(path), true)),

      // Streams
      StreamChanges: () => observeRpcStreamDefects("StreamChanges", changes.stream),
    };
  })
);
