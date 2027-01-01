import { writeFileAtomic } from "@magnitudedev/utils/atomic-file";
import { ProcessGroupController } from "@magnitudedev/utils/process-groups";
import { ProcessGroupControllerLive } from "@magnitudedev/utils/process-groups/native";
import { FetchHttpClient } from "@effect/platform";
import { ModelAssessmentsSnapshot } from "@magnitudedev/icn-protocol/schemas";
import { homedir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { nativeWindowsJobOwnerLayer, nativeWindowsPrivatePipesLayer } from "@magnitudedev/utils/windows-native";
import { WindowsIcnChildSpawner } from "./windows-child";
import { Clock, Duration, Effect, Layer, Option, Ref, Schema } from "effect";
import type { LocalModelsConfiguration } from "@magnitudedev/icn-protocol/schemas";
import {
  EMPTY_CUSTOM_MODELS_CONFIG,
  MagnitudeStorage,
  normalizeMemoryLimitsConfig,
  parseMemorySizeBytes,
  resolveUsableModelStoreLocation,
  type MemoryLimitsConfig,
} from "@magnitudedev/storage";
import {
  type AcnInstallationPlan,
  type AcnStartupProgress,
} from "@magnitudedev/acn-protocol";
import type { ArtifactInstallationEvent } from "@magnitudedev/release";
import {
  IcnBinaryResolutionConfig,
  IcnLifecycleConfig,
  IcnProcess,
  IcnModelAssessments,
  makeIcnExplore,
  makeIcnLocalModels,
  makeIcnDownloads,
  IcnCandidatesLive,
  makeIcnModelAssessments,
  makeIcnClient,
  makeIcnHuggingFaceCredential,
  makeIcnProcess,
  UnixIcnChildSpawner,
  makeIcnHardware,
  makeIcnEvents,
  IcnInstancesLive,
  IcnStorageConfig,
  IcnPreparationReporter,
  IcnUnexpectedExit,
} from "@magnitudedev/icn";
import { ACN_VERSION } from "../version";
import { hostDiscoveryEnvironment, resolveAutomaticLocations } from "./discovery-roots";
import { localModelsConfiguration } from "../custom-models";
import { HuggingFaceCredentialDeliveryLive } from "../hugging-face-credential-delivery";
import { AcnServiceLifecycle } from "../service-lifecycle";
import { isContainerInstallation } from "../container";

const artifactProgress = (
  event: Extract<ArtifactInstallationEvent, { readonly _tag: "Downloading" }>,
  plan: AcnInstallationPlan
): AcnStartupProgress => ({
  completed: Math.min(plan.inferenceEngineBytes, event.progress.acceptedBytes),
  totalBytes: plan.inferenceEngineBytes,
  unit: "Bytes",
  attempt: Option.some(event.progress.attempt),
});
const defaultDataDir = () => join(homedir(), ".magnitude");
// ICN bounds its own work (a stalled Hub transfer fails there), so its calls carry no client deadline.
// Bun's fetch otherwise ends every request after five minutes, and a repository inspection that
// outlasts that on a slow connection would be reported as ICN being unreachable.
const icnFetchOptions: globalThis.RequestInit & { readonly timeout: false } = { timeout: false };
export const icnHttpClient = FetchHttpClient.layer.pipe(
  Layer.provide(Layer.succeed(FetchHttpClient.RequestInit, icnFetchOptions)),
);
const AcceptanceAssessmentDiagnostics = Schema.Struct({
  assessments: ModelAssessmentsSnapshot,
  inferenceDiagnosticTail: Schema.String,
});

const acceptanceAssessmentDiagnostics = Layer.scopedDiscard(Effect.gen(function* () {
  const path = process.env.MAGNITUDE_ACCEPTANCE_ASSESSMENT_DIAGNOSTICS;
  if (!path) return;
  const assessments = yield* IcnModelAssessments;
  const icnProcess = yield* IcnProcess;
  yield* Effect.gen(function* () {
    for (;;) {
      yield* Effect.gen(function* () {
        const snapshot = (yield* assessments.get).state;
        const inferenceDiagnosticTail = yield* icnProcess.diagnosticTail;
        const report = yield* Schema.encode(Schema.parseJson(AcceptanceAssessmentDiagnostics))({
          assessments: snapshot,
          inferenceDiagnosticTail,
        });
        yield* writeFileAtomic(path, report);
      }).pipe(Effect.catchAll(() => Effect.void));
      yield* Effect.sleep("5 seconds");
    }
  }).pipe(Effect.forkScoped);
}));

const binarySource = (dataDir: string) => {
  const explicit = process.env.MAGNITUDE_ICN_PATH?.trim();
  if (explicit) {
    return {
      _tag: "Installation" as const,
      path: explicit,
    };
  }
  if (ACN_VERSION.includes("+dev.")) {
    return {
      _tag: "Installation" as const,
      path: resolve(
        import.meta.dir,
        "../../../../inference/target/development/installation.json"
      ),
    };
  }
  return {
    _tag: "Release" as const,
    version: ACN_VERSION,
    dataDir,
    releaseBaseUrl: (
      process.env.MAGNITUDE_RELEASE_BASE_URL ??
      "https://github.com/magnitudedev/magnitude/releases/download"
    ).replace(/\/+$/, ""),
  };
};

/**
 * The engine receives its store root once, at spawn. The configured `modelsDirectory` is read
 * here so a Settings change or a hand edit of config.json applies at the next service start.
 */
const resolveModelStore = (dataDir: string) =>
  Effect.gen(function* () {
    const storage = yield* MagnitudeStorage;
    const configured = yield* storage.config.load().pipe(
      Effect.map((config) => config.modelsDirectory),
      Effect.tapError((error) =>
        Effect.logWarning("Could not read modelsDirectory from config.json; using the default model store").pipe(
          Effect.annotateLogs({ cause: error.message })
        )
      ),
      Effect.orElseSucceed(() => Option.none<string>())
    );
    const location = yield* resolveUsableModelStoreLocation(dataDir, configured);
    if (Option.isSome(location.warning)) yield* Effect.logWarning(location.warning.value);
    yield* Effect.logInfo("Model store resolved").pipe(
      Effect.annotateLogs({ root: location.root, source: location.source })
    );
    return location.root;
  });

/**
 * The local-models snapshot ICN scans first, from the saved choices as they stand at spawn, chosen
 * drafters included with their persisted methods.
 */
const resolveLocalModelsSnapshot = Effect.gen(function* () {
  const storage = yield* MagnitudeStorage;
  const config = yield* storage.config.load().pipe(
    Effect.map((loaded) => Option.getOrElse(loaded.models, () => EMPTY_CUSTOM_MODELS_CONFIG)),
    Effect.tapError((error) =>
      Effect.logWarning("Could not read model choices from config.json; scanning only the automatic locations").pipe(
        Effect.annotateLogs({ cause: error.message })
      )
    ),
    Effect.orElseSucceed(() => EMPTY_CUSTOM_MODELS_CONFIG)
  );
  const locations = yield* resolveAutomaticLocations(hostDiscoveryEnvironment());
  return localModelsConfiguration(config, locations);
});

const resolveDevicePreference = Effect.gen(function* () {
  const storage = yield* MagnitudeStorage;
  return yield* storage.config.load().pipe(
    Effect.map((loaded) => loaded.devices),
    Effect.tapError((error) =>
      Effect.logWarning("Could not read GPU device selection from config.json; using automatic").pipe(
        Effect.annotateLogs({ cause: error.message }),
      ),
    ),
    Effect.orElseSucceed(() => Option.none()),
  );
});

const parsePinnedEnginePort = (raw: string): number | undefined => {
  const trimmed = raw.trim();
  if (!/^\d+$/.test(trimmed)) return undefined;
  const parsed = Number(trimmed);
  return Number.isSafeInteger(parsed) && parsed >= 1 && parsed <= 65535 ? parsed : undefined;
};

/**
 * Resolves the loopback port the inference engine binds on: `MAGNITUDE_ENGINE_PORT` when set to a
 * valid TCP port (1-65535), else `inference.enginePort` from `config.json`, else `0` (ephemeral).
 */
export const resolveEnginePortFrom = (
  configured: Option.Option<number>,
  environment: Readonly<Record<string, string | undefined>> = globalThis.process.env,
) =>
  Effect.gen(function* () {
    const raw = environment.MAGNITUDE_ENGINE_PORT?.trim();
    if (raw !== undefined && raw.length > 0) {
      const parsed = parsePinnedEnginePort(raw);
      if (parsed !== undefined) {
        yield* Effect.logInfo("Inference engine port pinned").pipe(
          Effect.annotateLogs({ port: parsed, source: "MAGNITUDE_ENGINE_PORT" }),
        );
        return parsed;
      }
      yield* Effect.logWarning(
        "Ignoring MAGNITUDE_ENGINE_PORT: must be an integer between 1 and 65535.",
      ).pipe(Effect.annotateLogs({ value: raw }));
    }
    if (Option.isSome(configured)) {
      yield* Effect.logInfo("Inference engine port pinned").pipe(
        Effect.annotateLogs({ port: configured.value, source: "config.json" }),
      );
      return configured.value;
    }
    return 0;
  });

const resolveEnginePort = Effect.gen(function* () {
  const storage = yield* MagnitudeStorage;
  const configured = yield* storage.config.load().pipe(
    Effect.map((loaded) =>
      Option.flatMap(loaded.inference, (inference) => Option.fromNullable(inference.enginePort)),
    ),
    Effect.tapError((error) =>
      Effect.logWarning("Could not read inference.enginePort from config.json; using an ephemeral port").pipe(
        Effect.annotateLogs({ cause: error.message }),
      ),
    ),
    Effect.orElseSucceed(() => Option.none<number>()),
  );
  return yield* resolveEnginePortFrom(configured);
});

const resolveCpuExperts = Effect.gen(function* () {
  const storage = yield* MagnitudeStorage;
  return yield* storage.config.load().pipe(
    Effect.map((loaded) => Option.getOrUndefined(loaded.inference)?.cpuExperts ?? true),
    Effect.tapError((error) =>
      Effect.logWarning("Could not read inference.cpuExperts from config.json; letting the CPU compute experts").pipe(
        Effect.annotateLogs({ cause: error.message }),
      ),
    ),
    Effect.orElseSucceed(() => true),
  );
});

const resolveModelIdleTimeout = Effect.gen(function* () {
  const storage = yield* MagnitudeStorage;
  return yield* storage.config.load().pipe(
    Effect.map((loaded) => loaded.modelIdleTimeoutMinutes),
    Effect.tapError((error) =>
      Effect.logWarning("Could not read modelIdleTimeoutMinutes from config.json; using one hour").pipe(
        Effect.annotateLogs({ cause: error.message }),
      ),
    ),
    Effect.orElseSucceed(() => Option.none<number | null>()),
  );
});

export const applyMemoryLimitEnvOverrides = (
  configured: Option.Option<MemoryLimitsConfig>,
  env: Readonly<Record<string, string | undefined>> = globalThis.process.env,
): { readonly limits: Option.Option<MemoryLimitsConfig>; readonly warnings: readonly string[] } => {
  const warnings: string[] = [];
  const readEnvBytes = (name: string): number | undefined => {
    const raw = env[name]?.trim();
    if (!raw) return undefined;
    const parsed = parseMemorySizeBytes(raw);
    if (Option.isNone(parsed)) {
      warnings.push(`Ignoring invalid ${name}="${raw}": expected a byte count or size such as 44G, 16GiB, or 512M`);
      return undefined;
    }
    return parsed.value;
  };
  const ramMax = readEnvBytes("MAGNITUDE_RAM_MAX");
  const ramReserve = readEnvBytes("MAGNITUDE_RAM_RESERVE");
  const vramMax = readEnvBytes("MAGNITUDE_VRAM_MAX");
  const vramReserve = readEnvBytes("MAGNITUDE_VRAM_RESERVE");
  const base = Option.getOrUndefined(configured);
  const host = (ramMax !== undefined || ramReserve !== undefined || base?.host !== undefined)
    ? {
        ...(base?.host ?? {}),
        ...(ramMax !== undefined ? { maxBytes: ramMax } : {}),
        ...(ramReserve !== undefined ? { reserveBytes: ramReserve } : {}),
      }
    : undefined;
  const vram = (vramMax !== undefined || vramReserve !== undefined || base?.vram !== undefined)
    ? {
        ...(base?.vram ?? {}),
        ...(vramMax !== undefined ? { maxBytes: vramMax } : {}),
        ...(vramReserve !== undefined ? { reserveBytes: vramReserve } : {}),
      }
    : undefined;
  const merged: MemoryLimitsConfig = {
    ...(host !== undefined ? { host } : {}),
    ...(vram !== undefined ? { vram } : {}),
    ...(base?.devices !== undefined ? { devices: base.devices } : {}),
  };
  return {
    limits: normalizeMemoryLimitsConfig(merged),
    warnings,
  };
};

const resolveMemoryLimits = Effect.gen(function* () {
  const storage = yield* MagnitudeStorage;
  const configured = yield* storage.config.load().pipe(
    Effect.map((loaded) => loaded.memoryLimits),
    Effect.tapError((error) =>
      Effect.logWarning("Could not read memory limits from config.json; using automatic").pipe(
        Effect.annotateLogs({ cause: error.message }),
      ),
    ),
    Effect.orElseSucceed(() => Option.none<MemoryLimitsConfig>()),
  );
  const resolved = applyMemoryLimitEnvOverrides(configured);
  for (const warning of resolved.warnings) {
    yield* Effect.logWarning(warning);
  }
  return resolved.limits;
});

const makeProcess = (
  dataDir: string,
  modelStore: string,
  localModels: LocalModelsConfiguration,
  devices: Option.Option<{ readonly mode: "automatic" | "custom"; readonly deviceIds: readonly string[] }>,
  enginePort: number,
  cpuExperts: boolean,
  modelIdleTimeoutMinutes: Option.Option<number | null>,
  memoryLimits: Option.Option<MemoryLimitsConfig>,
  container: boolean,
) =>
  makeIcnProcess(
    new IcnLifecycleConfig({
      binary: new IcnBinaryResolutionConfig({
        source: binarySource(dataDir),
        supportedApiVersion: 2,
        expectedNativeBuild: Option.none(),
        expectedTarget: Option.none(),
        requiredCapabilities: [
          "hardware",
          "model_catalog",
          "model_installed",
          "model_assessment",
          "model_downloads",
          "model_residency",
          "chat_streaming",
        ],
        probeTimeout: Duration.seconds(10),
      }),
      storage: new IcnStorageConfig({
        modelStore: Option.some(modelStore),
        cacheRoot: Option.some(join(dataDir, "cache")),
        localModelsConfigurationFile: join(dataDir, "cache", "local-models-configuration.json"),
        localModels,
        ...(Option.isSome(devices)
          ? {
              devicesConfigurationFile: join(dataDir, "cache", "devices-configuration.json"),
              devices: devices.value,
            }
          : {}),
        ...(Option.isSome(memoryLimits)
          ? {
              memoryLimitsConfigurationFile: join(dataDir, "cache", "memory-limits-configuration.json"),
              memoryLimits: memoryLimits.value,
            }
          : {}),
      }),
      modelIdleTimeoutMinutes,
      cpuExperts,
      host: "127.0.0.1",
      port: enginePort,
      startupTimeout: Duration.seconds(150),
      gracefulShutdownTimeout: Duration.seconds(15),
      forceShutdownTimeout: Duration.seconds(1),
      outputLimitBytes: 256 * 1024,
      logFile: Option.some(join(dataDir, "logs", "inference.log")),
      echoOutput: container,
    })
  ).pipe(Layer.provide(process.platform === "win32"
    ? WindowsIcnChildSpawner.pipe(Layer.provide(Layer.merge(
      nativeWindowsJobOwnerLayer(process.env.MAGNITUDE_NATIVE_HOST ?? join(dirname(process.execPath), "desktop-host.node")),
      nativeWindowsPrivatePipesLayer(process.env.MAGNITUDE_NATIVE_HOST ?? join(dirname(process.execPath), "desktop-host.node")),
    )))
    : UnixIcnChildSpawner.pipe(Layer.provide(Layer.succeed(ProcessGroupController, ProcessGroupControllerLive)))));

/**
 * What people are told when the engine stops unexpectedly: its exit status when it exited with one, else nothing, so
 * the owner says it in its own words. An engine killed by a signal reaches here as the platform's failure to read an
 * exit code, whose message is the whole command line; that stays in the log.
 */
export const icnExitDetail = (error: unknown): string | undefined =>
  error instanceof IcnUnexpectedExit ? `The inference engine stopped unexpectedly (exit status ${error.code}).` : undefined;

const makeSupervision = () =>
  Layer.scopedDiscard(
    Effect.gen(function* () {
      const icnProcess = yield* IcnProcess;
      const lifecycle = yield* AcnServiceLifecycle;
      yield* icnProcess.unexpectedExit.pipe(
        Effect.catchAll((error) =>
          Effect.logFatal("ICN exited unexpectedly; stopping ACN").pipe(
            Effect.annotateLogs({ cause: error.message }),
            Effect.zipRight(
              lifecycle.beginStopping({ reason: "icn-exited", detail: icnExitDetail(error) })
            )
          )
        ),
        Effect.forkScoped
      );
    })
  );

export const makeAcnIcn = (dataDir: string = defaultDataDir()) => {
  const preparation = Layer.effect(
    IcnPreparationReporter,
    Effect.gen(function* () {
      const lifecycle = yield* AcnServiceLifecycle;
      const state = yield* Ref.make<{
        readonly plan: Option.Option<AcnInstallationPlan>;
        readonly installationRequired: boolean;
      }>({
        plan: Option.none(),
        installationRequired: false,
      });
      return {
        report: (event) =>
          Effect.gen(function* () {
            switch (event._tag) {
              case "Resolving":
                return yield* lifecycle.reportStarting("Resolving", Option.none());
              case "Planned":
                return yield* Ref.update(state, (current) => ({
                  ...current,
                  plan: Option.some(event.plan),
                }));
              case "InstallationRequired":
                return yield* Ref.update(state, (current) => ({
                  ...current,
                  installationRequired: true,
                }));
              case "Artifact": {
                if (event.event._tag !== "Downloading") return;
                const current = yield* Ref.get(state);
                if (Option.isNone(current.plan)) {
                  return yield* Effect.dieMessage(
                    "ICN artifact download began before its installation plan"
                  );
                }
                yield* Ref.set(state, {
                  ...current,
                  installationRequired: true,
                });
                return yield* lifecycle.reportStarting(
                  {
                    _tag: "Installing",
                    phase: "DownloadingInferenceEngine",
                    plan: current.plan.value,
                  },
                  Option.some(
                    artifactProgress(event.event, current.plan.value)
                  )
                );
              }
              case "Retrying": {
                const seconds = Math.max(1, Math.round((event.retryAtMillis - (yield* Clock.currentTimeMillis)) / 1000));
                yield* Effect.logWarning(`${event.message} Retrying in ${seconds} s.`);
                return yield* lifecycle.reportRetrying({
                  message: event.message,
                  retryAtMillis: event.retryAtMillis,
                });
              }
              case "Starting": {
                const current = yield* Ref.get(state);
                if (!current.installationRequired) {
                  return yield* lifecycle.reportStarting("Starting", Option.none());
                }
                if (Option.isNone(current.plan)) {
                  return yield* Effect.dieMessage(
                    "ICN installation started without an installation plan"
                  );
                }
                return yield* lifecycle.reportStarting(
                  {
                    _tag: "Installing",
                    phase: "StartingMagnitude",
                    plan: current.plan.value,
                  },
                  Option.none()
                );
              }
            }
          }),
      };
    })
  );
  const process = Layer.unwrapEffect(
    Effect.all([
      resolveModelStore(dataDir),
      resolveLocalModelsSnapshot,
      resolveDevicePreference,
      resolveEnginePort,
      resolveCpuExperts,
      resolveModelIdleTimeout,
      resolveMemoryLimits,
      isContainerInstallation(),
    ]).pipe(
      Effect.map(([modelStore, localModels, devices, enginePort, cpuExperts, modelIdleTimeoutMinutes, memoryLimits, container]) =>
        makeProcess(dataDir, modelStore, localModels, devices, enginePort, cpuExperts, modelIdleTimeoutMinutes, memoryLimits, container).pipe(Layer.provide(preparation)))
    )
  );
  const supervisedProcess = Layer.provideMerge(makeSupervision(), process);
  const withClient = Layer.provideMerge(makeIcnClient().pipe(Layer.provide(icnHttpClient)), supervisedProcess);
  const withHubCredential = Layer.provideMerge(
    HuggingFaceCredentialDeliveryLive.pipe(Layer.provideMerge(makeIcnHuggingFaceCredential())),
    withClient,
  );
  const withEvents = Layer.provideMerge(makeIcnEvents(), withHubCredential);
  const withHardware = Layer.provideMerge(makeIcnHardware(), withEvents);
  const withExplore = Layer.provideMerge(makeIcnExplore(), withHardware);
  const withLocalModels = Layer.provideMerge(makeIcnLocalModels(), withExplore);
  const withDownloads = Layer.provideMerge(makeIcnDownloads(), withLocalModels);
  const withModels = Layer.provideMerge(IcnCandidatesLive, withDownloads);
  const withAssessments = Layer.provideMerge(makeIcnModelAssessments(), withModels);
  const withDiagnostics = globalThis.process.env.MAGNITUDE_ACCEPTANCE_ASSESSMENT_DIAGNOSTICS
    ? Layer.provideMerge(acceptanceAssessmentDiagnostics, withAssessments)
    : withAssessments;
  return Layer.provideMerge(IcnInstancesLive, withDiagnostics);
};
