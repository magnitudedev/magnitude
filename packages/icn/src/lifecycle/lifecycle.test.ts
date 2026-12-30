import { Deferred, Duration, Effect, Layer, Option, Stream } from "effect";
import * as FileSystem from "@effect/platform/FileSystem";
import * as HttpClient from "@effect/platform/HttpClient";
import * as HttpClientResponse from "@effect/platform/HttpClientResponse";
import { SystemError } from "@effect/platform/Error";
import * as BunContext from "@effect/platform-bun/BunContext";
import * as FetchHttpClient from "@effect/platform/FetchHttpClient";
import {
  chmod,
  mkdir,
  mkdtemp,
  readdir,
  realpath,
  rm,
  writeFile,
} from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { ICN_EXECUTABLE_NAME } from "@magnitudedev/release/executables";
import {
  IcnBinaryResolutionConfig,
  IcnBinaryResolver,
  IcnBinaryNotFound,
  IcnChildSpawner,
  IcnExitedBeforeReady,
  IcnProcess,
  makeIcnBinaryResolver,
  makeIcnProcess,
  IcnLifecycleConfig,
  IcnStorageConfig,
  renderIcnArguments,
  enginePortUnavailable,
  icnChildEnvironment,
  writeLocalModelsConfiguration,
  IcnPreparationReporter,
} from "./index.js";

const config = (
  host: "127.0.0.1" | "::1" = "127.0.0.1",
  port?: number,
  modelIdleTimeoutMinutes: Option.Option<number | null> = Option.none(),
) =>
  new IcnLifecycleConfig({
    binary: new IcnBinaryResolutionConfig({
      source: {
        _tag: "Installation",
        path: "/opt/magnitude/installation.json",
      },
      supportedApiVersion: 1,
      expectedNativeBuild: Option.none(),
      expectedTarget: Option.none(),
      requiredCapabilities: ["model_load_control"],
      probeTimeout: Duration.seconds(2),
    }),
    storage: new IcnStorageConfig({
      modelStore: Option.some("/data/models"),
      cacheRoot: Option.some("/data/cache"),
      localModelsConfigurationFile: "/data/cache/local-models-configuration.json",
      localModels: { roots: [], added: [], hidden: [], drafters: [], contexts: Option.none(), vision: Option.none(), sampling: Option.none() },
    }),
    modelIdleTimeoutMinutes,
    host,
    ...(port !== undefined ? { port } : {}),
    startupTimeout: Duration.seconds(30),
    gracefulShutdownTimeout: Duration.seconds(5),
    forceShutdownTimeout: Duration.seconds(2),
    outputLimitBytes: 64 * 1024,
    logFile: Option.none(),
    echoOutput: false,
  });

describe("ICN managed launch", () => {
  it("uses semantic tagged errors with derived messages and owned output", () => {
    const error = new IcnExitedBeforeReady({
      pid: 42,
      code: 17,
      output: "native startup failure",
    });

    expect(error._tag).toBe("IcnExitedBeforeReady");
    expect(error.message).toBe("Inference server process 42 exited with code 17 before readiness");
    expect(error.output).toBe("native startup failure");
    expect(error).not.toHaveProperty("operation");
    expect(error).not.toHaveProperty("reason");
    expect(error).not.toHaveProperty("diagnostic");
  });

  it("renders a model-free, owner-bound, port-zero command", () => {
    const args = renderIcnArguments(
      config(),
      "instance-1",
      "/opt/magnitude/installation.json",
    );
    expect(args).toEqual([
      "serve",
      "--bind",
      "127.0.0.1:0",
      "--instance-id",
      "instance-1",
      "--exit-on-stdin-eof",
      "--installation",
      "/opt/magnitude/installation.json",
      "--model-store",
      "/data/models",
      "--cache-root",
      "/data/cache",
      "--local-models-config",
      "/data/cache/local-models-configuration.json",
    ]);
    expect(args).not.toContain("--model");
    expect(args).not.toContain("--context-size");
  });

  it("renders a pinned loopback port when configured", () => {
    expect(
      renderIcnArguments(config("127.0.0.1", 10101), "instance-1", "/opt/magnitude/installation.json").slice(0, 3),
    ).toEqual(["serve", "--bind", "127.0.0.1:10101"]);
    expect(
      renderIcnArguments(config("::1", 10102), "instance-1", "/opt/magnitude/installation.json").slice(0, 3),
    ).toEqual(["serve", "--bind", "[::1]:10102"]);
  });

  it("reports a pinned port already in use with the port to change", () => {
    const output = "magnitude-inference failed to bind 127.0.0.1:10101: Address already in use (os error 98)";
    const failure = enginePortUnavailable(config("127.0.0.1", 10101), output);
    expect(Option.isSome(failure)).toBe(true);
    if (Option.isSome(failure)) {
      expect(failure.value._tag).toBe("IcnEnginePortUnavailable");
      expect(failure.value.message).toContain("127.0.0.1:10101");
      expect(failure.value.message).toContain("already in use");
      expect(failure.value.message).toContain("MAGNITUDE_ENGINE_PORT");
      expect(failure.value.output).toBe(output);
    }
  });

  it("reports a pinned port already in use from Windows bind stderr output", () => {
    const english =
      "magnitude-inference failed to bind 127.0.0.1:10101: Only one usage of each socket address (protocol/network address/port) is normally permitted. (os error 10048)";
    const messageOnly =
      "magnitude-inference failed to bind 127.0.0.1:10101: Only one usage of each socket address (protocol/network address/port) is normally permitted.";
    const localized =
      "magnitude-inference failed to bind 127.0.0.1:10101: Normalerweise darf jede Socketadresse nur jeweils einmal verwendet werden. (os error 10048)";

    for (const output of [english, messageOnly, localized]) {
      const failure = enginePortUnavailable(config("127.0.0.1", 10101), output);
      expect(Option.isSome(failure)).toBe(true);
      if (Option.isSome(failure)) {
        expect(failure.value._tag).toBe("IcnEnginePortUnavailable");
        expect(failure.value.message).toContain("127.0.0.1:10101");
        expect(failure.value.output).toBe(output);
      }
    }
  });

  it("brackets IPv6 hosts when reporting a pinned port already in use", () => {
    const output = "magnitude-inference failed to bind [::1]:10102: Address already in use (os error 48)";
    const failure = enginePortUnavailable(config("::1", 10102), output);
    expect(Option.isSome(failure)).toBe(true);
    if (Option.isSome(failure)) {
      expect(failure.value._tag).toBe("IcnEnginePortUnavailable");
      expect(failure.value.message).toContain("[::1]:10102");
      expect(failure.value.message).not.toContain("::1:10102");
    }
  });

  it("leaves an ephemeral port's exit as the plain early-exit error", () => {
    expect(Option.isNone(
      enginePortUnavailable(config(), "failed to bind 127.0.0.1:0: Address already in use"),
    )).toBe(true);
  });

  it("does not blame the port for an unrelated early exit", () => {
    expect(Option.isNone(
      enginePortUnavailable(config("127.0.0.1", 10101), "native startup failure"),
    )).toBe(true);
  });

  it("never gives ICN a Hugging Face token through its environment", () => {
    const environment = icnChildEnvironment({}, "secret", {})
    expect(environment.HF_HUB_DISABLE_IMPLICIT_TOKEN).toBe("1")
    expect(environment).not.toHaveProperty("HF_TOKEN")
  });

  it("writes the local-models snapshot named at spawn", async () => {
    const directory = await mkdtemp(join(tmpdir(), "icn-local-models-config-"));
    try {
      const file = join(directory, "nested", "local-models.json");
      await Effect.runPromise(writeLocalModelsConfiguration(new IcnStorageConfig({
        modelStore: Option.none(),
        cacheRoot: Option.none(),
        localModelsConfigurationFile: file,
        localModels: {
          roots: [{ kind: "Ollama", path: "/models/ollama", enabled: false }],
          added: [],
          hidden: ["hf:owner/repo/model.gguf"],
          drafters: [],
          contexts: Option.none(),
          vision: Option.none(), sampling: Option.none(),
        },
      })).pipe(Effect.provide(BunContext.layer)));
      expect(JSON.parse(await Bun.file(file).text())).toEqual({
        roots: [{ kind: "Ollama", path: "/models/ollama", enabled: false }],
        added: [],
        hidden: ["hf:owner/repo/model.gguf"],
        drafters: [],
      });
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("lands every one of many writers of the local-models snapshot whole", async () => {
    const directory = await mkdtemp(join(tmpdir(), "icn-local-models-config-"));
    try {
      const file = join(directory, "local-models.json");
      const snapshot = (index: number) => ({
        roots: [],
        added: [],
        hidden: [`hf:owner/repo/model-${index}.gguf`],
        drafters: [],
        contexts: Option.none(),
        vision: Option.none(), sampling: Option.none(),
      });
      // Before, every writer staged at `${file}.pending`: one renamed another's half-written file
      // or found its own gone.
      await Effect.runPromise(Effect.all(
        Array.from({ length: 16 }, (_, index) => writeLocalModelsConfiguration(new IcnStorageConfig({
          modelStore: Option.none(),
          cacheRoot: Option.none(),
          localModelsConfigurationFile: file,
          localModels: snapshot(index),
        }))),
        { concurrency: "unbounded" },
      ).pipe(Effect.provide(BunContext.layer)));
      const landed = JSON.parse(await Bun.file(file).text());
      expect(Array.from({ length: 16 }, (_, index) => ({
        roots: [],
        added: [],
        hidden: [`hf:owner/repo/model-${index}.gguf`],
        drafters: [],
      }))).toContainEqual(landed);
      expect(await readdir(directory)).toEqual(["local-models.json"]);
    } finally {
      await rm(directory, { recursive: true, force: true });
    }
  });

  it("brackets IPv6 loopback while retaining port zero", () => {
    expect(
      renderIcnArguments(
        config("::1"),
        "instance-2",
        "/opt/magnitude/installation.json",
      ).slice(0, 3)
    ).toEqual(["serve", "--bind", "[::1]:0"]);
  });

  it("passes a configured model idle timeout, maps null to 0 (never), and leaves the default to ICN", () => {
    expect(
      renderIcnArguments(config("127.0.0.1", undefined, Option.some(15)), "instance-3", "/opt/magnitude/installation.json").slice(-2)
    ).toEqual(["--model-idle-timeout-minutes", "15"]);
    expect(
      renderIcnArguments(config("127.0.0.1", undefined, Option.some(null)), "instance-3", "/opt/magnitude/installation.json").slice(-2)
    ).toEqual(["--model-idle-timeout-minutes", "0"]);
    expect(
      renderIcnArguments(config(), "instance-3", "/opt/magnitude/installation.json")
    ).not.toContain("--model-idle-timeout-minutes");
  });

  it.runIf(process.platform !== "win32")(
    "resolves and verifies an explicit binary before publication",
    async () => {
      const directory = await mkdtemp(join(tmpdir(), "icn-resolver-test-"));
      const executable = join(directory, "bin", ICN_EXECUTABLE_NAME);
      const installation = join(directory, "installation.json");
      await mkdir(join(directory, "bin"), { recursive: true });
      await mkdir(join(directory, "runtime"), { recursive: true });
      await writeFile(installation, "{}");
      await writeFile(
        executable,
        `#!/bin/sh\nprintf '%s\\n' '{"version":"1.0.0","api_version":1,"native_build":"native-test","target":"test-target","profile":"test","rustc":"rustc test","capabilities":["model_load_control"],"backends":["cpu"]}'\n`
      );
      await chmod(executable, 0o755);
      try {
        const resolution = await Effect.runPromise(
          Effect.gen(function* () {
            const resolver = yield* IcnBinaryResolver;
            return yield* resolver.resolve(
              new IcnBinaryResolutionConfig({
                source: {
                  _tag: "Installation",
                  path: installation,
                },
                supportedApiVersion: 1,
                expectedNativeBuild: Option.some("native-test"),
                expectedTarget: Option.some("test-target"),
                requiredCapabilities: ["model_load_control"],
                probeTimeout: Duration.seconds(2),
              })
            );
          }).pipe(
            Effect.provide(
              makeIcnBinaryResolver().pipe(
                Layer.provide(
                  Layer.succeed(IcnPreparationReporter, {
                    report: () => Effect.void,
                  }),
                ),
                Layer.provideMerge(
                  Layer.merge(BunContext.layer, FetchHttpClient.layer)
                )
              )
            )
          )
        );
        expect(resolution.path).toBe(await realpath(executable));
        expect(resolution.installation).toBe(installation);
        expect(resolution.identity.native_build).toBe("native-test");
      } finally {
        await rm(directory, { recursive: true, force: true });
      }
    }
  );

  it("reports an absent resolved binary as its exact domain variant", async () => {
    const missing = "/definitely-missing/magnitude/installation.json";
    const result = await Effect.runPromise(
      Effect.gen(function* () {
        const resolver = yield* IcnBinaryResolver;
        return yield* Effect.either(resolver.resolve(
          new IcnBinaryResolutionConfig({
            source: { _tag: "Installation", path: missing },
            supportedApiVersion: 1,
            expectedNativeBuild: Option.none(),
            expectedTarget: Option.none(),
            requiredCapabilities: [],
            probeTimeout: Duration.seconds(2),
          }),
        ));
      }).pipe(
        Effect.provide(
          makeIcnBinaryResolver().pipe(
            Layer.provide(Layer.succeed(IcnPreparationReporter, {
              report: () => Effect.void,
            })),
            Layer.provideMerge(Layer.merge(BunContext.layer, FetchHttpClient.layer)),
          ),
        ),
      ),
    );

    expect(result).toMatchObject({
      _tag: "Left",
      left: {
        _tag: "IcnBinaryNotFound",
        path: join(
          "/definitely-missing/magnitude",
          "bin",
          `${ICN_EXECUTABLE_NAME}${process.platform === "win32" ? ".exe" : ""}`,
        ),
      },
    });
    if (result._tag === "Left") expect(result.left).toBeInstanceOf(IcnBinaryNotFound);
  });

  it("propagates filesystem failures while checking binary existence", async () => {
    const failure = new SystemError({
      reason: "PermissionDenied",
      module: "FileSystem",
      method: "exists",
      pathOrDescriptor: "/restricted/magnitude/installation.json",
    });
    const result = await Effect.runPromise(
      Effect.gen(function* () {
        const baseFs = yield* FileSystem.FileSystem;
        const failingFs: FileSystem.FileSystem = {
          ...baseFs,
          exists: () => Effect.fail(failure),
        };
        return yield* Effect.gen(function* () {
          const resolver = yield* IcnBinaryResolver;
          return yield* Effect.either(resolver.resolve(
            new IcnBinaryResolutionConfig({
              source: { _tag: "Installation", path: failure.pathOrDescriptor as string },
              supportedApiVersion: 1,
              expectedNativeBuild: Option.none(),
              expectedTarget: Option.none(),
              requiredCapabilities: [],
              probeTimeout: Duration.seconds(2),
            }),
          ));
        }).pipe(
          Effect.provide(
            makeIcnBinaryResolver().pipe(
              Layer.provide(Layer.succeed(FileSystem.FileSystem, failingFs)),
              Layer.provide(Layer.succeed(IcnPreparationReporter, {
                report: () => Effect.void,
              })),
              Layer.provideMerge(Layer.merge(BunContext.layer, FetchHttpClient.layer)),
            ),
          ),
        );
      }).pipe(Effect.provide(BunContext.layer)),
    );

    expect(result._tag).toBe("Left");
    if (result._tag === "Left") expect(result.left).toBe(failure);
  });

  const runWithSimulatedSignalExit = async (mode: "expected-shutdown" | "unexpected-kill") => {
    const root = await mkdtemp(join(tmpdir(), "icn-signal-exit-test-"));
    const executable = join(root, "bin", ICN_EXECUTABLE_NAME);
    const installation = join(root, "installation.json");
    const localModelsFile = join(root, "cache", "local-models.json");
    await mkdir(join(root, "bin"), { recursive: true });
    await mkdir(join(root, "runtime"), { recursive: true });
    await writeFile(installation, "{}");
    await writeFile(
      executable,
      `#!/bin/sh\nprintf '%s\\n' '{"version":"1.0.0","api_version":2,"native_build":"native-test","target":"test-target","profile":"test","rustc":"rustc test","capabilities":["hardware"],"backends":["cpu"]}'\n`,
    );
    await chmod(executable, 0o755);

    const signalFailure = new SystemError({
      reason: "Unknown",
      module: "Command",
      method: "exitCode",
      pathOrDescriptor: `${executable} serve`,
      cause: new Error("Process interrupted due to receipt of signal: SIGKILL"),
    });

    try {
      return await Effect.runPromise(
        Effect.scoped(
          Effect.gen(function* () {
            const exitDeferred = yield* Deferred.make<number, SystemError>();
            let observedInstanceId = "";

            const spawner = Layer.succeed(IcnChildSpawner, {
              spawn: (launch) =>
                Effect.sync(() => {
                  const idIndex = launch.arguments.indexOf("--instance-id");
                  observedInstanceId = idIndex >= 0 ? (launch.arguments[idIndex + 1] ?? "") : "";
                  const startupLine = `MAGNITUDE_ICN_READY ${JSON.stringify({
                    type: "icn_ready",
                    protocolVersion: 1,
                    origin: "http://127.0.0.1:41234",
                    instanceId: observedInstanceId,
                    pid: 42424,
                    apiVersion: 2,
                    nativeBuild: "native-test",
                  })}\n`;
                  return {
                    pid: 42424,
                    stdout: Stream.make(new TextEncoder().encode(startupLine)),
                    stderr: Stream.empty,
                    exitCode: Deferred.await(exitDeferred),
                    terminate: Deferred.fail(exitDeferred, signalFailure).pipe(Effect.asVoid),
                  };
                }),
            });

            const fakeHttp = Layer.succeed(
              HttpClient.HttpClient,
              HttpClient.make((request) =>
                Effect.succeed(
                  HttpClientResponse.fromWeb(
                    request,
                    new Response(
                      JSON.stringify({
                        status: "ok",
                        ready: true,
                        version: "1.0.0",
                        apiVersion: 2,
                        instanceId: observedInstanceId,
                        nativeBuild: "native-test",
                      }),
                      { status: 200, headers: { "content-type": "application/json" } },
                    ),
                  ),
                ),
              ),
            );

            const lifecycleConfig = new IcnLifecycleConfig({
              binary: new IcnBinaryResolutionConfig({
                source: { _tag: "Installation", path: installation },
                supportedApiVersion: 2,
                expectedNativeBuild: Option.some("native-test"),
                expectedTarget: Option.some("test-target"),
                requiredCapabilities: ["hardware"],
                probeTimeout: Duration.seconds(2),
              }),
              storage: new IcnStorageConfig({
                modelStore: Option.some(join(root, "models")),
                cacheRoot: Option.some(join(root, "cache")),
                localModelsConfigurationFile: localModelsFile,
                localModels: { roots: [], added: [], hidden: [], drafters: [], contexts: Option.none(), vision: Option.none(), sampling: Option.none() },
              }),
              modelIdleTimeoutMinutes: Option.none(),
              host: "127.0.0.1",
              startupTimeout: Duration.seconds(5),
              gracefulShutdownTimeout: Duration.millis(100),
              forceShutdownTimeout: Duration.millis(100),
              outputLimitBytes: 64 * 1024,
              logFile: Option.none(),
              echoOutput: false,
            });

            const processLayer = makeIcnProcess(lifecycleConfig).pipe(
              Layer.provide(spawner),
              Layer.provide(fakeHttp),
              Layer.provide(Layer.succeed(IcnPreparationReporter, { report: () => Effect.void })),
              Layer.provide(BunContext.layer),
            );

            return yield* Effect.gen(function* () {
              const icn = yield* IcnProcess;
              const unexpected = yield* icn.unexpectedExit.pipe(Effect.either, Effect.forkScoped);

              if (mode === "expected-shutdown") {
                const shutdownResult = yield* Effect.either(icn.shutdown);
                const unexpectedOutcome = yield* Effect.timeoutOption(
                  Effect.flatMap(Effect.succeed(unexpected), (fiber) => fiber.await),
                  Duration.millis(50),
                );
                return { shutdownResult, unexpectedOutcome, signalFailure };
              }

              yield* Deferred.fail(exitDeferred, signalFailure);
              const unexpectedExit = yield* Effect.either(icn.unexpectedExit);
              return { shutdownResult: null, unexpectedExit, signalFailure };
            }).pipe(Effect.provide(processLayer));
          }),
        ),
      );
    } finally {
      await rm(root, { recursive: true, force: true });
    }
  };

  it.runIf(process.platform !== "win32")(
    "treats signal termination during expected shutdown as clean retirement instead of unexpectedExit",
    async () => {
      const outcome = await runWithSimulatedSignalExit("expected-shutdown");
      expect(outcome.shutdownResult?._tag).toBe("Right");
      expect(Option.isNone(outcome.unexpectedOutcome!)).toBe(true);
    },
  );

  it.runIf(process.platform !== "win32")(
    "still fails unexpectedExit with the platform error when ICN is killed by a signal while Ready",
    async () => {
      const outcome = await runWithSimulatedSignalExit("unexpected-kill");
      expect(outcome.unexpectedExit?._tag).toBe("Left");
      if (outcome.unexpectedExit?._tag === "Left") {
        expect(outcome.unexpectedExit.left).toBe(outcome.signalFailure);
      }
    },
  );

});

