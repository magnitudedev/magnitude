import { BunContext } from "@effect/platform-bun"
import { FetchHttpClient } from "@effect/platform"
import type { MagnitudeHealthResponse } from "@magnitudedev/acn-protocol"
import { ICN_EXECUTABLE_NAME } from "@magnitudedev/release/executables"
import { Deferred, Duration, Effect, Fiber, Stream } from "effect"
import { chmod, mkdir, mkdtemp, rm, writeFile } from "node:fs/promises"
import { createServer } from "node:net"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { describe, expect, it, vi } from "vitest"
import { launchAcnServer } from "./server"

const freePort = () =>
  new Promise<number>((resolve, reject) => {
    const server = createServer()
    server.once("error", reject)
    server.listen(0, "127.0.0.1", () => {
      const address = server.address()
      const port = typeof address === "object" && address ? address.port : 0
      server.close((error) => (error ? reject(error) : resolve(port)))
    })
  })

/**
 * Minimal fake `magnitude-inference` binary written in Bun so `launchAcnServer`
 * exercises its real `UnixIcnChildSpawner`, `BunHttpServer`, `InferenceActivity`,
 * and ordered scope teardown without needing a compiled Rust binary.
 */
const fakeIcnScript = (bunPath: string) => `#!${bunPath}
const args = process.argv.slice(2);
if (args[0] === "version") {
  console.log(JSON.stringify({
    version: "1.0.0",
    api_version: 2,
    native_build: "test-native",
    target: "test-target",
    profile: "test",
    rustc: "rustc test",
    capabilities: [
      "hardware",
      "model_catalog",
      "model_installed",
      "model_assessment",
      "model_downloads",
      "model_residency",
      "chat_streaming",
    ],
    backends: ["cpu"],
  }));
  process.exit(0);
}

const instanceIdIndex = args.indexOf("--instance-id");
const instanceId = instanceIdIndex >= 0 ? args[instanceIdIndex + 1] : "fake-icn";
const requestDelayMs = Number(process.env.FAKE_ICN_DELAY_MS ?? "300");
const markerFile = process.env.FAKE_ICN_INFLIGHT_FILE;

const hardwareSnapshot = {
  captured_at: 1,
  platform: "linux",
  architecture: "x86_64",
  form_factor: "unknown",
  cpu_model: "Test CPU",
  chip_cores: 2,
  logical_cpus: 4,
  cpu_pool_cores: 2,
  native_build: "test-native",
  topology_fingerprint: "test-fp",
  host_ram: {
    store: { id: "system", total_capacity_bytes: 64 * 1024 * 1024, allocation_capacity_bytes: 64 * 1024 * 1024, capacity_basis: "linux_mem_total" },
    current_free_bytes: 32 * 1024 * 1024,
  },
  device_memory: [],
  volumes: [],
  physical_devices: [{
    id: "host",
    kind: "cpu",
    executors: [{
      id: "host-cpu",
      backend: "cpu",
      name: "CPU",
      description: "CPU",
      device_placement: [],
      upload_placement: [],
      availability: { type: "available", stable_capacity_bytes: 60 * 1024 * 1024 },
    }],
  }],
  selected_executor: "host-cpu",
  access_paths: [],
  transfer_paths: [],
};

const json = (value) => new Response(JSON.stringify(value), { headers: { "content-type": "application/json" } });

const server = Bun.serve({
  hostname: "127.0.0.1",
  port: 0,
  idleTimeout: 0,
  async fetch(request) {
    const url = new URL(request.url);
    if (url.pathname === "/health") {
      return json({
        apiVersion: 2,
        instanceId,
        nativeBuild: "test-native",
        ready: true,
        status: "ok",
        version: "1.0.0",
      });
    }
    if (url.pathname === "/api/v1/events") {
      return new Response(new ReadableStream({
        start(controller) {
          controller.enqueue(new TextEncoder().encode(": connected\\n\\n"));
        },
      }), { headers: { "content-type": "text/event-stream" } });
    }
    if (url.pathname === "/api/v1/hardware") return json(hardwareSnapshot);
    if (url.pathname === "/api/v1/instances") return json({ revision: 1, instances: [] });
    if (url.pathname === "/api/v1/explore") return json({ families: [], models: [] });
    if (url.pathname === "/api/v1/local-models") return json({ revision: 1, reconciliationComplete: true, hidden: [], models: [], unsupported: [] });
    if (url.pathname === "/api/v1/downloads") return json({ downloads: [] });
    if (url.pathname === "/api/v1/model-assessments") {
      return json({
        revision: 1,
        environmentId: "test-env",
        measurement: { _tag: "Measured" },
        models: { _tag: "Available", entries: [], sourceRevision: 1 },
      });
    }
    if (url.pathname === "/api/v1/sources/hugging-face/credential") return new Response(null, { status: 204 });
    if (url.pathname === "/api/v1/local-models/configuration" && request.method === "PUT") return new Response(null, { status: 204 });
    if (url.pathname === "/v1/chat/completions") {
      const body = await request.json().catch(() => ({}));
      const delay = typeof body.delay_ms === "number" ? body.delay_ms : requestDelayMs;
      if (markerFile) await Bun.write(markerFile, String(Date.now()));
      if (body.stream) {
        const encoder = new TextEncoder();
        return new Response(new ReadableStream({
          async start(controller) {
            controller.enqueue(encoder.encode("data: {\\"choices\\":[{\\"delta\\":{\\"content\\":\\"part1\\"}}]}\\n\\n"));
            await Bun.sleep(delay);
            controller.enqueue(encoder.encode("data: {\\"choices\\":[{\\"delta\\":{\\"content\\":\\"part2\\"}}]}\\n\\n"));
            controller.enqueue(encoder.encode("data: [DONE]\\n\\n"));
            controller.close();
          },
        }), { headers: { "content-type": "text/event-stream" } });
      }
      await Bun.sleep(delay);
      return json({
        id: "chatcmpl-test",
        object: "chat.completion",
        choices: [{ index: 0, message: { role: "assistant", content: "OK" }, finish_reason: "stop" }],
      });
    }
    return new Response("not found", { status: 404 });
  },
});

console.log("MAGNITUDE_ICN_READY " + JSON.stringify({
  type: "icn_ready",
  protocolVersion: 1,
  apiVersion: 2,
  instanceId,
  nativeBuild: "test-native",
  origin: "http://127.0.0.1:" + server.port,
  pid: process.pid,
}));

const shutdownDelayMs = Number(process.env.FAKE_ICN_SHUTDOWN_DELAY_MS ?? "0");
const ignoreSigterm = process.env.FAKE_ICN_IGNORE_SIGTERM === "1";
let shuttingDown = false;
const shutdown = () => {
  if (ignoreSigterm || shuttingDown) return;
  shuttingDown = true;
  server.stop(true);
  if (shutdownDelayMs > 0) {
    setTimeout(() => process.exit(0), shutdownDelayMs);
  } else {
    process.exit(0);
  }
};
process.on("SIGTERM", shutdown);
process.on("SIGINT", shutdown);
process.stdin.resume();
process.stdin.on("end", shutdown);
`

const waitForFile = async (path: string, timeoutMs = 5000) => {
  const deadline = Date.now() + timeoutMs
  while (Date.now() < deadline) {
    if (await Bun.file(path).exists()) return
    await Bun.sleep(10)
  }
  throw new Error(`Timed out waiting for ${path}`)
}

const withFakeIcnAcn = async (
  options: {
    readonly drainTimeout?: Duration.DurationInput
    readonly shutdownDelayMs?: number
    readonly ignoreSigterm?: boolean
  } = {},
  run: (ctx: {
    readonly port: number
    readonly dataDir: string
    readonly inflightMarker: string
    readonly triggerShutdown: () => Effect.Effect<boolean>
    readonly awaitServerExit: Effect.Effect<void, unknown>
    readonly healthStates: readonly MagnitudeHealthResponse["state"]["_tag"][]
  }) => Effect.Effect<void, unknown>,
) => {
  const root = await mkdtemp(join(tmpdir(), "magnitude-handoff-drain-"))
  const dataDir = join(root, "data")
  const icnRoot = join(root, "icn")
  const executable = join(icnRoot, "bin", ICN_EXECUTABLE_NAME)
  const installation = join(icnRoot, "installation.json")
  const inflightMarker = join(root, "inflight.txt")
  await mkdir(dataDir, { recursive: true })
  await mkdir(join(icnRoot, "bin"), { recursive: true })
  await mkdir(join(icnRoot, "runtime"), { recursive: true })
  await writeFile(installation, "{}")
  await writeFile(executable, fakeIcnScript(process.execPath))
  await chmod(executable, 0o755)

  const port = await freePort()
  vi.stubEnv("MAGNITUDE_ICN_PATH", installation)
  vi.stubEnv("FAKE_ICN_DELAY_MS", "350")
  vi.stubEnv("FAKE_ICN_INFLIGHT_FILE", inflightMarker)
  if (options.shutdownDelayMs !== undefined) {
    vi.stubEnv("FAKE_ICN_SHUTDOWN_DELAY_MS", String(options.shutdownDelayMs))
  }
  if (options.ignoreSigterm) {
    vi.stubEnv("FAKE_ICN_IGNORE_SIGTERM", "1")
  }

  try {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const shutdown = yield* Deferred.make<void>()
      const ready = yield* Deferred.make<void>()
      const healthStates: MagnitudeHealthResponse["state"]["_tag"][] = []

      const serverFiber = yield* launchAcnServer({ dataDir, port, drainTimeout: options.drainTimeout }, {
        awaitStart: Effect.void,
        awaitShutdown: Deferred.await(shutdown),
        ownerState: Stream.never,
        request: () => Effect.never,
        reportHealth: (health) => Effect.sync(() => {
          healthStates.push(health.state._tag)
        }).pipe(
          Effect.zipRight(health.state._tag === "Ready" ? Deferred.succeed(ready, undefined) : Effect.void),
        ),
      }).pipe(
        Effect.provide([BunContext.layer, FetchHttpClient.layer]),
        Effect.forkScoped,
      )

      yield* Effect.raceFirst(
        Deferred.await(ready),
        Fiber.join(serverFiber).pipe(Effect.flatMap(() => Effect.dieMessage("ACN exited before Ready"))),
      ).pipe(Effect.timeout("10 seconds"))

      yield* run({
        port,
        dataDir,
        inflightMarker,
        triggerShutdown: () => Deferred.succeed(shutdown, undefined),
        awaitServerExit: Fiber.join(serverFiber).pipe(Effect.timeout("22 seconds")),
        healthStates,
      })
    })))
  } finally {
    vi.unstubAllEnvs()
    await rm(root, { recursive: true, force: true })
  }
}

describe.skipIf(process.platform === "win32")("ACN handoff shutdown draining (Issue #517 Part 1)", () => {
  it("drains an in-flight proxied inference request without returning HTTP 502 and rejects new arrivals with HTTP 503", async () => {
    await withFakeIcnAcn({}, ({ port, inflightMarker, triggerShutdown, awaitServerExit }) => Effect.gen(function* () {
      const inflightPromise = fetch(`http://127.0.0.1:${port}/inference/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "test", messages: [{ role: "user", content: "hi" }], delay_ms: 350 }),
      })

      yield* Effect.promise(() => waitForFile(inflightMarker))
      yield* triggerShutdown()
      // Give shutdown fiber a tick to enter Stopping/draining before sending new arrivals.
      yield* Effect.sleep("30 millis")

      const [newOpenAi, newAnthropic] = yield* Effect.promise(() => Promise.all([
        fetch(`http://127.0.0.1:${port}/inference/v1/chat/completions`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ model: "test", messages: [{ role: "user", content: "new" }] }),
        }),
        fetch(`http://127.0.0.1:${port}/inference/anthropic/v1/messages`, {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ model: "test", messages: [{ role: "user", content: "new" }] }),
        }),
      ]))

      expect(newOpenAi.status).toBe(503)
      expect(newOpenAi.headers.get("retry-after")).toBe("1")
      expect((yield* Effect.promise(() => newOpenAi.json())).error.code).toBe("service_unavailable")

      expect(newAnthropic.status).toBe(503)
      expect(newAnthropic.headers.get("retry-after")).toBe("1")
      expect((yield* Effect.promise(() => newAnthropic.json())).error.type).toBe("overloaded_error")

      const response = yield* Effect.promise(() => inflightPromise)
      const bodyText = yield* Effect.promise(() => response.text())
      expect(response.status, `Expected HTTP 200, got ${response.status}: ${bodyText}`).toBe(200)
      expect(JSON.parse(bodyText).choices[0].message.content).toBe("OK")

      yield* awaitServerExit
    }))
  }, 20000)

  it("drains an in-flight SSE streaming response to completion without truncation or HTTP 502", async () => {
    await withFakeIcnAcn({}, ({ port, inflightMarker, triggerShutdown, awaitServerExit }) => Effect.gen(function* () {
      const inflightPromise = fetch(`http://127.0.0.1:${port}/inference/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "test", stream: true, delay_ms: 300 }),
      })

      yield* Effect.promise(() => waitForFile(inflightMarker))
      const response = yield* Effect.promise(() => inflightPromise)
      expect(response.status).toBe(200)

      // Trigger shutdown mid-stream (after first chunk arrived, before second chunk & [DONE]).
      yield* triggerShutdown()

      const streamed = yield* Effect.promise(() => response.text())
      expect(streamed).toContain("part1")
      expect(streamed).toContain("part2")
      expect(streamed).toContain("[DONE]")

      yield* awaitServerExit
    }))
  }, 20000)

  it("bounds draining when an in-flight request exceeds drainTimeout and closes HTTP before ICN", async () => {
    await withFakeIcnAcn({ drainTimeout: Duration.millis(150) }, ({ port, inflightMarker, triggerShutdown, awaitServerExit }) => Effect.gen(function* () {
      const controller = new AbortController()
      const inflightPromise = fetch(`http://127.0.0.1:${port}/inference/v1/chat/completions`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ model: "test", delay_ms: 5000 }),
        signal: controller.signal,
      }).then(
        async (res) => ({ ok: true as const, status: res.status, body: await res.text() }),
        (error) => ({ ok: false as const, error: String(error) }),
      )

      yield* Effect.promise(() => waitForFile(inflightMarker))
      const startedShutdownAt = Date.now()
      yield* triggerShutdown()
      yield* awaitServerExit
      const elapsed = Date.now() - startedShutdownAt

      // Bounded drain finishes well under the 5000ms stuck upstream request.
      expect(elapsed).toBeLessThan(4500)
      controller.abort()
      const outcome = yield* Effect.promise(() => inflightPromise)
      // HTTP closed before ICN, so the request never received a spurious HTTP 502 gateway error.
      if (outcome.ok) {
        expect(outcome.status).not.toBe(502)
      }
    }))
  }, 20000)

  it("allows a slow-stopping ICN (>500ms) to exit cleanly on SIGTERM without SIGKILL or crashing ACN", async () => {
    await withFakeIcnAcn({ shutdownDelayMs: 800 }, ({ dataDir, triggerShutdown, awaitServerExit }) => Effect.gen(function* () {
      yield* triggerShutdown()
      yield* awaitServerExit
      const log = yield* Effect.promise(() => Bun.file(join(dataDir, "logs", "inference.log")).text())
      expect(log).toContain("magnitude-inference exited with code 0")
      expect(log).not.toContain("SIGKILL")
    }))
  }, 20000)

  it("completes administrative shutdown cleanly when ICN ignores SIGTERM and must be force-killed with SIGKILL", async () => {
    await withFakeIcnAcn({ ignoreSigterm: true }, ({ dataDir, triggerShutdown, awaitServerExit }) => Effect.gen(function* () {
      yield* triggerShutdown()
      // Must settle cleanly without failing with SystemError (SIGKILL) or AcnRestartRequired.
      yield* awaitServerExit
      const log = yield* Effect.promise(() => Bun.file(join(dataDir, "logs", "inference.log")).text())
      expect(log).toContain("SIGKILL")
    }))
  }, 30000)
})
