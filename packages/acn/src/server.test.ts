import { BunContext, BunHttpServer } from "@effect/platform-bun"
import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import type { MagnitudeHealthResponse } from "@magnitudedev/acn-protocol"
import { FetchHttpClient, HttpBody, HttpClient, HttpClientRequest, HttpServer, HttpServerRequest, HttpServerResponse } from "@effect/platform"
import * as HttpLayerRouter from "@effect/platform/HttpLayerRouter"
import { Rpc, RpcClient, RpcGroup, RpcSerialization, RpcServer } from "@effect/rpc"
import { Cause, Context, Deferred, Effect, Either, Exit, HashMap, Layer, Logger, LogLevel, Option, Queue, Schema, Scope, Stream } from "effect"
import { networkInterfaces } from "node:os"
import { LOOPBACK_ONLY, type NetworkAccess, type NetworkTls } from "@magnitudedev/storage"
import { IcnBinaryNotFound } from "@magnitudedev/icn"
import { describe, expect, it, vi } from "vitest"
import { ACN_INSTANCE_ID } from "./identity"
import { makeAcnServiceLifecycle } from "./service-lifecycle"
import { makeInferenceActivity } from "./inference-activity"
import { installRemoteAccessRoutes, makeRemoteAccess } from "./remote-access"
import { ACN_PUBLIC_PORT, AcnNetworkTlsError, AcnServerBindError, acnRpcServerOptions, acnStartupFailureDetail, bindHttpServer, formatBindError, installAcnRoutes, launchAcnServer, loopbackFallback, readNetworkAccess, readNetworkTls } from "./server"

describe("ACN startup failure presentation", () => {
  it("finishes a delayed stopping report after application acquisition fails", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-health-failure-"))
    const delivered: MagnitudeHealthResponse[] = []
    vi.stubEnv("MAGNITUDE_ICN_PATH", join(root, "absent-installation.json"))
    try {
      const result = await Effect.runPromise(launchAcnServer({ dataDir: root, port: 0 }, {
        awaitStart: Effect.void, awaitShutdown: Effect.never, ownerState: Stream.never, request: () => Effect.never,
        reportHealth: health => Effect.sleep(health.state._tag === "Stopping" ? "25 millis" : "0 millis").pipe(
          Effect.zipRight(Effect.sync(() => { delivered.push(health) })),
        ),
      }).pipe(Effect.exit, Effect.provide([BunContext.layer, FetchHttpClient.layer])))
      expect(result._tag).toBe("Failure")
      const terminal = delivered.at(-1)?.state
      expect(terminal?._tag).toBe("Stopping")
      if (terminal?._tag === "Stopping") {
        expect(terminal.reason).toBe("startup-failed")
        expect(terminal.safeDetail._tag).toBe("Some")
        if (terminal.safeDetail._tag === "Some") {
          expect(terminal.safeDetail.value).toContain("not found")
          expect(terminal.safeDetail.value).not.toContain("\n")
        }
      }
    } finally {
      vi.unstubAllEnvs()
      await rm(root, { recursive: true, force: true })
    }
  })
  it("preserves the actionable native error without its stack", () => {
    const error = new IcnBinaryNotFound({ path: "/isolated/bin/magnitude-inference" })
    expect(acnStartupFailureDetail(Cause.fail(error))).toBe(error.message)
  })
  it("bounds multiline messages and keeps defects in diagnostics", () => {
    expect(acnStartupFailureDetail(Cause.fail(new Error("Engine unavailable\nprivate diagnostic stack")))).toBe("Engine unavailable")
    expect(acnStartupFailureDetail(Cause.fail(new Error("x".repeat(2000))))).toHaveLength(500)
    expect(acnStartupFailureDetail(Cause.die(new Error("private defect")))).toBe("Magnitude service could not start. See diagnostics for details.")
  })
})

const TestRpcs = RpcGroup.make(
  Rpc.make("Ping", { success: Schema.String }),
  Rpc.make("Watch", { success: Schema.String, stream: true }),
)

const listen = (router: HttpLayerRouter.HttpRouter, port: number, hostname = "127.0.0.1") => Effect.gen(function* () {
  const infrastructure = yield* Layer.build(BunHttpServer.layer({
    hostname, port, idleTimeout: 0,
  }))
  const server = Context.get(infrastructure, HttpServer.HttpServer)
  yield* server.serve(router.asHttpEffect()).pipe(Effect.provide(infrastructure))
  if (server.address._tag !== "TcpAddress") return yield* Effect.dieMessage("Expected TCP")
  return server.address.port
})
const loopbackOrigin = (port: number) => `http://127.0.0.1:${port}`
const externalAddress = () => Object.values(networkInterfaces()).flat()
  .find(entry => entry !== undefined && entry.family === "IPv4" && !entry.internal)?.address

describe("ACN public HTTP listener", () => {
  it("serves fenced RPC and inference with shared lifecycle health, without a shutdown listener", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const http = yield* HttpClient.HttpClient
      const lifecycle = yield* makeAcnServiceLifecycle()
      const icn = yield* HttpLayerRouter.make
      yield* icn.add("GET", "/v1/models", Effect.gen(function* () {
        const request = yield* HttpServerRequest.HttpServerRequest
        expect(request.headers.authorization).toBe("Bearer private-icn")
        return HttpServerResponse.text("inference models")
      }))
      const icnOrigin = loopbackOrigin(yield* listen(icn, 0))
      const publicRouter = yield* HttpLayerRouter.make
      const remote = yield* makeRemoteAccess(LOOPBACK_ONLY)
      yield* installAcnRoutes(publicRouter, lifecycle, remote)
      const origin = loopbackOrigin(yield* listen(publicRouter, 0))
      expect(ACN_PUBLIC_PORT).toBe(10100)
      expect(yield* (yield* http.get(`${origin}/inference`)).text).toContain("/inference/v1")

      const rpc = (base: string, id: string | undefined, tag = "Ping") => http.execute(
        HttpClientRequest.post(`${base}/rpc`, {
          headers: id === undefined ? {} : { "x-magnitude-acn-id": id },
          body: HttpBody.text(`${JSON.stringify({
            _tag: "Request", id: "1", tag, payload: {}, headers: [],
          })}\n`, "application/ndjson"),
        }),
      )
      expect((yield* http.get(`${origin}/health`)).status).toBe(503)
      expect((yield* rpc(origin, ACN_INSTANCE_ID)).status).toBe(503)

      let dispatched = 0
      const rpcRouter = yield* HttpLayerRouter.make
      const protocol = yield* RpcServer.makeProtocolHttpRouter({ path: "/rpc" }).pipe(
        Effect.provideService(HttpLayerRouter.HttpRouter, rpcRouter),
        Effect.provide(RpcSerialization.layerNdjson),
      )
      yield* RpcServer.make(TestRpcs).pipe(
        Effect.provide(TestRpcs.toLayer({
          Ping: () => Effect.sync(() => { dispatched += 1; return "pong" }),
          Watch: () => Stream.make("first", "second"),
        })),
        Effect.provideService(RpcServer.Protocol, protocol),
        Effect.forkScoped,
      )
      yield* lifecycle.becomeReady(
        {
          rpc: { local: rpcRouter.asHttpEffect().pipe(Effect.orDie), remote: Option.none() },
          inference: {
            icn: {
              origin: new URL(icnOrigin),
              clientOptions: { headers: { authorization: "Bearer private-icn" } },
            },
          },
        },
        Option.none(),
      )

      expect((yield* http.get(`${origin}/health`)).status).toBe(200)
      expect((yield* rpc(origin, undefined)).status).toBe(409)
      expect((yield* rpc(origin, "previous-instance")).status).toBe(409)
      expect(dispatched).toBe(0)
      const pong = yield* rpc(origin, ACN_INSTANCE_ID)
      expect(pong.status).toBe(200)
      expect(yield* pong.text).toContain('"value":"pong"')
      expect(dispatched).toBe(1)
      const watch = yield* rpc(origin, ACN_INSTANCE_ID, "Watch")
      const events = yield* watch.text
      expect(events).toContain('"_tag":"Chunk"')
      expect(events).toContain("first")
      expect(events).toContain("second")
      const models = yield* http.get(`${origin}/inference/v1/models`)
      expect(models.status).toBe(200)
      expect(yield* models.text).toBe("inference models")
      expect((yield* http.get(`${origin}/inference/api/v1/models`)).status).toBe(404)

      expect((yield* http.post(`${origin}/shutdown`)).status).toBe(404)
      yield* lifecycle.beginStopping({ reason: "administrative" })
      expect((yield* http.get(`${origin}/health`)).status).toBe(503)
      expect((yield* rpc(origin, ACN_INSTANCE_ID)).status).toBe(503)
      expect(dispatched).toBe(1)
    })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer))))
  })

  it("captures local HTTP inference in the native debug route without exposing request bodies to other origins", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const http = yield* HttpClient.HttpClient
      const lifecycle = yield* makeAcnServiceLifecycle()
      const icn = yield* HttpLayerRouter.make
      const body = JSON.stringify({model: "test-model", messages: [{role: "user", content: "local prompt"}]})
      const admitted = yield* Deferred.make<void>()
      const release = yield* Deferred.make<void>()
      const activity = yield* makeInferenceActivity
      let blockFirst = true
      yield* icn.add("POST", "/v1/chat/completions", Effect.gen(function* () {
        const source = yield* HttpServerRequest.HttpServerRequest
        const incoming = yield* source.text.pipe(Effect.orDie)
        if (JSON.parse(incoming).stream === true) {
          const parsed = JSON.parse(incoming)
          expect(source.headers["magnitude-include-progress"]).toBeUndefined()
          expect(source.headers["magnitude-include-admitted-progress"]).toBe("true")
          expect(parsed.timings_per_token).toBe(true)
          if (parsed.model === "missing-model") {
            return HttpServerResponse.unsafeJson({error: {code: "model_not_found", message: "Missing model"}}, {status:404})
          }
          const timing = {cache_n:5,prompt_n:15,predicted_n:11,predicted_ms:1000,predicted_per_second:10,prompt_per_second:15,time_to_first_token_ms:2000}
          const frame = (v: unknown) => "data: "+JSON.stringify(v)+"\n\n"
          return HttpServerResponse.text(frame({model:"test-model",choices:[],progress:{phase:"prefill",completed_tokens:10,total_tokens:20,cached_tokens:5}})
            +frame({choices:[{delta:{content:"hello"}}],timings:timing})
            +frame({choices:[{delta:{},finish_reason:"stop"}],timings:timing})+"data: [DONE]\n\n", {contentType:"text/event-stream"})
        }
        expect(incoming).toBe(body)
        if (blockFirst) {
          blockFirst = false
          yield* Deferred.succeed(admitted, undefined)
          yield* Deferred.await(release)
        }
        return HttpServerResponse.unsafeJson({model: "test-model", choices: []})
      }))
      const icnOrigin = loopbackOrigin(yield* listen(icn, 0))
      const router = yield* HttpLayerRouter.make
      const remote = yield* makeRemoteAccess(LOOPBACK_ONLY)
      yield* installAcnRoutes(router, lifecycle, remote, false, join(tmpdir(), "magnitude-debug-test-empty"))
      const origin = loopbackOrigin(yield* listen(router, 0))
      const headers = {"x-magnitude-debug": "1"}
      expect((yield* http.get(`${origin}/api/inference-debug`)).status).toBe(403)
      expect((yield* http.get(`${origin}/api/inference-debug`, {headers: {...headers, origin: "https://untrusted.example"}})).status).toBe(403)
      for (const forwarded of [{"x-forwarded-for":"192.0.2.1"}, {forwarded:"for=192.0.2.1"}]) {
        expect((yield* http.get(`${origin}/api/inference-debug`, {headers: {...headers, ...forwarded}})).status).toBe(403)
        expect((yield* http.execute(HttpClientRequest.post(`${origin}/api/inference-debug/start`, {headers: {...headers, ...forwarded}}))).status).toBe(403)
      }
      const initial = yield* http.get(`${origin}/api/inference-debug`, {headers})
      expect(initial.status).toBe(200)
      expect((yield* initial.text)).toContain('"enabled":false')
      yield* lifecycle.becomeReady({
        rpc: {local: Effect.succeed(HttpServerResponse.empty()), remote: Option.none()},
        inference: {icn: {origin: new URL(icnOrigin), clientOptions: {headers: {}}}, activity},
      }, Option.none())
      const pending = fetch(origin+"/inference/v1/chat/completions", {method:"POST",headers:{"content-type":"application/json"},body}).then(response => response.text())
      yield* Deferred.await(admitted)
      try {
        const live = yield* http.get(origin+"/api/inference-debug", {headers})
        const status = JSON.parse(yield* live.text)
        expect(status).toMatchObject({enabled:false,serviceActive:1,requests:[],activeRequests:[{phase:"waiting",bodyState:"unavailable"}]})
        expect(JSON.stringify(status.activeRequests)).not.toContain("local prompt")
      } finally {
        yield* Deferred.succeed(release, undefined)
      }
      expect(yield* Effect.promise(() => pending)).toContain("test-model")
      const idle = yield* http.get(origin+"/api/inference-debug", {headers})
      expect(JSON.parse(yield* idle.text)).toMatchObject({enabled:false,serviceActive:0,requests:[],activeRequests:[]})
      const rejected = yield* http.execute(HttpClientRequest.post(origin+"/inference/v1/chat/completions", {
        body: HttpBody.text(JSON.stringify({model:"missing-model",stream:true}),"application/json"),
      }))
      expect(rejected.status).toBe(404)
      expect(JSON.parse(yield* rejected.text)).toEqual({error:{code:"model_not_found",message:"Missing model"}})
      const enable = yield* http.execute(HttpClientRequest.post(`${origin}/api/inference-debug/start`, {headers: {...headers, origin: "magnitude://app"}}))
      expect(enable.status).toBe(200)
      const response = yield* http.execute(HttpClientRequest.post(`${origin}/inference/v1/chat/completions`, {body: HttpBody.text(body, "application/json")}))
      expect(response.status).toBe(200)
      expect(yield* response.text).toContain("test-model")
      const snapshot = yield* http.get(`${origin}/api/inference-debug`, {headers})
      const text = yield* snapshot.text
      expect(text).not.toContain("local prompt")
      const request = JSON.parse(text).requests[0]
      expect(request).toMatchObject({phase: "complete", status: 200})
      const detail = yield* http.get(`${origin}/api/inference-debug/body?id=${request.id}`, {headers})
      expect(JSON.parse(yield* detail.text).body).toBe(body)
      const streamed = yield* http.execute(HttpClientRequest.post(origin+"/inference/v1/chat/completions", {body: HttpBody.text(JSON.stringify({model:"test-model",stream:true}),"application/json")}))
      const output = yield* streamed.text
      expect(output).not.toContain('"progress"')
      expect(output).toContain("hello")
      expect(output.match(/"timings"/g)).toHaveLength(1)
      const snapshot2 = yield* http.get(origin+"/api/inference-debug", {headers})
      const row = JSON.parse(yield* snapshot2.text).requests[0]
      expect(row).toMatchObject({phase:"complete",inputTokens:20,outputTokens:11,cachedTokens:5,generationTokensPerSecond:10,promptTokensPerSecond:15})
      expect((yield* http.execute(HttpClientRequest.post(`${origin}/api/inference-debug/stop`, {headers}))).status).toBe(200)
      const cleared = yield* http.get(`${origin}/api/inference-debug/body?id=${request.id}`, {headers})
      expect(JSON.parse(yield* cleared.text).body).toBe(null)
    })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer))))
  })

  it("returns structured 503 during Starting and Stopping, 404 on /api/health, 200 on /, and transitions atomically on becomeReady", async () => {
    const webDir = await mkdtemp(join(tmpdir(), "magnitude-acn-webapp-"))
    await Bun.write(join(webDir, "index.html"), "<!doctype html><div id=root>Desktop UI</div>")
    vi.stubEnv("MAGNITUDE_WEB_DIST", webDir)
    try {
      await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const http = yield* HttpClient.HttpClient
        const lifecycle = yield* makeAcnServiceLifecycle()
        const icn = yield* HttpLayerRouter.make
        yield* icn.add("GET", "/v1/models", Effect.succeed(HttpServerResponse.unsafeJson({ object: "list", data: [] })))
        const icnOrigin = loopbackOrigin(yield* listen(icn, 0))
        const publicRouter = yield* HttpLayerRouter.make
        const remote = yield* makeRemoteAccess(LOOPBACK_ONLY)
        yield* installAcnRoutes(publicRouter, lifecycle, remote)
        const origin = loopbackOrigin(yield* listen(publicRouter, 0))

        const postJson = (path: string, body = "{}") => http.execute(
          HttpClientRequest.post(`${origin}${path}`, { body: HttpBody.text(body, "application/json") }),
        )
        const postRpc = () => http.execute(
          HttpClientRequest.post(`${origin}/rpc`, {
            headers: { "x-magnitude-acn-id": ACN_INSTANCE_ID },
            body: HttpBody.text("{}\n", "application/ndjson"),
          }),
        )

        // During Starting: all service routes exist before bind and return structured 503, /api/health is 404 (not SPA HTML), and / loads UI.
        expect((yield* http.get(`${origin}/health`)).status).toBe(503)

        const apiHealth = yield* http.get(`${origin}/api/health`)
        expect(apiHealth.status).toBe(404)
        expect(yield* apiHealth.text).not.toContain("Desktop UI")

        const ui = yield* http.get(`${origin}/`)
        expect(ui.status).toBe(200)
        expect(yield* ui.text).toContain("Desktop UI")

        const startingModels = yield* http.get(`${origin}/inference/v1/models`)
        expect(startingModels.status).toBe(503)
        expect(startingModels.headers["retry-after"]).toBe("1")
        expect(yield* startingModels.json).toMatchObject({
          error: { type: "server_error", code: "service_unavailable" },
        })

        const startingChat = yield* postJson("/inference/v1/chat/completions")
        expect(startingChat.status).toBe(503)
        expect(startingChat.headers["retry-after"]).toBe("1")
        expect(yield* startingChat.json).toMatchObject({
          error: { type: "server_error", code: "service_unavailable" },
        })

        const startingAnthropic = yield* postJson("/inference/anthropic/v1/messages")
        expect(startingAnthropic.status).toBe(503)
        expect(startingAnthropic.headers["retry-after"]).toBe("1")
        expect(yield* startingAnthropic.json).toMatchObject({
          type: "error",
          error: { type: "overloaded_error" },
        })

        const startingRpc = yield* postRpc()
        expect(startingRpc.status).toBe(503)
        expect(startingRpc.headers["retry-after"]).toBe("1")

        // Immediately on becomeReady: /health, /inference/v1/models, and /rpc all atomically succeed with 200.
        const rpcRouter = yield* HttpLayerRouter.make
        yield* rpcRouter.add("POST", "/rpc", Effect.succeed(HttpServerResponse.text("rpc-ready")))
        yield* lifecycle.becomeReady(
          {
            rpc: { local: rpcRouter.asHttpEffect().pipe(Effect.orDie), remote: Option.none() },
            inference: { icn: { origin: new URL(icnOrigin), clientOptions: { headers: {} } } },
          },
          Option.none(),
        )
        expect((yield* http.get(`${origin}/health`)).status).toBe(200)
        expect((yield* http.get(`${origin}/inference/v1/models`)).status).toBe(200)
        const readyRpc = yield* postRpc()
        expect(readyRpc.status).toBe(200)
        expect(yield* readyRpc.text).toBe("rpc-ready")

        // On beginStopping: all service endpoints return structured 503 + Retry-After: 1.
        yield* lifecycle.beginStopping({ reason: "administrative" })
        expect((yield* http.get(`${origin}/health`)).status).toBe(503)
        const stoppingModels = yield* http.get(`${origin}/inference/v1/models`)
        expect(stoppingModels.status).toBe(503)
        expect(stoppingModels.headers["retry-after"]).toBe("1")
        expect(yield* stoppingModels.json).toMatchObject({
          error: { type: "server_error", code: "service_unavailable" },
        })
        const stoppingAnthropic = yield* postJson("/inference/anthropic/v1/messages")
        expect(stoppingAnthropic.status).toBe(503)
        expect(stoppingAnthropic.headers["retry-after"]).toBe("1")
        expect(yield* stoppingAnthropic.json).toMatchObject({
          type: "error",
          error: { type: "overloaded_error" },
        })
        const stoppingRpc = yield* postRpc()
        expect(stoppingRpc.status).toBe(503)
        expect(stoppingRpc.headers["retry-after"]).toBe("1")
      })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer))))
    } finally {
      vi.unstubAllEnvs()
      await rm(webDir, { recursive: true, force: true })
    }
  })
})

describe("ACN network access", () => {
  const network: NetworkAccess = {
    enabled: true, bind: "0.0.0.0", apiKey: Option.some("mag-test-key"), requireApiKey: true, remoteApp: false, allowedHosts: ["my-mac.local"], tls: Option.none(), warning: Option.none(),
  }
  it("keeps loopback callers unchanged and gates remote callers by key, host, and route", async () => {
    const external = externalAddress()
    if (external === undefined) return
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const http = yield* HttpClient.HttpClient
      const lifecycle = yield* makeAcnServiceLifecycle()
      const icn = yield* HttpLayerRouter.make
      yield* icn.add("GET", "/v1/models", Effect.succeed(HttpServerResponse.text("inference models")))
      const icnOrigin = loopbackOrigin(yield* listen(icn, 0))
      const publicRouter = yield* HttpLayerRouter.make
      const remoteAccess = yield* makeRemoteAccess(network)
      yield* installAcnRoutes(publicRouter, lifecycle, remoteAccess)
      const port = yield* listen(publicRouter, 0, "0.0.0.0")
      const local = loopbackOrigin(port)
      const remote = `http://${external}:${port}`
      const get = (url: string, headers: Record<string, string> = {}) => http.execute(HttpClientRequest.get(url, { headers }))
      const rpc = (base: string, headers: Record<string, string> = {}) => http.execute(HttpClientRequest.post(`${base}/rpc`, { headers: { "x-magnitude-acn-id": ACN_INSTANCE_ID, ...headers }, body: HttpBody.text("{}\n", "application/ndjson") }))

      // Unauthenticated remote caller during Starting still receives 401 (never 503 leak), while authorized caller gets 503.
      expect((yield* get(`${remote}/inference/v1/models`)).status).toBe(401)
      expect((yield* get(`${remote}/inference/v1/models`, { authorization: "Bearer mag-test-key" })).status).toBe(503)

      const rpcRouter = yield* HttpLayerRouter.make
      yield* rpcRouter.add("POST", "/rpc", Effect.succeed(HttpServerResponse.text("local-dispatched")))
      yield* lifecycle.becomeReady(
        {
          rpc: { local: rpcRouter.asHttpEffect().pipe(Effect.orDie), remote: Option.none() },
          inference: { icn: { origin: new URL(icnOrigin), clientOptions: { headers: {} } } },
        },
        Option.none(),
      )

      const localHealth = yield* get(`${local}/health`)
      expect(localHealth.status).toBe(200)
      expect(yield* localHealth.text).toContain('"id"')
      expect((yield* get(`${local}/inference/v1/models`)).status).toBe(200)
      expect((yield* rpc(local)).status).toBe(200)

      // Native network access exposes inference and minimal readiness only; web UI, /auth, and /rpc are 403 remotely.
      const remoteHealth = yield* get(`${remote}/health`)
      expect(remoteHealth.status).toBe(200)
      expect(yield* remoteHealth.text).not.toContain('"id"')
      expect((yield* get(`${remote}/`)).status).toBe(403)
      expect((yield* get(`${remote}/models`)).status).toBe(403)
      expect((yield* get(`${remote}/auth/session`)).status).toBe(403)
      expect((yield* http.execute(HttpClientRequest.post(`${remote}/auth/session`, {
        headers: { origin: remote },
        body: HttpBody.text(JSON.stringify({ key: "mag-test-key" }), "application/json"),
      }))).status).toBe(403)
      expect((yield* http.execute(HttpClientRequest.post(`${remote}/auth/session/end`, { headers: { origin: remote } }))).status).toBe(403)
      expect((yield* rpc(remote)).status).toBe(403)
      expect((yield* rpc(remote, { authorization: "Bearer mag-test-key", origin: remote })).status).toBe(403)
      expect((yield* get(`${remote}/api/inference-debug`, { authorization: "Bearer mag-test-key", "x-magnitude-debug": "1" })).status).toBe(403)
      const unauthenticated = yield* get(`${remote}/inference/v1/models`)
      expect(unauthenticated.status).toBe(401)
      expect(unauthenticated.headers["www-authenticate"]).toContain("Bearer")
      expect((yield* get(`${remote}/inference/v1/models`, { authorization: "Bearer magnitude-local" })).status).toBe(401)
      const bearer = yield* get(`${remote}/inference/v1/models`, { authorization: "Bearer mag-test-key" })
      expect(bearer.status).toBe(200)
      expect(yield* bearer.text).toBe("inference models")
      expect((yield* get(`${remote}/inference/v1/models`, { "x-api-key": "mag-test-key" })).status).toBe(200)
      for (const path of ["/INFERENCE/v1/models", "/Inference/v1/models", "//inference/v1/models", "/%69nference/v1/models"]) {
        expect((yield* get(`${remote}${path}`)).status).toBe(401)
      }
      expect((yield* get(`${remote}/INFERENCE/v1/models`, { authorization: "Bearer mag-test-key" })).status).toBe(200)
      for (const rpcPath of ["/%72pc", "/RPC", "//rpc"]) {
        expect((yield* http.execute(HttpClientRequest.post(`${remote}${rpcPath}`, { headers: { "x-magnitude-acn-id": ACN_INSTANCE_ID }, body: HttpBody.text("{}\n", "application/ndjson") }))).status).toBe(403)
      }
      for (const authPath of ["/%61uth/session", "/AUTH/session"]) {
        expect((yield* get(`${remote}${authPath}`)).status).toBe(403)
      }

      const preflight = yield* http.execute(HttpClientRequest.options(`${remote}/inference/v1/models`, { headers: { origin: "http://localhost:3000" } }))
      expect(preflight.status).toBe(204)
      expect(preflight.headers["access-control-allow-origin"]).toBe("http://localhost:3000")
      expect((yield* http.execute(HttpClientRequest.options(`${remote}/inference/v1/models`, { headers: { origin: "http://evil.com" } }))).status).toBe(403)
      expect((yield* get(`${remote}/health`, { host: "evil.com" })).status).toBe(421)
      expect((yield* get(`${remote}/health`, { host: "my-mac.local:1" })).status).toBe(200)
      expect((yield* get(`${remote}/health`, { host: "host.docker.internal:1" })).status).toBe(200)
      expect((yield* get(`${remote}/health`, { host: "mac.tail1234.ts.net" })).status).toBe(200)
    })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer))))
  })
  it("in container mode, admits a signed-in browser only from its own pages and enforces the remote RPC allowlist", async () => {
    const external = externalAddress()
    if (external === undefined) return
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const http = yield* HttpClient.HttpClient
      const lifecycle = yield* makeAcnServiceLifecycle()
      const publicRouter = yield* HttpLayerRouter.make
      const remoteAccess = yield* makeRemoteAccess({ ...network, remoteApp: true })
      yield* installAcnRoutes(publicRouter, lifecycle, remoteAccess, true)
      const port = yield* listen(publicRouter, 0, "0.0.0.0")
      const AllowedRpc = Rpc.make("Allowed", { success: Schema.String })
      const LocalOnlyRpc = Rpc.make("LocalOnly", { success: Schema.String })
      const LocalGroup = RpcGroup.make(AllowedRpc, LocalOnlyRpc)
      const RemoteGroup = RpcGroup.make(AllowedRpc)
      let localOnlyCalls = 0
      const handlers = LocalGroup.toLayer({
        Allowed: () => Effect.succeed("allowed-ok"),
        LocalOnly: () => Effect.sync(() => { localOnlyCalls += 1; return "local-only-ok" }),
      })
      const localRpcRouter = yield* HttpLayerRouter.make
      const localProtocol = yield* RpcServer.makeProtocolHttpRouter({ path: "/rpc" }).pipe(
        Effect.provideService(HttpLayerRouter.HttpRouter, localRpcRouter),
        Effect.provide(RpcSerialization.layerNdjson),
      )
      yield* RpcServer.make(LocalGroup, acnRpcServerOptions).pipe(
        Effect.provide(handlers),
        Effect.provideService(RpcServer.Protocol, localProtocol),
        Effect.forkScoped,
      )
      const remoteRpcRouter = yield* HttpLayerRouter.make
      const remoteProtocol = yield* RpcServer.makeProtocolHttpRouter({ path: "/rpc" }).pipe(
        Effect.provideService(HttpLayerRouter.HttpRouter, remoteRpcRouter),
        Effect.provide(RpcSerialization.layerNdjson),
      )
      yield* RpcServer.make(RemoteGroup, acnRpcServerOptions).pipe(
        Effect.provide(handlers),
        Effect.provideService(RpcServer.Protocol, remoteProtocol),
        Effect.forkScoped,
      )
      yield* lifecycle.becomeReady(
        {
          rpc: {
            local: localRpcRouter.asHttpEffect().pipe(Effect.orDie),
            remote: Option.some(remoteRpcRouter.asHttpEffect().pipe(Effect.orDie)),
          },
          inference: { icn: { origin: new URL("http://127.0.0.1:1"), clientOptions: { headers: {} } } },
        },
        Option.none(),
      )
      const local = loopbackOrigin(port)
      const remote = `http://${external}:${port}`
      const send = (method: "GET" | "POST", url: string, headers: Record<string, string> = {}, body?: string) => http.execute(
        (method === "GET" ? HttpClientRequest.get(url, { headers }) : HttpClientRequest.post(url, { headers, body: HttpBody.text(body ?? "{}", "application/json") })))
      const rpcCall = (base: string, tag: string, headers: Record<string, string> = {}) => http.execute(
        HttpClientRequest.post(`${base}/rpc`, {
          headers: { "x-magnitude-acn-id": ACN_INSTANCE_ID, ...headers },
          body: HttpBody.text(`${JSON.stringify({ _tag: "Request", id: "1", tag, payload: {}, headers: [] })}\n`, "application/ndjson"),
        }),
      )
      const rpc = (headers: Record<string, string>, tag = "Allowed") => rpcCall(remote, tag, headers)
      const status = (url: string, headers: Record<string, string> = {}) => send("GET", `${url}/auth/session`, headers).pipe(Effect.flatMap(response => response.json))

      expect(yield* status(local)).toEqual({ _tag: "Local" })
      expect(yield* status(remote)).toEqual({ _tag: "SignInRequired", keyConfigured: true })
      expect((yield* send("POST", `${remote}/auth/session`, {}, JSON.stringify({ key: "mag-test-key" }))).status).toBe(403)
      expect((yield* send("POST", `${remote}/auth/session`, { origin: "http://evil.com" }, JSON.stringify({ key: "mag-test-key" }))).status).toBe(403)
      const wrong = yield* send("POST", `${remote}/auth/session`, { origin: remote }, JSON.stringify({ key: "mag-wrong" }))
      expect(wrong.status).toBe(401)
      expect(yield* wrong.json).toEqual({ _tag: "SignInRefused", reason: "WrongKey" })

      const signedIn = yield* send("POST", `${remote}/auth/session`, { origin: remote }, JSON.stringify({ key: "mag-test-key" }))
      expect(signedIn.status).toBe(204)
      const setCookie = signedIn.headers["set-cookie"] ?? ""
      expect(setCookie).toMatch(/^magnitude_session=[\w-]{20,};/)
      expect(setCookie).toContain("HttpOnly")
      expect(setCookie).toContain("SameSite=Strict")
      expect(setCookie).not.toContain("Secure")
      const cookie = setCookie.split(";")[0]!
      const secure = yield* send("POST", `${remote}/auth/session`, { origin: remote, "x-forwarded-proto": "https" }, JSON.stringify({ key: "mag-test-key" }))
      expect(secure.headers["set-cookie"]).toContain("Secure")

      expect(yield* status(remote, { cookie })).toEqual({ _tag: "SignedIn" })
      expect(yield* (yield* send("GET", `${remote}/health`, { cookie })).text).toContain('"id"')
      const allowedRemote = yield* rpc({ cookie, origin: remote }, "Allowed")
      expect(allowedRemote.status).toBe(200)
      expect(yield* allowedRemote.text).toContain("allowed-ok")
      // Local-only RPCs are never dispatched through the remote RPC server, while loopback still runs them.
      const blockedRemote = yield* rpc({ cookie, origin: remote }, "LocalOnly")
      expect(yield* blockedRemote.text).not.toContain("local-only-ok")
      expect(localOnlyCalls).toBe(0)
      const allowedLocal = yield* rpcCall(local, "LocalOnly")
      expect(allowedLocal.status).toBe(200)
      expect(yield* allowedLocal.text).toContain("local-only-ok")
      expect(localOnlyCalls).toBe(1)

      expect((yield* rpc({ cookie })).status).toBe(403)
      expect((yield* rpc({ cookie, origin: "http://evil.com" })).status).toBe(403)
      expect((yield* rpc({ cookie: "magnitude_session=forged", origin: remote })).status).toBe(401)
      expect((yield* send("GET", `${remote}/inference/v1/models`, { cookie })).status).toBe(401)

      expect((yield* send("POST", `${remote}/auth/session/end`, { cookie })).status).toBe(403)
      const ended = yield* send("POST", `${remote}/auth/session/end`, { cookie, origin: remote })
      expect(ended.status).toBe(204)
      expect(ended.headers["set-cookie"]).toContain("Max-Age=0")
      expect((yield* rpc({ cookie, origin: remote })).status).toBe(401)
      expect(yield* (yield* send("GET", `${remote}/health`, { cookie })).text).not.toContain('"id"')
    })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer))))
  })
  it("in native mode with remoteApp: true (even when requireApiKey: false), serves web app, requires key sign-in, enforces remote RPC allowlist, and keeps native Host rules", async () => {
    const external = externalAddress()
    if (external === undefined) return
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const http = yield* HttpClient.HttpClient
      const lifecycle = yield* makeAcnServiceLifecycle()
      const icn = yield* HttpLayerRouter.make
      yield* icn.add("GET", "/v1/models", Effect.succeed(HttpServerResponse.text("inference models")))
      const icnOrigin = loopbackOrigin(yield* listen(icn, 0))
      const publicRouter = yield* HttpLayerRouter.make
      const nativeRemoteNetwork: NetworkAccess = {
        ...network,
        requireApiKey: false,
        remoteApp: true,
      }
      const remoteAccess = yield* makeRemoteAccess(nativeRemoteNetwork)
      // container = false: native installation with opt-in remoteApp
      yield* installAcnRoutes(publicRouter, lifecycle, remoteAccess, false)
      const port = yield* listen(publicRouter, 0, "0.0.0.0")

      const AllowedRpc = Rpc.make("GetNetworkAccess", { success: Schema.String })
      const LocalOnlyRpc = Rpc.make("SetNetworkAccess", { success: Schema.String })
      const LocalGroup = RpcGroup.make(AllowedRpc, LocalOnlyRpc)
      const RemoteGroup = RpcGroup.make(AllowedRpc)
      let setNetworkCalls = 0
      const handlers = LocalGroup.toLayer({
        GetNetworkAccess: () => Effect.succeed("read-ok"),
        SetNetworkAccess: () => Effect.sync(() => { setNetworkCalls += 1; return "write-ok" }),
      })
      const localRpcRouter = yield* HttpLayerRouter.make
      const localProtocol = yield* RpcServer.makeProtocolHttpRouter({ path: "/rpc" }).pipe(
        Effect.provideService(HttpLayerRouter.HttpRouter, localRpcRouter),
        Effect.provide(RpcSerialization.layerNdjson),
      )
      yield* RpcServer.make(LocalGroup, acnRpcServerOptions).pipe(
        Effect.provide(handlers),
        Effect.provideService(RpcServer.Protocol, localProtocol),
        Effect.forkScoped,
      )
      const remoteRpcRouter = yield* HttpLayerRouter.make
      const remoteProtocol = yield* RpcServer.makeProtocolHttpRouter({ path: "/rpc" }).pipe(
        Effect.provideService(HttpLayerRouter.HttpRouter, remoteRpcRouter),
        Effect.provide(RpcSerialization.layerNdjson),
      )
      yield* RpcServer.make(RemoteGroup, acnRpcServerOptions).pipe(
        Effect.provide(handlers),
        Effect.provideService(RpcServer.Protocol, remoteProtocol),
        Effect.forkScoped,
      )
      yield* lifecycle.becomeReady(
        {
          rpc: {
            local: localRpcRouter.asHttpEffect().pipe(Effect.orDie),
            remote: Option.some(remoteRpcRouter.asHttpEffect().pipe(Effect.orDie)),
          },
          inference: { icn: { origin: new URL(icnOrigin), clientOptions: { headers: {} } } },
        },
        Option.none(),
      )

      const remote = `http://${external}:${port}`
      const send = (method: "GET" | "POST", url: string, headers: Record<string, string> = {}, body?: string) => http.execute(
        method === "GET"
          ? HttpClientRequest.get(url, { headers })
          : HttpClientRequest.post(url, { headers, body: HttpBody.text(body ?? "{}", "application/json") }),
      )
      const rpcCall = (tag: string, headers: Record<string, string> = {}) => http.execute(
        HttpClientRequest.post(`${remote}/rpc`, {
          headers: { "x-magnitude-acn-id": ACN_INSTANCE_ID, ...headers },
          body: HttpBody.text(`${JSON.stringify({ _tag: "Request", id: "1", tag, payload: {}, headers: [] })}\n`, "application/ndjson"),
        }),
      )

      // Web app is not 403 remotely (even if built assets aren't present in test env, it serves web app route rather than 403).
      expect((yield* send("GET", `${remote}/`)).status).not.toBe(403)
      // Tailscale MagicDNS host is accepted, while Docker-only arbitrary-host-with-key relaxation stays OFF.
      expect((yield* send("GET", `${remote}/health`, { host: "box.tail1234.ts.net" })).status).toBe(200)
      expect((yield* send("GET", `${remote}/health`, { host: "magnitude:10100", authorization: "Bearer mag-test-key" })).status).toBe(421)
      // Inference allows keyless when requireApiKey: false, while remote web UI still requires sign-in.
      expect((yield* send("GET", `${remote}/inference/v1/models`)).status).toBe(200)
      expect(yield* (yield* send("GET", `${remote}/auth/session`)).json).toEqual({ _tag: "SignInRequired", keyConfigured: true })
      expect((yield* rpcCall("GetNetworkAccess", { origin: remote })).status).toBe(401)
      expect((yield* send("POST", `${remote}/auth/session`, { origin: remote }, JSON.stringify({ key: "wrong" }))).status).toBe(401)

      const signedIn = yield* send("POST", `${remote}/auth/session`, { origin: remote }, JSON.stringify({ key: "mag-test-key" }))
      expect(signedIn.status).toBe(204)
      const cookie = (signedIn.headers["set-cookie"] ?? "").split(";")[0]!

      expect(yield* (yield* send("GET", `${remote}/health`, { cookie })).text).toContain('"id"')
      const allowed = yield* rpcCall("GetNetworkAccess", { cookie, origin: remote })
      expect(allowed.status).toBe(200)
      expect(yield* allowed.text).toContain("read-ok")
      const blocked = yield* rpcCall("SetNetworkAccess", { cookie, origin: remote })
      expect(yield* blocked.text).not.toContain("write-ok")
      expect(setNetworkCalls).toBe(0)
    })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer))))
  })
  it("refuses non-local hosts and never gates while loopback only", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const http = yield* HttpClient.HttpClient
      const lifecycle = yield* makeAcnServiceLifecycle()
      const publicRouter = yield* HttpLayerRouter.make
      yield* installAcnRoutes(publicRouter, lifecycle, yield* makeRemoteAccess(LOOPBACK_ONLY))
      const origin = loopbackOrigin(yield* listen(publicRouter, 0))
      const get = (headers: Record<string, string>) => http.execute(HttpClientRequest.get(`${origin}/health`, { headers }))
      expect((yield* get({ host: "192.168.1.2:1" })).status).toBe(421)
      expect((yield* get({ host: "host.docker.internal" })).status).toBe(421)
      expect((yield* get({ host: "localhost:1" })).status).toBe(503)
    })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer))))
  })
  it.each([true, false])("admits any Host that sends the key only in a container (container=%s)", container => Effect.runPromise(Effect.scoped(Effect.gen(function* () {
    const http = yield* HttpClient.HttpClient
    const lifecycle = yield* makeAcnServiceLifecycle()
    const publicRouter = yield* HttpLayerRouter.make
    yield* installAcnRoutes(publicRouter, lifecycle, yield* makeRemoteAccess(network), container)
    const origin = loopbackOrigin(yield* listen(publicRouter, 0))
    const get = (headers: Record<string, string>) => http.execute(HttpClientRequest.get(`${origin}/health`, { headers }))
    expect((yield* get({ host: "magnitude:10100", authorization: "Bearer mag-test-key" })).status).toBe(container ? 503 : 421)
    expect((yield* get({ host: "magnitude:10100", "x-api-key": "mag-test-key" })).status).toBe(container ? 503 : 421)
    expect((yield* get({ host: "magnitude:10100", authorization: "Bearer mag-wrong" })).status).toBe(421)
    expect((yield* get({ host: "magnitude:10100" })).status).toBe(421)
  })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer)))))
})

describe("network access read at startup", () => {
  const withDataDir = async (config: unknown, use: (dataDir: string) => Promise<void>) => {
    const dataDir = await mkdtemp(join(tmpdir(), "magnitude-network-key-"))
    try {
      await Bun.write(join(dataDir, "config.json"), JSON.stringify(config))
      await use(dataDir)
    } finally {
      await rm(dataDir, { recursive: true, force: true })
    }
  }
  const read = (dataDir: string) => Effect.runPromise(readNetworkAccess(dataDir).pipe(Effect.provide(BunContext.layer)))
  const saved = (dataDir: string) => Bun.file(join(dataDir, "config.json")).json()

  it("makes and saves a key for network access turned on by hand, keeping the rest of config.json", () =>
    withDataDir({ network: { enabled: true }, unknownSetting: 1 }, async dataDir => {
      const network = await read(dataDir)
      expect(network.enabled).toBe(true)
      expect(network.remoteApp).toBe(false)
      expect(Option.getOrThrow(network.apiKey)).toMatch(/^mag-/)
      const config = await saved(dataDir)
      expect(config.network.apiKey).toBe(Option.getOrThrow(network.apiKey))
      expect(config.network.enabled).toBe(true)
      expect(config.unknownSetting).toBe(1)
      expect((await read(dataDir)).apiKey).toEqual(network.apiKey)
    }))
  it("makes and saves a key when remoteApp is enabled even if requireApiKey is false", () =>
    withDataDir({ network: { enabled: true, requireApiKey: false, remoteApp: true } }, async dataDir => {
      const network = await read(dataDir)
      expect(network.enabled).toBe(true)
      expect(network.requireApiKey).toBe(false)
      expect(network.remoteApp).toBe(true)
      expect(Option.getOrThrow(network.apiKey)).toMatch(/^mag-/)
      const config = await saved(dataDir)
      expect(config.network.apiKey).toBe(Option.getOrThrow(network.apiKey))
      expect(config.network.remoteApp).toBe(true)
    }))
  it("does not generate a key when requireApiKey and remoteApp are both false", () =>
    withDataDir({ network: { enabled: true, requireApiKey: false } }, async dataDir => {
      const network = await read(dataDir)
      expect(network.enabled).toBe(true)
      expect(network.requireApiKey).toBe(false)
      expect(network.remoteApp).toBe(false)
      expect(network.apiKey).toEqual(Option.none())
      expect((await saved(dataDir)).network.apiKey).toBeUndefined()
    }))
  const container = (key?: string) => Option.some({ networkKey: Option.fromNullable(key), allowedHosts: [] })
  const readIn = (dataDir: string, key?: string) => Effect.runPromise(readNetworkAccess(dataDir, container(key)).pipe(Effect.provide(BunContext.layer)))
  it("turns network access on in a container without a network block, and saves only the key it makes", () =>
    withDataDir({ unknownSetting: 1 }, async dataDir => {
      const network = await readIn(dataDir)
      expect([network.enabled, network.bind, network.requireApiKey, network.remoteApp]).toEqual([true, "0.0.0.0", true, true])
      const config = await saved(dataDir)
      expect(config.network).toEqual({ enabled: false, requireApiKey: true, allowedHosts: [], apiKey: Option.getOrThrow(network.apiKey) })
      expect(config.unknownSetting).toBe(1)
      expect((await readIn(dataDir)).apiKey).toEqual(network.apiKey)
      expect(await read(dataDir)).toEqual(LOOPBACK_ONLY)
    }))
  it("leaves a native installation's network settings as they were when its data directory is a container's volume", () =>
    withDataDir({ network: { enabled: false, bind: "192.168.1.5", requireApiKey: false, allowedHosts: ["a.local"] } }, async dataDir => {
      const network = await readIn(dataDir)
      expect([network.enabled, network.bind, network.requireApiKey, network.allowedHosts]).toEqual([true, "0.0.0.0", true, ["a.local"]])
      expect((await saved(dataDir)).network).toEqual({ enabled: false, bind: "192.168.1.5", requireApiKey: false, allowedHosts: ["a.local"], apiKey: Option.getOrThrow(network.apiKey) })
      expect(await read(dataDir)).toEqual(LOOPBACK_ONLY)
    }))
  it("keeps the key a container saved before, on a volume from an earlier release", () =>
    withDataDir({ network: { enabled: true, requireApiKey: true, allowedHosts: [], apiKey: "mag-saved-by-the-container" } }, async dataDir => {
      expect((await readIn(dataDir)).apiKey).toEqual(Option.some("mag-saved-by-the-container"))
      expect((await saved(dataDir)).network.apiKey).toBe("mag-saved-by-the-container")
    }))
  it("saves only the generated key in a container, not the host names from MAGNITUDE_ALLOWED_HOSTS", () =>
    withDataDir({}, async dataDir => {
      const network = await Effect.runPromise(readNetworkAccess(dataDir, Option.some({ networkKey: Option.none(), allowedHosts: ["nas.local"] })).pipe(Effect.provide(BunContext.layer)))
      expect(network.allowedHosts).toEqual(["nas.local"])
      expect((await saved(dataDir)).network).toEqual({ enabled: false, requireApiKey: true, allowedHosts: [], apiKey: Option.getOrThrow(network.apiKey) })
    }))
  it("uses MAGNITUDE_NETWORK_KEY in a container without saving it, over a saved key", () =>
    withDataDir({ network: { enabled: true, apiKey: "mag-saved" } }, async dataDir => {
      expect((await readIn(dataDir, "a-key-from-the-environment")).apiKey).toEqual(Option.some("a-key-from-the-environment"))
      expect((await saved(dataDir)).network.apiKey).toBe("mag-saved")
    }))
  it("logs a warning when config.json has an invalid network block instead of falling back silently", () =>
    withDataDir({ network: { enabled: true, bind: "192.168.1.5", tls: { certificate: "/etc/magnitude/tls.crt" } } }, async dataDir => {
      const warnings: Array<{ readonly message: string; readonly cause: unknown }> = []
      const capture = Logger.make(({ logLevel, message, annotations }) => {
        if (logLevel === LogLevel.Warning) {
          warnings.push({ message: String(message), cause: Option.getOrUndefined(HashMap.get(annotations, "cause")) })
        }
      })
      const network = await Effect.runPromise(
        readNetworkAccess(dataDir).pipe(
          Effect.provide(Layer.merge(BunContext.layer, Logger.replace(Logger.defaultLogger, capture))),
        ),
      )
      expect(network).toEqual(LOOPBACK_ONLY)
      expect(warnings.some(entry => entry.message.includes("Invalid network settings") && String(entry.cause ?? "").length > 0)).toBe(true)
    }))
    it("saves nothing in a container given MAGNITUDE_NETWORK_KEY", () =>
    withDataDir({ unknownSetting: 1 }, async dataDir => {
      expect((await readIn(dataDir, "a-key-from-the-environment")).enabled).toBe(true)
      expect(await saved(dataDir)).toEqual({ unknownSetting: 1 })
    }))
  it("stays on loopback when config.json is invalid, in a container too", () =>
    withDataDir("not an object", async dataDir => {
      expect(await readIn(dataDir)).toEqual(LOOPBACK_ONLY)
    }))
  it("leaves loopback-only access without a key", () =>
    withDataDir({ network: { enabled: false } }, async dataDir => {
      expect(await read(dataDir)).toEqual(LOOPBACK_ONLY)
      expect((await saved(dataDir)).network.apiKey).toBeUndefined()
    }))
})

const makeCertificate = async (dir: string, name: string, address: string): Promise<NetworkTls> => {
  const config = join(dir, `${name}.cnf`)
  await Bun.write(config, `[req]\nprompt = no\ndistinguished_name = dn\nx509_extensions = ext\n[dn]\nCN = ${address}\n[ext]\nsubjectAltName = IP:${address}\n`)
  const tls = { certificate: join(dir, `${name}.crt`), key: join(dir, `${name}.key`) }
  const openssl = Bun.spawnSync(["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-days", "1", "-config", config, "-keyout", tls.key, "-out", tls.certificate])
  if (!openssl.success) throw new Error(openssl.stderr.toString())
  return tls
}

describe.skipIf(Bun.which("openssl") === null)("network.tls", () => {
  it("serves network.bind over HTTPS and marks the sign-in cookie Secure", async () => {
    const external = externalAddress()
    if (external === undefined) return
    const dir = await mkdtemp(join(tmpdir(), "magnitude-tls-"))
    try {
      const tls = await makeCertificate(dir, "server", external)
      const network: NetworkAccess = {
        enabled: true, bind: external, apiKey: Option.some("mag-tls-key"), requireApiKey: true, remoteApp: true, allowedHosts: [], tls: Option.some(tls), warning: Option.none(),
      }
      const signedIn = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const router = yield* HttpLayerRouter.make
        yield* installRemoteAccessRoutes(router, yield* makeRemoteAccess(network))
        const bound = yield* bindHttpServer(external, 0, yield* Scope.Scope, Option.some(yield* readNetworkTls(tls)))
        const server = Context.get(bound, HttpServer.HttpServer)
        yield* server.serve(router.asHttpEffect()).pipe(Effect.provide(bound))
        const origin = `https://${external}:${server.address._tag === "TcpAddress" ? server.address.port : 0}`
        return yield* Effect.promise(() => fetch(`${origin}/auth/session`, {
          method: "POST",
          headers: { origin, "content-type": "application/json" },
          body: JSON.stringify({ key: "mag-tls-key" }),
          tls: { ca: Bun.file(tls.certificate) },
        }))
      })))
      expect(signedIn.status).toBe(204)
      expect(signedIn.headers.get("set-cookie")).toContain("Secure")
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })

  it("refuses a missing, malformed, or mismatched certificate or key with the file named", async () => {
    const dir = await mkdtemp(join(tmpdir(), "magnitude-tls-"))
    try {
      const server = await makeCertificate(dir, "server", "127.0.0.1")
      const other = await makeCertificate(dir, "other", "127.0.0.1")
      const malformed = join(dir, "malformed.crt")
      await Bun.write(malformed, "not a certificate")
      expect(Either.isRight(await Effect.runPromise(Effect.either(readNetworkTls(server))))).toBe(true)
      for (const [tls, named] of [
        [{ ...server, certificate: join(dir, "absent.crt") }, join(dir, "absent.crt")],
        [{ ...server, certificate: malformed }, malformed],
        [{ ...server, key: other.key }, other.key],
      ] as const) {
        const refused = await Effect.runPromise(Effect.flip(readNetworkTls(tls)))
        expect(refused).toBeInstanceOf(AcnNetworkTlsError)
        expect(refused.message).toContain(named)
      }
    } finally {
      await rm(dir, { recursive: true, force: true })
    }
  })
})

describe("HTTP bind error classification and stale bind fallback", () => {
  it("drops network.tls when network access falls back to loopback", () => {
    const tls = { certificate: "/etc/magnitude/tls.crt", key: "/etc/magnitude/tls.key" }
    const fallback = loopbackFallback({ ...LOOPBACK_ONLY, enabled: true, bind: "192.0.2.1", tls: Option.some(tls) }, "unavailable")
    expect(fallback.bind).toBe("127.0.0.1")
    expect(fallback.tls).toEqual(Option.none())
  })

  it("reports EADDRNOTAVAIL for an address not on any local interface instead of port-in-use", async () => {
    const exit = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const scope = yield* Scope.Scope
      return yield* bindHttpServer("192.0.2.1", 0, scope)
    })).pipe(Effect.exit))
    expect(Exit.isFailure(exit)).toBe(true)
    if (Exit.isFailure(exit)) {
      const failure = Cause.failureOption(exit.cause)
      expect(Option.isSome(failure)).toBe(true)
      if (Option.isSome(failure)) {
        expect(failure.value).toBeInstanceOf(AcnServerBindError)
        expect(failure.value.code).toEqual(Option.some("EADDRNOTAVAIL"))
        expect(failure.value.message).toContain("192.0.2.1")
        expect(failure.value.message).toContain("not available on any local network interface")
        expect(failure.value.message).not.toContain("in use")
      }
    }
  })

  it("reports EADDRINUSE when the port on a local address is already occupied", async () => {
    const holder = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response("ok") })
    const occupiedPort = holder.port
    expect(occupiedPort).toBeDefined()
    try {
      const exit = await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
        const scope = yield* Scope.Scope
        return yield* bindHttpServer("127.0.0.1", occupiedPort!, scope)
      })).pipe(Effect.exit))
      expect(Exit.isFailure(exit)).toBe(true)
      if (Exit.isFailure(exit)) {
        const failure = Cause.failureOption(exit.cause)
        expect(Option.isSome(failure)).toBe(true)
        if (Option.isSome(failure)) {
          expect(failure.value).toBeInstanceOf(AcnServerBindError)
          expect(failure.value.code).toEqual(Option.some("EADDRINUSE"))
          expect(failure.value.message).toContain(`port ${occupiedPort} is already in use`)
        }
      }
    } finally {
      holder.stop(true)
    }
  })

  const external = externalAddress()
  it.each([
    { unusable: "configured network.bind is unavailable", listener: (_root: string) => ({ bind: "192.0.2.1" }) },
    ...(external === undefined ? [] : [{
      unusable: "network.tls files cannot be read",
      listener: (root: string) => ({ bind: external, tls: { certificate: join(root, "absent.crt"), key: join(root, "absent.key") } }),
    }]),
  ])("falls back to loopback when $unusable instead of crash-looping", async ({ listener }) => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-stale-bind-"))
    const delivered: MagnitudeHealthResponse[] = []
    vi.stubEnv("MAGNITUDE_ICN_PATH", join(root, "absent-installation.json"))
    try {
      await Bun.write(join(root, "config.json"), JSON.stringify({
        network: {
          enabled: true,
          ...listener(root),
          requireApiKey: true,
          apiKey: "mag-stale-bind-test",
          allowedHosts: [],
        },
      }))
      const shutdown = Effect.runSync(Deferred.make<void>())
      // Allocate a free ephemeral port so we can probe /health while startup runs.
      const probe = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response() })
      const port = probe.port!
      probe.stop(true)

      let sawHealth = false
      const result = await Effect.runPromise(launchAcnServer({ dataDir: root, port }, {
        awaitStart: Effect.void,
        awaitShutdown: Deferred.await(shutdown),
        ownerState: Stream.never,
        request: () => Effect.never,
        reportHealth: health => Effect.gen(function* () {
          delivered.push(health)
          if (health.state._tag === "Starting" && !sawHealth) {
            const response = yield* Effect.tryPromise(() => fetch(`http://127.0.0.1:${port}/health`)).pipe(Effect.option)
            if (Option.isSome(response) && response.value.status === 503) {
              const body = yield* Effect.tryPromise(() => response.value.json() as Promise<{ service?: string }>).pipe(Effect.option)
              if (Option.isSome(body) && body.value.service === "magnitude-acn") sawHealth = true
            }
          }
        }),
      }).pipe(Effect.exit, Effect.provide([BunContext.layer, FetchHttpClient.layer])))

      // The server bound 127.0.0.1, served /health, and only stopped later when the missing test ICN failed to resolve.
      expect(sawHealth).toBe(true)
      expect(delivered.some(item => item.state._tag === "Starting")).toBe(true)
      expect(Exit.isFailure(result)).toBe(true)
      const terminal = delivered.at(-1)?.state
      expect(terminal?._tag).toBe("Stopping")
      if (terminal?._tag === "Stopping") {
        expect(terminal.reason).toBe("startup-failed")
        expect(Option.getOrElse(terminal.safeDetail, () => "")).not.toContain("in use")
        expect(Option.getOrElse(terminal.safeDetail, () => "")).not.toContain("Cannot bind")
      }
    } finally {
      vi.unstubAllEnvs()
      await rm(root, { recursive: true, force: true })
    }
  })

  it("formats Windows WSAEACCES without an active listener as reserved-range access denied, not port-in-use", () => {
    const reserved = formatBindError("0.0.0.0", 10100, Option.some("EACCES"), new Error("raw"), {
      platform: "win32",
      accepts: false,
    })
    expect(reserved).toContain("0.0.0.0:10100")
    expect(reserved).toContain("WSAEACCES 10013")
    expect(reserved).toContain("netsh int ipv4 show excludedportrange protocol=tcp")
    expect(reserved).toContain("MAGNITUDE_PORT")
    expect(reserved).toContain("network.port")
    expect(reserved.toLowerCase()).not.toContain("in use")

    const exclusive = formatBindError("127.0.0.1", 10100, Option.some("EACCES"), new Error("raw"), {
      platform: "win32",
      accepts: true,
    })
    expect(exclusive).toContain("port 10100 is already in use")
    expect(exclusive).toContain("MAGNITUDE_PORT")

    const unix = formatBindError("127.0.0.1", 80, Option.some("EACCES"), new Error("raw"), {
      platform: "linux",
      accepts: false,
    })
    expect(unix).toContain("EACCES")
    expect(unix.toLowerCase()).not.toContain("in use")
  })

  const probeLaunchPort = async (dataDir: string, expectedPort: number) => {
    const shutdown = Effect.runSync(Deferred.make<void>())
    let sawHealth = false
    await Effect.runPromise(launchAcnServer({ dataDir }, {
      awaitStart: Effect.void,
      awaitShutdown: Deferred.await(shutdown),
      ownerState: Stream.never,
      request: () => Effect.never,
      reportHealth: health => Effect.gen(function* () {
        if (health.state._tag === "Starting" && !sawHealth) {
          const response = yield* Effect.tryPromise(() => fetch(`http://127.0.0.1:${expectedPort}/health`)).pipe(Effect.option)
          if (Option.isSome(response) && response.value.status === 503) {
            const body = yield* Effect.tryPromise(() => response.value.json() as Promise<{ service?: string }>).pipe(Effect.option)
            if (Option.isSome(body) && body.value.service === "magnitude-acn") sawHealth = true
          }
        }
      }),
    }).pipe(Effect.exit, Effect.provide([BunContext.layer, FetchHttpClient.layer])))
    return sawHealth
  }

  it("binds a custom port configured via network.port in config.json", async () => {
    const probe = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response() })
    const configPort = probe.port!
    probe.stop(true)
    const root = await mkdtemp(join(tmpdir(), "magnitude-config-port-"))
    vi.stubEnv("MAGNITUDE_ICN_PATH", join(root, "absent-installation.json"))
    vi.stubEnv("MAGNITUDE_PORT", undefined)
    try {
      await Bun.write(join(root, "config.json"), JSON.stringify({ network: { port: configPort } }))
      expect(await probeLaunchPort(root, configPort)).toBe(true)
    } finally {
      vi.unstubAllEnvs()
      await rm(root, { recursive: true, force: true })
    }
  })

  it("lets MAGNITUDE_PORT override network.port in config.json", async () => {
    const probeA = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response() })
    const configPort = probeA.port!
    probeA.stop(true)
    const probeB = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response() })
    const envPort = probeB.port!
    probeB.stop(true)
    const root = await mkdtemp(join(tmpdir(), "magnitude-env-port-"))
    vi.stubEnv("MAGNITUDE_ICN_PATH", join(root, "absent-installation.json"))
    vi.stubEnv("MAGNITUDE_PORT", String(envPort))
    try {
      await Bun.write(join(root, "config.json"), JSON.stringify({ network: { port: configPort } }))
      expect(await probeLaunchPort(root, envPort)).toBe(true)
    } finally {
      vi.unstubAllEnvs()
      await rm(root, { recursive: true, force: true })
    }
  })

  it("reports terminal Stopping health with the classified bind error when launchAcnServer cannot bind", async () => {
    const holder = Bun.serve({ hostname: "127.0.0.1", port: 0, fetch: () => new Response("busy") })
    const occupiedPort = holder.port!
    const root = await mkdtemp(join(tmpdir(), "magnitude-bind-health-"))
    const delivered: MagnitudeHealthResponse[] = []
    try {
      const result = await Effect.runPromise(launchAcnServer({ dataDir: root, port: occupiedPort }, {
        awaitStart: Effect.void,
        awaitShutdown: Effect.never,
        ownerState: Stream.never,
        request: () => Effect.never,
        reportHealth: health => Effect.sync(() => { delivered.push(health) }),
      }).pipe(Effect.exit, Effect.provide([BunContext.layer, FetchHttpClient.layer])))

      expect(Exit.isFailure(result)).toBe(true)
      const terminal = delivered.at(-1)?.state
      expect(terminal?._tag).toBe("Stopping")
      if (terminal?._tag === "Stopping") {
        expect(terminal.reason).toBe("startup-failed")
        expect(terminal.permanent).toEqual(Option.some(true))
        expect(Option.getOrElse(terminal.safeDetail, () => "")).toContain(`port ${occupiedPort} is already in use`)
        expect(Option.getOrElse(terminal.safeDetail, () => "")).toContain("MAGNITUDE_PORT")
      }
    } finally {
      holder.stop(true)
      await rm(root, { recursive: true, force: true })
    }
  })
})

const DefectRpcs = RpcGroup.make(
  Rpc.make("Boom", { success: Schema.String }),
  Rpc.make("StreamChanges", { success: Schema.String, stream: true }),
)

describe("ACN RPC defects", () => {
  it("fails only the request whose handler died, while a subscription on the same connection keeps receiving changes", async () => {
    await Effect.runPromise(Effect.scoped(Effect.gen(function* () {
      const changes = yield* Queue.unbounded<string>()
      const router = yield* HttpLayerRouter.make
      const protocol = yield* RpcServer.makeProtocolHttpRouter({ path: "/rpc" }).pipe(
        Effect.provideService(HttpLayerRouter.HttpRouter, router),
        Effect.provide(RpcSerialization.layerNdjson),
      )
      yield* RpcServer.make(DefectRpcs, acnRpcServerOptions).pipe(
        Effect.provide(DefectRpcs.toLayer({
          Boom: () => Effect.die(new Error("inspection defect")),
          StreamChanges: () => Stream.fromQueue(changes),
        })),
        Effect.provideService(RpcServer.Protocol, protocol),
        Effect.forkScoped,
      )
      const origin = loopbackOrigin(yield* listen(router, 0))
      const client = yield* RpcClient.make(DefectRpcs).pipe(
        Effect.provide(RpcClient.layerProtocolHttp({ url: `${origin}/rpc` }).pipe(
          Layer.provide([FetchHttpClient.layer, RpcSerialization.layerNdjson]),
        )),
      )
      const received = yield* Queue.unbounded<string>()
      yield* client.StreamChanges().pipe(Stream.runForEach((change) => Queue.offer(received, change)), Effect.forkScoped)
      yield* Queue.offer(changes, "before")
      expect(yield* Queue.take(received)).toBe("before")

      const boom = yield* client.Boom().pipe(Effect.exit)
      expect(Exit.isFailure(boom)).toBe(true)

      yield* Queue.offer(changes, "after")
      expect(yield* Queue.take(received).pipe(Effect.timeout("2 seconds"))).toBe("after")
      expect(Exit.isFailure(yield* client.Boom().pipe(Effect.exit))).toBe(true)
    })).pipe(Effect.provide(Layer.merge(FetchHttpClient.layer, BunContext.layer))))
  })
})
