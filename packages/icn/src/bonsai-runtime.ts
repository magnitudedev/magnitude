/** Local compatibility patch, 2026-12-30: Bonsai Hadamard checkpoints require a
 * runtime implementing prism.hadamard.*, which the native Qwen adapter omits.
 * This adapter uses the pinned MIT-licensed llama.cpp runtime without changing weights.
 */
import { spawn, type ChildProcess } from "node:child_process"
import { createWriteStream, existsSync, readFileSync } from "node:fs"
import { createServer } from "node:net"
import { dirname, join } from "node:path"

export type RuntimeModel = { model: string; projector?: string; context: number }
export type RuntimeConfiguration = { executable: string; models: Record<string, RuntimeModel> }
type Fetch = (input: RequestInfo | URL, init?: RequestInit) => Promise<Response>
const nativeFetch: Fetch = (input, init) => globalThis.fetch(input, init)
const pause = (ms: number) => new Promise(resolve => setTimeout(resolve, ms))
const runtimeError = (message: string, status = 503) => Response.json({
  error: { code: "bonsai_runtime_unavailable", type: "server_error", message },
}, { status })

/** Preserve every protocol field, including reasoning, image parts and tool calls. */
export function prepareBonsaiRequest(body: Record<string, any>): Record<string, any> {
  const result: Record<string, any> = { ...body, chat_template_kwargs: { ...body.chat_template_kwargs } }
  if (typeof body.enable_thinking === "boolean") result.chat_template_kwargs.enable_thinking = body.enable_thinking
  if (typeof body.reasoning?.enabled === "boolean") result.chat_template_kwargs.enable_thinking = body.reasoning.enabled
  if (body.reasoning?.effort !== undefined && body.reasoning_effort === undefined) result.reasoning_effort = body.reasoning.effort
  if (body.reasoning_effort === "none") result.chat_template_kwargs.enable_thinking = false
  if (body.reasoning?.max_tokens !== undefined) result.reasoning_budget = body.reasoning.max_tokens
  if (body.thinking_budget_tokens !== undefined) result.reasoning_budget = body.thinking_budget_tokens
  if (body.repetition_penalty !== undefined) result.repeat_penalty = body.repetition_penalty
  return result
}

/** llama.cpp's timing extension omits fields required by Magnitude's decoder. */
export function normalizeBonsaiCompletion(value: any, firstTokenMs: number) {
  if (value.timings) value.timings = { parser_ms: 0, sampler_ms: 0, time_to_first_token_ms: firstTokenMs, ...value.timings }
  for (const choice of value.choices ?? []) if (choice.finish_reason === null) delete choice.finish_reason
  return value
}

export class BonsaiRuntime {
  private child?: ChildProcess
  private origin?: string
  private modelId?: string
  private pending?: Promise<string>
  private idle?: ReturnType<typeof setTimeout>
  private users = 0
  private readonly nativeOrigin: string
  private readonly onExit = () => { this.child?.kill() }

  constructor(
    private readonly configuration: RuntimeConfiguration,
    engineOrigin: string,
    private readonly engineHeaders: Record<string, string>,
    private readonly logFile: string,
    private readonly send: Fetch = nativeFetch,
  ) {
    this.nativeOrigin = new URL(engineOrigin).origin
    process.once("exit", this.onExit)
  }

  async dispose() {
    process.removeListener("exit", this.onExit)
    await this.stop()
  }

  private async stop() {
    if (this.idle) clearTimeout(this.idle)
    this.idle = undefined
    const child = this.child
    this.child = undefined
    this.origin = undefined
    this.modelId = undefined
    if (child && child.exitCode === null && child.signalCode === null) {
      const exited = new Promise<void>(resolve => child.once("exit", () => resolve()))
      child.kill()
      await Promise.race([exited, pause(10_000).then(() => { child.kill("SIGKILL") })])
    }
  }

  private async releaseNativeModels() {
    const list = async () => {
      const response = await this.send(`${this.nativeOrigin}/api/v1/instances`, { headers: this.engineHeaders })
      if (!response.ok) throw new Error(`Could not inspect native model residency (${response.status})`)
      return (await response.json() as any).instances as any[]
    }
    const instances = await list()
    for (const instance of instances) {
      if (!["Ready", "Loading"].includes(instance.lifecycle._tag)) continue
      const response = await this.send(`${this.nativeOrigin}/api/v1/instances/${encodeURIComponent(instance.id)}/stop`, {
        method: "POST", headers: this.engineHeaders,
      })
      if (!response.ok) throw new Error(`Could not release native model memory (${response.status})`)
    }
    for (let attempt = 0; attempt < 120; attempt++) {
      if ((await list()).every(instance => !["Ready", "Loading", "Stopping"].includes(instance.lifecycle._tag))) return
      await pause(250)
    }
    throw new Error("Native model memory was not released within 30 seconds")
  }

  private async start(modelId: string): Promise<string> {
    if (this.origin && this.modelId === modelId && this.child?.exitCode === null) return this.origin
    await this.stop()
    await this.releaseNativeModels()
    const model = this.configuration.models[modelId]!
    if (!existsSync(model.model) || !existsSync(this.configuration.executable)) throw new Error("The configured Bonsai model or llama.cpp runtime is missing")
    const port = await new Promise<number>((resolve, reject) => {
      const server = createServer()
      server.once("error", reject)
      server.listen(0, "127.0.0.1", () => {
        const address = server.address()
        if (!address || typeof address === "string") return reject(new Error("No local runtime port"))
        server.close(error => error ? reject(error) : resolve(address.port))
      })
    })
    const args = ["--model", model.model, "--alias", modelId, "--host", "127.0.0.1", "--port", String(port),
      "--ctx-size", String(model.context), "--parallel", "1", "--n-gpu-layers", "99", "--flash-attn", "on",
      "--cache-type-k", "q8_0", "--cache-type-v", "q8_0", "--jinja", "--no-webui", "--reasoning-format", "deepseek",
      "--temp", "1.0", "--top-p", "0.95", "--top-k", "20", "--min-p", "0.05"]
    if (model.projector && existsSync(model.projector)) args.push("--mmproj", model.projector)
    const log = createWriteStream(this.logFile, { flags: "a" })
    const child = spawn(this.configuration.executable, args, { windowsHide: true, stdio: ["ignore", "pipe", "pipe"] })
    this.child = child
    child.stdout?.pipe(log, { end: false })
    child.stderr?.pipe(log, { end: false })
    let launchError: Error | undefined
    child.once("error", error => { launchError = error })
    child.once("close", () => { log.end(); if (this.child === child) { this.origin = undefined; this.modelId = undefined } })
    const origin = `http://127.0.0.1:${port}`
    try {
      for (let attempt = 0; attempt < 600; attempt++) {
        if (launchError) throw launchError
        if (this.child !== child || child.exitCode !== null || child.signalCode !== null) throw new Error(`Bonsai runtime exited; see ${this.logFile}`)
        try {
          const health = await this.send(`${origin}/health`, { signal: AbortSignal.timeout(1000) })
          if (health.ok) { this.origin = origin; this.modelId = modelId; return origin }
        } catch { /* Runtime has not bound its port yet. */ }
        await pause(250)
      }
      throw new Error(`Bonsai runtime did not become ready; see ${this.logFile}`)
    } catch (error) { await this.stop(); throw error }
  }

  private async ready(model: string) {
    if (this.pending) await this.pending
    if (this.origin && this.modelId === model) return this.origin
    this.pending = this.start(model)
    try { return await this.pending } finally { this.pending = undefined }
  }

  private released() {
    this.users--
    if (this.users === 0) {
      this.idle = setTimeout(() => { void this.stop() }, 30 * 60_000)
      this.idle.unref()
    }
  }

  readonly fetch: Fetch = async (input, init) => {
    const url = new URL(input instanceof Request ? input.url : String(input))
    if (url.origin !== this.nativeOrigin) return this.send(input, init)
    const method = init?.method ?? (input instanceof Request ? input.method : "GET")
    if (method !== "POST") return this.send(input, init)
    if (url.pathname === "/api/v1/instances" || url.pathname.endsWith("/stop")) {
      if (this.pending) await this.pending
      await this.stop()
      return this.send(input, init)
    }
    if (url.pathname !== "/v1/chat/completions") return this.send(input, init)
    const request = new Request(input, init)
    let body: Record<string, any>
    try { body = await request.clone().json() as Record<string, any> } catch { return this.send(request) }
    if (!body.model || !this.configuration.models[body.model]) {
      if (this.pending) await this.pending
      await this.stop()
      return this.send(request)
    }
    this.users++
    if (this.idle) clearTimeout(this.idle)
    try {
      request.signal.throwIfAborted()
      const origin = await this.ready(body.model)
      request.signal.throwIfAborted()
      const started = performance.now()
      const response = await this.send(`${origin}/v1/chat/completions`, {
        method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify(prepareBonsaiRequest(body)), signal: request.signal,
      })
      if (!response.body) { this.released(); return response }
      if (!response.ok) { this.released(); return response }
      if (!body.stream) {
        const value = normalizeBonsaiCompletion(await response.json(), performance.now() - started)
        this.released()
        return Response.json(value, { status: response.status })
      }
      let firstTokenMs: number | undefined
      let buffered = ""
      const frames = new TransformStream<string, string>({
        transform: (chunk, controller) => {
          buffered += chunk
          for (;;) {
            const boundary = /\r?\n\r?\n/.exec(buffered)
            if (!boundary) break
            const frame = buffered.slice(0, boundary.index)
            buffered = buffered.slice(boundary.index + boundary[0].length)
            controller.enqueue(frame.replace(/^data: ?(.+)$/m, (line, data: string) => {
              if (data === "[DONE]") return line
              try {
                const value = JSON.parse(data)
                if (firstTokenMs === undefined && value.choices?.some((choice: any) => choice.delta?.content || choice.delta?.reasoning_content || choice.delta?.tool_calls)) firstTokenMs = performance.now() - started
                return `data: ${JSON.stringify(normalizeBonsaiCompletion(value, firstTokenMs ?? performance.now() - started))}`
              } catch { return line }
            }) + "\n\n")
          }
        },
        flush: controller => { if (buffered) controller.enqueue(buffered) },
      })
      const reader = response.body.pipeThrough(new TextDecoderStream()).pipeThrough(frames).pipeThrough(new TextEncoderStream()).getReader()
      let done = false
      const release = () => { if (!done) { done = true; this.released() } }
      const stream = new ReadableStream<Uint8Array>({
        pull: async controller => {
          try { const next = await reader.read(); if (next.done) { release(); controller.close() } else controller.enqueue(next.value) }
          catch (error) { release(); controller.error(error) }
        },
        cancel: async reason => { try { await reader.cancel(reason) } finally { release() } },
      })
      const headers = new Headers(response.headers)
      headers.delete("content-length")
      headers.delete("content-encoding")
      return new Response(stream, { status: response.status, headers })
    } catch (error) {
      this.released()
      if (request.signal.aborted) throw error
      return runtimeError(error instanceof Error ? error.message : String(error))
    }
  }
}

let runtime: BonsaiRuntime | undefined
export const bonsaiFetch: Fetch = (input, init) => runtime ? runtime.fetch(input, init) : nativeFetch(input, init)

export function configureBonsaiRuntime(engineOrigin: string, headers: Record<string, string> = {}) {
  const root = join(dirname(process.execPath), "bonsai-runtime")
  const file = join(root, "config.json")
  if (!existsSync(file)) return () => Promise.resolve()
  const configuration = JSON.parse(readFileSync(file, "utf8")) as RuntimeConfiguration
  const current = new BonsaiRuntime(configuration, engineOrigin, headers, join(root, "runtime.log"))
  runtime = current
  return async () => { if (runtime === current) runtime = undefined; await current.dispose() }
}

