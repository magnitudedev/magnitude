import { createParser } from "eventsource-parser"
import { open } from "node:fs/promises"
import { applyEdits, modify } from "jsonc-parser"
import type { InferenceDebugRow } from "@magnitudedev/acn-protocol"
import { makeUsageObservation } from "./serving-usage-observer"

const MAX_REQUESTS = 40
const MAX_BODY_BYTES = 1024 * 1024
const MAX_BODIES = 8
const CAPTURE_MS = 15 * 60_000
const LOG_BYTES = 32 * 1024
const isGeneration = (request: Request) => request.method === "POST" &&
  /\/(?:chat\/completions|responses|messages)$/.test(new URL(request.url).pathname)


/** Ask the existing native OpenAI streaming endpoint for diagnostic extensions.
 * Only the observed local streaming chat request is modified; the prompt,
 * controls and normal client-visible SSE contract are preserved. */
export async function prepareDebugTelemetry(source: Request) {
  const unchanged = { request: source, stripProgress: false, stripTimings: false }
  if (new URL(source.url).pathname !== "/inference/v1/chat/completions" ||
      source.headers.has("content-encoding") || !source.body ||
      Number(source.headers.get("content-length") ?? 0) > MAX_BODY_BYTES) return unchanged
  let reader: ReadableStreamDefaultReader<Uint8Array> | undefined
  try {
    reader = source.clone().body!.getReader()
    const decoder = new TextDecoder("utf-8", { fatal: true })
    let text = "", bytes = 0
    for (;;) {
      const next = await reader.read()
      if (next.done) break
      bytes += next.value.byteLength
      if (bytes > MAX_BODY_BYTES) return unchanged
      text += decoder.decode(next.value, { stream: true })
    }
    text += decoder.decode()
    const value = JSON.parse(text)
    if (!value || value.stream !== true) return unchanged
    const stripProgress = source.headers.get("Magnitude-Include-Progress")?.toLowerCase() !== "true" &&
      source.headers.get("Magnitude-Include-Admitted-Progress")?.toLowerCase() !== "true"
    const stripTimings = value.timings_per_token !== true
    if (!stripProgress && !stripTimings) return unchanged
    const headers = new Headers(source.headers)
    // The public progress header commits SSE before binding/admission and
    // converts their HTTP errors into 200 streams. Preserve that behaviour only
    // for clients that explicitly requested it; diagnostics use admitted progress.
    if (stripProgress) headers.set("Magnitude-Include-Admitted-Progress", "true")
    let body = text
    if (stripTimings) body = applyEdits(body, modify(body, ["timings_per_token"], true, {}))
    for (const key of ["content-length", "content-md5", "digest", "content-digest", "repr-digest"]) headers.delete(key)
    const request = new Request(source.url, { method: source.method, headers, body, signal: source.signal })
    // The clone is bounded, and the replacement has its own identical prompt.
    return { request, stripProgress, stripTimings }
  } catch { return unchanged }
  finally {
    if (reader) { void reader.cancel().catch(() => {}); reader.releaseLock() }
  }
}

/** Filter only the progress frames and intermediate timings injected above.
 * Terminal usage/timing and client-requested native extensions stay intact.
 * Native SSE uses one JSON data line per event; keep original other frames. */
export function stripDebugTelemetry(response: Response, options: { stripProgress: boolean; stripTimings: boolean }) {
  if ((!options.stripProgress && !options.stripTimings) || !response.body ||
      response.headers.has("content-encoding") ||
      !response.headers.get("content-type")?.includes("text/event-stream")) return response
  const decoder = new TextDecoder()
  const encoder = new TextEncoder()
  let pending = ""
  const filter = (event: string, separator: string) => {
    const lines = event.split(/\r?\n/)
    const dataLines = lines.filter(line => line.startsWith("data:"))
    if (dataLines.length !== 1) return event + separator
    const line = dataLines[0]!
    const index = lines.indexOf(line)
    const payload = line.slice(5).trimStart()
    try {
      const v = JSON.parse(payload)
      if (options.stripProgress && v.progress && Array.isArray(v.choices) && v.choices.length === 0 && !v.usage) return ""
      if (options.stripTimings && v.timings && !v.usage && Array.isArray(v.choices) && v.choices.length > 0 &&
          !v.choices.some((choice: { delta?: { role?: string }; finish_reason?: unknown }) => choice.delta?.role || choice.finish_reason != null)) {
        lines[index] = "data: " + applyEdits(payload, modify(payload, ["timings"], undefined, {}))
        return lines.join(event.includes("\r\n") ? "\r\n" : "\n") + separator
      }
    } catch { /* Non-JSON sentinel or an engine error: preserve. */ }
    return event + separator
  }
  const process = (controller: TransformStreamDefaultController<Uint8Array>, final = false) => {
    for (;;) {
      const delimiter = /\r?\n\r?\n/.exec(pending)
      if (!delimiter) break
      const out = filter(pending.slice(0, delimiter.index), delimiter[0])
      pending = pending.slice(delimiter.index + delimiter[0].length)
      if (out) controller.enqueue(encoder.encode(out))
    }
    // The engine emits bounded chunks. Preserve incomplete/unknown data, never
    // retain an unbounded event in the diagnostics path.
    if (pending.length > MAX_BODY_BYTES || final && pending) {
      controller.enqueue(encoder.encode(pending))
      pending = ""
    }
  }
  const stream = response.body.pipeThrough(new TransformStream<Uint8Array, Uint8Array>({
    transform(chunk, controller) { pending += decoder.decode(chunk, { stream: true }); process(controller) },
    flush(controller) { pending += decoder.decode(); process(controller, true) },
  }))
  const headers = new Headers(response.headers)
  for (const key of ["content-length", "content-md5", "digest", "content-digest", "repr-digest"]) headers.delete(key)
  return new Response(stream, { status: response.status, statusText: response.statusText, headers })
}

type DebugEntry = { row: InferenceDebugRow; body: string | null }

export const makeInferenceDebug = () => {
  const entries = new Map<string, DebugEntry>()
  // Only in-flight metadata is kept independently of opt-in request history.
  const active = new Map<string, InferenceDebugRow>()
  let expiresAt: number | null = null
  let expiry: ReturnType<typeof setTimeout> | undefined
  const stop = () => {
    expiresAt = null
    if (expiry !== undefined) clearTimeout(expiry)
    expiry = undefined
    for (const entry of entries.values()) entry.body = null
    entries.clear()
  }
  const enabled = () => {
    if (expiresAt !== null && expiresAt <= Date.now()) stop()
    return expiresAt !== null
  }
  const start = () => {
    stop()
    expiresAt = Date.now() + CAPTURE_MS
    expiry = setTimeout(stop, CAPTURE_MS)
    expiry.unref?.()
  }
  const clear = () => { for (const entry of entries.values()) entry.body = null; entries.clear() }
  const snapshot = () => {
    enabled()
    return { enabled: expiresAt !== null, expiresAt, requests: [...entries.values()].map(entry => ({ ...entry.row })).reverse(), activeRequests: [...active.values()].map(row => ({ ...row })).reverse() }
  }
  const body = (id: string) => { enabled(); return entries.get(id)?.body ?? null }
  const begin = (request: Request) => {
    if (!isGeneration(request)) return undefined
    const capturing = enabled()
    // Never record authorization headers or query strings. Only the explicitly
    // enabled, locally admitted generation requests are captured.
    const row: InferenceDebugRow = {
      id: crypto.randomUUID(), path: new URL(request.url).pathname, startedAt: Date.now(),
      phase: "waiting", model: null, engineRequestId: null, outputEvents: 0, status: null, elapsedMs: null, firstTokenMs: null,
      inputTokens: null, outputTokens: null, generationMs: null, progress: null, bodyState: capturing ? "pending" : "unavailable",
    }
    const entry: DebugEntry = { row, body: null }
    const started = performance.now()
    active.set(row.id, row)
    if (capturing) {
      entries.set(row.id, entry)
      if (entries.size > MAX_REQUESTS) entries.delete(entries.keys().next().value!)
    }
    let finished = false
    const finish = (phase: "complete" | "error" | "cancelled") => {
      if (finished) return
      finished = true
      row.phase = phase
      active.delete(row.id)
      row.elapsedMs = Math.round(performance.now() - started)
    }
    // Capture as a bounded side observation; no awaiting or consuming the
    // original request. A large/encoded body remains eligible for inference.
    const capture = async () => {
      if (request.headers.has("content-encoding") || !request.body ||
          Number(request.headers.get("content-length") || 0) > MAX_BODY_BYTES) {
        row.bodyState = "unavailable"
        return
      }
      let reader: ReadableStreamDefaultReader<Uint8Array> | undefined
      try {
        reader = request.clone().body!.getReader()
        const decoder = new TextDecoder()
        let bytes = 0, text = "", truncated = false
        while (entries.has(row.id)) {
          const chunk = await reader.read()
          if (chunk.done) break
          const part = chunk.value.subarray(0, MAX_BODY_BYTES - bytes)
          bytes += part.byteLength
          text += decoder.decode(part, { stream: true })
          if (part.byteLength < chunk.value.byteLength || bytes === MAX_BODY_BYTES) {
            truncated = true
            break
          }
        }
        if (!enabled() || !entries.has(row.id)) return
        text += decoder.decode()
        row.bodyState = truncated ? "truncated" : "available"
        entry.body = text
        try {
          const value = JSON.parse(text)
          if (typeof value.model === "string") row.model = value.model.slice(0, 512)
        } catch { /* The captured prefix is labelled truncated. */ }
        const withBodies = [...entries.values()].filter(value => value.body !== null)
        for (const evicted of withBodies.slice(0, Math.max(0, withBodies.length - MAX_BODIES))) {
          evicted.body = null
          evicted.row.bodyState = "unavailable"
        }
      } catch { row.bodyState = "unavailable" }
      finally {
        // Cancellation of one tee branch need not wait for the other branch.
        if (reader) { void reader.cancel().catch(() => {}); reader.releaseLock() }
      }
    }
    if (capturing) void capture()
    const observe = (response: Response): Response => {
      row.status = response.status
      row.engineRequestId = response.headers.get("request-id")?.slice(0, 512) ?? response.headers.get("x-request-id")?.slice(0, 512) ?? null
      if (!response.body) { finish(response.ok ? "complete" : "error"); return response }
      const streaming = response.headers.get("content-type")?.includes("text/event-stream") === true
      const observation = makeUsageObservation({ streaming, startedAt: started })
      const decoder = new TextDecoder()
      const limit = 1024 * 1024
      let buffer = ""
      let streamError = false
      let parsing = !response.headers.has("content-encoding")
      const inspect = (text: string) => {
        observation.pushJson(text)
        const p = observation.progress()
        if (p.firstOutputMs !== null) { row.phase = "generating"; row.firstTokenMs = p.firstOutputMs }
        row.outputEvents = p.outputEvents
        row.inputTokens = p.input ?? row.inputTokens
        row.cachedTokens = p.cached ?? row.cachedTokens
        row.outputTokens = p.output ?? row.outputTokens
        try {
          const value = JSON.parse(text)
          if (typeof value.model === "string") row.model = value.model.slice(0, 512)
          if (!row.engineRequestId && typeof value.id === "string") row.engineRequestId = value.id.slice(0, 512)
          if (value.error || value.type === "error" || value.type === "response.failed") streamError = true
          if (value.progress !== undefined && JSON.stringify(value.progress).length <= 4096) {
            row.progress = value.progress
            // The native engine starts generating before parser output is
            // necessarily visible to the client (e.g. buffered reasoning).
            if (value.progress?.phase === "generating") row.phase = "generating"
            if (value.progress?.phase === "prefill") {
              if (Number.isSafeInteger(value.progress.total_tokens)) row.inputTokens = value.progress.total_tokens
              if (Number.isSafeInteger(value.progress.cached_tokens)) row.cachedTokens = value.progress.cached_tokens
            }
          }
          // Native TimingSnapshots contain cumulative engine counters, not SSE
          // event counts. These are also emitted before terminal usage when
          // the streaming client asks for timings_per_token.
          const t = value.timings
          if (t && typeof t === "object") {
            const valid = (n: unknown): n is number => typeof n === "number" && Number.isFinite(n) && n >= 0
            if (valid(t.cache_n) && valid(t.prompt_n)) {
              row.cachedTokens = t.cache_n
              row.inputTokens = t.cache_n + t.prompt_n
            }
            if (valid(t.predicted_n)) row.outputTokens = t.predicted_n
            if (valid(t.prompt_per_second) && t.prompt_per_second > 0) row.promptTokensPerSecond = t.prompt_per_second
            if (valid(t.predicted_per_second) && t.predicted_per_second > 0) row.generationTokensPerSecond = t.predicted_per_second
            if (valid(t.predicted_ms) && t.predicted_ms > 0) row.generationMs = t.predicted_ms
            if (valid(t.time_to_first_token_ms) && t.time_to_first_token_ms > 0) row.firstTokenMs = t.time_to_first_token_ms
          }
        } catch { /* Includes the SSE done sentinel. */ }
      }
      const parser = createParser({ maxBufferSize: limit, onEvent: event => inspect(event.data) })
      const reader = response.body.getReader()
      const end = (phase: "complete" | "error" | "cancelled") => {
        const result = observation.finish()
        if (result._tag === "Some") {
          row.inputTokens = result.value.input ?? row.inputTokens
          row.cachedTokens = result.value.cached ?? row.cachedTokens
          row.outputTokens = result.value.output ?? row.outputTokens
          row.firstTokenMs = result.value.firstTokenMs ?? row.firstTokenMs
          row.generationMs = result.value.generationMs ?? row.generationMs
        }
        finish(phase)
      }
      const stream = new ReadableStream<Uint8Array>({
        async pull(controller) {
          try {
            const next = await reader.read()
            if (next.done) {
              if (parsing) {
                try { if (streaming) parser.feed(decoder.decode()); else inspect(buffer + decoder.decode()) }
                catch { /* Debug parsing must not fail inference. */ }
              }
              end(response.ok && !streamError ? "complete" : "error")
              controller.close()
              reader.releaseLock()
              return
            }
            if (!finished && row.phase === "waiting") row.phase = "receiving"
            if (parsing && !finished) {
              try {
                const text = decoder.decode(next.value, { stream: true })
                if (streaming) parser.feed(text)
                else if (buffer.length + text.length <= limit) buffer += text
                else { parsing = false; buffer = "" }
              } catch { parsing = false; buffer = "" }
            }
            controller.enqueue(next.value)
          } catch (error) {
            end("error")
            controller.error(error)
            reader.releaseLock()
          }
        },
        async cancel(reason) {
          end("cancelled")
          try { await reader.cancel(reason) } finally { reader.releaseLock() }
        },
      })
      return new Response(stream, { status: response.status, statusText: response.statusText, headers: response.headers })
    }
    return { observe, finish }
  }
  return { start, stop, clear, snapshot, body, begin }
}
export type InferenceDebug = ReturnType<typeof makeInferenceDebug>

/** Read only a bounded tail of the existing engine log; no new log file. */
export const readInferenceLogTail = async (path: string) => {
  try {
    const file = await open(path, "r")
    try {
      const size = (await file.stat()).size
      const buffer = new Uint8Array(Math.min(size, LOG_BYTES))
      const { bytesRead } = await file.read(buffer, 0, buffer.byteLength, size - buffer.byteLength)
      const text = new TextDecoder().decode(buffer.subarray(0, bytesRead))
      return size > LOG_BYTES ? text.slice(text.indexOf("\n") + 1) : text
    } finally { await file.close() }
  } catch { return null }
}
