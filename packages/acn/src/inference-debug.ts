import { createParser } from "eventsource-parser"
import { open } from "node:fs/promises"
import type { InferenceDebugRow } from "@magnitudedev/acn-protocol"
import { makeUsageObservation } from "./serving-usage-observer"

const MAX_REQUESTS = 40
const MAX_BODY_BYTES = 1024 * 1024
const MAX_BODIES = 8
const CAPTURE_MS = 15 * 60_000
const LOG_BYTES = 32 * 1024
const isGeneration = (request: Request) => request.method === "POST" &&
  /\/(?:chat\/completions|responses|messages)$/.test(new URL(request.url).pathname)

type DebugEntry = { row: InferenceDebugRow; body: string | null }

export const makeInferenceDebug = () => {
  const entries = new Map<string, DebugEntry>()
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
    return { enabled: expiresAt !== null, expiresAt, requests: [...entries.values()].map(entry => ({ ...entry.row })).reverse() }
  }
  const body = (id: string) => { enabled(); return entries.get(id)?.body ?? null }
  const begin = (request: Request) => {
    if (!enabled() || !isGeneration(request)) return undefined
    // Never record authorization headers or query strings. Only the explicitly
    // enabled, locally admitted generation requests are captured.
    const row: InferenceDebugRow = {
      id: crypto.randomUUID(), path: new URL(request.url).pathname, startedAt: Date.now(),
      phase: "waiting", model: null, engineRequestId: null, outputEvents: 0, status: null, elapsedMs: null, firstTokenMs: null,
      inputTokens: null, outputTokens: null, generationMs: null, progress: null, bodyState: "pending",
    }
    const entry: DebugEntry = { row, body: null }
    const started = performance.now()
    entries.set(row.id, entry)
    if (entries.size > MAX_REQUESTS) entries.delete(entries.keys().next().value!)
    let finished = false
    const finish = (phase: "complete" | "error" | "cancelled") => {
      if (finished) return
      finished = true
      row.phase = phase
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
    void capture()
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
        row.inputTokens = p.input
        row.outputTokens = p.output
        try {
          const value = JSON.parse(text)
          if (typeof value.model === "string") row.model = value.model.slice(0, 512)
          if (!row.engineRequestId && typeof value.id === "string") row.engineRequestId = value.id.slice(0, 512)
          if (value.error || value.type === "error" || value.type === "response.failed") streamError = true
          if (value.progress !== undefined && JSON.stringify(value.progress).length <= 4096) row.progress = value.progress
        } catch { /* Includes the SSE done sentinel. */ }
      }
      const parser = createParser({ maxBufferSize: limit, onEvent: event => inspect(event.data) })
      const reader = response.body.getReader()
      const end = (phase: "complete" | "error" | "cancelled") => {
        const result = observation.finish()
        if (result._tag === "Some") {
          row.inputTokens = result.value.input
          row.outputTokens = result.value.output
          row.firstTokenMs = result.value.firstTokenMs
          row.generationMs = result.value.generationMs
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
            if (parsing && enabled() && entries.has(row.id)) {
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
