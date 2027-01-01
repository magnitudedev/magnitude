import { useEffect, useRef, useState } from "react"
import type { InferenceDebugSnapshot, InferenceDebugRow } from "@magnitudedev/sdk"
import { useRemoteAccess } from "../remote-access"
import { Button } from "./ui/button"
import { Input } from "./ui/input"

const headers = { "x-magnitude-debug": "1" }
const label = (value: number | null) => value === null ? "Not reported" : value.toLocaleString()
const duration = (value: number | null) => value === null ? "Not reported" : value < 1000 ? `${Math.round(value)} ms` : `${(value / 1000).toFixed(1)} s`
const progressText = (row: InferenceDebugRow) => {
  if (!row.progress || typeof row.progress !== "object") return null
  const p = row.progress as Record<string, unknown>
  if (p.phase === "prefill" && typeof p.completed_tokens === "number" && typeof p.total_tokens === "number")
    return `Prefill: ${label(p.completed_tokens)} / ${label(p.total_tokens)} tokens`
  if (p.phase === "model_loading" && typeof p.fraction === "number") return `Model loading: ${Math.round(p.fraction * 100)}%`
  return typeof p.phase === "string" ? p.phase.replaceAll("_", " ") : null
}

export type DebugModelStatus = { name: string; state: string; fraction?: number }
const rate = (value: number | null | undefined) => value != null ? value.toFixed(1) + " tok/s" : "Not reported"
const activeRow = (row: InferenceDebugRow) => !["complete", "error", "cancelled"].includes(row.phase)

export function LiveInferenceStatus({ model, requests, clock, activeRequests, serviceActive, stale }: {
  model?: DebugModelStatus | null; requests: readonly InferenceDebugRow[]; clock: number
  activeRequests?: readonly InferenceDebugRow[]; serviceActive?: number | null; stale?: boolean
}) {
  const active = activeRequests ?? requests.filter(activeRow)
  const shown = active.length ? active : requests.filter(row => !activeRow(row)).slice(0, 1)
  const totalActive = Math.max(active.length, serviceActive ?? 0)
  const loading = model?.fraction !== undefined || model?.state.startsWith("Loading")
  const prefilling = active.some(row => row.phase !== "generating" &&
    row.progress && typeof row.progress === "object" && (row.progress as Record<string, unknown>).phase === "prefill")
  const generating = active.some(row => row.phase === "generating")
  const state = stale ? "Status unavailable" : loading ? model!.state :
    generating ? "Generating" : prefilling ? "Processing prompt" :
    totalActive > 0 ? "Processing request" :
    serviceActive == null ? "Activity unknown" : model?.state === "Ready" ? "Idle" : model?.state ?? (model === null ? "No model loaded" : "Model state unavailable")

  return <section aria-label="Live model status" className="rounded-md border border-slate-200 p-3 space-y-3 dark:border-slate-750">
    <div className="flex justify-between gap-3">
      <h3 className="font-medium text-sm">Live model status</h3>
      <span className="text-xs text-slate-500">{stale ? "Last update unavailable" : totalActive ? totalActive + " active request(s)" : serviceActive == null ? "Activity unknown" : "No active request"}</span>
    </div>
    <div className="break-words text-sm">{model?.name ?? (model === null ? "No active local model" : "Model state unavailable")}</div>
    <div className="text-xs text-slate-600 dark:text-slate-300" aria-live="polite" aria-label="Current inference status">{state}{model?.fraction !== undefined ? " · " + Math.round(model.fraction * 100) + "%" : ""}</div>
    {model?.fraction !== undefined && <progress aria-label="Model loading progress" value={model.fraction} max={1} className="w-full" />}
    {!active.length && shown.length > 0 && <p className="text-xs text-slate-500">Last captured request</p>}
    {shown.map(row => {
      const p = row.progress && typeof row.progress === "object" ? row.progress as Record<string, unknown> : null
      const prefilling = p?.phase === "prefill" && activeRow(row) && row.phase !== "generating"
      const total = typeof p?.total_tokens === "number" ? p.total_tokens : 0
      const done = typeof p?.completed_tokens === "number" ? p.completed_tokens : 0
      return <div key={row.id} className="space-y-2 border-t border-slate-200 pt-2 dark:border-slate-750">
        <div className="flex justify-between gap-2 text-sm"><span className="break-all">{row.model ?? row.path}</span><span>{activeRow(row) ? (row.phase === "generating" ? "Generating" : progressText(row) ?? row.phase) : row.phase}</span></div>
        {prefilling && total > 0 && <progress aria-label="Prompt processing progress" value={Math.min(done, total)} max={total} className="w-full" />}
        <dl className="grid grid-cols-2 gap-2 text-xs sm:grid-cols-3">
          <div><dt className="text-slate-500">Prompt tokens</dt><dd>{label(row.inputTokens)}</dd></div>
          <div><dt className="text-slate-500">Cached tokens</dt><dd>{label(row.cachedTokens ?? null)}</dd></div>
          <div><dt className="text-slate-500">Generated tokens</dt><dd>{label(row.outputTokens)}</dd></div>
          <div><dt className="text-slate-500">Prompt rate</dt><dd>{rate(row.promptTokensPerSecond)}</dd></div>
          <div><dt className="text-slate-500">Generation rate</dt><dd>{rate(row.generationTokensPerSecond)}</dd></div>
          <div><dt className="text-slate-500">Elapsed</dt><dd>{duration(row.elapsedMs ?? Math.max(0, clock - row.startedAt))}</dd></div>
          <div><dt className="text-slate-500">First token</dt><dd>{duration(row.firstTokenMs)}</dd></div>
        </dl>
      </div>
    })}
    <p className="text-xs text-slate-500">Status and available live metrics update even with capture off. Request history and prompt contents require capture. Some clients report activity without an exact phase.</p>
  </section>
}

export function InferenceDebugPanel({ model }: { model?: DebugModelStatus | null } = {}) {
  const { origin, remote } = useRemoteAccess()
  const [snapshot, setSnapshot] = useState<InferenceDebugSnapshot | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [paused, setPaused] = useState(false)
  const [filter, setFilter] = useState("")
  const [selected, setSelected] = useState<string | null>(null)
  const [body, setBody] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [copied, setCopied] = useState(false)
  const [clock, setClock] = useState(Date.now())
  const logRef = useRef<HTMLPreElement>(null)
  useEffect(() => { if (!paused && logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight }, [snapshot?.engineLog, paused])
  const base = `${origin}/api/inference-debug`
  useEffect(() => {
    if (remote || paused || busy) return
    const abort = new AbortController()
    let timer: ReturnType<typeof setTimeout> | undefined
    const read = async () => {
      try {
        const result = await fetch(base, { headers, cache: "no-store", signal: abort.signal })
        if (!result.ok) throw new Error("Live diagnostics are unavailable.")
        const value = await result.json() as InferenceDebugSnapshot
        if (!abort.signal.aborted) { setSnapshot(value); setClock(Date.now()); setError(null) }
      } catch (cause) { if (!abort.signal.aborted) setError(cause instanceof Error ? cause.message : "Could not read diagnostics.") }
      finally { if (!abort.signal.aborted) timer = setTimeout(read, 1000) }
    }
    void read()
    return () => { abort.abort(); if (timer !== undefined) clearTimeout(timer) }
  }, [base, remote, paused, busy])
  useEffect(() => {
    if (!snapshot?.enabled || snapshot.expiresAt === null) return
    const timer = setTimeout(() => {
      setSnapshot(value => value === null ? null : { ...value, enabled: false, requests: [] })
      setSelected(null)
      setBody(null)
    }, Math.max(0, snapshot.expiresAt - Date.now()))
    return () => clearTimeout(timer)
  }, [snapshot?.enabled, snapshot?.expiresAt])
  const current = snapshot?.requests.find(row => row.id === selected)
  useEffect(() => {
    setBody(null)
    if (remote || !snapshot?.enabled || !current || current.bodyState === "pending" || current.bodyState === "unavailable") return
    const abort = new AbortController()
    void fetch(`${base}/body?id=${encodeURIComponent(current.id)}`, { headers, cache: "no-store", signal: abort.signal })
      .then(response => { if (!response.ok) throw new Error("Could not load request"); return response.json() })
      .then(value => { if (!abort.signal.aborted) setBody(typeof value.body === "string" ? value.body : null) })
      .catch(() => { if (!abort.signal.aborted) setBody(null) })
    return () => abort.abort()
  }, [base, remote, snapshot?.enabled, current?.id, current?.bodyState])
  const action = async (name: "start" | "stop" | "clear") => {
    setBusy(true)
    setSelected(null)
    setBody(null)
    setCopied(false)
    if (name === "stop" || name === "clear") setSnapshot(value => value === null ? null : { ...value, enabled: name === "stop" ? false : value.enabled, requests: [] })
    try {
      const result = await fetch(`${base}/${name}`, { method: "POST", headers, cache: "no-store" })
      if (!result.ok) throw new Error("Could not change capture.")
      const value = await result.json() as Omit<InferenceDebugSnapshot, "engineLog">
      setSnapshot(previous => ({ ...value, engineLog: previous?.engineLog ?? null }))
      setPaused(false)
      setError(null)
    } catch (cause) { setError(cause instanceof Error ? cause.message : "Could not change capture.") }
    finally { setBusy(false) }
  }
  if (remote) return <p className="text-sm text-slate-500">Live diagnostics are available only on the computer running Magnitude.</p>
  const rows = (snapshot?.requests ?? []).filter(row => [row.path, row.model, row.phase, row.id, row.engineRequestId].some(value => value?.toLowerCase().includes(filter.toLowerCase())))
  const copy = async () => {
    try { if (body !== null) { await navigator.clipboard.writeText(body); setCopied(true) } }
    catch { setError("Clipboard unavailable. Select and copy the request text instead.") }
  }
  return <section aria-label="Live inference debug" className="space-y-4">
    <div>
      <h2 className="text-base font-semibold">Live inference debug</h2>
      <p className="mt-1 text-xs text-slate-500">Watch local HTTP inference requests and the engine log. Capture can contain private prompts and tool data. It is kept in memory only, expires after 15 minutes, and is cleared when stopped.</p>
    </div>
    <LiveInferenceStatus model={model} requests={snapshot?.requests ?? []} activeRequests={snapshot?.activeRequests} serviceActive={snapshot?.serviceActive} stale={error !== null} clock={clock} />
    <div className="flex flex-wrap items-center gap-2">
      <Button size="sm" disabled={busy || snapshot === null} onClick={() => void action(snapshot?.enabled ? "stop" : "start")}>{snapshot?.enabled ? "Stop & clear capture" : "Start capture"}</Button>
      <Button size="sm" variant="outline" disabled={busy} onClick={() => setPaused(value => !value)}>{paused ? "Resume display" : "Pause display"}</Button>
      <Button size="sm" variant="outline" disabled={busy || !snapshot?.enabled} onClick={() => void action("clear")}>Clear requests</Button>
      <span className="text-xs text-slate-500">{snapshot?.enabled ? "Capturing" : "Capture off"}{paused ? " · Display paused" : ""}</span>
    </div>
    {error && <p role="alert" className="text-sm text-red-600">{error}</p>}
    <Input aria-label="Filter requests" placeholder="Filter by model, path, status or ID" value={filter} onChange={event => setFilter(event.target.value)} />
    <div className="max-h-56 overflow-auto rounded-md border border-slate-200 dark:border-slate-750">
      {rows.length === 0 ? <p className="p-3 text-xs text-slate-500">{snapshot?.enabled ? "Waiting for a new local inference request…" : "Enable capture to inspect incoming requests."}</p> : rows.map(row =>
        <button key={row.id} type="button" aria-pressed={selected === row.id} onClick={() => { setSelected(row.id); setCopied(false) }} className="block w-full border-b border-slate-100 p-2 text-left text-xs hover:bg-slate-100 dark:border-slate-800 dark:hover:bg-slate-800">
          <div className="flex flex-wrap justify-between gap-1"><span>{new Date(row.startedAt).toLocaleTimeString()} · {row.phase} {row.status === null ? "" : `(${row.status})`}</span><span>{duration(row.elapsedMs ?? Math.max(0, clock - row.startedAt))}</span></div>
          <div className="break-all font-mono text-slate-500">{row.model ?? row.path} · {row.id.slice(0, 8)}</div>
          {progressText(row) && <div>{progressText(row)}</div>}
        </button>)}
    </div>
    {current && <div className="space-y-2 rounded-md border border-slate-200 p-3 dark:border-slate-750">
      <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs"><span>Input: {label(current.inputTokens)}</span><span>Output: {label(current.outputTokens)}</span><span>Output events: {current.outputEvents.toLocaleString()}</span><span>First token: {duration(current.firstTokenMs)}</span><span>Generation: {duration(current.generationMs)}</span></div>
      <p className="break-all text-xs text-slate-500">Engine request ID: {current.engineRequestId ?? "Not reported"}</p>
      <div className="flex justify-between gap-2"><h3 className="text-sm font-medium">Incoming request JSON</h3><Button size="sm" variant="outline" disabled={body === null} onClick={() => void copy()}>{copied ? "Copied" : "Copy request"}</Button></div>
      <p className="text-xs text-slate-500">The HTTP body sent by the client, not the engine-rendered token prompt.{current.bodyState === "truncated" ? " Capture is limited to the first 1 MiB." : ""}</p>
      <pre className="max-h-64 overflow-auto whitespace-pre-wrap break-all rounded bg-slate-100 p-2 text-xs dark:bg-slate-900">{body ?? (current.bodyState === "pending" ? "Receiving request…" : "Request body not retained.")}</pre>
    </div>}
    <div className="space-y-2">
      <h3 className="text-sm font-medium">Engine log (latest 32 KiB)</h3>
      <p className="text-xs text-slate-500">Model loading, expert memory, prefill and errors emitted by the engine; not all entries can be attributed to an individual request.</p>
      <pre ref={logRef} className="max-h-72 overflow-auto whitespace-pre-wrap break-all rounded bg-slate-100 p-2 text-xs dark:bg-slate-900">{snapshot?.engineLog ?? "Engine log unavailable."}</pre>
    </div>
  </section>
}
