/** Local, opt-in inference diagnostics. Request contents are separate from the polled list. */
export type DebugPhase = "waiting" | "receiving" | "generating" | "complete" | "error" | "cancelled"
export interface InferenceDebugRow {
  readonly id: string
  readonly path: string
  readonly startedAt: number
  phase: DebugPhase
  model: string | null
  engineRequestId: string | null
  outputEvents: number
  status: number | null
  elapsedMs: number | null
  firstTokenMs: number | null
  inputTokens: number | null
  outputTokens: number | null
  generationMs: number | null
  cachedTokens?: number | null
  promptTokensPerSecond?: number | null
  generationTokensPerSecond?: number | null
  progress: unknown
  bodyState: "pending" | "available" | "truncated" | "unavailable"
}
export interface InferenceDebugSnapshot {
  readonly enabled: boolean
  readonly expiresAt: number | null
  readonly requests: readonly InferenceDebugRow[]
  /** Transient HTTP activity; no request bodies or history are retained without capture. */
  readonly activeRequests: readonly InferenceDebugRow[]
  readonly serviceActive: number | null
  readonly engineLog: string | null
}
