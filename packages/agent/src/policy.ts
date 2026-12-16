import type { ResponseFailure } from "@magnitudedev/acn-protocol/schemas/model-call"

/** Consecutive failed model calls after which a turn ends failed. */
export const MAX_CONSECUTIVE_FAILURES = 5

/** The wait before the next attempt after `failures` consecutive failed model calls. */
export const retryDelayMs = (failures: number) => Math.min(30_000, 1_000 * 2 ** Math.max(0, failures - 1))

/** The engine's failure for a prompt longer than the loaded context, which compaction answers. */
export const exceedsContext = (failure: ResponseFailure) =>
  failure._tag === "inference" && failure.code === "context_length_exceeded"

/** Whether another attempt could pass: the service unreachable or restarting, a broken stream, a transient engine error, or a prompt compaction can shorten. */
export const retryable = (failure: ResponseFailure) => {
  switch (failure._tag) {
    case "unreachable":
    case "protocol":
      return true
    case "inference":
      return failure.retryable || exceedsContext(failure)
    case "rejected":
    case "storage":
      return false
  }
}

/** The share of the model's context after which the conversation is compacted before the next step. */
export const COMPACTION_RATIO = 0.85

/** The newest part of the conversation kept word for word after compaction, in estimated tokens: 12k, or a seventh of a small context so the summary and tail stay well under the soft limit. */
export const compactionTailTokens = (contextLength: number | undefined) => Math.min(12_000, Math.floor((contextLength ?? Number.POSITIVE_INFINITY) / 7))

/**
 * Characters per token for estimates of text the engine has not counted. Prose runs near four, but code,
 * tables, numbers and unusual words run nearer three; erring low compacts a little early instead of
 * sending a prompt the context cannot hold.
 */
export const CHARS_PER_TOKEN = 3

/** A rough token count of a number of characters, for decisions that only need its size. */
export const tokensOfChars = (chars: number) => Math.ceil(chars / CHARS_PER_TOKEN)

/** A rough token count of text, for decisions that only need its size. */
export const estimateTokens = (text: string) => tokensOfChars(text.length)

/** Room kept free in the context for the summary request, its instruction and the summary written back: a quarter of the context, at most 16k tokens. */
export const summaryReserveTokens = (contextLength: number) => Math.min(16_384, Math.floor(contextLength / 4))

/** The byte limit of one tool result: about an eighth of the context, at most 50 KB, at least 8 KB. */
export const outputLimitBytes = (contextLength: number | undefined) =>
  Math.max(8 * 1024, Math.min(50 * 1024, Math.floor(((contextLength ?? 32_768) * CHARS_PER_TOKEN) / 8)))

/** Room beyond a result's limit for the bracketed lines a tool adds around its cut output (header, status, cut marker). */
export const HARNESS_LINES_BYTES = 2048

/** The smallest result a call gets once its step has used its room, enough to say the output was cut. */
export const MIN_RESULT_BYTES = 1024

/**
 * The estimated tokens of conversation a summary request carries, after the system prompt, tools and reserve.
 * It is the whole conversation whenever that fits, so the request extends the prompt the engine has cached
 * and only the instruction is new to read.
 */
export const summaryBudgetTokens = (contextLength: number, prefixTokens: number) =>
  Math.max(0, contextLength - prefixTokens - summaryReserveTokens(contextLength))

/**
 * The bytes a step's tool results may add together: what still fits in the context after the prompt and the
 * summary's reserve, so the conversation always fits whole for its summary however many calls a step makes.
 */
export const stepResultBudgetBytes = (contextLength: number | undefined, promptTokens: number) =>
  contextLength === undefined
    ? Number.POSITIVE_INFINITY
    : Math.max(0, (contextLength - promptTokens - summaryReserveTokens(contextLength)) * CHARS_PER_TOKEN)

/** The most lines a tool result keeps, whatever its bytes. */
export const OUTPUT_LINE_LIMIT = 2000

/** The default and longest time a shell command may run in the foreground. */
export const SHELL_DEFAULT_TIMEOUT_MS = 120_000
export const SHELL_MAX_TIMEOUT_MS = 600_000
