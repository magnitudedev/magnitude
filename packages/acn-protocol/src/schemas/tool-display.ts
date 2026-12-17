import { Schema } from "effect"
import { optional, tagged } from "./codec"

// Optional typed execution details recorded alongside tool output ContentBlock[]s,
// discriminated by world-level operation rather than tool name.

const count = Schema.NonNegativeInt

export const FileChange = Schema.Struct({
  path: Schema.String,
  type: Schema.Literal("create", "edit", "delete"),
  lines: optional(count),
  replacements: optional(count),
  startLine: optional(count),
  before: optional(Schema.String),
  after: optional(Schema.String),
})
export type FileChange = typeof FileChange.Type

export const FileReadDetails = tagged("file_read", {
  path: Schema.String,
  kind: Schema.Literal("file", "directory", "image", "document"),
  startLine: optional(count),
  endLine: optional(count),
  totalLines: optional(count),
})
export type FileReadDetails = typeof FileReadDetails.Type

export const FileChangeDetails = tagged("file_change", {
  changes: Schema.NonEmptyArray(FileChange),
})
export type FileChangeDetails = typeof FileChangeDetails.Type

export const SearchDetails = tagged("search", {
  path: optional(Schema.String),
  matches: count,
  files: optional(count),
  truncated: Schema.Boolean,
})
export type SearchDetails = typeof SearchDetails.Type

export const CommandDetails = tagged("command", {
  workdir: optional(Schema.String),
  exitCode: optional(Schema.Int),
  signal: optional(Schema.String),
  durationMs: Schema.NonNegative,
  timedOut: Schema.Boolean,
})
export type CommandDetails = typeof CommandDetails.Type

export const ToolDetails = Schema.Union(
  FileReadDetails,
  FileChangeDetails,
  SearchDetails,
  CommandDetails,
)
export type ToolDetails = typeof ToolDetails.Type
