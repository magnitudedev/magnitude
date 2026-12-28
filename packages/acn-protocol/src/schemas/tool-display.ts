import { Option, Schema } from "effect"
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

const commandDetailsV1Fields = {
  workdir: optional(Schema.String),
  exitCode: optional(Schema.Int),
  signal: optional(Schema.String),
  durationMs: Schema.NonNegative,
  timedOut: Schema.Boolean,
}

export const CommandDetails = tagged("command", {
  ...commandDetailsV1Fields,
  timeoutMs: optional(Schema.NonNegative),
})
export type CommandDetails = typeof CommandDetails.Type

export const CommandDetailsV1 = Schema.transform(
  tagged("command", commandDetailsV1Fields),
  Schema.typeSchema(CommandDetails),
  {
    strict: true,
    decode: (details) => ({ ...details, timeoutMs: Option.none() }),
    encode: ({ timeoutMs: _unused, ...details }) => details,
  },
)

export const ToolDetails = Schema.Union(
  FileReadDetails,
  FileChangeDetails,
  SearchDetails,
  CommandDetails,
)
export type ToolDetails = typeof ToolDetails.Type

export const ToolDetailsV1 = Schema.Union(
  FileReadDetails,
  FileChangeDetails,
  SearchDetails,
  CommandDetailsV1,
)
