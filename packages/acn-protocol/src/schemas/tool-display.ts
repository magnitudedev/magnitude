import { Schema } from "effect"
import { optional, tagged } from "./codec"

// What a finished tool call shows the user, declared by each tool next to the text the model gets
// (spec 3.2). Presentation (labels, icons, grouping, diffs) is computed from these by clients.

const count = Schema.NonNegativeInt

export const ReadDisplay = tagged("read", {
  path: Schema.String,
  kind: Schema.Literal("file", "directory", "image"),
  startLine: count,
  endLine: count,
  totalLines: count,
})

export const WriteDisplay = tagged("write", {
  path: Schema.String,
  lines: count,
  created: Schema.Boolean,
  content: Schema.String,
})

export const EditDisplay = tagged("edit", {
  path: Schema.String,
  oldString: Schema.String,
  newString: Schema.String,
  replacements: count,
  startLine: count,
})

export const GlobDisplay = tagged("glob", {
  pattern: Schema.String,
  path: Schema.String,
  count,
  truncated: Schema.Boolean,
})

export const GrepDisplay = tagged("grep", {
  pattern: Schema.String,
  path: Schema.String,
  matches: count,
  files: count,
  truncated: Schema.Boolean,
})

/** A command run, with the tail of its output as a terminal would show it; calls recorded before the output was kept have none. */
export const ShellDisplay = tagged("shell", {
  command: Schema.String,
  workdir: Schema.String,
  exitCode: optional(Schema.Int),
  durationMs: Schema.NonNegative,
  timedOut: Schema.Boolean,
  output: optional(Schema.String),
})

/** A skill the agent started: its name and the folder holding its SKILL.md. */
export const SkillDisplay = tagged("skill", {
  name: Schema.String,
  path: Schema.String,
})

export const ToolDisplay = Schema.Union(
  SkillDisplay,
  ReadDisplay,
  WriteDisplay,
  EditDisplay,
  GlobDisplay,
  GrepDisplay,
  ShellDisplay,
)
export type ToolDisplay = typeof ToolDisplay.Type
