import type { CommandExecutor } from "@effect/platform/CommandExecutor"
import type { FileSystem } from "@effect/platform/FileSystem"
import type { Path } from "@effect/platform/Path"
import { Data, type Effect, Option, type Schema } from "effect"
import type { ContentBlock, StoredFile } from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { ToolDetails } from "@magnitudedev/acn-protocol/schemas/tool-display"
import { makeJsonSchema } from "@magnitudedev/utils/schema"
import type { OfferedSkill } from "../services"

/** What a tool call may use beyond its input: where it runs, where its blobs go, its result's limit, and the skills on offer. */
export interface ToolContext {
  readonly callId: ToolCallId
  readonly workingDirectory: string
  readonly homeDirectory: string
  readonly sessionDirectory: string
  readonly limitBytes: number
  readonly shell: ShellInfo
  readonly skills: ReadonlyArray<OfferedSkill>
  readonly saveImage: (image: { readonly name?: string; readonly bytes: Uint8Array }) => Effect.Effect<StoredFile, ToolFailure>
  readonly reportOutput: (tail: string) => Effect.Effect<void>
}

export interface ShellInfo {
  readonly name: string
  readonly executable: string
  readonly args: ReadonlyArray<string>
  readonly windows: boolean
}

/** A finished call: ordered `ContentBlock[]` payload, optional structured `ToolDetails`, and optional truncation preference. */
export interface ToolSuccess {
  readonly content: ReadonlyArray<ContentBlock>
  readonly details: Option.Option<ToolDetails>
  readonly keep?: "head" | "tail"
}

/** A call that could not do its work: `message` is the summary; optional `content` gives hints or partial output. */
export class ToolFailure extends Data.TaggedError("ToolFailure")<{
  readonly message: string
  readonly content?: ReadonlyArray<ContentBlock>
  readonly details?: ToolDetails
}> {}

export const textBlock = (
  text: string,
  extra: { readonly saved?: StoredFile; readonly truncated?: boolean } = {},
): ContentBlock => ({
  _tag: "text",
  text,
  saved: Option.fromNullable(extra.saved),
  truncated: extra.truncated ? Option.some(true) : Option.none(),
})

export const fileBlock = (file: StoredFile): ContentBlock => ({
  _tag: "file",
  file,
})

export const failure = (
  message: string,
  extra: { readonly content?: ReadonlyArray<ContentBlock>; readonly details?: ToolDetails } = {},
) =>
  new ToolFailure({
    message,
    content: extra.content !== undefined && extra.content.length > 0 ? extra.content : undefined,
    details: extra.details,
  })

export type ToolRequirements = FileSystem | Path | CommandExecutor

export interface Tool<Input = any> {
  readonly readOnly: boolean
  readonly name: string
  readonly description: (shell: ShellInfo) => string
  readonly input: Schema.Schema<Input, any>
  readonly execute: (input: Input, context: ToolContext) => Effect.Effect<ToolSuccess, ToolFailure, ToolRequirements>
}

export const defineTool = <Input>(tool: Tool<Input>): Tool<Input> => tool

export const success = (
  content: ReadonlyArray<ContentBlock>,
  details?: ToolDetails,
  extra: { readonly keep?: "head" | "tail" } = {},
): ToolSuccess => ({
  content,
  details: Option.fromNullable(details),
  keep: extra.keep,
})

/** A tool's definition as the engine's `tools` entry, with machine-specific text filled in. */
export const toolDefinition = (tool: Tool, shell: ShellInfo) => {
  const { $schema: _, ...parameters } = makeJsonSchema(tool.input) as Record<string, unknown>
  return { type: "function" as const, function: { name: tool.name, description: tool.description(shell), parameters } }
}
