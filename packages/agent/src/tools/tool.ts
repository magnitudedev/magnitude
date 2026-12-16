import type { CommandExecutor } from "@effect/platform/CommandExecutor"
import type { FileSystem } from "@effect/platform/FileSystem"
import type { Path } from "@effect/platform/Path"
import { Data, type Effect, Option, type Schema } from "effect"
import type { OfferedSkill, SavedImage, ToolOutputCut } from "@magnitudedev/acn-protocol/schemas/agent-event"
import type { ToolCallId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { ToolDisplay } from "@magnitudedev/acn-protocol/schemas/tool-display"
import { makeJsonSchema } from "@magnitudedev/utils/schema"

/** What a tool call may use beyond its input: where it runs, where its saved output goes, its result's limit, and the skills on offer. */
export interface ToolContext {
  readonly callId: ToolCallId
  readonly homeDirectory: string
  readonly sessionDirectory: string
  readonly limitBytes: number
  readonly shell: ShellInfo
  readonly skills: ReadonlyArray<OfferedSkill>
  readonly saveImage: (image: { readonly name: string; readonly bytes: Uint8Array }) => Effect.Effect<SavedImage, ToolFailure>
  readonly reportOutput: (tail: string) => Effect.Effect<void>
}

export interface ShellInfo {
  readonly name: string
  readonly executable: string
  readonly args: ReadonlyArray<string>
  readonly windows: boolean
}

/** A finished call: the text the model gets, any images, what the user sees, and where a cut output was saved. */
export interface ToolSuccess {
  readonly modelText: string
  readonly images: ReadonlyArray<SavedImage>
  readonly display: ToolDisplay
  readonly cut: Option.Option<ToolOutputCut>
}

/** A call that could not do its work: `modelText` tells the model what failed and what to try. */
export class ToolFailure extends Data.TaggedError("ToolFailure")<{
  readonly message: string
  readonly modelText: string
}> {}

export const failure = (message: string, hint?: string) =>
  new ToolFailure({ message, modelText: hint === undefined ? message : `${message} ${hint}` })

export type ToolRequirements = FileSystem | Path | CommandExecutor

export interface Tool<Input = any> {
  readonly name: string
  readonly description: (shell: ShellInfo) => string
  readonly input: Schema.Schema<Input, any>
  readonly execute: (input: Input, context: ToolContext) => Effect.Effect<ToolSuccess, ToolFailure, ToolRequirements>
}

export const defineTool = <Input>(tool: Tool<Input>): Tool<Input> => tool

export const success = (modelText: string, display: ToolDisplay, extra: { readonly images?: ReadonlyArray<SavedImage>; readonly cut?: ToolOutputCut } = {}): ToolSuccess => ({
  modelText,
  images: extra.images ?? [],
  display,
  cut: Option.fromNullable(extra.cut),
})

/** A tool's definition as the engine's `tools` entry, with machine-specific text filled in. */
export const toolDefinition = (tool: Tool, shell: ShellInfo) => {
  const { $schema: _, ...parameters } = makeJsonSchema(tool.input) as Record<string, unknown>
  return { type: "function" as const, function: { name: tool.name, description: tool.description(shell), parameters } }
}
