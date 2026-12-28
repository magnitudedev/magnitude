import { editTool } from "./edit"
import { readTool } from "./read"
import { globTool, grepTool } from "./search"
import { shellTool } from "./shell"
import { skillTool } from "./skill"
import type { ShellInfo, Tool } from "./tool"
import { toolDefinition } from "./tool"
import { writeTool } from "./write"

export * from "./tool"
export { machineShell } from "./shell-select"

/** Every tool the agent can run, in the order the model is told about them. */
export const toolkit: ReadonlyArray<Tool> = [readTool, writeTool, editTool, globTool, grepTool, shellTool, skillTool]

export const toolNamed = (name: string) => toolkit.find((tool) => tool.name === name)

/** The tools' names as a sentence, for telling the model which exist. */
export const toolNames = (tools = toolkit) => tools.map((tool) => tool.name).join(", ").replace(/, ([^,]*)$/, " and $1")

/** The tool definitions as the engine's `tools`, rendered once when a session starts. */
export const renderToolDefinitions = (shell: ShellInfo) =>
  JSON.stringify(toolkit.map((tool) => toolDefinition(tool, shell)))
