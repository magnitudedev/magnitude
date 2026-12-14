import { describe, expect, it } from "vitest"
import { Command, type CommandUnknownOpts } from "@commander-js/extra-typings"
import { completionShells, generateCompletion, registerCompletionCommand } from "./completion"

const createProgram = (): Command => {
  const program = new Command().name("magnitude").option("-v, --version", "Print the Magnitude version")
  program.command("status").description("Show status").option("--json", "Print JSON")
  const models = program.command("models").description("Manage models")
  models.command("list").description("List models").option("--family <family>", "Filter by family")
  models.command("show").description("Show a model").argument("<model>").option("--json", "Print JSON")
  registerCompletionCommand(program)
  return program
}

const commandTree = (command: CommandUnknownOpts): readonly CommandUnknownOpts[] =>
  [command, ...command.commands.flatMap(commandTree)]

describe("shell completion generation", () => {
  it.each(completionShells)("describes every command and long flag for %s", (shell) => {
    const program = createProgram()
    const script = generateCompletion(program, shell)
    expect(script).toContain("magnitude")
    for (const command of commandTree(program)) {
      expect(script).toContain(command.name())
      for (const option of command.options) {
        if (option.long !== undefined) {
          expect(script).toContain(shell === "fish" ? `-l ${option.long.slice(2)}` : option.long)
        }
      }
    }
  })

  it.each(completionShells)("is deterministic for %s", (shell) => {
    expect(generateCompletion(createProgram(), shell)).toBe(generateCompletion(createProgram(), shell))
  })

  it("rejects an unknown shell", () => {
    expect(() => generateCompletion(createProgram(), "powershell")).toThrow(
      'Unsupported shell "powershell". Available shells: bash, zsh, fish.',
    )
  })

  it("registers the completion command", () => {
    expect(createProgram().commands.map((command) => command.name())).toContain("completion")
  })
})
