import { execFileSync } from "node:child_process"
import { describe, expect, it } from "vitest"
import { Argument, Command, Option, type CommandUnknownOpts } from "@commander-js/extra-typings"
import { createProgram } from "../program"
import { completionShells, generateCompletion, registerCompletionCommand } from "./completion"

const visibleCommandTree = (command: CommandUnknownOpts): readonly CommandUnknownOpts[] => {
  const help = command.createHelp()
  return [command, ...help.visibleCommands(command).flatMap(visibleCommandTree)]
}

const createFixtureProgram = (): Command => {
  const program = new Command().name("magnitude").option("-v, --version", "Print the Magnitude version")
  program.command("status").description("Show status: summary").option("--json", "Print JSON")
  program.command("report")
    .description("Emit a report")
    .addArgument(new Argument("<kind>", "Report kind").choices(["short", "full"]))
    .addOption(new Option("-f, --format <format>", "Output format: json or text").choices(["json", "text"]))
  registerCompletionCommand(program)
  return program
}

const hasShell = (shell: string): boolean => {
  try {
    execFileSync(shell, ["-c", "exit 0"], { stdio: "ignore" })
    return true
  } catch {
    return false
  }
}

describe("shell completion generation", () => {
  it.each(completionShells)("covers every visible command and long flag of the real CLI for %s", (shell) => {
    const program = createProgram()
    const script = generateCompletion(program, shell)
    expect(script).toContain("magnitude")
    for (const command of visibleCommandTree(program)) {
      const help = command.createHelp()
      expect(script).toContain(command.name())
      for (const option of help.visibleOptions(command)) {
        if (option.long !== undefined) {
          expect(script).toContain(shell === "fish" ? `-l ${option.long.slice(2)}` : option.long)
        }
      }
    }
  })

  it.each(completionShells)("excludes hidden CLI commands for %s", (shell) => {
    const script = generateCompletion(createProgram(), shell)
    for (const hidden of [
      "_verify-windows-installation",
      "native-runtime-check",
      "_convert-server",
      "_install-application-update",
    ]) {
      expect(script).not.toContain(hidden)
    }
  })

  it.each(completionShells)("completes completion <shell> choices and Commander argChoices for %s", (shell) => {
    const realScript = generateCompletion(createProgram(), shell)
    for (const targetShell of completionShells) {
      expect(realScript).toContain(targetShell)
    }

    const fixtureScript = generateCompletion(createFixtureProgram(), shell)
    for (const choice of ["short", "full", "json", "text"]) {
      expect(fixtureScript).toContain(choice)
    }
  })

  it.each(completionShells)("is deterministic for %s", (shell) => {
    expect(generateCompletion(createProgram(), shell)).toBe(generateCompletion(createProgram(), shell))
  })

  it("supports eval/source and _describe with escaped colons in zsh", () => {
    const script = generateCompletion(createProgram(), "zsh")
    expect(script).toContain('if [ "$funcstack[1]" = "_magnitude" ]; then')
    expect(script).toContain('_magnitude "$@"')
    expect(script).toContain("compdef _magnitude magnitude")
    expect(script).toContain("_describe")
    expect(script).toContain("\\:")
  })

  it("disables default file completion with -f in fish", () => {
    const script = generateCompletion(createProgram(), "fish")
    const completeLines = script.split("\n").filter((line) => line.startsWith("complete "))
    expect(completeLines.length).toBeGreaterThan(0)
    for (const line of completeLines) {
      expect(line).toMatch(/^complete -c magnitude -f /)
    }
  })

  it("generates a native PowerShell argument completer", () => {
    const script = generateCompletion(createProgram(), "powershell")
    expect(script).toContain("Register-ArgumentCompleter -Native -CommandName magnitude -ScriptBlock")
    expect(script).toContain("[System.Management.Automation.CompletionResult]::new(")
  })

  it("rejects an unknown shell", () => {
    expect(() => generateCompletion(createProgram(), "tcsh")).toThrow(
      'Unsupported shell "tcsh". Available shells: bash, zsh, fish, powershell.',
    )
  })

  it("registers the completion command on the real CLI", () => {
    const completion = createProgram().commands.find((command) => command.name() === "completion")
    expect(completion).toBeDefined()
    expect(completion?.registeredArguments[0]?.argChoices).toEqual([...completionShells])
  })

  it.runIf(hasShell("bash"))("produces valid bash syntax", () => {
    for (const program of [createProgram(), createFixtureProgram()]) {
      execFileSync("bash", ["-n"], { input: generateCompletion(program, "bash"), stdio: ["pipe", "pipe", "pipe"] })
    }
  })

  it.runIf(hasShell("zsh"))("produces valid zsh syntax", () => {
    for (const program of [createProgram(), createFixtureProgram()]) {
      execFileSync("zsh", ["-n"], { input: generateCompletion(program, "zsh"), stdio: ["pipe", "pipe", "pipe"] })
    }
  })
})
