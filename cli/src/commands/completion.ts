import { Argument, type Command, type CommandUnknownOpts } from "@commander-js/extra-typings"
import { Data, Effect } from "effect"
import { runCommand } from "./output"

/** Shells `magnitude completion` generates scripts for. */
export const completionShells = ["bash", "zsh", "fish", "powershell"] as const
export type CompletionShell = (typeof completionShells)[number]

export const isCompletionShell = (value: string): value is CompletionShell =>
  (completionShells as readonly string[]).includes(value)

interface CompletionOption {
  readonly short?: string
  readonly long?: string
  readonly description?: string
  readonly takesValue: boolean
  readonly choices?: readonly string[]
}

/** One command of the tree the scripts complete, with the words that lead to it. */
interface CompletionCommand {
  readonly name: string
  readonly path: readonly string[]
  readonly description?: string
  readonly options: readonly CompletionOption[]
  readonly argumentChoices: readonly string[]
  readonly subcommands: readonly CompletionCommand[]
}

/** The visible command tree: hidden commands and flags are not offered by completions. */
const completionCommand = (command: CommandUnknownOpts, path: readonly string[]): CompletionCommand => {
  const help = command.createHelp()
  return {
    name: path[path.length - 1]!,
    path,
    description: command.description() || undefined,
    options: help.visibleOptions(command).map((option) => ({
      short: option.short,
      long: option.long,
      description: option.description || undefined,
      takesValue: option.required,
      choices: option.argChoices !== undefined && option.argChoices.length > 0 ? option.argChoices : undefined,
    })),
    argumentChoices: command.registeredArguments.flatMap((argument) => argument.argChoices ?? []),
    subcommands: help.visibleCommands(command).map((subcommand) =>
      completionCommand(subcommand, [...path, subcommand.name()])),
  }
}

const flatten = (command: CompletionCommand): readonly CompletionCommand[] =>
  [command, ...command.subcommands.flatMap(flatten)]

interface CompletionCandidate {
  readonly word: string
  readonly description?: string
}

/** The candidates offered at a command: its subcommands, finite argument choices, and flags. */
const candidatesFor = (command: CompletionCommand): readonly CompletionCandidate[] => [
  ...command.subcommands.map((subcommand) => ({
    word: subcommand.name,
    description: subcommand.description,
  })),
  ...command.argumentChoices.map((choice) => ({ word: choice })),
  ...command.options.flatMap((option) =>
    [option.short, option.long]
      .filter((word): word is string => word !== undefined)
      .map((word) => ({ word, description: option.description }))),
]

interface OptionChoiceCase {
  readonly commandPath: string
  readonly flag: string
  readonly choices: readonly string[]
}

const optionChoiceCases = (commands: readonly CompletionCommand[]): readonly OptionChoiceCase[] =>
  commands.flatMap((command) =>
    command.options.flatMap((option) =>
      option.choices === undefined
        ? []
        : [option.short, option.long]
            .filter((flag): flag is string => flag !== undefined)
            .map((flag) => ({
              commandPath: command.path.join(" "),
              flag,
              choices: option.choices!,
            }))))

interface CompletionTransition {
  readonly from: string
  readonly token: string
  readonly to: string
}

/** How a typed subcommand moves the completion from one command to its child. */
const transitions = (commands: readonly CompletionCommand[]): readonly CompletionTransition[] =>
  commands.flatMap((command) => command.subcommands.map((subcommand) => ({
    from: command.path.join(" "),
    token: subcommand.name,
    to: subcommand.path.join(" "),
  })))

const identifier = (name: string): string => name.replace(/[^A-Za-z0-9_]/g, "_")

const doubleQuoted = (value: string): string =>
  `"${value.replace(/[\\"$`]/g, (character) => `\\${character}`)}"`

const singleLine = (value: string): string => value.replace(/\r?\n/g, " ")

const zshSingleQuoted = (value: string): string => `'${value.replace(/'/g, `'\\''`)}'`

const zshDescribeItem = (word: string, description?: string): string => {
  const escapedWord = word.replace(/\\/g, "\\\\").replace(/:/g, "\\:")
  if (description === undefined) return zshSingleQuoted(escapedWord)
  const escapedDescription = singleLine(description).replace(/\\/g, "\\\\").replace(/:/g, "\\:")
  return zshSingleQuoted(`${escapedWord}:${escapedDescription}`)
}

const fishQuoted = (value: string): string =>
  `'${singleLine(value).replace(/\\/g, "\\\\").replace(/'/g, "\\'")}'`

const powershellQuoted = (value: string): string =>
  `'${singleLine(value).replace(/'/g, "''")}'`

const renderBash = (root: CompletionCommand): string => {
  const commands = flatten(root)
  const optionChoices = optionChoiceCases(commands)
  const functionName = `_${identifier(root.name)}`
  return [
    `# bash completion for ${root.name}`,
    `# Generated by \`${root.name} completion bash\`.`,
    "",
    `${functionName}() {`,
    optionChoices.length > 0 ? "  local cur prev cmd i" : "  local cur cmd i",
    '  cur="${COMP_WORDS[COMP_CWORD]}"',
    ...(optionChoices.length > 0 ? ['  prev="${COMP_WORDS[COMP_CWORD-1]}"'] : []),
    `  cmd=${doubleQuoted(root.name)}`,
    "  for ((i = 1; i < COMP_CWORD; i++)); do",
    '    case "$cmd ${COMP_WORDS[i]}" in',
    ...transitions(commands).map(({ from, token, to }) =>
      `      ${doubleQuoted(`${from} ${token}`)}) cmd=${doubleQuoted(to)} ;;`),
    "    esac",
    "  done",
    ...(optionChoices.length === 0 ? [] : [
      '  case "$cmd $prev" in',
      ...optionChoices.flatMap(({ commandPath, flag, choices }) => [
        `    ${doubleQuoted(`${commandPath} ${flag}`)})`,
        `      COMPREPLY=( $(compgen -W ${doubleQuoted(choices.join(" "))} -- "$cur") )`,
        "      return",
        "      ;;",
      ]),
      "  esac",
    ]),
    '  case "$cmd" in',
    ...commands.flatMap((command) => [
      `    ${doubleQuoted(command.path.join(" "))})`,
      `      COMPREPLY=( $(compgen -W ${doubleQuoted(candidatesFor(command).map((candidate) => candidate.word).join(" "))} -- "$cur") )`,
      "      ;;",
    ]),
    "  esac",
    "}",
    "",
    `complete -F ${functionName} ${root.name}`,
    "",
  ].join("\n")
}

const renderZsh = (root: CompletionCommand): string => {
  const commands = flatten(root)
  const optionChoices = optionChoiceCases(commands)
  const functionName = `_${identifier(root.name)}`
  return [
    `#compdef ${root.name}`,
    `# Generated by \`${root.name} completion zsh\`.`,
    "",
    `${functionName}() {`,
    `  local cmd=${doubleQuoted(root.name)} i`,
    "  for ((i = 2; i < CURRENT; i++)); do",
    '    case "$cmd ${words[i]}" in',
    ...transitions(commands).map(({ from, token, to }) =>
      `      ${doubleQuoted(`${from} ${token}`)}) cmd=${doubleQuoted(to)} ;;`),
    "    esac",
    "  done",
    "  local -a candidates",
    ...(optionChoices.length === 0 ? [] : [
      '  local prev="${words[CURRENT-1]}"',
      '  case "$cmd $prev" in',
      ...optionChoices.flatMap(({ commandPath, flag, choices }) => [
        `    ${doubleQuoted(`${commandPath} ${flag}`)})`,
        `      candidates=(${choices.map((choice) => zshDescribeItem(choice)).join(" ")})`,
        "      _describe 'values' candidates",
        "      return",
        "      ;;",
      ]),
      "  esac",
    ]),
    '  case "$cmd" in',
    ...commands.flatMap((command) => {
      const candidates = candidatesFor(command)
      return [
        `    ${doubleQuoted(command.path.join(" "))})`,
        ...(candidates.length === 0
          ? ["      candidates=()"]
          : [
              "      candidates=(",
              ...candidates.map(({ word, description }) => `        ${zshDescribeItem(word, description)}`),
              "      )",
            ]),
        "      ;;",
      ]
    }),
    "  esac",
    "  (( ${#candidates} )) && _describe 'command' candidates",
    "}",
    "",
    `if [ "$funcstack[1]" = ${doubleQuoted(functionName)} ]; then`,
    `  ${functionName} "$@"`,
    "else",
    `  compdef ${functionName} ${root.name}`,
    "fi",
    "",
  ].join("\n")
}

const renderFish = (root: CompletionCommand): string => {
  const commands = flatten(root)
  const pathFunction = `__${identifier(root.name)}_path`
  const transitionLines = transitions(commands).flatMap(({ from, token, to }) => [
    `            case ${fishQuoted(`${from} ${token}`)}`,
    `                set path ${fishQuoted(to)}`,
  ])
  return [
    `# fish completion for ${root.name}`,
    `# Generated by \`${root.name} completion fish\`.`,
    "",
    `function ${pathFunction}`,
    `    set -l path ${fishQuoted(root.name)}`,
    "    set -l tokens (commandline -opc)",
    "    for token in $tokens[2..-1]",
    ...(transitionLines.length === 0 ? [] : [
      '        switch "$path $token"',
      ...transitionLines,
      "        end",
    ]),
    "    end",
    "    echo $path",
    "end",
    "",
    ...commands.flatMap((command) => {
      const condition = fishQuoted(`test (${pathFunction}) = "${command.path.join(" ")}"`)
      return [
        ...command.subcommands.map((subcommand) =>
          `complete -c ${root.name} -f -n ${condition} -a ${fishQuoted(subcommand.name)}${subcommand.description === undefined ? "" : ` -d ${fishQuoted(subcommand.description)}`}`),
        ...command.argumentChoices.map((choice) =>
          `complete -c ${root.name} -f -n ${condition} -a ${fishQuoted(choice)}`),
        ...command.options.flatMap((option) => {
          const flags = [
            option.long === undefined ? undefined : `-l ${option.long.slice(2)}`,
            option.short === undefined ? undefined : `-s ${option.short.slice(1)}`,
          ].filter((flag): flag is string => flag !== undefined)
          const choicesFlag = option.choices === undefined ? "" : ` -a ${fishQuoted(option.choices.join(" "))}`
          return flags.length === 0 ? [] : [
            `complete -c ${root.name} -f -n ${condition} ${flags.join(" ")}${option.takesValue ? " -r" : ""}${choicesFlag}${option.description === undefined ? "" : ` -d ${fishQuoted(option.description)}`}`,
          ]
        }),
      ]
    }),
    "",
  ].join("\n")
}

const renderPowerShell = (root: CompletionCommand): string => {
  const commands = flatten(root)
  const optionChoices = optionChoiceCases(commands)
  const transitionEntries = transitions(commands).map(({ from, token, to }) =>
    `        ${powershellQuoted(`${from} ${token}`)} = ${powershellQuoted(to)}`)
  const optionChoiceEntries = optionChoices.map(({ commandPath, flag, choices }) =>
    `        ${powershellQuoted(`${commandPath} ${flag}`)} = @(${choices.map((choice) => `@{ T = ${powershellQuoted(choice)}; D = '' }`).join(", ")})`)
  const commandCases = commands.flatMap((command) => [
    `        ${powershellQuoted(command.path.join(" "))} {`,
    ...candidatesFor(command).map(({ word, description }) =>
      `            @{ T = ${powershellQuoted(word)}; D = ${powershellQuoted(description ?? "")} }`),
    "        }",
  ])
  return [
    `# PowerShell completion for ${root.name}`,
    `# Generated by \`${root.name} completion powershell\`.`,
    "",
    `Register-ArgumentCompleter -Native -CommandName ${root.name} -ScriptBlock {`,
    "    param($wordToComplete, $commandAst, $cursorPosition)",
    "",
    "    $tokens = @($commandAst.CommandElements | Where-Object { $_.Extent.StartOffset -lt $cursorPosition } | ForEach-Object { $_.Extent.Text })",
    "    $limit = if ($wordToComplete -eq '') { $tokens.Count } else { $tokens.Count - 1 }",
    `    $cmd = ${powershellQuoted(root.name)}`,
    ...(transitionEntries.length === 0
      ? ["    $transitions = @{}"]
      : ["    $transitions = @{", ...transitionEntries, "    }"]),
    "    for ($i = 1; $i -lt $limit; $i++) {",
    '        $key = "$cmd $($tokens[$i])"',
    "        if ($transitions.ContainsKey($key)) { $cmd = $transitions[$key] }",
    "    }",
    ...(optionChoiceEntries.length === 0
      ? [
          "    $items = switch ($cmd) {",
          ...commandCases,
          "    }",
        ]
      : [
          "    $prev = if ($limit -gt 1) { $tokens[$limit - 1] } else { '' }",
          "    $optionChoices = @{",
          ...optionChoiceEntries,
          "    }",
          '    $items = if ($optionChoices.ContainsKey("$cmd $prev")) {',
          '        $optionChoices["$cmd $prev"]',
          "    } else {",
          "        switch ($cmd) {",
          ...commandCases.map((line) => `    ${line}`),
          "        }",
          "    }",
        ]),
    "    foreach ($item in @($items)) {",
    "        if ($null -eq $item) { continue }",
    "        if ($item.T.StartsWith($wordToComplete, [System.StringComparison]::OrdinalIgnoreCase)) {",
    "            $type = if ($item.T.StartsWith('-')) { 'ParameterName' } else { 'ParameterValue' }",
    "            $tip = if ($item.D) { $item.D } else { $item.T }",
    "            [System.Management.Automation.CompletionResult]::new($item.T, $item.T, $type, $tip)",
    "        }",
    "    }",
    "}",
    "",
  ].join("\n")
}

/**
 * A shell completion script for a command tree. Pure: it only reads the tree, so it is testable
 * without parsing argv.
 */
export const generateCompletion = (commandTree: CommandUnknownOpts, shell: string): string => {
  if (!isCompletionShell(shell)) {
    throw new Error(`Unsupported shell "${shell}". Available shells: ${completionShells.join(", ")}.`)
  }
  const root = completionCommand(commandTree, [commandTree.name()])
  switch (shell) {
    case "bash": return renderBash(root)
    case "zsh": return renderZsh(root)
    case "fish": return renderFish(root)
    case "powershell": return renderPowerShell(root)
  }
}

class CompletionFailed extends Data.TaggedError("CompletionFailed")<{
  readonly message: string
}> {}

export const registerCompletionCommand = (program: Command): void => {
  program
    .command("completion")
    .description("Generate a shell completion script")
    .addArgument(new Argument("<shell>", "Shell to generate a completion script for").choices(completionShells))
    .allowExcessArguments(false)
    .action((shell) => runCommand({
      effect: Effect.try({
        try: () => generateCompletion(program, shell),
        catch: (error) => new CompletionFailed({
          message: error instanceof Error ? error.message : String(error),
        }),
      }),
      render: (script) => script,
    }))
}
