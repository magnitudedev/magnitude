import { win32 } from "node:path"
import { Effect, Schema } from "effect"
export interface WindowsChildCommand {
  readonly executable: string
  readonly arguments: ReadonlyArray<string>
  readonly environment: Readonly<Record<string, string | undefined>>
}

/** Single-code-unit uppercase fold for JS-side Windows environment deduplication (native CompareStringOrdinal remains authoritative). */
const foldWindowsEnvironmentKey = (key: string): string => {
  let folded = ""
  for (const character of key) {
    const upper = character.toUpperCase()
    folded += upper.length === 1 ? upper : character
  }
  return folded
}

const collapseWindowsEnvironment = (
  ...layers: ReadonlyArray<WindowsChildCommand["environment"]>
): Record<string, string> => {
  const entries = new Map<string, readonly [string, string]>()
  for (const layer of layers) {
    for (const [key, value] of Object.entries(layer)) {
      const folded = foldWindowsEnvironmentKey(key)
      entries.delete(folded)
      if (value !== undefined) entries.set(folded, [key, value])
    }
  }
  return Object.fromEntries(entries.values())
}

/** Merges and deduplicates Windows environment names regardless of their casing (later entries win). */
export const mergeWindowsEnvironment = (
  inherited: WindowsChildCommand["environment"],
  overrides: WindowsChildCommand["environment"],
): WindowsChildCommand["environment"] => collapseWindowsEnvironment(inherited, overrides)

const text = Schema.String.pipe(Schema.filter(value => !value.includes("\0")))
const executable = text.pipe(Schema.filter(value => win32.isAbsolute(value) && win32.parse(value).root.length > 1 && !value.includes('"')))
const environmentKey = text.pipe(Schema.filter(value => value.length > 0 && (!value.includes("=") || /^=[a-z]:$/i.test(value))))
const commandSchema = Schema.Struct({
  executable,
  arguments: Schema.Array(text),
  environment: Schema.Record({ key: environmentKey, value: text }),
})
export class WindowsCommandInvalid extends Schema.TaggedError<WindowsCommandInvalid>()("WindowsCommandInvalid", { message: Schema.String }) {}
export const WindowsCommandLine = Schema.String.pipe(Schema.maxLength(32766), Schema.brand("WindowsCommandLine"))
export type WindowsCommandLine = typeof WindowsCommandLine.Type
export const WindowsEnvironmentBlock = Schema.String.pipe(Schema.maxLength(1048576), Schema.brand("WindowsEnvironmentBlock"))
export type WindowsEnvironmentBlock = typeof WindowsEnvironmentBlock.Type

/** CRT argv quoting for the known Node/Bun/Rust executable; never invokes a command shell. */
const quote = (argument: string) => '"' + argument.replace(/(\\*)"/g, '$1$1\\"').replace(/(\\+)$/g, '$1$1') + '"'
export const encodeWindowsCommand = (input: WindowsChildCommand) => Effect.gen(function* () {
  const command = yield* Schema.decodeUnknown(commandSchema, { onExcessProperty: "error" })({ ...input, environment: Object.fromEntries(
    Object.entries(input.environment).filter((entry): entry is [string, string] => entry[1] !== undefined),
  ) }).pipe(Effect.mapError(() => new WindowsCommandInvalid({ message: "The Windows child command contains an invalid executable, argument or environment entry." })))
  const commandLine = yield* Schema.decodeUnknown(WindowsCommandLine)([command.executable, ...command.arguments].map(quote).join(" ")).pipe(
    Effect.mapError(() => new WindowsCommandInvalid({ message: "The Windows child command exceeds the native command-line limit." })),
  )
  // Collapse case-duplicate keys here (last entry wins); the native boundary performs final
  // ordering and deduplication with Windows' own CompareStringOrdinal.
  const deduplicated = collapseWindowsEnvironment(command.environment)
  const environment = yield* Schema.decodeUnknown(WindowsEnvironmentBlock)(Object.entries(deduplicated).map(([key, value]) => `${key}=${value}`).join("\0") + "\0\0").pipe(
    Effect.mapError(() => new WindowsCommandInvalid({ message: "The Windows child environment exceeds the native buffer limit." })),
  )
  return { executable: command.executable, commandLine, environment }
})
