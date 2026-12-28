import { parse as parseToml } from "smol-toml"
import * as FileSystem from "@effect/platform/FileSystem"
import * as Path from "@effect/platform/Path"
import { HarnessIdSchema, ProviderModelIdSchema, type HarnessId, type ProviderModelId } from "@magnitudedev/sdk"
import {
  MAGNITUDE_CLAUDE_CODE_PROXY_BASE_URL,
  MAGNITUDE_CODEX_PROXY_BASE_URL,
  MAGNITUDE_HERMES_PROXY_BASE_URL,
  MAGNITUDE_INFERENCE_BASE_URL,
} from "@magnitudedev/sdk"
import { Effect, Option, Schema } from "effect"
import { applyEdits, modify, parse, type ParseError } from "jsonc-parser"
import { isDeepStrictEqual } from "node:util"
import { parseDocument, type Tags } from "yaml"
import { writeFileAtomic } from "./configuration-file"
import * as Command from "@effect/platform/Command"
import { findExecutable, harnessCommand } from "./executable"
import type { HarnessConnector, HarnessRestore } from "./contract"

export const OPENAI_BASE_URL = new URL("v1", MAGNITUDE_INFERENCE_BASE_URL).href.replace(/\/$/, "")
export const CODEX_PROXY_BASE_URL = MAGNITUDE_CODEX_PROXY_BASE_URL.replace(/\/$/, "")
export const HERMES_PROXY_BASE_URL = MAGNITUDE_HERMES_PROXY_BASE_URL.replace(/\/$/, "")
export const ANTHROPIC_BASE_URL = MAGNITUDE_CLAUDE_CODE_PROXY_BASE_URL.replace(/\/$/, "")
export const harnessEndpoints = (origin?: string) => {
  const atOrigin = (url: string) => origin === undefined ? url : new URL(new URL(url).pathname, origin).href.replace(/\/$/, "")
  return {
    openai: atOrigin(OPENAI_BASE_URL),
    codex: atOrigin(CODEX_PROXY_BASE_URL),
    hermes: atOrigin(HERMES_PROXY_BASE_URL),
    anthropic: atOrigin(ANTHROPIC_BASE_URL),
  }
}
export const LOCAL_TOKEN = "magnitude-local"
export const CHAT_COMPLETIONS_API = "openai-completions" as const
export const OPENAI_COMPATIBLE_PACKAGE = "@ai-sdk/openai-compatible" as const
export const LOCAL_ANTHROPIC_MODEL_PREFIX = "anthropic-local/"
export const LOCAL_CODEX_MODEL_PREFIX = "magnitude-local/"
export const LOCAL_HERMES_MODEL_PREFIX = "magnitude-local/"

export const anthropicLocalModelId = (modelId: string): string =>
  `${LOCAL_ANTHROPIC_MODEL_PREFIX}${modelId}`

export const isAnthropicLocalModelId = (modelId: unknown): modelId is string =>
  typeof modelId === "string" && modelId.startsWith(LOCAL_ANTHROPIC_MODEL_PREFIX)

export const codexLocalModelId = (modelId: string): string =>
  `${LOCAL_CODEX_MODEL_PREFIX}${modelId}`

export const isCodexLocalModelId = (modelId: unknown): modelId is string =>
  typeof modelId === "string" && modelId.startsWith(LOCAL_CODEX_MODEL_PREFIX)

export const hermesLocalModelId = (modelId: string): string =>
  `${LOCAL_HERMES_MODEL_PREFIX}${modelId}`

/** Normalize a harness selection whose provider and model are stored separately. */
/** The Magnitude model a harness selection names: the selection without Magnitude's prefix, else none. */
export const magnitudeSelection = (selection: unknown, prefix: string): Option.Option<ProviderModelId> =>
  typeof selection === "string" && selection.startsWith(prefix) && selection.length > prefix.length
    ? Option.getRight(Schema.decodeUnknownEither(ProviderModelIdSchema)(selection.slice(prefix.length)))
    : Option.none()

export const qualifiedModelSelection = (provider: unknown, model: unknown): Option.Option<string> =>
  typeof provider === "string" && provider.length > 0 && typeof model === "string" && model.length > 0
    ? Option.some(`${provider}/${model}`)
    : Option.none()

export const captureProviderSelection = (provider: unknown, model: unknown, ownedProvider: string): HarnessRestore => {
  if (typeof provider !== "string" || provider.length === 0 || provider === ownedProvider) {
    return { model: Option.none() }
  }
  const selection = qualifiedModelSelection(provider, model)
  return Option.isNone(selection) ? { model: selection, provider } : { model: selection }
}

export const splitQualifiedModelSelection = (
  selection: string,
): { readonly provider: string; readonly model: string } | undefined => {
  const separator = selection.indexOf("/")
  return separator <= 0 || separator === selection.length - 1
    ? undefined
    : { provider: selection.slice(0, separator), model: selection.slice(separator + 1) }
}

export const restoreProviderSelection = (
  restore: HarnessRestore,
  ownedProvider: string,
): { readonly provider?: string; readonly model?: string } => {
  const previous = Option.match(restore.model, { onNone: () => undefined, onSome: splitQualifiedModelSelection })
  const provider = previous?.provider ?? restore.provider
  return provider === undefined || provider === ownedProvider ? {} : previous ?? { provider }
}

export const tomlTopLevelValue = (source: string, key: string): unknown => {
  const value = parseToml(source.trim() === "" ? "" : source)
  return value !== null && typeof value === "object" ? (value as Record<string, unknown>)[key] : undefined
}

const tomlScalar = (value: string): string => JSON.stringify(value)

/** A line starts a statement only when the text before it is complete TOML, not inside a multi-line value. */
const startsTomlStatement = (lines: ReadonlyArray<string>, index: number): boolean => {
  try {
    parseToml(lines.slice(0, index).join("\n") + "\n")
    return true
  } catch {
    return false
  }
}

const firstTomlTable = (lines: ReadonlyArray<string>): number =>
  lines.findIndex((line, index) => /^\s*\[/.test(line) && startsTomlStatement(lines, index))

/** Update string-valued top-level TOML keys while preserving unrelated text and tables. */
export const updateTomlTopLevel = (
  source: string,
  changes: ReadonlyArray<readonly [string, string | undefined]>,
): string => {
  const lines = source.split("\n")
  const additions: string[] = []
  for (const [key, value] of changes) {
    const matcher = new RegExp(`^\\s*${key}\\s*=`)
    const firstTable = firstTomlTable(lines)
    const boundary = firstTable === -1 ? lines.length : firstTable
    const index = lines.slice(0, boundary)
      .findIndex((line, position) => matcher.test(line) && startsTomlStatement(lines, position))
    if (index >= 0) {
      if (value === undefined) lines.splice(index, 1)
      else lines[index] = `${key} = ${tomlScalar(value)}`
    } else if (value !== undefined) {
      additions.push(`${key} = ${tomlScalar(value)}`)
    }
  }
  if (additions.length > 0) {
    const insertion = firstTomlTable(lines)
    lines.splice(insertion === -1 ? Math.max(0, lines.length - 1) : insertion, 0, ...additions)
  }
  return lines.join("\n")
}

export const removeTomlTable = (source: string, table: string): string => {
  const lines = source.split("\n")
  const header = `[${table}]`
  const start = lines.findIndex((line) => line.trim() === header)
  if (start < 0) return source
  let end = start + 1
  while (end < lines.length && !/^\s*\[/.test(lines[end]!)) end += 1
  lines.splice(start, end - start)
  return lines.join("\n")
}

export const readOr = (file: string, fallback: string) => FileSystem.FileSystem.pipe(
  Effect.flatMap((fs) => fs.readFileString(file)),
  Effect.catchTag("SystemError", (error) => error.reason === "NotFound"
    ? Effect.succeed(fallback)
    : Effect.fail(error)),
)

export const updateJsonc = (
  source: string,
  changes: ReadonlyArray<readonly [ReadonlyArray<string | number>, unknown]>,
): string => {
  const errors: ParseError[] = []
  const value = parse(source, errors, { allowTrailingComma: true, disallowComments: false })
  if (errors.length > 0 || value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("configuration is not a JSON object")
  }
  return changes.reduce((current, [segments, next]) => applyEdits(
    current,
    modify(current, [...segments], next, {
      formattingOptions: { insertSpaces: true, tabSize: 2, eol: "\n" },
    }),
  ), source)
}

export const jsonObject = (source: string): Record<string, unknown> => {
  const errors: ParseError[] = []
  const value = parse(source, errors, { allowTrailingComma: true, disallowComments: false })
  if (errors.length > 0 || value === null || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("configuration is not a JSON object")
  }
  return value as Record<string, unknown>
}

export const valueAt = (value: unknown, segments: ReadonlyArray<string>): unknown => segments.reduce<unknown>(
  (current, segment) => current !== null && typeof current === "object"
    ? (current as Record<string, unknown>)[segment]
    : undefined,
  value,
)

export type OwnedValue = readonly [ReadonlyArray<string>, unknown]

export const removeOwnedJsonc = (source: string, owned: ReadonlyArray<OwnedValue>): string => {
  const value = jsonObject(source)
  return owned.reduce((current, [segments, expected]) => {
    if (!isDeepStrictEqual(valueAt(value, segments), expected)) return current
    return applyEdits(current, modify(current, [...segments], undefined, {
      formattingOptions: { insertSpaces: true, tabSize: 2, eol: "\n" },
    }))
  }, source)
}

export const removeJsoncPaths = (
  source: string,
  paths: ReadonlyArray<ReadonlyArray<string>>,
): string => paths.reduce((current, segments) => valueAt(jsonObject(current), segments) === undefined ? current : applyEdits(current, modify(
  current,
  [...segments],
  undefined,
  { formattingOptions: { insertSpaces: true, tabSize: 2, eol: "\n" } },
)), source)

/**
 * Print a parsed number as it was written. Printed from its value, a 19-digit ID is rounded, and `0644` becomes `644`,
 * another number to a YAML 1.1 reader such as Hermes.
 */
const numbersAsWritten = (tags: Tags): Tags => tags.map((tag): Tags[number] => {
  if (typeof tag === "string" || tag.collection || !tag.stringify || !/:(?:int|float)$/.test(tag.tag)) return tag
  const stringify = tag.stringify
  return {
    ...tag,
    stringify: (node, ...context) => node.source && Object.is(Number(node.source), Number(node.value))
      ? node.source
      : stringify(node, ...context),
  }
})

/** Parse configuration to edit and print again; printing covers the whole file, not only the edited paths. */
const editableYaml = (source: string) => {
  const document = parseDocument(source.trim() === "" ? "{}\n" : source, { customTags: numbersAsWritten })
  if (document.errors.length > 0) throw new Error("configuration is not valid YAML")
  return document
}

export const updateYaml = (
  source: string,
  changes: ReadonlyArray<readonly [ReadonlyArray<string>, unknown]>,
): string => {
  const document = editableYaml(source)
  for (const [segments, value] of changes) document.setIn([...segments], value)
  return String(document)
}

const deleteYamlPath = (document: ReturnType<typeof parseDocument>, segments: ReadonlyArray<string>): void => {
  if (valueAt(document.toJS(), segments) === undefined) return
  document.deleteIn([...segments])
  for (let length = segments.length - 1; length > 0; length -= 1) {
    const parent = segments.slice(0, length)
    const value = valueAt(document.toJS(), parent)
    if (value === null || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length > 0) break
    document.deleteIn([...parent])
  }
}

export const removeYamlPaths = (
  source: string,
  paths: ReadonlyArray<ReadonlyArray<string>>,
): string => {
  const document = editableYaml(source)
  for (const segments of paths) deleteYamlPath(document, segments)
  return String(document)
}

export const removeOwnedYaml = (
  source: string,
  owned: ReadonlyArray<OwnedValue>,
): string => {
  const document = editableYaml(source)
  for (const [segments, expected] of owned) {
    if (isDeepStrictEqual(valueAt(document.toJS(), segments), expected)) {
      deleteYamlPath(document, segments)
    }
  }
  return String(document)
}

export const writeIfChanged = (file: string, source: string, next: string) => next === source
  ? Effect.void
  : writeFileAtomic(file, next)

export interface FallbackInstallation {
  readonly executable: string
  /** Whether invoking `versionArguments` on `executable` is safe (false for GUI desktop binaries). */
  readonly probeVersion: boolean
}

interface ConnectorDefinition extends Omit<HarnessConnector, "id" | "detect"> {
  readonly id: Parameters<typeof HarnessIdSchema.make>[0]
  readonly executable: string
  readonly versionArguments?: ReadonlyArray<string>
  readonly fallbackInstallation?: (searchPath: string) => FallbackInstallation | undefined
}

/** The version an installed executable reports, for a harness whose command line differs between versions. */
const installedVersion = (executable: string, args: ReadonlyArray<string>) => harnessCommand(executable, args).pipe(
  Effect.flatMap(Command.string),
  Effect.timeout("5 seconds"),
  Effect.map((output) => output.match(/\d+\.\d+\.\d+\S*/)?.[0]),
  Effect.orElseSucceed(() => undefined),
)

export const defineConnector = (definition: ConnectorDefinition): HarnessConnector => {
  const id = HarnessIdSchema.make(definition.id)
  return {
    id,
    name: definition.name,
    executable: definition.executable,
    ...(definition.note === undefined ? {} : { note: definition.note }),
    ...(definition.companion === undefined ? {} : { companion: definition.companion }),
    ...(definition.skillRequired === true ? { skillRequired: true } : {}),
    skillInstallationTarget: definition.skillInstallationTarget,
    configurationFiles: definition.configurationFiles,
    selectedModel: definition.selectedModel,
    ...(definition.takenOver === undefined ? {} : { takenOver: definition.takenOver }),
    connect: definition.connect,
    disconnect: definition.disconnect,
    detect: (searchPath) => {
      const onPath = findExecutable(definition.executable, searchPath)
      const resolved: FallbackInstallation | undefined = onPath !== undefined
        ? { executable: onPath, probeVersion: true }
        : definition.fallbackInstallation?.(searchPath)
      if (resolved === undefined) return Effect.succeed(Option.none())
      if (!resolved.probeVersion || definition.versionArguments === undefined) {
        return Effect.succeed(Option.some({ executable: resolved.executable }))
      }
      return installedVersion(resolved.executable, definition.versionArguments).pipe(
        Effect.map((version) => Option.some(
          version === undefined ? { executable: resolved.executable } : { executable: resolved.executable, version },
        )),
      )
    },
  }
}
