import { homedir } from "node:os"
import { isAbsolute, join, resolve } from "node:path"
import {
  ExploreGroupIdSchema,
  HuggingFaceRepositoryIdSchema,
  ImageTokensSchema,
  ModelIdSchema,
  type ContextChoice,
  type DrafterReference,
  type ExploreGroupId,
  type HuggingFaceRepositoryId,
  type ModelId,
} from "@magnitudedev/sdk"
import { Data, Effect, Option, Schema } from "effect"

export class ModelCommandError extends Data.TaggedError("ModelCommandError")<{
  readonly message: string
}> {}

const fail = (message: string) => Effect.fail(new ModelCommandError({ message }))

const isModelId = Schema.is(ModelIdSchema)

/** Whether a string looks like a legacy `<base>:<variant>` alias rather than a canonical ID or repo reference. */
export const isLegacyModelAlias = (input: string): boolean => {
  if (input.length === 0 || input.startsWith("hf:") || input.startsWith("local:")) return false
  if (input.includes("/") || input.includes("\\") || /\s/.test(input)) return false
  const parts = input.split(":")
  return (parts.length === 2 || parts.length === 3) && parts.every((part) => part.length > 0)
}

export const decodeModelId = (input: string): Effect.Effect<ModelId, ModelCommandError> =>
  Schema.decodeUnknown(ModelIdSchema)(input).pipe(
    Effect.mapError(() => new ModelCommandError({ message: `Invalid model ID: ${input}` })),
  )

export type ModelIdReference =
  | { readonly _tag: "Canonical"; readonly modelId: ModelId }
  | { readonly _tag: "Legacy"; readonly alias: string }

/** Accepts canonical `hf:` / `local:` IDs and boundary-only legacy `<base>:<variant>` aliases. */
export const parseModelIdReference = (input: string): Effect.Effect<ModelIdReference, ModelCommandError> => {
  if (isModelId(input)) return Effect.succeed({ _tag: "Canonical", modelId: input })
  if (isLegacyModelAlias(input)) return Effect.succeed({ _tag: "Legacy", alias: input })
  return fail(`Invalid model ID: ${input}`)
}

const HUGGING_FACE_HOSTS = new Set(["huggingface.co", "www.huggingface.co", "hf.co"])

/** A Hugging Face repository named by `owner/repo[:QUANT]` or a huggingface.co link. */
export interface HuggingFaceReference {
  readonly repository: HuggingFaceRepositoryId
  readonly revision: Option.Option<string>
  readonly version: Option.Option<string>
  readonly file: Option.Option<string>
}

const decodeRepository = (value: string): Option.Option<HuggingFaceRepositoryId> =>
  Option.getRight(Schema.decodeUnknownEither(HuggingFaceRepositoryIdSchema)(value))

const parseHuggingFaceUrl = (input: string): Option.Option<HuggingFaceReference> => {
  let parts: string[]
  try {
    const url = new URL(input)
    if ((url.protocol !== "https:" && url.protocol !== "http:") || !HUGGING_FACE_HOSTS.has(url.hostname)) {
      return Option.none()
    }
    parts = url.pathname.split("/").filter((part) => part.length > 0).map(decodeURIComponent)
  } catch (error) {
    if (!(error instanceof TypeError || error instanceof URIError)) throw error
    return Option.none()
  }
  const [owner, repo, kind, revision, ...rest] = parts
  if (owner === undefined || repo === undefined) return Option.none()
  const file = (kind === "blob" || kind === "resolve") && rest.length > 0 ? Option.some(rest.join("/")) : Option.none()
  return Option.map(decodeRepository(`${owner}/${repo}`), (repository) => ({
    repository,
    revision: kind !== undefined && revision !== undefined && ["tree", "blob", "resolve"].includes(kind)
      ? Option.some(revision)
      : Option.none(),
    version: Option.none(),
    file,
  }))
}

const parseRepositoryReference = (input: string): Option.Option<HuggingFaceReference> => {
  const withoutPrefix = input.startsWith("hf:") ? input.slice(3) : input
  const separator = withoutPrefix.lastIndexOf(":")
  const head = separator < 0 ? withoutPrefix : withoutPrefix.slice(0, separator)
  const version = separator < 0 ? Option.none<string>() : Option.some(withoutPrefix.slice(separator + 1))
  if (Option.exists(version, (value) => value.length === 0 || value.includes("/"))) return Option.none()
  const [owner, rawName, ...fileParts] = head.split("/")
  if (owner === undefined || rawName === undefined) return Option.none()
  const filePath = fileParts.join("/")
  if (fileParts.length > 0 && (Option.isSome(version) || !filePath.toLowerCase().endsWith(".gguf"))) {
    return Option.none()
  }
  const at = rawName.indexOf("@")
  const name = at >= 0 ? rawName.slice(0, at) : rawName
  const revision = at >= 0 ? Option.some(rawName.slice(at + 1)) : Option.none<string>()
  if (Option.exists(revision, (value) => value.length === 0 || /\s/.test(value))) return Option.none()
  return Option.map(decodeRepository(`${owner}/${name}`), (repository) => ({
    repository,
    revision,
    version,
    file: fileParts.length > 0 ? Option.some(filePath) : Option.none(),
  }))
}

export const parseHuggingFaceReference = (input: string): Option.Option<HuggingFaceReference> =>
  /^https?:\/\//i.test(input)
    ? parseHuggingFaceUrl(input)
    : /^(?:www\.)?(?:huggingface\.co|hf\.co)\//i.test(input)
      ? parseHuggingFaceUrl(`https://${input}`)
      : parseRepositoryReference(input)

/** The Hugging Face file an `hf:owner/repo/path.gguf` model ID names, as the service reads it: `owner/repo/path.gguf`. */
export const huggingFaceFileOfModelId = (modelId: string): Option.Option<string> =>
  /^hf:[^/]+\/[^/]+\/.+\.gguf$/i.test(modelId) ? Option.some(modelId.slice("hf:".length)) : Option.none()

export const MODEL_REFERENCE_MESSAGE = "Expected a model ID, a Hugging Face link, or owner/repo[:QUANT]"

/** Whether a string can name an Explore model group without its quant (such as `lfm3-1.7b`). */
export const isExploreGroupReference = (input: string): boolean =>
  Schema.is(ExploreGroupIdSchema)(input) && !/\s/.test(input) && !isLocalPathReference(input)

export type PullReference =
  | { readonly _tag: "Model"; readonly modelId: ModelId }
  | { readonly _tag: "Legacy"; readonly alias: string }
  | { readonly _tag: "ExploreGroup"; readonly groupId: ExploreGroupId }
  | { readonly _tag: "HuggingFace"; readonly reference: HuggingFaceReference }

export const parsePullReference = (input: string): Effect.Effect<PullReference, ModelCommandError> => {
  if (input.length === 0 || isLocalPathReference(input)) return fail(`${MODEL_REFERENCE_MESSAGE}: ${input}`)
  if (isModelId(input)) return Effect.succeed({ _tag: "Model", modelId: input })
  if (isLegacyModelAlias(input)) return Effect.succeed({ _tag: "Legacy", alias: input })
  return Option.match(parseHuggingFaceReference(input), {
    onSome: (reference) => Effect.succeed({ _tag: "HuggingFace" as const, reference }),
    onNone: () => isExploreGroupReference(input)
      ? Effect.succeed({ _tag: "ExploreGroup" as const, groupId: input as ExploreGroupId })
      : fail(`${MODEL_REFERENCE_MESSAGE}: ${input}`),
  })
}

/** Whether a reference names a file on this computer rather than something on Hugging Face. */
export const isLocalPathReference = (input: string): boolean =>
  input.startsWith("/")
  || input.startsWith("./")
  || input.startsWith("../")
  || input.startsWith("~")
  || input.startsWith("\\")
  || /^[A-Za-z]:[\\/]/.test(input)
  || input.startsWith(".\\")
  || input.startsWith("..\\")
  || (input.toLowerCase().endsWith(".gguf") && input.split("/").length <= 2 && !input.includes(":"))

/** Paths are sent to the service absolute, since it does not share this process's working directory. */
export const absolutePath = (input: string, cwd = process.cwd()): string =>
  input === "~"
    ? homedir()
    : input.startsWith("~/") || input.startsWith("~\\")
      ? join(homedir(), input.slice(2))
      : isAbsolute(input) ? input : resolve(cwd, input)

export const BUILT_IN_DRAFTER = "built-in"

export type DrafterArgument =
  | { readonly _tag: "Auto" }
  | { readonly _tag: "None" }
  | { readonly _tag: "Reference"; readonly reference: DrafterReference }
  | { readonly _tag: "Lookup"; readonly reference: string }

/** `auto`, `none`, `built-in`, or any Hugging Face or local drafter the service resolves. */
export const parseDrafterArgument = (
  input: string,
  cwd = process.cwd(),
): Effect.Effect<DrafterArgument, ModelCommandError> => {
  const value = input.trim()
  if (value.length === 0) return fail("Drafter must be auto, none, built-in, a Hugging Face reference, or a GGUF path")
  const lower = value.toLowerCase()
  if (lower === "auto") return Effect.succeed({ _tag: "Auto" })
  if (lower === "none") return Effect.succeed({ _tag: "None" })
  if (lower === BUILT_IN_DRAFTER) return Effect.succeed({ _tag: "Reference", reference: { _tag: "Embedded" } })
  return Effect.succeed({
    _tag: "Lookup",
    reference: isLocalPathReference(value) ? absolutePath(value, cwd) : value,
  })
}

/** The argument that selects this drafter again with `--drafter` or `models drafter`. */
export const drafterReferenceArgument = (reference: DrafterReference): string => {
  switch (reference._tag) {
    case "Embedded": return BUILT_IN_DRAFTER
    case "HuggingFace": return `${reference.repository}/${reference.path}`
    case "Local": return reference.path
  }
}

export const MINIMUM_CONTEXT_TOKENS = 4_096

/** Parses `auto`, `<n>k` (e.g. `24k`, `64k`), `<n>m` (e.g. `1m`), or an exact positive token count. */
export const parseContextArgument = (input: string): Effect.Effect<ContextChoice, ModelCommandError> => {
  const value = input.trim().toLowerCase()
  if (value === "auto") return Effect.succeed({ _tag: "Auto" })
  const invalid = "Context must be auto, a size like 24k, 64k, or 1m, or a token count of at least 4096"
  const match = /^(\d+)(k|m)?$/.exec(value)
  if (match === null) return fail(invalid)
  const amount = Number(match[1])
  const unit = match[2]
  const multiplier = unit === "m" ? 1_048_576 : unit === "k" ? 1_024 : 1
  const tokens = amount * multiplier
  if (!Number.isSafeInteger(tokens) || tokens < MINIMUM_CONTEXT_TOKENS) return fail(invalid)
  return Effect.succeed({ _tag: "Fixed", tokens })
}

export const parseImageTokensArgument = (input: string): Effect.Effect<Option.Option<number>, ModelCommandError> => {
  const value = input.trim().toLowerCase()
  if (value === "auto") return Effect.succeed(Option.none())
  const tokens = /^\d+$/.test(value) ? Number(value) : Number.NaN
  return Schema.is(ImageTokensSchema)(tokens)
    ? Effect.succeed(Option.some(tokens))
    : fail("Image tokens must be auto or a positive token count")
}
