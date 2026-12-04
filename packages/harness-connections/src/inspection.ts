import { json5Object } from "./json5"
import { Effect, Option, Schema } from "effect"
import { parse as parseToml } from "smol-toml"
import { parseDocument } from "yaml"
import { isDeepStrictEqual } from "node:util"
import type { HarnessConnector, HarnessModel } from "./contract"
import type { HarnessConnectionPaths } from "./paths"
import { harnessEndpoints, jsonObject, readOr, valueAt } from "./shared"
import { CLAUDE_AUTH_TOKEN_PLACEHOLDER, CLAUDE_GATEWAY_DISCOVERY, claudeCodeHasLogin } from "./connectors/claude-code"
import { clineModelCatalog, clineProviderSettings } from "./connectors/cline"
import { hermesProviderConfig } from "./connectors/hermes"
import { ohMyPiProviderConfig } from "./connectors/oh-my-pi"
import { openClawProviderConfig } from "./connectors/openclaw"
import { openCodeProviderConfig, readOpenCodeConfiguration } from "./connectors/opencode"
import { piProviderConfig } from "./connectors/pi"

import { ConnectionInspection } from "@magnitudedev/sdk"
export { ConnectionInspection } from "@magnitudedev/sdk"

const disconnected = (reason: string): ConnectionInspection => ({ _tag: "Disconnected", reason })
const connected: ConnectionInspection = { _tag: "Connected" }
const yamlObject = (source: string): unknown => {
  const document = parseDocument(source)
  if (document.errors.length > 0) throw document.errors[0]
  return document.toJS()
}
const includesFields = (actual: unknown, expected: unknown): boolean => {
  if (expected === null || typeof expected !== "object") return isDeepStrictEqual(actual, expected)
  if (Array.isArray(expected)) return Array.isArray(actual) && expected.every((value) => actual.some((candidate) => includesFields(candidate, value)))
  if (actual === null || typeof actual !== "object" || Array.isArray(actual)) return false
  return Object.entries(expected).every(([key, value]) => includesFields(valueAt(actual, [key]), value))
}

/** A skill file's text with LF line endings: a build checked out on Windows bundles the skill with CRLF, and a skill compares by its text, not its line endings. */
export const skillText = (contents: string) => contents.replace(/\r\n/g, "\n")

/** Read owned configuration fields; never repair files or start a harness while inspecting. */
export const inspectHarnessConnection = (
  paths: HarnessConnectionPaths,
  connector: HarnessConnector,
  models: ReadonlyArray<HarnessModel>,
  requiredSkill: Option.Option<string>,
  serviceEndpoint?: string,
) => Effect.gen(function* () {
  const endpoints = harnessEndpoints(serviceEndpoint)
  const read = (path: string, format: "json" | "json5" | "yaml" | "toml" = "json") => readOr(path, format === "toml" ? "" : "{}").pipe(
    Effect.flatMap((source) => Effect.try({
      try: () => format === "yaml" ? yamlObject(source) : format === "toml" ? parseToml(source) : format === "json5" ? json5Object(source) : jsonObject(source),
      catch: (): ConnectionInspection => ({ _tag: "Unavailable", reason: `Fix invalid configuration in ${path} before reconnecting or disconnecting` }),
    })),
  )
  // Whether Magnitude's own entry exists at all: absent means never connected, present but different means changed.
  let present = false
  const owned = (value: unknown) => { present ||= value !== undefined; return value }
  const provider = (path: string, segments: ReadonlyArray<string>, expected: unknown, format: "json" | "json5" | "yaml" = "json") =>
    read(path, format).pipe(Effect.map((document) => includesFields(owned(valueAt(document, segments)), expected)))
  let valid = false
  switch (connector.id) {
    case "pi": valid = yield* provider(paths.piModels, ["providers", "magnitude"], piProviderConfig(models, endpoints.openai)); break
    case "opencode": {
      const document = yield* readOpenCodeConfiguration(paths).pipe(
        Effect.catchTag("UnknownException", () => Effect.fail<ConnectionInspection>({ _tag: "Unavailable", reason: "Fix invalid OpenCode configuration before reconnecting or disconnecting" })),
      )
      valid = includesFields(owned(valueAt(document, ["provider", "magnitude"])), openCodeProviderConfig(models, endpoints.openai))
      break
    }
    case "hermes": valid = yield* provider(paths.hermes, ["providers", "magnitude"], hermesProviderConfig(models, endpoints.openai), "yaml"); break
    case "openclaw": valid = yield* provider(paths.openclaw, ["models", "providers", "magnitude"], openClawProviderConfig(models, endpoints.openai), "json5"); break
    case "oh-my-pi": valid = yield* provider(paths.ompModels, ["providers", "magnitude"], ohMyPiProviderConfig(models, endpoints.openai), "yaml"); break
    case "claude-code": {
      const settings = yield* read(paths.claude)
      owned(valueAt(settings, ["env", "ANTHROPIC_BASE_URL"]) === endpoints.anthropic ? true : undefined)
      valid = includesFields(valueAt(settings, ["env"]), {
        ANTHROPIC_BASE_URL: endpoints.anthropic, CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY: CLAUDE_GATEWAY_DISCOVERY,
      }) && (valueAt(settings, ["env", "ANTHROPIC_AUTH_TOKEN"]) === CLAUDE_AUTH_TOKEN_PLACEHOLDER
        || (yield* claudeCodeHasLogin(paths, settings)))
      break
    }
    case "cline":
      valid = (yield* provider(paths.clineProviders, ["providers", "openai-compatible", "settings"], clineProviderSettings(Option.none(), endpoints.openai)))
        && (yield* provider(paths.clineModels, ["providers", "openai-compatible", "models"], clineModelCatalog(models)))
      break
    case "codex": {
      const document = yield* read(paths.codexUser, "toml")
      valid = includesFields(owned(valueAt(document, ["model_providers", "magnitude"])), {
        base_url: endpoints.codex, wire_api: "responses", requires_openai_auth: true, supports_websockets: true,
      }) && valueAt(document, ["model_catalog_json"]) === paths.codexModels
      if (valid) {
        const catalog = yield* read(paths.codexModels)
        const entries = valueAt(catalog, ["models"])
        valid = Array.isArray(entries) && models.every((model) => entries.some((entry) => valueAt(entry, ["slug"]) === `magnitude-local/${model.id}`))
      }
      break
    }
  }
  if (!valid) return disconnected(present ? "Magnitude configuration has changed" : "Not connected")
  if (Option.isSome(requiredSkill)) {
    const path = paths.skillInstallations[connector.skillInstallationTarget].skillFile
    if (skillText(yield* readOr(path, "")) !== skillText(requiredSkill.value)) return disconnected("Magnitude skill is missing or has changed")
  }
  if (connector.companion !== undefined && !(yield* connector.companion.inspect)) {
    return disconnected("Magnitude plugin is missing, disabled, or incompatible")
  }
  return connected
}).pipe(
  Effect.catchAll((error) => Effect.succeed<ConnectionInspection>(
    Schema.is(ConnectionInspection)(error) ? error
      : { _tag: "Unavailable", reason: String(error) },
  )),
)
