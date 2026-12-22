import { FileSystem } from "@effect/platform"
import { Effect, Schema } from "effect"
import { fileURLToPath } from "node:url"
import { decodePublisherPublicKey } from "../../src/hosted-update/manifest"

const Configuration = Schema.Struct({
  origin: Schema.String.pipe(Schema.pattern(/^https:\/\/[a-zA-Z0-9.-]+(?::[0-9]+)?$/)),
  appleTeam: Schema.String.pipe(Schema.pattern(/^[A-Z0-9]{10}$/)),
  publicKey: Schema.NonEmptyString,
})

/** Publisher identity is a release input; downloaded offers cannot override it. */
export const renderUnixInstallationScript = (input: typeof Configuration.Type) => Effect.gen(function* () {
  const configuration = yield* Schema.decodeUnknown(Configuration)(input, { onExcessProperty: "error" })
  yield* decodePublisherPublicKey(configuration.publicKey)
  const fs = yield* FileSystem.FileSystem
  const template = (yield* fs.readFileString(fileURLToPath(new URL("../../resources/install.sh", import.meta.url))))
    .replace(/\r\n/g, "\n")
  return template.replaceAll("@MAGNITUDE_INSTALL_ORIGIN@", configuration.origin)
    .replaceAll("@MAGNITUDE_APPLE_TEAM@", configuration.appleTeam)
    .replaceAll("@MAGNITUDE_PUBLISHER_KEY@", Buffer.from(configuration.publicKey).toString("base64"))
})

const WindowsConfiguration = Schema.Struct({
  origin: Configuration.fields.origin,
  publisher: Schema.NonEmptyString.pipe(Schema.maxLength(256), Schema.filter(value => !/[^\x20-\x7e]/.test(value))),
})

/**
 * `install.ps1` must be pure ASCII with no UTF-8 BOM:
 * - Pure ASCII avoids any UTF-8 vs Windows-1252 ambiguity in Windows PowerShell 5.1 and
 *   its Authenticode SIP (`pwrshsip.dll`), so the script can be signed without a BOM.
 * - A leading UTF-8 BOM (`U+FEFF`) breaks `irm ... | iex` and `[scriptblock]::Create((irm ...))`
 *   with `ParseException: Unexpected attribute 'CmdletBinding'` in both PS 5.1 and PS 7.
 */
const AsciiPowershellScript = Schema.String.pipe(
  Schema.filter(
    (value) => !value.startsWith("\uFEFF") && !/[^\x00-\x7f]/.test(value),
    { message: () => "install.ps1 must be pure ASCII without a UTF-8 BOM (use PowerShell [char]0x... escapes for Unicode)" },
  ),
)

export const renderWindowsInstallationScript = (input: typeof WindowsConfiguration.Type) => Effect.gen(function* () {
  const configuration = yield* Schema.decodeUnknown(WindowsConfiguration)(input, { onExcessProperty: "error" })
  const fs = yield* FileSystem.FileSystem
  // Decode via Buffer (not readFileString/TextDecoder) so a leading UTF-8 BOM is never silently stripped.
  const template = Buffer.from(yield* fs.readFile(fileURLToPath(new URL("../../resources/install.ps1", import.meta.url)))).toString("utf8")
  const rendered = template.replaceAll("@MAGNITUDE_INSTALL_ORIGIN@", configuration.origin)
    .replaceAll("@MAGNITUDE_WINDOWS_PUBLISHER@", configuration.publisher.replaceAll("'", "''"))
  return yield* Schema.decodeUnknown(AsciiPowershellScript)(rendered)
})
