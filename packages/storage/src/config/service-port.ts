import { readFileSync } from "node:fs"
import { Option } from "effect"
import { DEFAULT_SERVICE_PORT } from "@magnitudedev/acn-protocol"
import { makeGlobalStoragePaths } from "../paths"

export { DEFAULT_SERVICE_PORT }

export const SERVICE_PORT_ENV = "MAGNITUDE_PORT"
export const DEFAULT_ISOLATED_SERVICE_PORT = 11_101
export const DEFAULT_ACCEPTANCE_SERVICE_PORT = 11_143

type ProcessEnvironment = Readonly<Record<string, string | undefined>>

const readEnvVar = (
  environment: ProcessEnvironment,
  name: string,
  platform: string,
): string | undefined => {
  const direct = environment[name]
  if (direct !== undefined) return direct
  if (platform !== "win32") return undefined
  const target = name.toUpperCase()
  for (const [key, value] of Object.entries(environment)) {
    if (value !== undefined && key.toUpperCase() === target) return value
  }
  return undefined
}

/** Parses a TCP port string (integer 1-65535); returns none for empty or invalid values. */
export const parseServicePort = (raw: string | undefined): Option.Option<number> => {
  const trimmed = raw?.trim()
  if (!trimmed || !/^\d+$/.test(trimmed)) return Option.none()
  const parsed = Number(trimmed)
  return Number.isSafeInteger(parsed) && parsed >= 1 && parsed <= 65535
    ? Option.some(parsed)
    : Option.none()
}

const isValidTcpPort = (value: unknown): value is number =>
  typeof value === "number" && Number.isSafeInteger(value) && value >= 1 && value <= 65535

/**
 * Reads `network.port` from `<dataDirectory>/config.json` synchronously.
 * Returns `Option.none()` when the file is absent, unreadable, malformed, or omits a valid TCP port.
 */
export const readConfiguredServicePortSync = (dataDirectory: string): Option.Option<number> => {
  const configFile = makeGlobalStoragePaths(dataDirectory).configFile
  try {
    const raw = readFileSync(configFile, "utf8")
    const parsed: unknown = JSON.parse(raw)
    if (typeof parsed !== "object" || parsed === null || !("network" in parsed)) {
      return Option.none()
    }
    const network = (parsed as { readonly network?: unknown }).network
    if (typeof network !== "object" || network === null || !("port" in network)) {
      return Option.none()
    }
    const port = (network as { readonly port?: unknown }).port
    return isValidTcpPort(port) ? Option.some(port) : Option.none()
  } catch {
    return Option.none()
  }
}

export interface ResolveServicePortOptions {
  readonly dataDirectory: string
  readonly isolated?: boolean
  readonly acceptance?: boolean
  readonly explicitPort?: number
  readonly configuredPort?: Option.Option<number>
  readonly environment?: ProcessEnvironment
  readonly platform?: string
}

/**
 * Single owner for resolving the main Magnitude HTTP service port across Desktop, CLI, and ACN.
 *
 * Precedence:
 * - Explicit caller override (`explicitPort`), if given
 * - On isolated profiles only: `MAGNITUDE_DEV_PORT` (valid 1-65535)
 * - `MAGNITUDE_PORT` environment variable (valid 1-65535)
 * - `network.port` from `<dataDirectory>/config.json` (valid 1-65535)
 * - Profile default (`10100` for production, `11101` for dev/isolated, `11143` for update acceptance)
 */
export const resolveServicePort = (options: ResolveServicePortOptions): number => {
  if (options.explicitPort !== undefined) return options.explicitPort
  const environment = options.environment ?? process.env
  const platform = options.platform ?? process.platform
  const isolated = options.isolated ?? false
  const acceptance = options.acceptance ?? false

  if (isolated) {
    const devPort = parseServicePort(readEnvVar(environment, "MAGNITUDE_DEV_PORT", platform))
    if (Option.isSome(devPort)) return devPort.value
  }
  const envPort = parseServicePort(readEnvVar(environment, SERVICE_PORT_ENV, platform))
  if (Option.isSome(envPort)) return envPort.value

  const configured = options.configuredPort ?? readConfiguredServicePortSync(options.dataDirectory)
  if (Option.isSome(configured)) return configured.value

  return isolated
    ? (acceptance ? DEFAULT_ACCEPTANCE_SERVICE_PORT : DEFAULT_ISOLATED_SERVICE_PORT)
    : DEFAULT_SERVICE_PORT
}

/**
 * Single owner for formatting EACCES / WSAEACCES (10013) bind failures when no process is accepting
 * connections on the target port. Kept concise (<= 240 chars) so Desktop's failure banner never
 * truncates the remediation hint.
 */
export const formatPortAccessDeniedMessage = (
  target: string,
  port: number,
  platform: NodeJS.Platform = process.platform,
): string =>
  platform === "win32"
    ? `Cannot bind ${target}: access denied (WSAEACCES 10013) — port ${port} may be Windows-reserved (Hyper-V/WinNAT). Check \`netsh int ipv4 show excludedportrange protocol=tcp\`, or set MAGNITUDE_PORT or network.port in config.json.`
    : `Cannot bind ${target}: permission denied (EACCES). Choose another port (1024-65535) with MAGNITUDE_PORT or network.port in config.json.`
