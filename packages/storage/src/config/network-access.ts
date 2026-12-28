import { randomBytes } from 'node:crypto'
import { isIP } from 'node:net'
import { Option } from 'effect'
import type { NetworkAccessConfig } from '../types/config'

export const LOOPBACK_BIND = '127.0.0.1'
export const ALL_INTERFACES_BIND = '0.0.0.0'

export interface NetworkAccess {
  readonly enabled: boolean
  readonly bind: string
  readonly apiKey: Option.Option<string>
  readonly requireApiKey: boolean
  readonly remoteApp: boolean
  readonly allowedHosts: ReadonlyArray<string>
  readonly tls: Option.Option<NetworkTls>
  readonly warning: Option.Option<string>
}

export interface NetworkTls {
  readonly certificate: string
  readonly key: string
}

export const LOOPBACK_ONLY: NetworkAccess = {
  enabled: false,
  bind: LOOPBACK_BIND,
  apiKey: Option.none(),
  requireApiKey: true,
  remoteApp: false,
  allowedHosts: [],
  tls: Option.none(),
  warning: Option.none(),
}

/** Turns the saved `network` object into what the service binds and enforces. Disabled means loopback only. */
export const resolveNetworkAccess = (config: Option.Option<NetworkAccessConfig>): NetworkAccess => {
  if (Option.isNone(config) || !config.value.enabled) return LOOPBACK_ONLY
  const value = config.value
  const bind = value.bind?.trim()
  const bindIsAddress = bind !== undefined && isIP(bind) !== 0
  const address = bindIsAddress && !isUnspecifiedAddress(bind) ? bind : ALL_INTERFACES_BIND
  const tls = Option.fromNullable(value.tls)
  if (Option.isSome(tls) && (address === ALL_INTERFACES_BIND || isLoopbackAddress(address))) {
    return {
      ...LOOPBACK_ONLY,
      warning: Option.some('network.tls needs network.bind set to one IP address of this computer other than loopback. Listening on 127.0.0.1 only.'),
    }
  }
  return {
    enabled: true,
    bind: address,
    apiKey: Option.fromNullable(value.apiKey),
    requireApiKey: value.requireApiKey,
    remoteApp: value.remoteApp === true,
    allowedHosts: value.allowedHosts,
    tls,
    warning: bind !== undefined && !bindIsAddress
      ? Option.some(`Ignoring network.bind "${bind}": it must be an IP address. Listening on all interfaces.`)
      : Option.none(),
  }
}

export const generateApiKey = (): string => `mag-${randomBytes(24).toString('base64url')}`

const parseIpv6Group = (segment: string): readonly number[] | undefined => {
  if (segment.length === 0) return []
  const parts = segment.split(':')
  const hextets: number[] = []
  for (let i = 0; i < parts.length; i++) {
    const part = parts[i]!
    if (part.includes('.')) {
      if (i !== parts.length - 1 || isIP(part) !== 4) return undefined
      const octets = part.split('.').map(Number)
      if (octets.length !== 4) return undefined
      hextets.push((octets[0]! << 8) | octets[1]!, (octets[2]! << 8) | octets[3]!)
    } else {
      const value = Number.parseInt(part, 16)
      if (!Number.isInteger(value) || value < 0 || value > 0xffff) return undefined
      hextets.push(value)
    }
  }
  return hextets
}

const parseIpv6Hextets = (bare: string): readonly number[] | undefined => {
  if (isIP(bare) !== 6) return undefined
  const compressed = bare.split('::')
  if (compressed.length > 2) return undefined
  const left = parseIpv6Group(compressed[0]!)
  if (left === undefined) return undefined
  if (compressed.length === 1) return left.length === 8 ? left : undefined
  const right = parseIpv6Group(compressed[1]!)
  if (right === undefined) return undefined
  const zeros = 8 - left.length - right.length
  if (zeros < 0) return undefined
  return [...left, ...Array<number>(zeros).fill(0), ...right]
}

const isIpv4Mapped = (h: readonly number[]): boolean =>
  h[0] === 0 && h[1] === 0 && h[2] === 0 && h[3] === 0 && h[4] === 0 && h[5] === 0xffff

/** Whether an IP literal is an unspecified (all-interfaces) address in IPv4, IPv6, or IPv4-mapped IPv6 form. */
export const isUnspecifiedAddress = (address: string): boolean => {
  const bare = address.trim().replace(/^\[|\]$/g, '').toLowerCase()
  if (bare === ALL_INTERFACES_BIND) return true
  const h = parseIpv6Hextets(bare)
  if (h === undefined) return false
  return h.every(part => part === 0) || (isIpv4Mapped(h) && h[6] === 0 && h[7] === 0)
}

/** Whether a socket peer address is this machine's loopback, as IPv6 or as IPv4 (mapped or not). */
export const isLoopbackAddress = (address: string): boolean => {
  const bare = address.trim().replace(/^\[|\]$/g, '').toLowerCase()
  if (isIP(bare) === 4) return bare.startsWith('127.')
  const h = parseIpv6Hextets(bare)
  if (h === undefined) return false
  const isIpv6Loopback = h[0] === 0 && h[1] === 0 && h[2] === 0 && h[3] === 0
    && h[4] === 0 && h[5] === 0 && h[6] === 0 && h[7] === 1
  return isIpv6Loopback || (isIpv4Mapped(h) && (h[6]! >> 8) === 127)
}

const LOCAL_HOST_NAMES = new Set(['localhost', '127.0.0.1', '[::1]'])
const BUILT_IN_ALLOWED_HOSTS = ['host.docker.internal']

const splitHostPort = (header: string): string => {
  const trimmed = header.trim().toLowerCase()
  if (trimmed.startsWith('[')) return trimmed.replace(/\]:\d+$/, ']')
  return trimmed.replace(/:\d+$/, '')
}

/**
 * The Host header a request may carry. Local names are always accepted. With network access on,
 * IP literals, Docker's host name, Tailscale MagicDNS names, and configured names are accepted as
 * well. Anything else is refused, which is what defeats DNS rebinding from a browser.
 */
export const isAllowedHostHeader = (header: string | undefined, network: NetworkAccess): boolean => {
  if (header === undefined) return false
  const host = splitHostPort(header)
  if (LOCAL_HOST_NAMES.has(host)) return true
  if (!network.enabled) return false
  if (isIP(host.replace(/^\[|\]$/g, '')) !== 0) return true
  if (BUILT_IN_ALLOWED_HOSTS.includes(host)) return true
  if (host.endsWith('.ts.net')) return true
  return network.allowedHosts.some(allowed => allowed.trim().toLowerCase() === host)
}

type KeyHeaders = { readonly authorization?: string; readonly 'x-api-key'?: string }

/** Whether a request presents the configured key, as a bearer token or `x-api-key`. */
export const presentsNetworkKey = (headers: KeyHeaders, network: NetworkAccess): boolean => {
  if (Option.isNone(network.apiKey)) return false
  const bearer = headers.authorization?.match(/^Bearer\s+(.+)$/i)?.[1]?.trim()
  const presented = bearer ?? headers['x-api-key']?.trim()
  return presented !== undefined && constantTimeEqual(presented, network.apiKey.value)
}

/** Whether a remote inference request carries the configured key, when one is required. */
export const authorizesRemoteInference = (headers: KeyHeaders, network: NetworkAccess): boolean =>
  !network.requireApiKey || presentsNetworkKey(headers, network)

/**
 * The Host rule for a request. In a container, other containers reach the service by names nobody can
 * list ahead of time, such as a compose service name. A DNS-rebinding page can't know the network
 * access key, so in a container a request that presents it is admitted under any Host.
 */
export const admitsRequestHost = (headers: KeyHeaders & { readonly host?: string }, network: NetworkAccess, container: boolean): boolean =>
  isAllowedHostHeader(headers.host, network) || (container && network.enabled && presentsNetworkKey(headers, network))

const constantTimeEqual = (a: string, b: string): boolean => {
  const left = Buffer.from(a)
  const right = Buffer.from(b)
  if (left.length !== right.length) return false
  let difference = 0
  for (let index = 0; index < left.length; index += 1) difference |= left[index]! ^ right[index]!
  return difference === 0
}
