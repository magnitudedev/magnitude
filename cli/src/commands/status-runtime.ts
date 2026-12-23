import { applicationDataDirectory, desktopApplication, desktopIsolatedProfile, desktopServiceOrigin, readDesktopLoginStartup, updateDesktopApplication } from "../server/application"
import { containerUpdateNotice } from "@magnitudedev/daemon-management/application-update"
import { readServerReach, renderServerReach, type ServerReach } from "../server/server-reach"
import { formatLocalModelDisplayName, localModelResidency } from "@magnitudedev/client-common"
import type { ApplicationOwner } from "@magnitudedev/sdk/desktop-host"
import { Command, CommandExecutor, FetchHttpClient, FileSystem, HttpClient, HttpClientResponse } from "@effect/platform"
import { BunContext } from "@effect/platform-bun"
import { Clock, Effect, Option } from "effect"
import { AcnHealthResponseSchema, type AcnHealthResponse } from "@magnitudedev/sdk"
import { isIP } from "node:net"
import { userInfo } from "node:os"
import { existingAcnConnection } from "../server/acn-connection"
import { runCommand } from "./output"

interface ActiveModel {
  readonly displayName: string
  readonly status: "Loading" | "Ready" | "Stopping"
}

interface ServiceStatusPresentation {
  readonly status: "Stopped" | "Starting" | "Ready" | "Stopping" | "Failed" | "CleanupFailed"
  readonly address: string
  readonly version: Option.Option<string>
  readonly pinnedVersion?: Option.Option<string>
  readonly startsAutomaticallyOnLogin: Option.Option<boolean>
  readonly activeModel: { readonly _tag: "Unavailable" } | { readonly _tag: "Observed"; readonly model: Option.Option<ActiveModel> }
  readonly owner: Option.Option<ApplicationOwner>
  readonly reach: Option.Option<ServerReach>
  readonly elsewhere: Option.Option<Elsewhere>
  readonly retrying: Option.Option<StartupRetry>
  readonly imageNotice: Option.Option<string>
}

/** A startup step that failed and runs again on its own, as the service reported it when status was read. */
interface StartupRetry {
  readonly message: string
  readonly inSeconds: number
}

const startupRetry = (health: AcnHealthResponse, now: number): Option.Option<StartupRetry> =>
  health.state._tag === "Starting"
    ? Option.map(health.state.retry, retry => ({ message: retry.message, inSeconds: Math.max(0, Math.ceil((retry.retryAtMillis - now) / 1000)) }))
    : Option.none()

/**
 * A service answering on this profile's port that this account can't observe or control: another
 * account's, when the system says whose it is, or otherwise just one outside this profile.
 */
export type Elsewhere = { readonly _tag: "OtherAccount"; readonly account: string } | { readonly _tag: "Unknown" }

/** The uid that owns the socket listening on a loopback or wildcard address at `port`, from `/proc/net/tcp` or `tcp6`. */
export const listeningUid = (table: string, port: number): Option.Option<number> => {
  const hexPort = port.toString(16).toUpperCase().padStart(4, "0")
  const row = table.split("\n").map(line => line.trim().split(/\s+/))
    .find(fields => fields[1]?.endsWith(`:${hexPort}`) && fields[3] === "0A" && fields[7] !== undefined)
  return Option.fromNullable(row?.[7]).pipe(Option.map(Number), Option.filter(Number.isInteger))
}

/** Who owns the service answering on the port, where the system says: Linux's socket table. */
const portAccount = Effect.gen(function* () {
  const fs = yield* FileSystem.FileSystem
  const read = (path: string) => fs.readFileString(path).pipe(Effect.orElseSucceed(() => ""))
  if (process.platform !== "linux") return Option.none<string>()
  const port = Number(new URL(desktopServiceOrigin).port)
  const tables = [yield* read("/proc/net/tcp"), yield* read("/proc/net/tcp6")]
  const owner = Option.firstSomeOf(tables.map(table => listeningUid(table, port)))
  if (Option.isNone(owner)) return Option.none<string>()
  if (owner.value === process.getuid?.()) return Option.some(userInfo().username)
  const executor = yield* CommandExecutor.CommandExecutor
  const name = (yield* executor.string(Command.make("/usr/bin/id", "-un", String(owner.value))).pipe(Effect.orElseSucceed(() => ""))).trim()
  return Option.some(name || `uid ${owner.value}`)
})

/**
 * The service answering on this computer's own port when this account has no application of its
 * own: another account's app, `serve` or server. Isolated profiles use their own ports, so they
 * never mistake another Magnitude on the default port for theirs. One this account runs isn't elsewhere.
 */
const readElsewhere: Effect.Effect<Option.Option<{ readonly health: AcnHealthResponse; readonly elsewhere: Elsewhere }>> = desktopIsolatedProfile ? Effect.succeed(Option.none()) : Effect.gen(function* () {
  const response = yield* HttpClient.get(`${desktopServiceOrigin}/health`)
  const health = yield* HttpClientResponse.schemaBodyJson(AcnHealthResponseSchema)(response)
  const account = yield* portAccount
  if (Option.contains(account, userInfo().username)) return Option.none<{ readonly health: AcnHealthResponse; readonly elsewhere: Elsewhere }>()
  const elsewhere: Elsewhere = Option.match(account, { onNone: () => ({ _tag: "Unknown" }), onSome: account => ({ _tag: "OtherAccount", account }) })
  return Option.some({ health, elsewhere })
}).pipe(Effect.scoped, Effect.timeout("2 seconds"), Effect.orElseSucceed(() => Option.none()), Effect.provide([FetchHttpClient.layer, BunContext.layer]))

const readActiveModel = Effect.scoped(Effect.gen(function* () {
  const connection = yield* existingAcnConnection
  const catalog = yield* connection.client.models.getCatalog({})
  if (catalog._tag === "Initializing") return { _tag: "Unavailable" } as const
  for (const entry of catalog.models) {
    if (entry._tag !== "Local") continue
    const model = entry.product
    const residency = Option.getOrUndefined(localModelResidency(model))
    if (residency === undefined) continue
    if (residency._tag !== "Requested"
      && residency._tag !== "Loading"
      && residency._tag !== "Ready"
      && residency._tag !== "Stopping") continue
    return { _tag: "Observed", model: Option.some({
      displayName: formatLocalModelDisplayName(model),
      status: residency._tag === "Requested" ? "Loading" as const : residency._tag,
    }) } as const
  }
  return { _tag: "Observed", model: Option.none<ActiveModel>() } as const
}))

const ownStatus = desktopApplication.observe.pipe(
  Effect.map(Option.some),
  Effect.catchTag("ApplicationControlUnavailable", () => Effect.succeed(Option.none())),
  Effect.flatMap((snapshot) => {
    const origin = Option.isSome(snapshot) ? snapshot.value.endpoint : desktopServiceOrigin
    const address = new URL(origin).host
    const state = Option.isSome(snapshot) ? snapshot.value.service : undefined
    const activeModel = state?._tag === "Ready" ? readActiveModel.pipe(
      Effect.timeout("2 seconds"),
      Effect.orElseSucceed(() => ({ _tag: "Unavailable" } as const)),
    ) : Effect.succeed({ _tag: "Unavailable" } as const)
    const reach = state?._tag === "Ready" ? applicationDataDirectory.pipe(
      Effect.flatMap(dataDirectory => readServerReach({ endpoint: origin, dataDirectory, service: false })), Effect.option)
      : Effect.succeed(Option.none<ServerReach>())
    const updateStatus = Option.isSome(snapshot) ? updateDesktopApplication("status").pipe(
      Effect.map(result => Option.some(result.state)),
      Effect.timeout("2 seconds"), Effect.orElseSucceed(() => Option.none())) : Effect.succeed(Option.none())
    return Effect.all({ model: activeModel, reach, updateStatus, now: Clock.currentTimeMillis, login: Option.isSome(snapshot) && snapshot.value.owner._tag === "Desktop" ? readDesktopLoginStartup.pipe(Effect.map(state => state._tag === "Enabled" ? Option.some(true) : state._tag === "Disabled" ? Option.some(false) : Option.none<boolean>()), Effect.orElseSucceed(() => Option.none<boolean>())) : Effect.succeed(Option.none<boolean>()) }, { concurrency: "unbounded" }).pipe(Effect.map(({ model, login, reach, updateStatus, now }): ServiceStatusPresentation => {
      const imageNotice = Option.flatMap(updateStatus, state =>
        state.transfer._tag === "ImageAvailable" ? Option.some(containerUpdateNotice(state.transfer.version, state.transfer.image)) : Option.none<string>())
      const pinnedVersion = Option.flatMap(updateStatus, state =>
        state.preference._tag === "Known" ? state.preference.pinnedVersion : Option.none<string>())
      return {
        status: state?._tag ?? "Stopped", address,
        version: state?._tag === "Ready" ? Option.some(String(state.health.version)) : Option.none(),
        pinnedVersion,
        startsAutomaticallyOnLogin: login, activeModel: model,
        owner: Option.map(snapshot, value => value.owner), reach, elsewhere: Option.none(), imageNotice,
        retrying: state?._tag === "Starting" ? Option.flatMap(state.health, health => startupRetry(health, now)) : Option.none(),
      }
    }))
  }),
)

const publicServiceStatus = ownStatus.pipe(Effect.flatMap(status => Option.isSome(status.owner) ? Effect.succeed(status)
  : Effect.all([readElsewhere, Clock.currentTimeMillis]).pipe(Effect.map(([found, now]) => Option.match(found, {
    onNone: () => status,
    onSome: ({ health, elsewhere }): ServiceStatusPresentation => ({
      ...status, status: health.state._tag, version: Option.some(String(health.version)),
      elsewhere: Option.some(elsewhere), retrying: startupRetry(health, now),
    }),
  })))))

const ownerName = (status: ServiceStatusPresentation) => Option.match(status.owner, {
  onNone: () => Option.match(status.elsewhere, { onNone: () => "None",
    onSome: other => other._tag === "OtherAccount" ? `Another account (${other.account})` : "Not this profile" }), onSome: owner => owner._tag })

/** With network access active the service also listens on all interfaces or its configured address, as ACN resolves it. */
const listeningAddress = (status: ServiceStatusPresentation) => {
  const network = Option.getOrUndefined(Option.flatMap(status.reach, reach => reach.network))
  if (!network?.enabled || network.pending) return status.address
  const configured = Option.getOrUndefined(network.bind)?.trim()
  if (configured === undefined || isIP(configured) === 0 || configured === "0.0.0.0" || configured === "::") return `*:${network.port} (all interfaces)`
  return `${status.address}, ${isIP(configured) === 6 ? `[${configured}]` : configured}:${network.port}`
}

export const renderStatus = (status: ServiceStatusPresentation): string => [
  "Magnitude service",
  `  Runtime         ${status.status}`,
  ...Option.match(status.retrying, { onNone: () => [], onSome: retry => [
    `  Retrying        ${retry.message} Trying again ${retry.inSeconds === 0 ? "now" : `in ${retry.inSeconds} s`}.`] }),
  `  Owner           ${ownerName(status)}`,
  ...(Option.isSome(status.owner) && status.owner.value._tag === "Desktop" ? [
    `  Tray            ${status.owner.value.tray._tag === "Unavailable" ? `Unavailable · ${status.owner.value.tray.message}` : status.owner.value.tray._tag}`,
    `  Starts at login ${Option.match(status.startsAutomaticallyOnLogin, { onNone: () => "Unavailable", onSome: value => value ? "Yes" : "No" })}`,
  ] : []),
  ...(Option.isSome(status.version) ? (() => {
    const runningVersion = status.version.value
    return [
      `  Version         ${Option.match(status.pinnedVersion ?? Option.none(), {
        onNone: () => runningVersion,
        onSome: pinned => pinned === runningVersion ? `${runningVersion} (pinned)` : `${runningVersion} (pinned to ${pinned})`,
      })}`,
      `  Address         ${listeningAddress(status)}`,
    ]
  })() : []),
  ...(status.status === "Ready" ? [`  Active model    ${status.activeModel._tag === "Unavailable" ? "Unavailable" : Option.match(status.activeModel.model, {
    onNone: () => "None",
    onSome: (model) => model.status === "Ready"
      ? model.displayName
      : `${model.displayName} - ${model.status}`,
  })}`] : []),
  ...Option.match(status.reach, { onNone: () => [], onSome: reach => ["", ...renderServerReach(reach).map(line => `  ${line}`)] }),
  ...Option.match(status.imageNotice, { onNone: () => [], onSome: notice => ["", notice] }),
  ...Option.match(status.elsewhere, { onNone: () => [], onSome: other => other._tag === "OtherAccount" ? ["",
    `Magnitude is running on this computer for another account (${other.account}). This account can't see or control it;`,
    "that account can quit it."]
    : ["", "Another Magnitude is answering on this computer's port, outside this profile. This account can't see or control it."] }),
  ...(Option.isNone(status.owner) && Option.isNone(status.elsewhere) ? [
    "", "Not running", "Run `magnitude serve`, or open the Magnitude desktop app if it's installed.",
  ] : []),
  "",
].join("\n")

export const runStatus = () => runCommand({
  effect: publicServiceStatus,
  render: status => renderStatus(status),
})
