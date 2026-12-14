import { CommandExecutor, FetchHttpClient, HttpClient } from "@effect/platform"
import { BunContext } from "@effect/platform-bun"
import { Effect, Layer } from "effect"
import { join } from "node:path"
import { harnessCommandExecutor, makeHarnessConnectionService, resolveHarnessConnectionPaths } from "@magnitudedev/harness-connections"
import { BunSqliteDriverLayer } from "@magnitudedev/storage/sqlite/bun"
import { desktopApplication, desktopDataDirectory, desktopIsolatedProfile, desktopServiceOrigin } from "./application"
import { NoServiceRunning } from "./acn-connection"

const activeLocalServiceOrigin = desktopApplication.observe.pipe(
  Effect.map(snapshot => snapshot.endpoint),
  Effect.orElseSucceed(() => desktopServiceOrigin),
)

/**
 * Connecting needs the models the service on this machine offers. It is reached on loopback, not
 * through the owner socket, which a new member of the server's group cannot use until they log in again.
 */
export const requireLocalService = activeLocalServiceOrigin.pipe(
  Effect.flatMap(origin => HttpClient.get(`${origin}/health`)),
  Effect.timeout("3 seconds"), Effect.asVoid, Effect.mapError(() => new NoServiceRunning()), Effect.provide(FetchHttpClient.layer))

/**
 * Harness connections for the person running the CLI, written by this process into their own home
 * and pointing at the service on this machine. The service may run as another account (the Linux
 * server's `magnitude` user), so it never writes them for the CLI.
 */
export const localHarnessConnections = Effect.gen(function* () {
  const environment = Object.fromEntries(Object.entries(process.env).filter((entry): entry is [string, string] => entry[1] !== undefined))
  const executor = yield* harnessCommandExecutor(environment)
  const serviceEndpoint = yield* activeLocalServiceOrigin
  return yield* makeHarnessConnectionService({
    paths: yield* resolveHarnessConnectionPaths(desktopIsolatedProfile ? join(desktopDataDirectory, "harness-home") : undefined, environment),
    serviceEndpoint,
  }).pipe(Effect.provideService(CommandExecutor.CommandExecutor, executor))
}).pipe(Effect.provide(Layer.mergeAll(BunContext.layer, FetchHttpClient.layer, BunSqliteDriverLayer)))
