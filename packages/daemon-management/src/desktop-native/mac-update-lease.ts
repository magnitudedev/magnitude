import { Context, Effect, Layer, Option, Schema, Scope } from "effect"
import { createRequire } from "node:module"

export class MacUpdateAdmissionFailed extends Schema.TaggedError<MacUpdateAdmissionFailed>()("MacUpdateAdmissionFailed", {}) {
  override get message() { return "The application installation could not be locked safely." }
}
export class MacUpdateInstallationBusy extends Schema.TaggedError<MacUpdateInstallationBusy>()("MacUpdateInstallationBusy", {}) {
  override get message() { return "Magnitude is using this installation. Stop the running application before installing an update." }
}
export type MacInstallationReadOnlyReason = "NotOwner" | "NotWritable" | "UnsafeLocation" | "AdmissionUnavailable"
export type MacInstallationLeaseStatus =
  | { readonly _tag: "Writable" }
  | { readonly _tag: "ReadOnly"; readonly reason: MacInstallationReadOnlyReason }
export interface MacInstallationLease {
  readonly status: MacInstallationLeaseStatus
  readonly validate: Effect.Effect<void, MacUpdateAdmissionFailed>
}
export const MAC_UPDATE_LEASE_DESCRIPTOR = "MAGNITUDE_MAC_UPDATE_LEASE_FD"
export interface MacExclusiveInstallationLease {
  readonly bundle: string
  readonly validate: Effect.Effect<void, MacUpdateAdmissionFailed>
  readonly replaceProcess: (executable: string, args: readonly string[], environment: Readonly<Record<string, string | undefined>>) => Effect.Effect<never, MacUpdateAdmissionFailed>
}
export interface MacUpdateAdmission {
  readonly shared: (bundle: string) => Effect.Effect<Option.Option<MacInstallationLease>, MacUpdateAdmissionFailed, Scope.Scope>
  readonly exclusive: (bundle: string) => Effect.Effect<Option.Option<MacExclusiveInstallationLease>, MacUpdateAdmissionFailed, Scope.Scope>
  readonly adopt: (bundle: string, descriptor: number) => Effect.Effect<MacExclusiveInstallationLease, MacUpdateAdmissionFailed, Scope.Scope>
}
export const MacUpdateAdmission = Context.GenericTag<MacUpdateAdmission>("@magnitudedev/daemon-management/MacUpdateAdmission")

export const macReadOnlyUpdateMessage = (reason: MacInstallationReadOnlyReason): string => {
  switch (reason) {
    case "NotOwner":
      return "Application updates must be installed by the user who owns this Magnitude installation."
    case "NotWritable":
      return "In-place updates require permission to modify the folder containing Magnitude. Ask an administrator to update Magnitude."
    case "UnsafeLocation":
      return "In-place updates are disabled because Magnitude is installed in a world-writable folder. Move Magnitude to Applications to enable updates."
    case "AdmissionUnavailable":
      return "In-place updates are unavailable because this Magnitude installation could not be locked safely."
  }
}

export const macReadOnlyLogMessage = (reason: MacInstallationReadOnlyReason): string => {
  switch (reason) {
    case "NotOwner":
      return "Running Magnitude from an installation owned by another user; in-place updates are disabled."
    case "NotWritable":
      return "Running Magnitude from a non-writable installation folder; in-place updates are disabled."
    case "UnsafeLocation":
      return "Running Magnitude from a world-writable folder; in-place updates are disabled."
    case "AdmissionUnavailable":
      return "Could not lock the macOS application installation; continuing with in-place updates disabled."
  }
}

type NativeReadOnlyReason = "NotOwner" | "NotWritable" | "UnsafeLocation"
interface NativeAcquireResult {
  readonly lease: object | null
  readonly writable: boolean
  readonly reason: NativeReadOnlyReason | null
}
const isNativeReadOnlyReason = (value: unknown): value is NativeReadOnlyReason =>
  value === "NotOwner" || value === "NotWritable" || value === "UnsafeLocation"

const attempt = <A>(run: () => A) => Effect.try({ try: run, catch: () => new MacUpdateAdmissionFailed() })

/** Scope retains installation admission independently of per-user application ownership. */
export const nativeMacUpdateAdmission = (addonPath: string) => Layer.effect(MacUpdateAdmission, Effect.gen(function* () {
  const native = yield* attempt(() => createRequire(import.meta.url)(addonPath) as {
    readonly acquireMacUpdateLease: (bundle: string, exclusive: boolean) => NativeAcquireResult | null
    readonly adoptMacUpdateLease: (bundle: string, descriptor: number) => object
    readonly prepareMacUpdateLeaseExec: (lease: object) => number
    readonly cancelMacUpdateLeaseExec: (lease: object) => void
    readonly replaceProcess: (executable: string, args: readonly string[], environment: readonly string[]) => never
    readonly releaseMacUpdateLease: (lease: object) => void
    readonly validateMacUpdateLease: (lease: object) => void
  })
  const acquire = (bundle: string, exclusive: boolean) => Effect.acquireRelease(
    attempt(() => native.acquireMacUpdateLease(bundle, exclusive)).pipe(
      Effect.flatMap((result): Effect.Effect<
        | { readonly _tag: "Busy" }
        | { readonly _tag: "Acquired"; readonly lease: object | null; readonly status: MacInstallationLeaseStatus },
        MacUpdateAdmissionFailed
      > => {
        if (result === null) return Effect.succeed({ _tag: "Busy" })
        if (result.writable) {
          if (result.lease === null) return Effect.fail(new MacUpdateAdmissionFailed())
          return Effect.succeed({ _tag: "Acquired", lease: result.lease, status: { _tag: "Writable" } })
        }
        if (exclusive || !isNativeReadOnlyReason(result.reason)) {
          if (result.lease !== null) native.releaseMacUpdateLease(result.lease)
          return Effect.fail(new MacUpdateAdmissionFailed())
        }
        return Effect.succeed({ _tag: "Acquired", lease: result.lease, status: { _tag: "ReadOnly", reason: result.reason } })
      }),
    ),
    acquired => Effect.sync(() => { if (acquired._tag === "Acquired" && acquired.lease !== null) native.releaseMacUpdateLease(acquired.lease) }),
  )
  const validate = (lease: object) => attempt(() => native.validateMacUpdateLease(lease))
  const exclusiveLease = (lease: object, bundle: string): MacExclusiveInstallationLease => ({
    bundle,
    validate: validate(lease),
    replaceProcess: (executable, args, environment) => attempt(() => {
      const descriptor = native.prepareMacUpdateLeaseExec(lease)
      try {
        const inherited = { ...environment, [MAC_UPDATE_LEASE_DESCRIPTOR]: String(descriptor) }
        return native.replaceProcess(executable, args, Object.entries(inherited).flatMap(([key, value]) => value === undefined ? [] : [`${key}=${value}`]))
      } finally { native.cancelMacUpdateLeaseExec(lease) }
    }),
  })
  return MacUpdateAdmission.of({
    shared: bundle => acquire(bundle, false).pipe(Effect.map(acquired =>
      acquired._tag === "Busy"
        ? Option.none()
        : Option.some({
            status: acquired.status,
            validate: acquired.lease !== null ? validate(acquired.lease) : Effect.void,
          }),
    )),
    exclusive: bundle => acquire(bundle, true).pipe(Effect.flatMap(acquired => {
      if (acquired._tag === "Busy") return Effect.succeed(Option.none())
      if (acquired.lease === null) return Effect.fail(new MacUpdateAdmissionFailed())
      return Effect.succeed(Option.some(exclusiveLease(acquired.lease, bundle)))
    })),
    adopt: (bundle, descriptor) => Effect.acquireRelease(attempt(() => native.adoptMacUpdateLease(bundle, descriptor)),
      lease => Effect.sync(() => native.releaseMacUpdateLease(lease))).pipe(Effect.map(lease => exclusiveLease(lease, bundle))),
  })
}))

/** Retained by each installed application owner until its service tree has retired. */
export const acquireMacApplicationInstallationLease = (
  bundle: string,
): Effect.Effect<MacInstallationLeaseStatus, MacUpdateInstallationBusy, MacUpdateAdmission | Scope.Scope> => Effect.gen(function* () {
  const admission = yield* MacUpdateAdmission
  const lease = yield* admission.shared(bundle)
  if (Option.isNone(lease)) return yield* new MacUpdateInstallationBusy()
  yield* lease.value.validate
  return lease.value.status
}).pipe(
  Effect.catchTag("MacUpdateAdmissionFailed", () =>
    Effect.succeed<MacInstallationLeaseStatus>({ _tag: "ReadOnly", reason: "AdmissionUnavailable" }),
  ),
)
