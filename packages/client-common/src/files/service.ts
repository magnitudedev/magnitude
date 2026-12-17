/**
 * Host files as observed by the file panel: resolve and read queries kept
 * fresh by `WatchFile`. Freshness is a dependency of observation — the watch
 * for a file is open exactly while one of its queries is observed — so no
 * component mounts a watch and no selection is tracked here.
 */
import { Atom, Registry } from "@effect-atom/atom-react"
import type { RpcClientError } from "@effect/rpc/RpcClientError"
import { Context, Effect, Fiber, Layer, Option, Runtime, Stream } from "effect"
import { Key, QueryClient, Subscription, type Query } from "@magnitudedev/effect-query"
import { Files as FilesBoundary } from "../operations"
import { type ReadFileFormat, type ReadFileResult, type ResolvePathResult } from "@magnitudedev/sdk"
import { ClientEffectQuery } from "../state/client-effect-query"

export interface FileInput {
  readonly cwd: string
  readonly path: string
}

/** A read of a file: its format, and the page from `offset`, at most `limit` bytes when given. */
export interface ReadInput extends FileInput {
  readonly format: ReadFileFormat
  readonly offset: number
  readonly limit: Option.Option<number>
}

const MAX_MEMOIZED_ENTRIES = 256

/** Bounded LRU memoization so long-running sessions never leak atoms indefinitely. */
const memoized = <Input, A extends object>(
  key: (input: Input) => string,
  make: (input: Input) => A,
  maxEntries = MAX_MEMOIZED_ENTRIES,
) => {
  const entries = new Map<string, A>()
  return (input: Input): A => {
    const id = key(input)
    const existing = entries.get(id)
    if (existing !== undefined) {
      // Refresh recency
      entries.delete(id)
      entries.set(id, existing)
      return existing
    }
    const created = make(input)
    entries.set(id, created)
    if (entries.size > maxEntries) {
      const oldest = entries.keys().next().value
      if (oldest !== undefined) entries.delete(oldest)
    }
    return created
  }
}

const makeFiles = Effect.gen(function* () {
  const effectQuery = yield* ClientEffectQuery
  const queryClient = yield* QueryClient.QueryClient
  const runtime = yield* Effect.runtime<Registry.AtomRegistry>()
  const runFork = Runtime.runFork(runtime)

  const matchesFile = (key: unknown, input: FileInput): boolean =>
    typeof key === "object"
    && key !== null
    && "cwd" in key
    && "path" in key
    && (key as { readonly cwd: unknown }).cwd === input.cwd
    && (key as { readonly path: unknown }).path === input.path

  /** Invalidates only the ReadFile and ResolvePath queries scoped to the watched `{ cwd, path }`. */
  const invalidateFile = (input: FileInput) =>
    queryClient.invalidate({ ...FilesBoundary.ReadFile.match(), predicate: (entry) => matchesFile(entry.key, input) }).pipe(
      Effect.zipRight(queryClient.invalidate({ ...FilesBoundary.ResolvePath.match(), predicate: (entry) => matchesFile(entry.key, input) })),
    )

  /**
   * Open while observed: drains `WatchFile` for the file into scoped invalidation, and
   * rereads on every (re)connection since events may have been missed.
   */
  const watch = memoized(
    (input: FileInput) => Key.canonical(input),
    (input: FileInput) => Atom.make((get): void => {
      const subscription = effectQuery.Files.WatchFile(input)
      const invalidate = invalidateFile(input)
      let attempt = 0
      get.subscribe(subscription, (state) => {
        if (state.attempt === attempt) return
        attempt = state.attempt
        if (attempt > 1) runFork(invalidate)
      }, { immediate: true })
      const fiber = runFork(Subscription.events(subscription).pipe(
        Stream.runForEach(() => invalidate),
      ))
      get.addFinalizer(() => {
        runFork(Fiber.interrupt(fiber))
      })
    }),
  )

  const resolve = memoized(
    (input: FileInput) => Key.canonical(input),
    (input: FileInput): Atom.Atom<Query.State<ResolvePathResult, Query.Error<typeof FilesBoundary.ResolvePath> | RpcClientError>> =>
      Atom.make((get) => {
        get(watch(input))
        return get(effectQuery.Files.ResolvePath({ ...input, checkExists: true }))
      }),
  )

  const read = memoized(
    (input: ReadInput) => Key.canonical({ ...input, limit: Option.getOrNull(input.limit) }),
    (input: ReadInput): Atom.Atom<Query.State<ReadFileResult, Query.Error<typeof FilesBoundary.ReadFile> | RpcClientError>> =>
      Atom.make((get) => {
        get(watch({ cwd: input.cwd, path: input.path }))
        return get(effectQuery.Files.ReadFile(input))
      }),
  )

  return {
    /** Resolution of `path` against `cwd`, live while observed. */
    resolve,
    /** Content of `path` under `cwd`, live while observed. */
    read,
  }
})

export interface Files extends Effect.Effect.Success<typeof makeFiles> {}

export const Files = Context.GenericTag<Files>("client/Files")

export const FilesLive = Layer.scoped(Files, makeFiles)
