import { FileSystem, Path } from "@effect/platform"
import type { PlatformError } from "@effect/platform/Error"
import { Array, Cause, Chunk, Duration, Effect, Layer, Option, Order, type ParseResult, Schema, ScopedCache, Stream } from "effect"
import { SessionConfig } from "@magnitudedev/acn-protocol/schemas/transcript"
import type { AgentEvent } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { SessionId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { GlobalStorage } from "../services/global-storage"
import { enableWal, type SqliteCheckpointIncomplete, type SqliteWalRefused, transaction, userVersion } from "../sqlite/database"
import { type SqliteBinding, type SqliteConnection, SqliteDriver, type SqliteDriverError } from "../sqlite/driver"
import { committedRecord } from "./record"
import {
  SessionRecord,
  SessionStore,
  SessionStoreCorrupt,
  type SessionStoreError,
  SessionStoreIncompatible,
  SessionStoreRejected,
  SessionStoreUnavailable,
  sessionStoreVersion,
} from "./store"
import { decodeStoredEventRow, StoredAgentEvent } from "./stored-event"

// A session file's format has one owner, its `user_version`, which is `sessionStoreVersion` for this
// format. Any addition to the stored shape bumps `sessionStoreVersion` and adds the upgrade from the
// previous format to `upgrades`. A file of a later format is refused as newer.

const tables = ["events", "meta"]

// `events` is a rowid table whose `position` is commit order. `version` is the event type's schema
// version and `created_at` the event's time in epoch ms; `data` is the event's other fields as JSON.
// `meta` holds the session's one record row, written in the transaction of every commit.
const schema = [
  `CREATE TABLE events (
    position   INTEGER PRIMARY KEY AUTOINCREMENT,
    type       TEXT    NOT NULL,
    version    INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    data       TEXT    NOT NULL
  )`,
  `CREATE TABLE meta (
    id            INTEGER PRIMARY KEY CHECK (id = 1),
    title         TEXT    NOT NULL,
    message_count INTEGER NOT NULL,
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL,
    config        TEXT    NOT NULL DEFAULT '{}'
  )`,
]

interface Upgrade {
  readonly tables: ReadonlyArray<string>
  readonly statements: ReadonlyArray<string>
}
type Upgrades<Version extends number, Earlier extends ReadonlyArray<Upgrade> = []> =
  [...Earlier, Upgrade]["length"] extends Version ? Earlier : Upgrades<Version, [...Earlier, Upgrade]>
const upgrades: Upgrades<typeof sessionStoreVersion> = []
const earlier: ReadonlyArray<Upgrade> = upgrades
const formats = [...earlier.map((upgrade) => upgrade.tables), tables]
const stamp = `PRAGMA user_version=${sessionStoreVersion}`

const pragmas = ["PRAGMA busy_timeout=5000", "PRAGMA synchronous=FULL", "PRAGMA secure_delete=ON"]

const append = "INSERT INTO events (type, version, created_at, data) VALUES (?, ?, ?, ?)"
const writeMeta = `INSERT INTO meta (id, title, message_count, created_at, updated_at) VALUES (1, ?, ?, ?, ?)
  ON CONFLICT (id) DO UPDATE SET title = excluded.title, message_count = excluded.message_count, updated_at = excluded.updated_at`
const readMeta = "SELECT title, message_count, created_at, updated_at FROM meta WHERE id = 1"

const configJson = Schema.parseJson(SessionConfig)
const decodeConfig = Schema.decodeUnknown(Schema.Struct({ config: configJson }))
const writeConfig = (db: SqliteConnection, config: SessionConfig) =>
  Effect.flatMap(Schema.encode(configJson)(config), json =>
    db.execute("UPDATE meta SET config = ? WHERE id = 1", [json])).pipe(Effect.asVoid)

const page = 1000
const eventsFile = "events.sqlite"

const Tables = Schema.Array(Schema.Struct({ name: Schema.String }))
const Positioned = Schema.Struct({ position: Schema.Number })
const MetaRow = Schema.Struct({
  title: Schema.String,
  message_count: Schema.Number,
  created_at: Schema.Number,
  updated_at: Schema.Number,
})

type Statement = readonly [sql: string, bindings: readonly SqliteBinding[]]
type DatabaseError = SqliteDriverError | SqliteWalRefused | SqliteCheckpointIncomplete

const raise = <E extends SessionStoreError>(error: E): Effect.Effect<never, E> =>
  Effect.zipRight(Effect.logError("Session store failed", Cause.fail(error)), Effect.fail(error))
const unavailable = (cause: DatabaseError | PlatformError) => raise(new SessionStoreUnavailable({ cause }))
const corrupt = (cause: ParseResult.ParseError) => raise(new SessionStoreCorrupt({ cause }))
const rejected = (cause: ParseResult.ParseError) => raise(new SessionStoreRejected({ cause }))
const failed = (error: DatabaseError | ParseResult.ParseError): Effect.Effect<never, SessionStoreUnavailable | SessionStoreCorrupt> =>
  error._tag === "ParseError" ? corrupt(error) : unavailable(error)

const encodeEvent = (event: AgentEvent) => Effect.catchAll(Schema.encode(StoredAgentEvent)(event), rejected)
const decodeEvents = (rows: ReadonlyArray<unknown>) =>
  Effect.forEach(rows, decodeStoredEventRow).pipe(Effect.catchAll(raise))
const decodePosition = Schema.decodeUnknown(Positioned)
const decodeMeta = Schema.decodeUnknown(Schema.Array(MetaRow))
const decodeRecord = Schema.decodeUnknown(SessionRecord)

const checkFormat = (db: SqliteConnection) => transaction(db, Effect.gen(function* () {
  const found = yield* userVersion(db)
  const present = yield* db.query("SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name").pipe(
    Effect.flatMap(Schema.decodeUnknown(Tables)),
    Effect.map((rows) => rows.map(({ name }) => name)),
  )
  const apply = (statements: ReadonlyArray<string>) => Effect.forEach([...statements, stamp], (sql) => db.execute(sql), { discard: true })
  if (found === 0 && present.length === 0) return yield* apply(schema)
  const recognised = Option.exists(Array.get(formats, found - 1), (expected) =>
    expected.length === present.length && expected.every((table) => present.includes(table)))
  if (!recognised) return yield* new SessionStoreIncompatible({ reason: { _tag: "Format", format: { version: found, tables: present } } })
  // Development builds wrote v1 before meta.config existed. Keep those conversations readable.
  if ((yield* db.query("SELECT name FROM pragma_table_info('meta') WHERE name = 'config'")).length === 0) {
    yield* db.execute("ALTER TABLE meta ADD COLUMN config TEXT NOT NULL DEFAULT '{}'")
  }
  if (found < sessionStoreVersion) yield* apply(earlier.slice(found - 1).flatMap((upgrade) => upgrade.statements))
})).pipe(Effect.catchAll((error): Effect.Effect<never, SessionStoreError> => {
  switch (error._tag) {
    case "SessionStoreIncompatible":
      return raise(error)
    case "SqliteDriverNotADatabase":
      return raise(new SessionStoreIncompatible({ reason: { _tag: "NotADatabase" } }))
    default:
      return failed(error)
  }
}))

interface Opened {
  readonly db: SqliteConnection
  readonly lock: Effect.Semaphore
}

/** `SessionStore` over one file per session. A session's file opens on first use and closes after idling. */
export const SessionStoreLive = Layer.scoped(
  SessionStore,
  Effect.gen(function* () {
    const storage = yield* GlobalStorage
    const driver = yield* SqliteDriver
    const fs = yield* FileSystem.FileSystem
    const path = yield* Path.Path
    const root = storage.paths.sessionsRoot
    const directory = (id: SessionId) => path.join(root, id)
    const file = (id: SessionId) => path.join(directory(id), eventsFile)

    const connections = yield* ScopedCache.make({
      capacity: 256,
      timeToLive: Duration.minutes(10),
      lookup: (id: SessionId) => Effect.gen(function* () {
        yield* fs.makeDirectory(directory(id), { recursive: true }).pipe(Effect.catchAll(unavailable))
        const db = yield* driver.open(file(id), { create: true }).pipe(Effect.catchAll(unavailable))
        yield* Effect.forEach(pragmas, (sql) => db.execute(sql), { discard: true }).pipe(Effect.catchAll(unavailable))
        yield* checkFormat(db)
        yield* enableWal(db).pipe(Effect.catchAll(failed))
        return { db, lock: yield* Effect.makeSemaphore(1) } satisfies Opened
      }),
    })

    const opened = (id: SessionId) => connections.get(id).pipe(Effect.tapError(() => connections.invalidate(id)))
    const use = <A, E>(id: SessionId, f: (db: SqliteConnection) => Effect.Effect<A, E>) =>
      Effect.scoped(Effect.flatMap(opened(id), ({ db, lock }) => lock.withPermits(1)(f(db))))
    const atomically = <A>(id: SessionId, f: (db: SqliteConnection) => Effect.Effect<A, DatabaseError | ParseResult.ParseError>) =>
      use(id, (db) => Effect.catchAll(transaction(db, f(db)), failed))

    const recordOf = (id: SessionId, db: SqliteConnection) => db.query(readMeta).pipe(
      Effect.flatMap(decodeMeta),
      Effect.flatMap((rows) => Effect.transposeMapOption(Array.head(rows), (row) => decodeRecord({
        id,
        title: row.title,
        messageCount: row.message_count,
        time: { created: row.created_at, updated: row.updated_at },
      }))),
    )

    const exists = (id: SessionId) => fs.exists(file(id)).pipe(Effect.catchAll(unavailable))

    const record = (id: SessionId) => Effect.flatMap(exists(id), (present) => present
      ? use(id, (db) => Effect.catchAll(recordOf(id, db), failed))
      : Effect.succeed(Option.none<SessionRecord>()))

    return SessionStore.of({
      directory,
      getConfig: (id) => use(id, db => db.query("SELECT config FROM meta WHERE id = 1").pipe(
        Effect.flatMap(rows => decodeConfig(rows[0])), Effect.map(row => row.config), Effect.catchAll(failed),
      )),
      setConfig: (id, config) => atomically(id, db => writeConfig(db, config)),
      session: (id) => ({
        commit: (events, config) => Effect.gen(function* () {
          const rows = yield* Effect.forEach(events, encodeEvent)
          yield* atomically(id, (db) => Effect.gen(function* () {
            const next = committedRecord(id, yield* recordOf(id, db), events)
            const statements: Statement[] = rows.map((row) => [append, [row.type, row.version, row.created_at, row.data]])
            if (Option.isSome(next)) {
              const encoded = yield* Schema.encode(SessionRecord)(next.value)
              statements.push([writeMeta, [encoded.title, encoded.messageCount, encoded.time.created, encoded.time.updated]])
            }
            yield* Effect.forEach(statements, ([sql, bindings]) => db.execute(sql, bindings), { discard: true })
            if (config) yield* writeConfig(db, config)
          }))
        }),
        read: Stream.unwrap(Effect.map(exists(id), (present) => present
          ? Stream.paginateChunkEffect(0, (after) =>
              use(id, (db) => Effect.catchAll(db.query(`SELECT position, type, version, created_at, data FROM events WHERE position > ? ORDER BY position LIMIT ${page}`, [after]), unavailable)).pipe(
                Effect.flatMap((rows) => Effect.all([
                  decodeEvents(rows),
                  rows.length < page
                    ? Effect.succeed(Option.none<number>())
                    : Effect.map(decodePosition(rows[rows.length - 1]), ({ position }) => Option.some(position)).pipe(Effect.catchAll(corrupt)),
                ])),
                Effect.map(([events, next]) => [Chunk.fromIterable(events), next] as const),
              ))
          : Stream.empty)),
      }),
      record,
      page: ({ offset, limit }) => Effect.gen(function* () {
        const present = yield* fs.exists(root).pipe(Effect.catchAll(unavailable))
        if (!present) return []
        const names = yield* fs.readDirectory(root).pipe(Effect.catchAll(unavailable))
        const ids = names.filter((name) => !name.startsWith(".")).map((name) => SessionId.make(name))
        const records = yield* Effect.forEach(ids, (id) => record(id).pipe(
          Effect.catchAll((error) => Effect.as(Effect.logWarning("Skipped an unreadable session").pipe(Effect.annotateLogs({ session: id, error: error._tag })), Option.none<SessionRecord>())),
        ), { concurrency: 8 })
        const byActivity = Order.reverse(Order.mapInput(Order.number, (record: SessionRecord) => record.time.updated.epochMillis))
        return Array.sort(Array.getSomes(records), byActivity).slice(offset, offset + limit)
      }),
      delete: (id) => Effect.gen(function* () {
        yield* connections.invalidate(id)
        yield* fs.remove(directory(id), { recursive: true }).pipe(
          Effect.catchIf((error) => error._tag === "SystemError" && error.reason === "NotFound", () => Effect.void),
          Effect.catchAll(unavailable),
        )
      }),
    })
  })
)
