import { homedir } from "node:os"
import { FileSystem, Path } from "@effect/platform"
import type { PlatformError } from "@effect/platform/Error"
import { Array, Cause, Chunk, Duration, Effect, Layer, Option, Order, type ParseResult, Schema, ScopedCache, Stream } from "effect"
import { SessionConfig } from "@magnitudedev/acn-protocol/schemas/transcript"
import type { AgentEvent } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { SessionId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { DirectoryPathSchema } from "@magnitudedev/acn-protocol/schemas/paths"
import { GlobalStorage } from "../services/global-storage"
import { enableWal, type SqliteCheckpointIncomplete, type SqliteWalRefused, transaction, userVersion } from "../sqlite/database"
import { type SqliteBinding, type SqliteConnection, SqliteDriver, type SqliteDriverError } from "../sqlite/driver"
import { committedRecord } from "./record"
import {
  SessionConfigConflict,
  SessionRecord,
  SessionStore,
  SessionStoreCorrupt,
  type SessionStoreError,
  SessionStoreIncompatible,
  SessionStoreRejected,
  SessionStoreUnavailable,
  isSessionStoreError,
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
const metaV2 = `CREATE TABLE meta (
    id            INTEGER PRIMARY KEY CHECK (id = 1),
    title         TEXT    NOT NULL,
    message_count INTEGER NOT NULL,
    created_at    INTEGER NOT NULL,
    updated_at    INTEGER NOT NULL,
    reply_id      TEXT,
    config        TEXT    NOT NULL
  )`
const schema = [
  `CREATE TABLE events (
    position   INTEGER PRIMARY KEY AUTOINCREMENT,
    type       TEXT    NOT NULL,
    version    INTEGER NOT NULL,
    created_at INTEGER NOT NULL,
    data       TEXT    NOT NULL
  )`,
  metaV2,
]

interface Upgrade {
  readonly tables: ReadonlyArray<string>
  readonly apply: (db: SqliteConnection) => Effect.Effect<void, DatabaseError | ParseResult.ParseError>
}
type Upgrades<Version extends number, Earlier extends ReadonlyArray<Upgrade> = []> =
  [...Earlier, Upgrade]["length"] extends Version ? Earlier : Upgrades<Version, [...Earlier, Upgrade]>
// The current reply is the final step's nonempty text of a successfully completed turn.
// Only run this reverse scan on turn completion and v1 upgrade, never when listing chats.
const cacheReply = `UPDATE meta SET reply_id = (
  SELECT json_extract(t.data, '$.turnId') FROM events t
  WHERE t.position = (SELECT max(position) FROM events WHERE type IN ('turn_started','turn_ended'))
    AND t.type = 'turn_ended' AND json_extract(t.data, '$.outcome.type') = 'completed'
    AND json_extract(t.data, '$.outcome.limit') IS NULL
    AND EXISTS (SELECT 1 FROM events o WHERE o.position > (SELECT max(position) FROM events WHERE type IN ('step_started','turn_started'))
      AND o.type='step_output' AND json_extract(o.data,'$.part')='text'
      AND length(trim(json_extract(o.data,'$.text'),char(9,10,13,32)))>0)
) WHERE id=1`

const upgrades: Upgrades<typeof sessionStoreVersion> = [{
  tables,
  apply: db => Effect.gen(function* () {
    // Both development variants used v1. Preserve existing selections, including read-only.
    const [legacy] = yield* db.query("SELECT * FROM meta WHERE id=1")
    const { config } = yield* Schema.decodeUnknown(Schema.Struct({ config: Schema.optional(Schema.String) }))(legacy ?? {})
    yield* db.execute("ALTER TABLE meta RENAME TO legacy_meta")
    yield* db.execute(metaV2)
    yield* db.execute(`INSERT INTO meta(id,title,message_count,created_at,updated_at,config)
      SELECT id,title,message_count,created_at,updated_at,json_insert(?, '$.mode','full','$.revision',0) FROM legacy_meta`, [config ?? "{}"])
    yield* db.execute("DROP TABLE legacy_meta")
    // Pre-selection chats used the last step's thinking level until a model was chosen.
    yield* db.execute(`UPDATE meta SET config=json_insert(config, '$.reasoningEffort', last.effort)
      FROM (SELECT json_extract(data, '$.params.reasoningEffort') AS effort
            FROM events WHERE type='step_started' ORDER BY position DESC LIMIT 1) AS last
      WHERE json_type(config, '$.model') IS NULL AND last.effort IS NOT NULL`)
    yield* db.execute("UPDATE events SET data=json_insert(data,'$.mode','full') WHERE type='step_started'")
    yield* db.execute(cacheReply)
  }),
}]
const earlier: ReadonlyArray<Upgrade> = upgrades
const formats = [...earlier.map((upgrade) => upgrade.tables), tables]
const stamp = `PRAGMA user_version=${sessionStoreVersion}`

const pragmas = ["PRAGMA busy_timeout=5000", "PRAGMA synchronous=FULL", "PRAGMA secure_delete=ON"]

const append = "INSERT INTO events (type, version, created_at, data) VALUES (?, ?, ?, ?)"
const createMeta = "INSERT INTO meta (id, title, message_count, created_at, updated_at, config) VALUES (1, ?, ?, ?, ?, ?)"
const writeMeta = "UPDATE meta SET title=?, message_count=?, updated_at=? WHERE id=1"
const readMeta = "SELECT title, message_count, created_at, updated_at, reply_id, config FROM meta WHERE id = 1"

const configJson = Schema.parseJson(SessionConfig)
const configRow = Schema.Struct({ config: Schema.parseJson(Schema.Record({ key: Schema.String, value: Schema.Unknown })) })
const decodeConfig = (row: unknown) => Effect.gen(function* () {
  const { config } = yield* Schema.decodeUnknown(configRow)(row).pipe(Effect.catchAll(corrupt))
  if (Object.keys(config).some(key => !Object.hasOwn(SessionConfig.fields, key)) ||
      (typeof config.mode === "string" && !Schema.is(SessionConfig.fields.mode)(config.mode))) {
    return yield* new SessionStoreIncompatible({ reason: { _tag: "NewerConfig" } })
  }
  return yield* Schema.decodeUnknown(SessionConfig)(config).pipe(Effect.catchAll(corrupt))
})
const readConfig = (db: SqliteConnection) => db.query("SELECT config FROM meta WHERE id = 1").pipe(
  Effect.catchAll(error => unavailable(error)), Effect.flatMap(rows => decodeConfig(rows[0])),
)

// Always called within BEGIN IMMEDIATE. No other writer can change this row until commit.
const compareConfig = (db: SqliteConnection, revision: number) => Effect.gen(function* () {
  const current = yield* readConfig(db)
  if (current.revision !== revision) return yield* new SessionConfigConflict({ current })
  return current
})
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
  reply_id: Schema.NullOr(Schema.String),
  created_at: Schema.Number,
  updated_at: Schema.Number,
  config: Schema.String,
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
  if (found < sessionStoreVersion) {
    for (const upgrade of earlier.slice(found - 1)) yield* upgrade.apply(db)
    yield* db.execute(stamp)
  }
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
    const atomically = <A>(id: SessionId, f: (db: SqliteConnection) => Effect.Effect<A, DatabaseError | ParseResult.ParseError | SessionStoreError>) =>
      use(id, (db) => Effect.catchAll(transaction(db, f(db)), (error): Effect.Effect<never, SessionStoreError> =>
        isSessionStoreError(error) ? Effect.fail(error) : failed(error)))

    const defaultCwd = DirectoryPathSchema.make(path.resolve(homedir()))
    const recordOf = (id: SessionId, db: SqliteConnection) => db.query(readMeta).pipe(
      Effect.flatMap(decodeMeta),
      Effect.flatMap((rows) => Effect.transposeMapOption(Array.head(rows), (row) => Effect.gen(function* () {
        const config = yield* decodeConfig(row)
        return yield* decodeRecord({
          id,
          title: row.title,
          cwd: Option.getOrElse(config.cwd, () => defaultCwd),
          messageCount: row.message_count,
          ...(row.reply_id === null ? {} : { replyId: row.reply_id }),
          time: { created: row.created_at, updated: row.updated_at },
        })
      }))),
    )

    const exists = (id: SessionId) => fs.exists(file(id)).pipe(Effect.catchAll(unavailable))

    const record = (id: SessionId) => Effect.flatMap(exists(id), (present) => present
      ? use(id, (db) => Effect.catchAll(recordOf(id, db), (error): Effect.Effect<never, SessionStoreError> =>
          isSessionStoreError(error) ? Effect.fail(error) : failed(error)))
      : Effect.succeed(Option.none<SessionRecord>()))

    return SessionStore.of({
      directory,
      getConfig: (id) => use(id, readConfig),
      setConfig: (id, config) => atomically(id, db => Effect.zipRight(
        compareConfig(db, config.revision - 1), writeConfig(db, config),
      )),
      session: (id) => ({
        commit: (events, send) => Effect.gen(function* () {
          const rows = yield* Effect.forEach(events, encodeEvent)
          yield* atomically(id, (db) => Effect.gen(function* () {
            const previous = yield* recordOf(id, db)
            const next = committedRecord(id, previous, events, Option.getOrElse(send?.config.cwd ?? Option.none(), () => defaultCwd))
            const statements: Statement[] = rows.map((row) => [append, [row.type, row.version, row.created_at, row.data]])
            if (Option.isSome(next)) {
              const encoded = yield* Schema.encode(SessionRecord)(next.value)
              if (Option.isNone(previous)) {
                if (!send) return yield* Effect.dieMessage("A session must start with an explicit configuration")
                const json = yield* Schema.encode(configJson)(send.config)
                statements.push([createMeta, [encoded.title, encoded.messageCount, encoded.time.created, encoded.time.updated, json]])
              } else {
                if (send) {
                  const current = yield* compareConfig(db, send.expectedRevision)
                  if (current.mode !== send.config.mode || events.some(event => event._tag === "session_started")) {
                    return yield* new SessionConfigConflict({ current })
                  }
                  if (current.revision !== send.config.revision) {
                    yield* writeConfig(db, { ...send.config, mode: current.mode, cwd: current.cwd })
                  }
                }
                statements.push([writeMeta, [encoded.title, encoded.messageCount, encoded.time.updated]])
              }
            }
            yield* Effect.forEach(statements, ([sql, bindings]) => db.execute(sql, bindings), { discard: true })
            if (events.some(event => event._tag === "turn_ended")) yield* db.execute(cacheReply)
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
