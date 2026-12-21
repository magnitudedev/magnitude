import { Database } from "bun:sqlite"
import { existsSync, readdirSync } from "node:fs"
import { homedir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Effect, Layer, Schema, Stream } from "effect"
import { EventStore } from "@magnitudedev/event-engine"
import { AgentEvent } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { StoredAgentEventRow } from "@magnitudedev/storage"
import { AgentEngineDefinition } from "../src/service"
import { AgentInference } from "../src/inference"
import { CurrentSession, InferenceObserver } from "../src/services"
import { Live } from "../src/projections/live"
import { Session } from "../src/projections/session"
import { Transcript } from "../src/projections/transcript"
import { Turn } from "../src/projections/turn"
import { Window } from "../src/projections/window"

// Inspects agent sessions: their logs, single events, and any projection replayed from the log.
//   bun session list
//   bun session events <id> [--type a,b] [--from N] [--to N]
//   bun session event <id> <index>
//   bun session search <keyword> <id> | --last N
//   bun session projection <id> <Session|Turn|Window|Transcript|Live|all> [--at N]
// Sessions live in `<data dir>/sessions/<id>/events.sqlite`; the data dir is `MAGNITUDE_DATA_DIR` or `~/.magnitude`.

const dataDir = process.env.MAGNITUDE_DATA_DIR ?? join(homedir(), ".magnitude")
const sessionsRoot = join(dataDir, "sessions")
const args = process.argv.slice(2)
const flag = (name: string) => {
  const index = args.indexOf(`--${name}`)
  return index === -1 ? undefined : args[index + 1]
}

interface Row { readonly position: number; readonly type: string; readonly version: number; readonly created_at: number; readonly data: string }

const fileOf = (id: string) => join(sessionsRoot, id, "events.sqlite")
const rows = (id: string): ReadonlyArray<Row> => {
  const file = fileOf(id)
  if (!existsSync(file)) throw new Error(`No session ${id} in ${sessionsRoot}`)
  const db = new Database(file, { readonly: true })
  try {
    return db.query("SELECT position, type, version, created_at, data FROM events ORDER BY position").all() as Row[]
  } finally {
    db.close()
  }
}
const sessions = () => existsSync(sessionsRoot)
  ? readdirSync(sessionsRoot).filter((name) => existsSync(fileOf(name)))
  : []
const meta = (id: string) => {
  const db = new Database(fileOf(id), { readonly: true })
  try {
    return db.query("SELECT title, message_count, updated_at FROM meta WHERE id = 1").get() as { title: string; message_count: number; updated_at: number } | null
  } finally {
    db.close()
  }
}
const decode = Schema.decodeUnknownSync(Schema.Array(StoredAgentEventRow))

const projections = { Session, Turn, Window, Transcript, Live } as const

const replay = (id: string, at: number | undefined) => Effect.scoped(Effect.gen(function* () {
  const events = decode(rows(id)).slice(0, at === undefined ? undefined : at + 1)
  const store = yield* EventStore.memory<AgentEvent>()
  yield* store.commit(events)
  const runtime = yield* AgentEngineDefinition.open({ store: { read: Stream.fromIterable(events), commit: store.commit } }).pipe(
    Effect.provideService(CurrentSession, { id: id as never, directory: join(sessionsRoot, id) }),
    Effect.provideService(AgentInference, { models: Effect.die("replay only"), generate: () => Stream.die("replay only") } as never),
    Effect.provideService(InferenceObserver, { hold: Effect.void, record: () => Effect.void }),
  )
  const read = <P extends (typeof projections)[keyof typeof projections]>(projection: P) => runtime.read.get(projection as never)
  return yield* Effect.all(Object.fromEntries(Object.entries(projections).map(([name, projection]) => [name, read(projection)])))
})).pipe(Effect.provide(Layer.mergeAll(BunContext.layer)))

const print = (value: unknown) => console.log(JSON.stringify(value, null, 2))

const main = async () => {
  const [command, first, second] = args
  switch (command) {
    case "list":
      for (const id of sessions().sort((a, b) => (meta(b)?.updated_at ?? 0) - (meta(a)?.updated_at ?? 0)).slice(0, Number(flag("limit") ?? 20))) {
        const info = meta(id)
        console.log([id, info ? new Date(info.updated_at).toISOString() : "-", `${info?.message_count ?? 0} messages`, info?.title ?? ""].join("  "))
      }
      return
    case "events": {
      const types = flag("type")?.split(",")
      const from = Number(flag("from") ?? 0)
      const to = Number(flag("to") ?? Number.MAX_SAFE_INTEGER)
      rows(first!).forEach((row, index) => {
        if (index < from || index > to || (types !== undefined && !types.includes(row.type))) return
        console.log(`${index}\t${new Date(row.created_at).toISOString()}\t${row.type}`)
      })
      return
    }
    case "event": {
      const row = rows(first!)[Number(second)]
      if (row === undefined) throw new Error(`No event ${second}`)
      print({ index: Number(second), type: row.type, version: row.version, time: new Date(row.created_at).toISOString(), ...JSON.parse(row.data) })
      return
    }
    case "search": {
      const last = flag("last")
      const ids = last !== undefined ? sessions().slice(-Number(last)) : [second!]
      for (const id of ids) {
        rows(id).forEach((row, index) => {
          const at = row.data.toLowerCase().indexOf(first!.toLowerCase())
          if (at !== -1) console.log(`${id}\t${index}\t${row.type}\t…${row.data.slice(Math.max(0, at - 40), at + 80)}…`)
        })
      }
      return
    }
    case "projection": {
      const at = flag("at")
      const state = await Effect.runPromise(replay(first!, at === undefined ? undefined : Number(at)))
      print(second === "all" || second === undefined ? state : (state as Record<string, unknown>)[second])
      return
    }
    default:
      console.log("Usage: bun session list | events <id> | event <id> <index> | search <keyword> <id> | projection <id> <name|all> [--at N]")
  }
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : String(error))
  process.exitCode = 1
})
