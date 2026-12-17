import { HashMap, Option, Schema } from "effect"
import { Projection } from "@magnitudedev/event-engine"
import { type ContentBlock, GenerationParams, StoredFile, type UserPart } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { BlobId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { titleFromParts } from "@magnitudedev/storage"
import { AgentEngine } from "../engine"

export const SessionState = Schema.Struct({
  started: Schema.Boolean,
  model: Schema.Option(ServingModelId),
  params: Schema.Option(GenerationParams),
  title: Schema.Option(Schema.String),
  initialTitle: Schema.Option(Schema.String),
  blobs: Schema.HashMap({ key: BlobId, value: StoredFile }),
})
export type SessionState = typeof SessionState.Type

const collectBlobsFromBlocks = (
  blocks: ReadonlyArray<ContentBlock>,
  into: HashMap.HashMap<BlobId, StoredFile>,
): HashMap.HashMap<BlobId, StoredFile> =>
  blocks.reduce((map, block) => {
    switch (block._tag) {
      case "file":
        return HashMap.set(map, block.file.id, block.file)
      case "text":
        return Option.match(block.saved, {
          onNone: () => map,
          onSome: (file) => HashMap.set(map, file.id, file),
        })
    }
  }, into)

const collectBlobsFromParts = (
  parts: ReadonlyArray<UserPart>,
  into: HashMap.HashMap<BlobId, StoredFile>,
): HashMap.HashMap<BlobId, StoredFile> =>
  parts.reduce((map, part) => {
    switch (part._tag) {
      case "file":
        return HashMap.set(map, part.file.id, part.file)
      case "file_mention":
        return Option.match(part.snapshot, {
          onNone: () => map,
          onSome: (snapshot) => collectBlobsFromBlocks(snapshot.content, map),
        })
      default:
        return map
    }
  }, into)

/**
 * Pure durable session metadata folded solely from `events.sqlite` (zero host I/O, zero ambients):
 * whether the session exists, last used model/params, authoritative title, and every `StoredFile`
 * blob referenced by the session so `ReadBlob` and `ReadToolOutput` can validate blob ownership.
 */
export const Session = AgentEngine.Projection.singleton({
  name: "Session",
  state: SessionState,
  initial: {
    started: false,
    model: Option.none(),
    params: Option.none(),
    title: Option.none(),
    initialTitle: Option.none(),
    blobs: HashMap.empty(),
  } as SessionState,
  handlers: (on) => [
    on.event("session_started", ({ state }) => Projection.set<SessionState>({ ...state, started: true })),
    on.event("session_renamed", ({ event, state }) => Projection.set<SessionState>({ ...state, title: Option.some(event.title) })),
    on.event("message_sent", ({ event, state }) => Projection.set<SessionState>({
      ...state,
      initialTitle: Option.orElse(state.initialTitle, () => {
        const derived = titleFromParts(event.parts)
        return derived.length > 0 ? Option.some(derived) : Option.none()
      }),
      blobs: collectBlobsFromParts(event.parts, state.blobs),
    })),
    on.event("step_started", ({ event, state }) => Projection.set<SessionState>({
      ...state,
      model: Option.some(event.model),
      params: Option.some(event.params),
    })),
    on.event("tool_call_ended", ({ event, state }) => {
      const blocks = event.outcome._tag === "completed"
        ? event.outcome.content
        : Option.getOrElse(event.outcome.content, () => [] as ReadonlyArray<ContentBlock>)
      const nextBlobs = collectBlobsFromBlocks(blocks, state.blobs)
      return nextBlobs === state.blobs ? Projection.keep : Projection.set<SessionState>({ ...state, blobs: nextBlobs })
    }),
    on.event("compaction_ended", ({ event, state }) => {
      if (event.outcome._tag !== "completed") return Projection.keep
      const nextBlobs = collectBlobsFromBlocks(event.outcome.summary, state.blobs)
      return nextBlobs === state.blobs ? Projection.keep : Projection.set<SessionState>({ ...state, blobs: nextBlobs })
    }),
  ],
})

/** Whether the session exists: its log begins with `session_started`. */
export const exists = (state: SessionState) => state.started

/** Authoritative current title of the session inside the transaction lock. */
export const currentTitle = (state: SessionState): string =>
  Option.getOrElse(Option.orElse(state.title, () => state.initialTitle), () => "New conversation")
