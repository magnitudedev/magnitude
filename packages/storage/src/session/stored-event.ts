import { ParseResult, Schema } from "effect"
import { AgentEvent, StoredAgentEvents } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { Fields, FieldsWithout } from "./stored-fields"

// The only mapping between an `events` row and an agent event. The row's `type` and `version`
// columns own the event's type and schema version, and `created_at` owns its `time`; `data` holds the
// rest of the encoded event and never repeats them.

type Versioned = { readonly version: number; readonly value: unknown }
type Type = AgentEvent["_tag"]

const isType = (type: string): type is Type => Object.hasOwn(StoredAgentEvents, type)
const schemaOf = (type: Type) => StoredAgentEvents[type] as Schema.Schema<AgentEvent, Versioned>

const EventRow = Schema.Struct({
  type: Schema.String,
  version: Schema.Number,
  created_at: Schema.Number,
  data: Schema.parseJson(FieldsWithout("type", "version", "time")),
})

const Encoded = Schema.Struct({ type: Schema.String, time: Schema.Number }, Fields)

export const StoredAgentEvent = Schema.transformOrFail(EventRow, Schema.typeSchema(AgentEvent), {
  strict: true,
  decode: ({ type, version, created_at, data }, _, ast) =>
    isType(type)
      ? ParseResult.decodeUnknown(schemaOf(type), { onExcessProperty: "error" })({ version, value: { ...data, type, time: created_at } })
      : ParseResult.fail(new ParseResult.Type(ast, type, `Event type ${type} is not supported`)),
  encode: (event) => ParseResult.flatMap(ParseResult.encode(schemaOf(event._tag))(event), ({ version, value }) =>
    ParseResult.map(ParseResult.decodeUnknown(Encoded)(value), ({ type, time, ...data }) => ({ type, version, created_at: time, data }))),
})
