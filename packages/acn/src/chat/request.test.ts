import { Effect, Option } from "effect"
import { describe, expect, it } from "vitest"
import type { ChatUserMessage } from "@magnitudedev/acn-protocol"
import { at, newId, started } from "./chat.test-support"
import { buildRequest } from "./request"

describe("chat inference request audio", () => {
  it("carries a stored user WAV attachment as an input_audio content part before its text", async () => {
    const data = "UklGRgAAAABXQVZF"
    const message: ChatUserMessage = {
      _tag: "user",
      id: newId(),
      text: "transcribe this",
      audio: Option.some({ data, mediaType: "audio/wav" }),
      time: at(0),
    }
    const request = await Effect.runPromise(buildRequest([message], started(newId(), 0)))
    expect(request.messages[1]).toMatchObject({
      role: "user",
      content: [
        { type: "input_audio", input_audio: { data, format: "wav" } },
        { type: "text", text: "transcribe this" },
      ],
    })
  })

  it("carries an audio-only user message without inventing text", async () => {
    const data = "UklGRgAAAABXQVZF"
    const message: ChatUserMessage = {
      _tag: "user",
      id: newId(),
      text: "",
      audio: Option.some({ data, mediaType: "audio/wav" }),
      time: at(0),
    }
    const request = await Effect.runPromise(buildRequest([message], started(newId(), 0)))
    expect(request.messages[1]).toMatchObject({
      role: "user",
      content: [{ type: "input_audio", input_audio: { data, format: "wav" } }],
    })
  })
})
