import { Effect, Option, Stream } from "effect"
import { describe, expect, it } from "vitest"
import type { ChatImage, ChatMessage } from "@magnitudedev/acn-protocol"
import { at, done, newChat, newId, payload, serviceFixture, started, text } from "./chat.test-support"
import { buildRequest } from "./request"
import { ChatService } from "./service"

const image: ChatImage = { mediaType: "image/png", width: 4, height: 3, data: "AAAA" }

const asking = (images: readonly ChatImage[], value = "What is this?"): ChatMessage =>
  ({ _tag: "user", id: newId(), text: value, time: at(0), images: Option.some(images) })

const plain: ChatMessage = { _tag: "user", id: newId(), text: "Hello", time: at(0), images: Option.none() }

const request = (history: readonly ChatMessage[]) => Effect.runSync(buildRequest(history, started(newId(), 0)))

describe("a message that carries images", () => {
  it("is sent as its text and each image inline, so the model reads them in the order they were added", () => {
    const [, user] = request([asking([image, { ...image, data: "BBBB" }])]).messages
    expect(user).toEqual({
      role: "user",
      content: [
        { type: "text", text: "What is this?" },
        { type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } },
        { type: "image_url", image_url: { url: "data:image/png;base64,BBBB" } },
      ],
    })
  })

  it("sends only the images when the message has no text of its own", () => {
    const [, user] = request([asking([image], "")]).messages
    expect(user).toEqual({ role: "user", content: [{ type: "image_url", image_url: { url: "data:image/png;base64,AAAA" } }] })
  })

  it("leaves a message without images a plain string, which every model reads as it always has", () => {
    const [, user] = request([plain]).messages
    expect(user).toEqual({ role: "user", content: "Hello" })
  })
})

describe("a model that reads only text", () => {
  it("refuses a message carrying images rather than dropping them, and sends nothing", async () => {
    const f = await Effect.runPromise(serviceFixture(() => Stream.make(text("ok"), done())))
    const chatId = newChat()
    const failure = await f.run(Effect.gen(function* () {
      const service = yield* ChatService
      return yield* Effect.flip(service.start({ ...payload(chatId, ""), uploads: Option.some([image]) }))
    }))
    expect(failure).toMatchObject({ _tag: "InvalidChatRequest", reason: "images_unsupported" })
    expect(f.requests).toHaveLength(0)
  })
})
