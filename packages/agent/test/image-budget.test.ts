import { mkdtemp, rm } from "node:fs/promises"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { BunContext } from "@effect/platform-bun"
import { Effect, Either, Option } from "effect"
import { describe, expect, it } from "vitest"
import type { GenerationParams, StoredFile } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { MAX_IMAGE_FILE_UPLOAD_BYTES } from "@magnitudedev/acn-protocol/schemas/attachments"
import { BlobId, MessageId } from "@magnitudedev/acn-protocol/schemas/identifier"
import { ServingModelId } from "@magnitudedev/acn-protocol/schemas/serving-usage"
import { materializeMessage } from "../src/attachments"
import { writeBlobAtomically } from "../src/blobs"
import {
  estimatedPreparedImageBytes,
  imageDimensions,
  imageInfo,
  isViewableImageMediaType,
  MAX_PREPARED_IMAGE_BYTES,
  MAX_REQUEST_PREPARED_IMAGE_BYTES,
  saveImage,
} from "../src/images"
import type { WindowEntry, WindowState } from "../src/projections/window"
import { buildRequest, droppedImageIds, MAX_REQUEST_IMAGE_BYTES } from "../src/request"

const ENGINE_MAX_PREPARED_BYTES = 512 * 1024 * 1024
const qwenPreparedBytes = (width: number, height: number) =>
  Math.ceil(width / 32) * 32 * Math.ceil(height / 32) * 32 * 3 * 2 * 4

/** Minimal valid PNG header with the requested IHDR pixel dimensions and tiny compressed byte size. */
const syntheticPng = (width: number, height: number): Uint8Array => {
  const bytes = new Uint8Array(33)
  bytes.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], 0)
  const view = new DataView(bytes.buffer)
  view.setUint32(8, 13)
  bytes.set([0x49, 0x48, 0x44, 0x52], 12) // IHDR
  view.setUint32(16, width)
  view.setUint32(20, height)
  bytes[24] = 8
  bytes[25] = 2
  return bytes
}

/** Minimal valid JPEG header with APP0 + SOF0 (0xc0) or SOF2 (0xc2) frame dimensions. */
const syntheticJpeg = (width: number, height: number, sofMarker: 0xc0 | 0xc2 = 0xc0): Uint8Array => {
  const bytes = new Uint8Array(2 + 8 + 11 + 2)
  const view = new DataView(bytes.buffer)
  // SOI
  bytes[0] = 0xff
  bytes[1] = 0xd8
  // APP0 (length = 6, 4 payload bytes)
  bytes[2] = 0xff
  bytes[3] = 0xe0
  view.setUint16(4, 6)
  // SOF0 / SOF2 (length = 9)
  bytes[10] = 0xff
  bytes[11] = sofMarker
  view.setUint16(12, 9)
  bytes[14] = 8
  view.setUint16(15, height)
  view.setUint16(17, width)
  // EOI
  bytes[21] = 0xff
  bytes[22] = 0xd9
  return bytes
}

/** Minimal WebP VP8X header. */
const syntheticWebpVp8x = (width: number, height: number): Uint8Array => {
  const bytes = new Uint8Array(30)
  bytes.set([0x52, 0x49, 0x46, 0x46], 0) // RIFF
  bytes.set([0x57, 0x45, 0x42, 0x50], 8) // WEBP
  bytes.set([0x56, 0x50, 0x38, 0x58], 12) // VP8X
  const w = width - 1
  const h = height - 1
  bytes[24] = w & 0xff
  bytes[25] = (w >> 8) & 0xff
  bytes[26] = (w >> 16) & 0xff
  bytes[27] = h & 0xff
  bytes[28] = (h >> 8) & 0xff
  bytes[29] = (h >> 16) & 0xff
  return bytes
}

/** Minimal WebP VP8 (lossy) header. */
const syntheticWebpVp8 = (width: number, height: number): Uint8Array => {
  const bytes = new Uint8Array(30)
  const view = new DataView(bytes.buffer)
  bytes.set([0x52, 0x49, 0x46, 0x46], 0) // RIFF
  bytes.set([0x57, 0x45, 0x42, 0x50], 8) // WEBP
  bytes.set([0x56, 0x50, 0x38, 0x20], 12) // VP8 
  bytes.set([0x9d, 0x01, 0x2a], 23)
  view.setUint16(26, width & 0x3fff, true)
  view.setUint16(28, height & 0x3fff, true)
  return bytes
}

/** Minimal WebP VP8L (lossless) header (25 bytes). */
const syntheticWebpVp8l = (width: number, height: number): Uint8Array => {
  const bytes = new Uint8Array(25)
  bytes.set([0x52, 0x49, 0x46, 0x46], 0) // RIFF
  bytes.set([0x57, 0x45, 0x42, 0x50], 8) // WEBP
  bytes.set([0x56, 0x50, 0x38, 0x4c], 12) // VP8L
  bytes[20] = 0x2f
  const w = width - 1
  const h = height - 1
  bytes[21] = w & 0xff
  bytes[22] = ((w >> 8) & 0x3f) | ((h & 0x03) << 6)
  bytes[23] = (h >> 2) & 0xff
  bytes[24] = (h >> 10) & 0x0f
  return bytes
}

/** Minimal GIF89a header. */
const syntheticGif = (width: number, height: number): Uint8Array => {
  const bytes = new Uint8Array(10)
  const view = new DataView(bytes.buffer)
  bytes.set([0x47, 0x49, 0x46, 0x38, 0x39, 0x61], 0)
  view.setUint16(6, width, true)
  view.setUint16(8, height, true)
  return bytes
}

/** Minimal BMP (BITMAPINFOHEADER, supports negative top-down height). */
const syntheticBmp = (width: number, height: number, topDown = false): Uint8Array => {
  const bytes = new Uint8Array(26)
  const view = new DataView(bytes.buffer)
  bytes[0] = 0x42 // B
  bytes[1] = 0x4d // M
  view.setUint32(14, 40, true) // BITMAPINFOHEADER
  view.setInt32(18, width, true)
  view.setInt32(22, topDown ? -height : height, true)
  return bytes
}

const emptyParams: GenerationParams = {
  reasoningEffort: Option.none(),
  temperature: Option.none(),
  maxOutputTokens: Option.none(),
  topP: Option.none(),
  topK: Option.none(),
  minP: Option.none(),
  repetitionPenalty: Option.none(),
  presencePenalty: Option.none(),
  frequencyPenalty: Option.none(),
  seed: Option.none(),
  stop: Option.none(),
}

const baseWindow = (entries: ReadonlyArray<WindowEntry>): WindowState => ({
  mode: "full",
  entries,
  pending: [],
  step: Option.none(),
  openCalls: [],
  summary: Option.none(),
  promptTokens: Option.none(),
  tokensSinceReport: 0,
  stepResultTokens: 0,
  note: Option.none(),
  forcedCompaction: false,
  summarizing: Option.none(),
  activeTurn: Option.none(),
})

const imageFile = (id: string, width: number | undefined, height: number | undefined, bytes = 200_000, mediaType = "image/png"): StoredFile => ({
  id: BlobId.make(id),
  mediaType,
  bytes,
  name: Option.some(`${id}.png`),
  width: Option.fromNullable(width),
  height: Option.fromNullable(height),
  durationMs: Option.none(),
  truncated: Option.none(),
})

describe("#885 image header dimension parsing", () => {
  it("parses dimensions across PNG, JPEG (SOF0/SOF2), WebP (VP8/VP8L/VP8X), GIF, and BMP", () => {
    expect(imageDimensions(syntheticPng(1080, 2400))).toEqual(Option.some({ width: 1080, height: 2400 }))
    expect(imageDimensions(syntheticJpeg(1920, 1080, 0xc0))).toEqual(Option.some({ width: 1920, height: 1080 }))
    expect(imageDimensions(syntheticJpeg(2560, 1440, 0xc2))).toEqual(Option.some({ width: 2560, height: 1440 }))
    expect(imageDimensions(syntheticWebpVp8x(1440, 3120))).toEqual(Option.some({ width: 1440, height: 3120 }))
    expect(imageDimensions(syntheticWebpVp8(1280, 720))).toEqual(Option.some({ width: 1280, height: 720 }))
    expect(imageDimensions(syntheticWebpVp8l(800, 600))).toEqual(Option.some({ width: 800, height: 600 }))
    expect(imageDimensions(syntheticGif(640, 480))).toEqual(Option.some({ width: 640, height: 480 }))
    expect(imageDimensions(syntheticBmp(1024, 768))).toEqual(Option.some({ width: 1024, height: 768 }))
    expect(imageDimensions(syntheticBmp(1024, 768, true))).toEqual(Option.some({ width: 1024, height: 768 }))
    expect(imageDimensions(new Uint8Array([1, 2, 3]))).toEqual(Option.none())

    // imageInfo filters out BMP (unsupported by inference decoder) while keeping PNG/JPEG/WebP/GIF
    expect(imageInfo(syntheticBmp(1024, 768))).toEqual(Option.none())
    expect(imageInfo(syntheticWebpVp8l(800, 600))).toEqual(
      Option.some({ mediaType: "image/webp", width: 800, height: 600 }),
    )
  })
})

describe("#885 prepared image pixel budget eviction", () => {
  it("evicts oldest 1080x2400 screenshots in droppedImageIds before prepared pixels exceed 512 MiB", () => {
    const screenshots = Array.from({ length: 12 }, (_, i) => imageFile(`shot-${i}`, 1080, 2400, 180_000))
    const dropped = droppedImageIds(screenshots)
    const kept = screenshots.filter((img) => !dropped.has(img.id))
    const totalPrepared = kept.reduce(
      (sum, img) => sum + qwenPreparedBytes(Option.getOrThrow(img.width), Option.getOrThrow(img.height)),
      0,
    )
    const totalEstimated = kept.reduce(
      (sum, img) => sum + estimatedPreparedImageBytes(Option.getOrThrow(img.width), Option.getOrThrow(img.height)),
      0,
    )
    expect(kept.length).toBe(7)
    expect(dropped.size).toBe(5)
    for (let i = 0; i < 5; i += 1) expect(dropped.has(BlobId.make(`shot-${i}`))).toBe(true)
    for (let i = 5; i < 12; i += 1) expect(dropped.has(BlobId.make(`shot-${i}`))).toBe(false)
    expect(totalEstimated).toBeLessThanOrEqual(MAX_REQUEST_PREPARED_IMAGE_BYTES)
    expect(totalPrepared).toBeLessThanOrEqual(ENGINE_MAX_PREPARED_BYTES)
  })

  it("evicts oldest mixed-format images in buildRequest even when StoredFile lacks stored dimensions", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-img-budget-"))
    const fixtures: ReadonlyArray<{ readonly name: string; readonly mediaType: string; readonly bytes: Uint8Array }> = [
      { name: "s0.png", mediaType: "image/png", bytes: syntheticPng(1080, 2400) },
      { name: "s1.jpg", mediaType: "image/jpeg", bytes: syntheticJpeg(1080, 2400, 0xc0) },
      { name: "s2.jpg", mediaType: "image/jpeg", bytes: syntheticJpeg(1080, 2400, 0xc2) },
      { name: "s3.webp", mediaType: "image/webp", bytes: syntheticWebpVp8x(1080, 2400) },
      { name: "s4.webp", mediaType: "image/webp", bytes: syntheticWebpVp8(1080, 2400) },
      { name: "s5.webp", mediaType: "image/webp", bytes: syntheticWebpVp8l(1080, 2400) },
      { name: "s6.png", mediaType: "image/png", bytes: syntheticPng(1080, 2400) },
      { name: "s7.jpg", mediaType: "image/jpeg", bytes: syntheticJpeg(1080, 2400) },
      { name: "s8.png", mediaType: "image/png", bytes: syntheticPng(1080, 2400) },
    ]
    const saved: StoredFile[] = []
    for (const fixture of fixtures) {
      const file = await Effect.runPromise(
        writeBlobAtomically(root, {
          bytes: fixture.bytes,
          mediaType: fixture.mediaType,
          name: fixture.name,
        }).pipe(Effect.provide(BunContext.layer)),
      )
      saved.push(file)
    }
    const entries: WindowEntry[] = saved.map((file, i) => ({
      _tag: "user",
      messageId: MessageId.make(`m-${i}`),
      parts: [{ _tag: "file", file }],
    }))
    const req = await Effect.runPromise(
      buildRequest({
        host: { workingDirectory: root, os: "macOS", shell: "zsh", date: "2026-12-25" },
        toolsJson: "[]",
        model: ServingModelId.make("m"),
        capabilities: { vision: true, tools: true, reasoning: false, contextLength: Option.some(131072) },
        params: emptyParams,
        window: baseWindow(entries),
        sessionDirectory: root,
        extra: [],
        tools: true,
      }).pipe(Effect.provide(BunContext.layer)),
    )
    const imageUrlParts = req.messages.flatMap((msg) =>
      Array.isArray(msg.content) ? msg.content.filter((part) => part.type === "image_url") : [],
    )
    expect(imageUrlParts.length).toBe(7)
    expect(imageUrlParts.length * qwenPreparedBytes(1080, 2400)).toBeLessThanOrEqual(ENGINE_MAX_PREPARED_BYTES)
    const rendered = JSON.stringify(req.messages)
    expect(rendered).toContain("Older image left out to save space")
  })

  it("still preserves a single valid large photo while dropping older images, and drops undecodable monster images without wedging", async () => {
    // 5000x4000 = 20 MP -> decodes within 512 MiB (320 MiB RGBA) and engine resizes to <= 384 MiB
    const withLargeValid = [
      imageFile("old-small", 512, 512, 10_000),
      imageFile("new-20mp", 5000, 4000, 500_000),
    ]
    const droppedLarge = droppedImageIds(withLargeValid)
    expect(droppedLarge.has(BlobId.make("old-small"))).toBe(true)
    expect(droppedLarge.has(BlobId.make("new-20mp"))).toBe(false)

    // 8000x8000 = 64 MP -> exceeds engine 512 MiB decode capacity -> dropped even if newest so thread never wedges
    const withUndecodable = [
      imageFile("good-shot", 1080, 2400, 150_000),
      imageFile("monster-64mp", 8000, 8000, 500_000),
    ]
    const droppedMonster = droppedImageIds(withUndecodable)
    expect(droppedMonster.has(BlobId.make("monster-64mp"))).toBe(true)
    expect(droppedMonster.has(BlobId.make("good-shot"))).toBe(false)

    // saveImage also rejects undecodable monster images upfront
    const root = await mkdtemp(join(tmpdir(), "magnitude-img-save-"))
    const result = await Effect.runPromise(
      saveImage(root, { name: "monster.png", bytes: syntheticPng(8000, 8000) }).pipe(
        Effect.either,
        Effect.provide(BunContext.layer),
      ),
    )
    expect(Either.isLeft(result)).toBe(true)
    if (Either.isLeft(result)) {
      expect(result.left.message).toContain("too many pixels")
    }
  })

  it("enforces raw byte cap and conservative fallback for images with unknown dimensions", () => {
    const heavyRaw = Array.from({ length: 4 }, (_, i) => imageFile(`raw-${i}`, 64, 64, 7 * 1024 * 1024))
    const droppedRaw = droppedImageIds(heavyRaw)
    const keptRawBytes = heavyRaw.filter((img) => !droppedRaw.has(img.id)).reduce((s, img) => s + img.bytes, 0)
    expect(keptRawBytes).toBeLessThanOrEqual(MAX_REQUEST_IMAGE_BYTES)
    expect(droppedRaw.size).toBe(2)

    const unknownDims = Array.from({ length: 10 }, (_, i) => imageFile(`unk-${i}`, undefined, undefined, 50_000))
    const droppedUnknown = droppedImageIds(unknownDims)
    expect(droppedUnknown.size).toBe(3)
    expect(unknownDims.length - droppedUnknown.size).toBe(7)
    expect(MAX_REQUEST_PREPARED_IMAGE_BYTES).toBeLessThan(MAX_PREPARED_IMAGE_BYTES)
  })
})

describe("non-viewable and oversized image attachments", () => {
  it("treats non-PNG/JPEG/WebP image/* raw_file uploads as attached files rather than image_url", async () => {
    expect(isViewableImageMediaType("image/png")).toBe(true)
    expect(isViewableImageMediaType("image/jpeg")).toBe(true)
    expect(isViewableImageMediaType("image/webp")).toBe(true)
    for (const unsupported of ["image/svg+xml", "image/gif", "image/bmp", "image/heic", "image/avif", "image/tiff", "image/x-icon"]) {
      expect(isViewableImageMediaType(unsupported), unsupported).toBe(false)
    }

    const root = await mkdtemp(join(tmpdir(), "magnitude-img-nonviewable-"))
    try {
      const svgBytes = new TextEncoder().encode("<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"16\" height=\"16\"></svg>")
      const gifBytes = syntheticGif(320, 240)
      const bmpBytes = syntheticBmp(640, 480)
      const pngBytes = syntheticPng(200, 100)

      const materialized = await Effect.runPromise(
        materializeMessage({
          sessionDirectory: root,
          homeDirectory: root,
          text: "Inspect these files",
          mentions: [],
          uploads: [
            { type: "raw_file", filename: "logo.svg", mediaType: "image/svg+xml", data: Buffer.from(svgBytes).toString("base64") },
            { type: "raw_file", filename: "anim.gif", mediaType: "image/gif", data: Buffer.from(gifBytes).toString("base64") },
            { type: "raw_file", filename: "scan.bmp", mediaType: "image/bmp", data: Buffer.from(bmpBytes).toString("base64") },
            { type: "raw_image_file", filename: "shot.png", mediaType: "image/png", width: 200, height: 100, data: Buffer.from(pngBytes).toString("base64") },
          ],
        }).pipe(Effect.provide(BunContext.layer)),
      )

      const req = await Effect.runPromise(
        buildRequest({
          host: { workingDirectory: root, os: "macOS", shell: "zsh", date: "2026-12-26" },
          toolsJson: "[]",
          model: ServingModelId.make("m"),
          capabilities: { vision: true, tools: true, reasoning: false, contextLength: Option.some(131072) },
          params: emptyParams,
          window: baseWindow([{ _tag: "user", messageId: MessageId.make("m-1"), parts: materialized.parts }]),
          sessionDirectory: root,
          extra: [],
          tools: true,
        }).pipe(Effect.provide(BunContext.layer)),
      )

      const parts = req.messages.flatMap((msg) => (Array.isArray(msg.content) ? msg.content : []))
      const imageUrls = parts.filter((part) => part.type === "image_url")
      const texts = parts.flatMap((part) => (part.type === "text" ? [part.text] : [])).join("\n")

      // Only the viewable PNG becomes an image_url; SVG, GIF, and BMP are rendered as attached files.
      expect(imageUrls).toHaveLength(1)
      expect(imageUrls[0]?.image_url.url.startsWith("data:image/png;base64,")).toBe(true)
      expect(texts).toContain("[Attached file: logo.svg (image/svg+xml), saved at ")
      expect(texts).toContain("[Attached file: anim.gif (image/gif), saved at ")
      expect(texts).toContain("[Attached file: scan.bmp (image/bmp), saved at ")
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })

  it("drops oversized, empty, extreme-dimension, and extreme-aspect viewable images without wedging or evicting valid ones", async () => {
    const valid = imageFile("valid", 512, 512, 100_000)
    const tooLargeRaw = imageFile("too-large", 512, 512, MAX_IMAGE_FILE_UPLOAD_BYTES + 1)
    const emptyImg = imageFile("empty", 512, 512, 0)
    const tooWide = imageFile("too-wide", 40_000, 100, 100_000)
    const extremeAspect = imageFile("extreme-aspect", 2_500, 10, 50_000)

    const dropped = droppedImageIds([valid, tooLargeRaw, emptyImg, tooWide, extremeAspect])
    expect(dropped.has(valid.id)).toBe(false)
    expect(dropped.has(tooLargeRaw.id)).toBe(true)
    expect(dropped.has(emptyImg.id)).toBe(true)
    expect(dropped.has(tooWide.id)).toBe(true)
    expect(dropped.has(extremeAspect.id)).toBe(true)

    const root = await mkdtemp(join(tmpdir(), "magnitude-img-limits-"))
    try {
      const savedValid = await Effect.runPromise(
        writeBlobAtomically(root, { bytes: syntheticPng(512, 512), mediaType: "image/png", name: "valid.png" })
          .pipe(Effect.provide(BunContext.layer)),
      )
      const savedExtreme = await Effect.runPromise(
        writeBlobAtomically(root, { bytes: syntheticPng(40_000, 100), mediaType: "image/png", name: "wide.png" })
          .pipe(Effect.provide(BunContext.layer)),
      )

      const req = await Effect.runPromise(
        buildRequest({
          host: { workingDirectory: root, os: "macOS", shell: "zsh", date: "2026-12-26" },
          toolsJson: "[]",
          model: ServingModelId.make("m"),
          capabilities: { vision: true, tools: true, reasoning: false, contextLength: Option.some(131072) },
          params: emptyParams,
          window: baseWindow([
            { _tag: "user", messageId: MessageId.make("m-1"), parts: [{ _tag: "file", file: savedValid }] },
            { _tag: "user", messageId: MessageId.make("m-2"), parts: [{ _tag: "file", file: savedExtreme }] },
          ]),
          sessionDirectory: root,
          extra: [],
          tools: true,
        }).pipe(Effect.provide(BunContext.layer)),
      )

      const parts = req.messages.flatMap((msg) => (Array.isArray(msg.content) ? msg.content : []))
      const imageUrls = parts.filter((part) => part.type === "image_url")
      const texts = req.messages.map((msg) =>
        typeof msg.content === "string"
          ? msg.content
          : Array.isArray(msg.content)
          ? msg.content.flatMap((part) => (part.type === "text" ? [part.text] : [])).join("\n")
          : "",
      ).join("\n")

      expect(imageUrls).toHaveLength(1)
      expect(texts).toContain("[Image left out because it exceeds the model's image limits.]")
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })

  it("filters ineligible images before MAX_IMAGES count budgeting so 16 valid plus 1 oversized keeps all 16 valid images", () => {
    const sixteenValid = Array.from({ length: 16 }, (_, i) => imageFile(`valid-${i}`, 128, 128, 50_000))
    const oversized = imageFile("oversized-17th", 128, 128, MAX_IMAGE_FILE_UPLOAD_BYTES + 1)

    const dropped = droppedImageIds([...sixteenValid, oversized])
    expect(dropped.has(oversized.id)).toBe(true)
    for (const img of sixteenValid) {
      expect(dropped.has(img.id), img.id).toBe(false)
    }
    expect(dropped.size).toBe(1)
  })

  it("rejects direct RPC raw_file attachments with supported image MIME labels but corrupt or non-viewable bytes before forwarding", async () => {
    const root = await mkdtemp(join(tmpdir(), "magnitude-img-corrupt-rpc-"))
    try {
      const validPngs = await Effect.runPromise(
        Effect.forEach(
          Array.from({ length: 16 }, (_, i) => i),
          (i) => writeBlobAtomically(root, {
            bytes: syntheticPng(128, 128),
            mediaType: "image/png",
            name: `valid-${i}.png`,
            width: 128,
            height: 128,
          }),
        ).pipe(Effect.provide(BunContext.layer)),
      )

      // Direct RPC raw_file uploads claiming image/png with corrupt text bytes and GIF bytes
      const materialized = await Effect.runPromise(
        materializeMessage({
          sessionDirectory: root,
          homeDirectory: root,
          text: "Check mislabeled RPC uploads",
          mentions: [],
          uploads: [
            {
              type: "raw_file",
              filename: "corrupt.png",
              mediaType: "image/png",
              data: Buffer.from("not-a-valid-png-header").toString("base64"),
            },
            {
              type: "raw_file",
              filename: "disguised.png",
              mediaType: "image/png",
              data: Buffer.from(syntheticGif(320, 240)).toString("base64"),
            },
          ],
        }).pipe(Effect.provide(BunContext.layer)),
      )

      // Also simulate a legacy/pre-existing StoredFile with populated dimensions but corrupt bytes on disk
      const preExistingCorrupt = await Effect.runPromise(
        writeBlobAtomically(root, {
          bytes: new TextEncoder().encode("corrupt-bytes-with-stale-dims"),
          mediaType: "image/jpeg",
          name: "stale.jpg",
          width: 100,
          height: 100,
        }).pipe(Effect.provide(BunContext.layer)),
      )

      const entries: Array<WindowEntry> = [
        ...validPngs.slice(0, 15).map((file, i): WindowEntry => ({
          _tag: "user",
          messageId: MessageId.make(`v-${i}`),
          parts: [{ _tag: "file", file }],
        })),
        { _tag: "user", messageId: MessageId.make("m-rpc"), parts: materialized.parts },
        { _tag: "user", messageId: MessageId.make("m-stale"), parts: [{ _tag: "file", file: preExistingCorrupt }] },
      ]

      const req = await Effect.runPromise(
        buildRequest({
          host: { workingDirectory: root, os: "macOS", shell: "zsh", date: "2026-12-27" },
          toolsJson: "[]",
          model: ServingModelId.make("m"),
          capabilities: { vision: true, tools: true, reasoning: false, contextLength: Option.some(131072) },
          params: emptyParams,
          window: baseWindow(entries),
          sessionDirectory: root,
          extra: [],
          tools: true,
        }).pipe(Effect.provide(BunContext.layer)),
      )

      const parts = req.messages.flatMap((msg) => (Array.isArray(msg.content) ? msg.content : []))
      const imageUrls = parts.filter((part) => part.type === "image_url")
      const texts = req.messages.map((msg) =>
        typeof msg.content === "string"
          ? msg.content
          : Array.isArray(msg.content)
          ? msg.content.flatMap((part) => (part.type === "text" ? [part.text] : [])).join("\n")
          : "",
      ).join("\n")

      // All 15 valid PNGs survive (neither corrupt nor disguised GIF evicted any valid image),
      // and none of the corrupt/mislabeled files are forwarded as image_url.
      expect(imageUrls).toHaveLength(15)
      expect(imageUrls.every((part) => part.image_url.url.startsWith("data:image/png;base64,"))).toBe(true)
      expect(texts).toContain("[Image left out because the file is not a valid viewable image (PNG, JPEG, or WebP).]")
      expect(texts).not.toContain("Older image left out to save space")
    } finally {
      await rm(root, { recursive: true, force: true })
    }
  })
})
