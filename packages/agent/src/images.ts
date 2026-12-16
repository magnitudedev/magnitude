import { FileSystem } from "@effect/platform/FileSystem"
import { Path } from "@effect/platform/Path"
import { Effect, Option } from "effect"
import {
  canonicalExtensionForImageMediaType,
  imageMediaTypeFromFilename,
  type ImageMediaType,
  MAX_IMAGE_FILE_UPLOAD_BYTES,
} from "@magnitudedev/acn-protocol/schemas/attachments"
import { generateAttachmentId } from "@magnitudedev/acn-protocol/schemas/identifier"
import type { SavedImage } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { failure } from "./tools/tool"

/** Matches `inference/engine/artifacts/src/preprocessing.rs` (`MAX_IMAGE_DIMENSION`, `ASPECT_LIMIT`). */
const MAX_IMAGE_DIMENSION = 32_768
const MAX_IMAGE_ASPECT_RATIO = 200

const validImageInfo = (mediaType: ImageMediaType, width: number, height: number) =>
  width > 0 && height > 0 ? Option.some({ mediaType, width, height }) : Option.none()

/** An image's type and size from its first bytes: PNG, JPEG, GIF or WebP. */
export const imageInfo = (bytes: Uint8Array): Option.Option<{ readonly mediaType: ImageMediaType; readonly width: number; readonly height: number }> => {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (bytes.length > 24 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return validImageInfo("image/png", view.getUint32(16), view.getUint32(20))
  }
  if (bytes.length > 10 && bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46) {
    return validImageInfo("image/gif", view.getUint16(6, true), view.getUint16(8, true))
  }
  if (
    bytes.length > 30 &&
    bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
    bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50
  ) {
    const chunk = String.fromCharCode(bytes[12]!, bytes[13]!, bytes[14]!, bytes[15]!)
    if (chunk === "VP8X") {
      return validImageInfo(
        "image/webp",
        1 + (bytes[24]! | (bytes[25]! << 8) | (bytes[26]! << 16)),
        1 + (bytes[27]! | (bytes[28]! << 8) | (bytes[29]! << 16)),
      )
    }
    if (chunk === "VP8 ") {
      return validImageInfo("image/webp", view.getUint16(26, true) & 0x3fff, view.getUint16(28, true) & 0x3fff)
    }
    if (chunk === "VP8L") {
      const b = bytes
      return validImageInfo(
        "image/webp",
        1 + (((b[22]! & 0x3f) << 8) | b[21]!),
        1 + (((b[24]! & 0x0f) << 10) | (b[23]! << 2) | ((b[22]! & 0xc0) >> 6)),
      )
    }
  }
  if (bytes.length > 4 && bytes[0] === 0xff && bytes[1] === 0xd8) {
    let offset = 2
    while (offset < bytes.length) {
      if (bytes[offset] !== 0xff) return Option.none()
      while (offset < bytes.length && bytes[offset] === 0xff) offset += 1
      if (offset >= bytes.length) return Option.none()
      const marker = bytes[offset]!
      offset += 1
      if (marker === 0x00 || marker === 0x01 || (marker >= 0xd0 && marker <= 0xd9)) {
        if (marker === 0xd9) return Option.none()
        continue
      }
      if (offset + 2 > bytes.length) return Option.none()
      const length = view.getUint16(offset)
      if (length < 2 || offset + length > bytes.length) return Option.none()
      if (marker >= 0xc0 && marker <= 0xcf && marker !== 0xc4 && marker !== 0xc8 && marker !== 0xcc) {
        if (offset + 7 > bytes.length) return Option.none()
        return validImageInfo("image/jpeg", view.getUint16(offset + 5), view.getUint16(offset + 3))
      }
      offset += length
    }
  }
  return Option.none()
}

/** Saves image bytes into the session's `attachments/` folder, once, as they enter history. */
export const saveImage = (sessionDirectory: string, image: { readonly name: string; readonly bytes: Uint8Array }) => Effect.gen(function* () {
  const fs = yield* FileSystem
  const path = yield* Path
  if (image.bytes.byteLength > MAX_IMAGE_FILE_UPLOAD_BYTES) {
    return yield* Effect.fail(failure(`${image.name} is larger than 8 MB, so it cannot be shown to the model.`))
  }
  const info = yield* Option.match(imageInfo(image.bytes), {
    onNone: () => Option.match(Option.fromNullable(imageMediaTypeFromFilename(image.name)), {
      onNone: () => Effect.fail(failure(`${image.name} is not an image the model can view.`)),
      onSome: () => Effect.fail(failure(`${image.name} could not be decoded as an image.`)),
    }),
    onSome: Effect.succeed,
  })
  // `magnitude-inference` decodes PNG, JPEG, and WebP only (`image` crate features).
  if (info.mediaType === "image/gif") {
    return yield* Effect.fail(failure(`${image.name} is a GIF, which local models cannot view. Attach PNG, JPEG, or WebP images.`))
  }
  if (
    info.width > MAX_IMAGE_DIMENSION ||
    info.height > MAX_IMAGE_DIMENSION ||
    Math.max(info.width, info.height) / Math.min(info.width, info.height) > MAX_IMAGE_ASPECT_RATIO
  ) {
    return yield* Effect.fail(failure(`${image.name} has unsupported dimensions (${info.width}×${info.height}).`))
  }
  const id = yield* generateAttachmentId
  const directory = path.join(sessionDirectory, "attachments")
  yield* fs.makeDirectory(directory, { recursive: true }).pipe(Effect.mapError(() => failure("The image could not be saved.")))
  yield* fs.writeFile(path.join(directory, `${id}.${canonicalExtensionForImageMediaType(info.mediaType)}`), image.bytes).pipe(Effect.mapError(() => failure("The image could not be saved.")))
  return { id, name: image.name, mediaType: info.mediaType, bytes: image.bytes.byteLength, width: info.width, height: info.height } satisfies SavedImage
})
