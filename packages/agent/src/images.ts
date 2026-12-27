import { Effect, Option } from "effect"
import {
  imageMediaTypeFromFilename,
  type ImageMediaType,
  isViewableImageMediaType,
  MAX_IMAGE_FILE_UPLOAD_BYTES,
  VIEWABLE_IMAGE_MEDIA_TYPES,
  type ViewableImageMediaType,
} from "@magnitudedev/acn-protocol/schemas/attachments"
import type { StoredFile } from "@magnitudedev/acn-protocol/schemas/agent-event"
import { writeBlobAtomically } from "./blobs"
import { failure } from "./tools/tool"

export { isViewableImageMediaType, VIEWABLE_IMAGE_MEDIA_TYPES, type ViewableImageMediaType }

/** Matches `inference/engine/artifacts/src/media.rs` (`MAX_PREPARED_BYTES = 512 << 20`). */
export const MAX_PREPARED_IMAGE_BYTES = 512 * 1024 * 1024

/**
 * Conservative per-request prepared pixel budget beneath `magnitude-inference`'s 512 MiB
 * `MAX_PREPARED_BYTES` ceiling. Leaves 64 MiB headroom for processor metadata tensors,
 * slice overviews, and model-specific alignment differences.
 */
export const MAX_REQUEST_PREPARED_IMAGE_BYTES = 448 * 1024 * 1024

/**
 * Conservative prepared byte estimate when neither `StoredFile` metadata nor file header
 * bytes yield pixel dimensions (~1 full-screen 1080×2400 screenshot).
 */
export const UNKNOWN_IMAGE_PREPARED_BYTES = 64 * 1024 * 1024

/** Upper bound on vision cell side (`patch * merge`, e.g. 28, 32, 42, 48) across model families. */
const PREPARED_IMAGE_CELL_ALIGN = 48
/** Worst-case prepared storage per pixel: 3 RGB channels × 2 temporal frames × 4-byte f32. */
const PREPARED_IMAGE_BYTES_PER_PIXEL = 3 * 2 * 4
/** Worst-case decoded pixel buffer per pixel in `preprocessing.rs` (RGBA f32). */
const MAX_DECODED_IMAGE_BYTES_PER_PIXEL = 16

/** Matches `inference/engine/artifacts/src/preprocessing.rs` (`MAX_IMAGE_DIMENSION`, `ASPECT_LIMIT`). */
const MAX_IMAGE_DIMENSION = 32_768
const MAX_IMAGE_ASPECT_RATIO = 200

/** Conservative prepared tensor byte estimate matching `ImageProcessor::prepared_rows`. */
export const estimatedPreparedImageBytes = (width: number, height: number): number => {
  const alignedWidth = Math.ceil(width / PREPARED_IMAGE_CELL_ALIGN) * PREPARED_IMAGE_CELL_ALIGN
  const alignedHeight = Math.ceil(height / PREPARED_IMAGE_CELL_ALIGN) * PREPARED_IMAGE_CELL_ALIGN
  return alignedWidth * alignedHeight * PREPARED_IMAGE_BYTES_PER_PIXEL
}

/** Whether pixel dimensions exceed `preprocessing.rs` dimension or aspect-ratio limits. */
export const exceedsImageDimensions = (width: number, height: number): boolean =>
  width <= 0
  || height <= 0
  || width > MAX_IMAGE_DIMENSION
  || height > MAX_IMAGE_DIMENSION
  || Math.max(width, height) / Math.min(width, height) > MAX_IMAGE_ASPECT_RATIO

/** Whether a single image's raw decoded pixel buffer exceeds `MAX_PREPARED_IMAGE_BYTES` in `preprocessing.rs`. */
export const exceedsDecodedImageCapacity = (width: number, height: number): boolean =>
  width * height * MAX_DECODED_IMAGE_BYTES_PER_PIXEL > MAX_PREPARED_IMAGE_BYTES

type ParsedImageHeader = {
  readonly mediaType: ImageMediaType | "image/bmp"
  readonly width: number
  readonly height: number
}

const validHeader = (
  mediaType: ParsedImageHeader["mediaType"],
  width: number,
  height: number,
): Option.Option<ParsedImageHeader> =>
  width > 0 && height > 0 ? Option.some({ mediaType, width, height }) : Option.none()

/** Parses image format and pixel dimensions from header bytes: PNG, JPEG, WebP, GIF, or BMP. */
const parseImageHeader = (bytes: Uint8Array): Option.Option<ParsedImageHeader> => {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  if (bytes.length >= 24 && bytes[0] === 0x89 && bytes[1] === 0x50 && bytes[2] === 0x4e && bytes[3] === 0x47) {
    return validHeader("image/png", view.getUint32(16), view.getUint32(20))
  }
  if (bytes.length >= 10 && bytes[0] === 0x47 && bytes[1] === 0x49 && bytes[2] === 0x46) {
    return validHeader("image/gif", view.getUint16(6, true), view.getUint16(8, true))
  }
  if (bytes.length >= 22 && bytes[0] === 0x42 && bytes[1] === 0x4d) {
    const dibSize = view.getUint32(14, true)
    if (dibSize === 12) {
      return validHeader("image/bmp", view.getUint16(18, true), view.getUint16(20, true))
    }
    if (dibSize >= 40 && bytes.length >= 26) {
      return validHeader("image/bmp", view.getInt32(18, true), Math.abs(view.getInt32(22, true)))
    }
  }
  if (
    bytes.length >= 25 &&
    bytes[0] === 0x52 && bytes[1] === 0x49 && bytes[2] === 0x46 && bytes[3] === 0x46 &&
    bytes[8] === 0x57 && bytes[9] === 0x45 && bytes[10] === 0x42 && bytes[11] === 0x50
  ) {
    const chunk = String.fromCharCode(bytes[12]!, bytes[13]!, bytes[14]!, bytes[15]!)
    if (chunk === "VP8X" && bytes.length >= 30) {
      return validHeader(
        "image/webp",
        1 + (bytes[24]! | (bytes[25]! << 8) | (bytes[26]! << 16)),
        1 + (bytes[27]! | (bytes[28]! << 8) | (bytes[29]! << 16)),
      )
    }
    if (chunk === "VP8 " && bytes.length >= 30) {
      return validHeader("image/webp", view.getUint16(26, true) & 0x3fff, view.getUint16(28, true) & 0x3fff)
    }
    if (chunk === "VP8L" && bytes.length >= 25) {
      const b = bytes
      return validHeader(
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
        return validHeader("image/jpeg", view.getUint16(offset + 5), view.getUint16(offset + 3))
      }
      offset += length
    }
  }
  return Option.none()
}

/** An image's pixel dimensions from its header bytes: PNG, JPEG, WebP, GIF, or BMP. */
export const imageDimensions = (bytes: Uint8Array): Option.Option<{ readonly width: number; readonly height: number }> =>
  Option.map(parseImageHeader(bytes), ({ width, height }) => ({ width, height }))

/** An image's type and size from its first bytes: PNG, JPEG, GIF or WebP. */
export const imageInfo = (bytes: Uint8Array): Option.Option<{ readonly mediaType: ImageMediaType; readonly width: number; readonly height: number }> =>
  Option.filter(parseImageHeader(bytes), (header): header is { readonly mediaType: ImageMediaType; readonly width: number; readonly height: number } =>
    header.mediaType !== "image/bmp",
  )

/** An image's sniffed header only when `magnitude-inference` can decode it (PNG, JPEG, or WebP). */
export const viewableImageInfo = (bytes: Uint8Array): Option.Option<{ readonly mediaType: ViewableImageMediaType; readonly width: number; readonly height: number }> =>
  Option.filter(imageInfo(bytes), (header): header is { readonly mediaType: ViewableImageMediaType; readonly width: number; readonly height: number } =>
    isViewableImageMediaType(header.mediaType),
  )

/** Validates and atomically saves image bytes into `sessions/<sessionId>/blobs/<id>`. */
export const saveImage = (sessionDirectory: string, image: { readonly name?: string; readonly bytes: Uint8Array }) => Effect.gen(function* () {
  const label = image.name ?? "image"
  if (image.bytes.byteLength > MAX_IMAGE_FILE_UPLOAD_BYTES) {
    return yield* Effect.fail(failure(`${label} is larger than 8 MB, so it cannot be shown to the model.`))
  }
  const info = yield* Option.match(imageInfo(image.bytes), {
    onNone: () => Option.match(Option.fromNullable(image.name === undefined ? null : imageMediaTypeFromFilename(image.name)), {
      onNone: () => Effect.fail(failure(`${label} is not an image the model can view.`)),
      onSome: () => Effect.fail(failure(`${label} could not be decoded as an image.`)),
    }),
    onSome: Effect.succeed,
  })
  // `magnitude-inference` decodes PNG, JPEG, and WebP only (`image` crate features).
  if (info.mediaType === "image/gif") {
    return yield* Effect.fail(failure(`${label} is a GIF, which local models cannot view. Attach PNG, JPEG, or WebP images.`))
  }
  if (exceedsImageDimensions(info.width, info.height)) {
    return yield* Effect.fail(failure(`${label} has unsupported dimensions (${info.width}×${info.height}).`))
  }
  if (exceedsDecodedImageCapacity(info.width, info.height)) {
    return yield* Effect.fail(failure(`${label} has too many pixels (${info.width}×${info.height}) for the model to decode.`))
  }
  return yield* writeBlobAtomically(sessionDirectory, {
    bytes: image.bytes,
    mediaType: info.mediaType,
    name: image.name,
    width: info.width,
    height: info.height,
  }).pipe(Effect.mapError(() => failure("The image could not be saved.")))
})
