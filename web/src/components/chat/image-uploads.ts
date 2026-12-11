import { MAX_MESSAGE_IMAGES, MAX_MESSAGE_IMAGE_BASE64_LENGTH, type ChatImageUpload, imageMediaTypeFromMime } from "@magnitudedev/sdk"

/**
 * The longest edge an image is scaled to before it is sent: enough for a model to read a screenshot
 * or a photo, small enough that a message's log stays quick to replay.
 */
export const MAX_IMAGE_EDGE = 1024

export const TOO_MANY_IMAGES = `A message holds up to ${MAX_MESSAGE_IMAGES} images.`
export const UNSUPPORTED_IMAGE = "That file is not a PNG, JPEG, WebP or GIF image."
export const IMAGE_TOO_LARGE = "That image is too large to send. Try a smaller one."
export const IMAGE_UNREADABLE = "That image could not be read."

/** An image's size as it is sent: its own when it already fits, else its longest edge scaled down to fit. */
export const scaledSize = ({ width, height }: { readonly width: number; readonly height: number }) => {
  const longest = Math.max(width, height)
  if (longest <= MAX_IMAGE_EDGE) return { width: Math.max(1, Math.round(width)), height: Math.max(1, Math.round(height)) }
  const scale = MAX_IMAGE_EDGE / longest
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) }
}

/** The images among files dropped, pasted or chosen: everything else is left to the text field. */
export const imageFilesFrom = (files: readonly File[]): readonly File[] =>
  files.filter((file) => imageMediaTypeFromMime(file.type) !== null)

/** Whether adding `adding` images to `existing` overruns what one message holds. */
export const exceedsImageCount = (existing: number, adding: number): boolean =>
  existing + adding > MAX_MESSAGE_IMAGES

const drawn = (bitmap: ImageBitmap, size: { readonly width: number; readonly height: number }) => {
  const canvas = document.createElement("canvas")
  canvas.width = size.width
  canvas.height = size.height
  const context = canvas.getContext("2d")
  if (context === null) throw new Error(IMAGE_UNREADABLE)
  context.drawImage(bitmap, 0, 0, size.width, size.height)
  return canvas
}

const encoded = (canvas: HTMLCanvasElement, mediaType: string, quality?: number) =>
  new Promise<Blob>((resolve, reject) =>
    canvas.toBlob((blob) => (blob === null ? reject(new Error(IMAGE_UNREADABLE)) : resolve(blob)), mediaType, quality))

const base64Of = (blob: Blob) =>
  new Promise<string>((resolve, reject) => {
    const reader = new FileReader()
    reader.onload = () => resolve(String(reader.result).split(",")[1] ?? "")
    reader.onerror = () => reject(new Error(IMAGE_UNREADABLE))
    reader.readAsDataURL(blob)
  })

/**
 * An image as a message sends it: scaled to `MAX_IMAGE_EDGE`, then encoded until its bytes fit one
 * message. A PNG stays lossless while it fits, so a screenshot's text stays legible; past that, and
 * for every other type, it is re-encoded as a JPEG at the best quality that fits.
 */
export const toImageUpload = async (file: Blob): Promise<ChatImageUpload> => {
  const mediaType = imageMediaTypeFromMime(file.type)
  if (mediaType === null) throw new Error(UNSUPPORTED_IMAGE)
  const bitmap = await createImageBitmap(file)
  try {
    const size = scaledSize(bitmap)
    const canvas = drawn(bitmap, size)
    const attempts: ReadonlyArray<readonly [string, number | undefined]> = mediaType === "image/png"
      ? [["image/png", undefined], ["image/jpeg", 0.85], ["image/jpeg", 0.7]]
      : [["image/jpeg", 0.9], ["image/jpeg", 0.75], ["image/jpeg", 0.6]]
    for (const [type, quality] of attempts) {
      const data = await base64Of(await encoded(canvas, type, quality))
      if (data.length <= MAX_MESSAGE_IMAGE_BASE64_LENGTH) {
        return { mediaType: type === "image/png" ? "image/png" : "image/jpeg", width: size.width, height: size.height, data }
      }
    }
    throw new Error(IMAGE_TOO_LARGE)
  } finally {
    bitmap.close()
  }
}

/** The uploads for these images, appended to the ones already in the draft. */
export const uploadImages = async (existing: readonly ChatImageUpload[], files: readonly File[]): Promise<readonly ChatImageUpload[]> => {
  const images = imageFilesFrom(files)
  if (images.length === 0) throw new Error(UNSUPPORTED_IMAGE)
  if (exceedsImageCount(existing.length, images.length)) throw new Error(TOO_MANY_IMAGES)
  const added = await Promise.all(images.map(toImageUpload))
  return [...existing, ...added]
}
