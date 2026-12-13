import { useRef, useState } from "react"
import { Option } from "effect"
import { Result, useAtomValue } from "@effect-atom/atom-react"
import {
  type AttachmentId,
  type ChatAttachment,
  imageMediaTypeFromFilename,
  imageMediaTypeFromMime,
  type RawMessageUpload,
  type SavedImage,
  type SessionId,
} from "@magnitudedev/sdk"
import {
  formatStorageSize,
  type PendingUpload,
  type UploadKind,
  uploadProblem,
  useAgentClient,
} from "@magnitudedev/client-common"
import { Popover } from "@base-ui/react/popover"
import {
  FileIcon,
  FilePdfIcon,
  FileTextIcon,
  ImageIcon,
  PlusIcon,
} from "@phosphor-icons/react"
import { Dialog, DialogContent, DialogHeader, DialogTitle } from "../ui/dialog"
import { ActionTooltip } from "../ui/tooltip"
import { CopyText } from "./shared"

const TEXT_TYPES = /^(text\/|application\/(json|xml|javascript|x-yaml|toml|x-sh|typescript|x-typescript))/
const TEXT_EXTENSIONS = /\.(txt|md|markdown|mdx|csv|tsv|json|jsonc|ya?ml|toml|xml|html?|css|scss|less|js|mjs|cjs|jsx|ts|mts|cts|tsx|py|rb|go|rs|java|kt|swift|c|h|cc|cpp|hpp|cs|php|sh|zsh|bash|fish|ps1|bat|ini|cfg|conf|env|log|sql|graphql|gql|proto|dockerfile|makefile|gitignore)$/i
const TEXT_FILENAMES = /^(dockerfile|makefile|readme|license|changelog|\.env(\..+)?|\.gitignore)$/i

export const IMAGE_ACCEPT = "image/png,image/jpeg,image/webp,.png,.jpg,.jpeg,.webp"
export const DOCUMENT_ACCEPT =
  ".pdf,application/pdf,.txt,.md,.markdown,.csv,.tsv,.json,.yaml,.yml,.toml,.xml,.html,.css,.js,.jsx,.ts,.tsx,.py,.rb,.go,.rs,.java,.c,.h,.cpp,.hpp,.sh,.sql,.log,text/*"

export const classifyFile = (file: { readonly name: string; readonly type: string }): UploadKind => {
  const imageType = imageMediaTypeFromMime(file.type) ?? imageMediaTypeFromFilename(file.name)
  // Local inference decodes PNG, JPEG, and WebP only (not GIF).
  if (imageType !== null && imageType !== "image/gif") {
    return "image"
  }
  if (file.type.toLowerCase() === "application/pdf" || file.name.toLowerCase().endsWith(".pdf")) {
    return "pdf"
  }
  if (
    TEXT_TYPES.test(file.type) ||
    TEXT_EXTENSIONS.test(file.name) ||
    TEXT_FILENAMES.test(file.name.trim())
  ) {
    return "text"
  }
  return "unsupported"
}

const toBase64 = (buffer: ArrayBuffer) => {
  let binary = ""
  const bytes = new Uint8Array(buffer)
  for (let i = 0; i < bytes.length; i += 0x8000) {
    binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  }
  return btoa(binary)
}

const imageSize = (url: string) =>
  new Promise<{ width: number; height: number }>((resolve) => {
    const image = new Image()
    image.onload = () => resolve({ width: image.naturalWidth, height: image.naturalHeight })
    image.onerror = () => resolve({ width: 0, height: 0 })
    image.src = url
  })

/** Converts a chosen, dropped, or pasted File into a staged upload with optional image thumbnail preview. */
export const fileToUpload = async (file: File, pasted = false): Promise<PendingUpload> => {
  const data = toBase64(await file.arrayBuffer())
  const key = `${file.name}:${file.size}:${Date.now()}:${Math.random()}`
  const kind = classifyFile(file)
  if (kind === "image") {
    const mediaType = imageMediaTypeFromMime(file.type) ?? imageMediaTypeFromFilename(file.name) ?? "image/png"
    const previewUrl = URL.createObjectURL(file)
    const { width, height } = await imageSize(previewUrl)
    const upload: RawMessageUpload = pasted
      ? { type: "raw_image_clipboard", data, mediaType, width, height }
      : { type: "raw_image_file", data, filename: file.name, mediaType, width, height }
    return {
      key,
      name: pasted ? "Pasted image" : file.name,
      upload,
      previewUrl: Option.some(previewUrl),
    }
  }
  if (kind === "text") {
    return {
      key,
      name: file.name,
      upload: { type: "raw_text_file", data, filename: file.name },
      previewUrl: Option.none(),
    }
  }
  return {
    key,
    name: file.name,
    upload: {
      type: "raw_file",
      data,
      filename: file.name,
      mediaType: file.type || "application/pdf",
    },
    previewUrl: Option.none(),
  }
}

/** Keep the target composer busy until every selected file has either been staged or rejected. */
export const stageChatFiles = async (
  files: FileList | ReadonlyArray<File>,
  callbacks: {
    readonly pasted: boolean
    readonly preparing: (delta: 1 | -1) => void
    readonly uploads: () => ReadonlyArray<PendingUpload>
    readonly add: (uploads: ReadonlyArray<PendingUpload>) => void
    readonly notice: (message: string) => void
  },
) => {
  callbacks.preparing(1)
  try {
    const added: Array<PendingUpload> = []
    for (const file of [...files]) {
      const problem = uploadProblem([...callbacks.uploads(), ...added], {
        name: callbacks.pasted ? "The pasted image" : file.name,
        size: file.size,
        kind: classifyFile(file),
      })
      if (Option.isSome(problem)) {
        callbacks.notice(problem.value)
        continue
      }
      const upload = await fileToUpload(file, callbacks.pasted).catch(() => undefined)
      if (upload === undefined) callbacks.notice(`${file.name} could not be read.`)
      else added.push(upload)
    }
    if (added.length > 0) callbacks.add(added)
  } finally {
    callbacks.preparing(-1)
  }
}

export const revokeUploadPreviews = (uploads: ReadonlyArray<PendingUpload>) => {
  for (const upload of uploads) {
    if (Option.isSome(upload.previewUrl)) URL.revokeObjectURL(upload.previewUrl.value)
  }
}

/** Bottom-left composer + menu for attaching images, PDFs, or text/code files. */
export function AddAttachmentMenu({
  onFiles,
  input,
  disabled,
}: {
  onFiles: (files: FileList) => void
  input: React.RefObject<HTMLTextAreaElement | null>
  disabled?: boolean
}) {
  const [open, setOpen] = useState(false)
  const imageInput = useRef<HTMLInputElement>(null)
  const docInput = useRef<HTMLInputElement>(null)

  const handleChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    if (event.target.files && event.target.files.length > 0) {
      onFiles(event.target.files)
    }
    event.target.value = ""
  }

  return (
    <>
      <input ref={imageInput} type="file" multiple accept={IMAGE_ACCEPT} hidden onChange={handleChange} />
      <input ref={docInput} type="file" multiple accept={DOCUMENT_ACCEPT} hidden onChange={handleChange} />
      <Popover.Root open={open} onOpenChange={setOpen}>
        <ActionTooltip
          label="Add images or files"
          trigger={
            <Popover.Trigger
              type="button"
              aria-label="Add images or files"
              disabled={disabled}
              className="chat-composer-icon"
            >
              <PlusIcon />
            </Popover.Trigger>
          }
        />
        <Popover.Portal>
          <Popover.Positioner side="top" align="start" sideOffset={6} className="isolate z-50">
            <Popover.Popup finalFocus={input} className="chat-popover w-52">
              <div className="chat-popover-list">
                <button
                  type="button"
                  onClick={() => {
                    setOpen(false)
                    imageInput.current?.click()
                  }}
                >
                  <span className="chat-popover-row">
                    <ImageIcon className="size-4 shrink-0" />
                    Add images
                  </span>
                </button>
                <button
                  type="button"
                  onClick={() => {
                    setOpen(false)
                    docInput.current?.click()
                  }}
                >
                  <span className="chat-popover-row">
                    <FileTextIcon className="size-4 shrink-0" />
                    Add PDF or text file
                  </span>
                </button>
              </div>
            </Popover.Popup>
          </Popover.Positioner>
        </Popover.Portal>
      </Popover.Root>
    </>
  )
}

/** Staged attachment chips rendered above the composer textarea. */
export function ComposerUploadChips({
  uploads,
  onRemove,
}: {
  uploads: ReadonlyArray<PendingUpload>
  onRemove: (upload: PendingUpload) => void
}) {
  if (uploads.length === 0) return null
  return (
    <div className="mb-2 flex flex-wrap gap-1.5" aria-label="Attached files">
      {uploads.map((upload) => {
        const isPdf = upload.upload.type === "raw_file"
        return (
          <span key={upload.key} className="chat-chip">
            <span className="chat-chip-open">
              {Option.match(upload.previewUrl, {
                onNone: () =>
                  isPdf ? (
                    <FilePdfIcon aria-hidden="true" className="size-3.5 shrink-0" />
                  ) : (
                    <FileIcon aria-hidden="true" className="size-3.5 shrink-0" />
                  ),
                onSome: (url) => <img src={url} alt="" className="chat-chip-thumb" />,
              })}
              <span className="truncate">{upload.name}</span>
            </span>
            <button
              type="button"
              aria-label={`Remove ${upload.name}`}
              className="chat-chip-remove"
              onClick={() => onRemove(upload)}
            >
              ×
            </button>
          </span>
        )
      })}
    </div>
  )
}

function ImageAttachmentThumb({
  chatId,
  image,
  onOpen,
}: {
  chatId: SessionId
  image: SavedImage
  onOpen: (src: string) => void
}) {
  const client = useAgentClient()
  const loaded = useAtomValue(client.Chat.ReadChatAttachment({ chatId, attachmentId: image.id })).result
  const src = Result.isSuccess(loaded) && Option.isSome(loaded.value.data)
    ? `data:${loaded.value.mediaType};base64,${loaded.value.data.value}`
    : null

  if (src === null) {
    return (
      <span className="chat-chip">
        <span className="chat-chip-open">
          <ImageIcon aria-hidden="true" className="size-3.5 shrink-0" />
          <span className="truncate">{image.name}</span>
        </span>
      </span>
    )
  }

  return (
    <button
      type="button"
      onClick={() => onOpen(src)}
      aria-label={`View image ${image.name}`}
      className="group relative overflow-hidden rounded-xl border border-slate-200 bg-slate-100 transition-opacity hover:opacity-90 focus-visible:outline-2 focus-visible:outline-blue-500 dark:border-slate-700 dark:bg-slate-850"
    >
      <img
        src={src}
        alt={image.name}
        className="block max-h-44 max-w-[220px] object-cover"
      />
    </button>
  )
}

function TextPreviewDialog({
  chatId,
  attachment,
  onClose,
  notify,
}: {
  chatId: SessionId
  attachment: Extract<ChatAttachment, { _tag: "text_file" | "file" }>
  onClose: () => void
  notify: (text: string) => void
}) {
  const client = useAgentClient()
  const loaded = useAtomValue(
    client.Chat.ReadChatAttachment({ chatId, attachmentId: attachment.id }),
  ).result
  const text = Result.isSuccess(loaded) ? Option.getOrUndefined(loaded.value.text) : undefined
  const subtitle =
    attachment._tag === "file" && Option.isSome(attachment.pageCount)
      ? `${attachment.pageCount.value} ${attachment.pageCount.value === 1 ? "page" : "pages"} · ${formatStorageSize(attachment.bytes)}${attachment.truncated ? " · Truncated" : ""}`
      : `${formatStorageSize(attachment.bytes)}${attachment.truncated ? " · Truncated" : ""}`

  return (
    <Dialog open onOpenChange={(open) => { if (!open) onClose() }}>
      <DialogContent className="flex max-h-[80vh] flex-col sm:max-w-2xl">
        <DialogHeader className="min-w-0 pr-8">
          <DialogTitle className="truncate">{attachment.name}</DialogTitle>
          <p className="text-xs text-slate-500 dark:text-slate-400">{subtitle}</p>
        </DialogHeader>
        <div className="min-h-0 flex-1 overflow-auto rounded-md border border-slate-200 bg-slate-50 p-3 dark:border-slate-750 dark:bg-slate-900">
          {Result.isInitial(loaded) ? (
            <p className="text-xs text-slate-500">Loading attachment…</p>
          ) : Result.isFailure(loaded) || text === undefined ? (
            <p className="text-xs text-red-600 dark:text-red-400">Could not load this attachment.</p>
          ) : (
            <pre className="whitespace-pre-wrap break-words font-mono text-xs leading-5 text-slate-800 dark:text-slate-200">
              {text}
            </pre>
          )}
        </div>
        {text !== undefined && text.length > 0 && (
          <div className="flex justify-end">
            <CopyText text={text} label="Copy attachment text" notify={notify} />
          </div>
        )}
      </DialogContent>
    </Dialog>
  )
}

/** Attachments rendered above a sent user message bubble (thumbnails + chips, with lightbox & text preview dialogs). */
export function MessageAttachments({
  chatId,
  attachments,
  notify,
}: {
  chatId: SessionId
  attachments: ReadonlyArray<ChatAttachment>
  notify: (text: string) => void
}) {
  const [lightbox, setLightbox] = useState<{ readonly name: string; readonly src: string } | null>(null)
  const [previewDoc, setPreviewDoc] = useState<Extract<ChatAttachment, { _tag: "text_file" | "file" }> | null>(null)

  if (attachments.length === 0) return null

  const images = attachments.filter((a): a is Extract<ChatAttachment, { _tag: "image" }> => a._tag === "image")
  const documents = attachments.filter(
    (a): a is Extract<ChatAttachment, { _tag: "text_file" | "file" }> => a._tag !== "image",
  )

  return (
    <>
      {images.length > 0 && (
        <div className="flex flex-wrap items-end justify-end gap-2">
          {images.map((item) => (
            <ImageAttachmentThumb
              key={item.image.id}
              chatId={chatId}
              image={item.image}
              onOpen={(src) => setLightbox({ name: item.image.name, src })}
            />
          ))}
        </div>
      )}
      {documents.length > 0 && (
        <div className="flex flex-wrap justify-end gap-1.5">
          {documents.map((item) => {
            const isPdf = item._tag === "file" && item.mediaType === "application/pdf"
            const meta =
              item._tag === "file" && Option.isSome(item.pageCount)
                ? `${item.pageCount.value}p`
                : formatStorageSize(item.bytes)
            return (
              <span key={item.id as AttachmentId} className="chat-chip">
                <button
                  type="button"
                  className="chat-chip-open"
                  onClick={() => setPreviewDoc(item)}
                  aria-label={`Preview ${item.name}`}
                >
                  {isPdf ? (
                    <FilePdfIcon aria-hidden="true" className="size-3.5 shrink-0" />
                  ) : (
                    <FileIcon aria-hidden="true" className="size-3.5 shrink-0" />
                  )}
                  <span className="truncate">{item.name}</span>
                  <span className="shrink-0 text-[11px] text-slate-400 dark:text-slate-500">{meta}</span>
                </button>
              </span>
            )
          })}
        </div>
      )}
      {lightbox !== null && (
        <Dialog open onOpenChange={(open) => { if (!open) setLightbox(null) }}>
          <DialogContent className="flex max-h-[90vh] flex-col sm:max-w-4xl">
            <DialogHeader className="min-w-0 pr-8">
              <DialogTitle className="truncate">{lightbox.name}</DialogTitle>
            </DialogHeader>
            <div className="flex min-h-0 flex-1 items-center justify-center overflow-auto">
              <img
                src={lightbox.src}
                alt={lightbox.name}
                className="max-h-[76vh] max-w-full rounded-lg object-contain"
              />
            </div>
          </DialogContent>
        </Dialog>
      )}
      {previewDoc !== null && (
        <TextPreviewDialog
          chatId={chatId}
          attachment={previewDoc}
          onClose={() => setPreviewDoc(null)}
          notify={notify}
        />
      )}
    </>
  )
}
