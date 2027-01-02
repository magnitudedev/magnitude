import { Registry } from "@effect-atom/atom-react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { SessionId } from "@magnitudedev/sdk"
import { draftSendable, emptyDraft, preparingUploads, sessionDraft } from "@magnitudedev/client-common"
import { attachFiles, draftToSend, removePreparing } from "./composer"
import { translateUi, type UiTranslator } from "../../i18n/draft"

/** A file whose read ends when the test says so. */
const slowFile = (name: string, type = "text/plain") => {
  let finish!: () => void
  let fail!: () => void
  const read = new Promise<ArrayBuffer>((resolve, reject) => {
    finish = () => resolve(new Uint8Array([97]).buffer)
    fail = () => reject(new Error("read failed"))
  })
  const file = new File(["a"], name, { type })
  Object.defineProperty(file, "arrayBuffer", { value: () => read })
  return { file, finish, fail }
}

const chat = SessionId.make("chat")

const composer = () => {
  const registry = Registry.make()
  const notices: string[] = []
  return {
    registry,
    notices,
    attach: (...files: ReadonlyArray<{ readonly file: File }>) => attachFiles(registry, chat, files.map(({ file }) => file), false, (text) => notices.push(text)),
    write: (text: string) => registry.set(sessionDraft(chat), { ...registry.get(sessionDraft(chat)), text }),
    reading: () => registry.get(preparingUploads(chat)).map((item) => item.name),
    attached: () => registry.get(sessionDraft(chat)).uploads.map((upload) => upload.name),
    sendable: () => draftSendable(registry.get(sessionDraft(chat)), registry.get(preparingUploads(chat))),
  }
}

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe("attaching files to a message", () => {
  it("keeps Korean attachment errors while the shared registry guards preparing uploads", async () => {
    const { registry, notices, reading, sendable } = composer()
    const trUi: UiTranslator = (source, params) => translateUi("ko", source, params)
    const large = slowFile("huge.png", "image/png")
    Object.defineProperty(large.file, "size", { value: 9 * 1024 * 1024 })
    await attachFiles(registry, chat, [large.file], true, (text) => notices.push(text), trUi)
    expect(notices).toEqual([trUi("{name} is larger than {limit}, the most an image can be, so it was not attached.", { name: trUi("The pasted image"), limit: "8 MB" })])
    expect(reading()).toEqual([])

    const folder = slowFile("folder")
    const done = attachFiles(registry, chat, [folder.file], false, (text) => notices.push(text), trUi)
    expect(reading()).toEqual(["folder"])
    expect(sendable()).toBe(false)
    folder.fail()
    await done
    expect(notices[1]).toBe(trUi("{name} could not be added. To include a folder, use + and choose it.", { name: "folder" }))
    expect(reading()).toEqual([])
  })

  it("holds the message until every file is read, keeping what is typed meanwhile", async () => {
    const { registry, attach, write, reading, attached, sendable } = composer()
    write("Summarise")
    const [first, second, third] = [slowFile("first.log"), slowFile("second.log"), slowFile("third.log")]
    const both = attach(first, second)
    const later = attach(third)
    expect(reading()).toEqual(["first.log", "second.log", "third.log"])
    expect(sendable()).toBe(false)

    third.finish()
    await later
    write("Summarise these")
    expect(sendable()).toBe(false)

    first.finish()
    second.finish()
    await both
    expect(sendable()).toBe(true)
    expect(attached()).toEqual(["third.log", "first.log", "second.log"])
    expect(registry.get(sessionDraft(chat)).text).toBe("Summarise these")
    expect(registry.get(sessionDraft(null)).uploads).toEqual([])
  })

  it("keeps files in the order they were chosen, whichever is read first", async () => {
    const { attach, attached } = composer()
    const [first, second, third] = [slowFile("1.txt"), slowFile("2.txt"), slowFile("3.txt")]
    const done = attach(first, second, third)
    third.finish()
    await expect.poll(attached).toEqual(["3.txt"])
    first.finish()
    await expect.poll(attached).toEqual(["1.txt", "3.txt"])
    second.finish()
    await done
    expect(attached()).toEqual(["1.txt", "2.txt", "3.txt"])
  })

  it("lets the message go once a file that cannot be read is reported, with the files beside it", async () => {
    const { attach, notices, reading, attached, sendable } = composer()
    const [folder, notes] = [slowFile("folder"), slowFile("notes.txt")]
    const done = attach(folder, notes)
    folder.fail()
    notes.finish()
    await done
    expect(reading()).toEqual([])
    expect(attached()).toEqual(["notes.txt"])
    expect(sendable()).toBe(true)
    expect(notices).toHaveLength(1)
  })

  it("reads the files beside one that never finishes, and sends once that one is removed", async () => {
    const { registry, attach, reading, attached, sendable } = composer()
    const [stuck, quick] = [slowFile("network-drive.log"), slowFile("quick.txt")]
    void attach(stuck, quick)
    quick.finish()
    await expect.poll(attached).toEqual(["quick.txt"])
    expect(reading()).toEqual(["network-drive.log"])
    expect(sendable()).toBe(false)
    registry.set(preparingUploads(chat), [])
    expect(sendable()).toBe(true)
  })

  it("does not add a file that was removed while it was read", async () => {
    const { registry, attach, write, attached, sendable } = composer()
    const stuck = slowFile("network-drive.log")
    const done = attach(stuck)
    registry.set(preparingUploads(chat), [])
    write("Never mind the log")
    expect(sendable()).toBe(true)
    stuck.finish()
    await done
    expect(attached()).toEqual([])
  })

  it("does not bring back a file that joined when the one beside it is removed before the next render", async () => {
    const { registry, attach, reading, attached, sendable } = composer()
    const [quick, stuck] = [slowFile("quick.txt"), slowFile("network-drive.log")]
    void attach(quick, stuck)
    const rendered = registry.get(preparingUploads(chat))
    quick.finish()
    await expect.poll(attached).toEqual(["quick.txt"])
    removePreparing(registry, chat, rendered[1]!)
    expect(reading()).toEqual([])
    expect(attached()).toEqual(["quick.txt"])
    expect(sendable()).toBe(true)
  })

  it("frees the preview of an image that was removed while it was read, and keeps one that joins", async () => {
    vi.stubGlobal("Image", class {
      onload?: () => void
      set src(_: string) { queueMicrotask(() => this.onload?.()) }
    })
    const created = vi.spyOn(URL, "createObjectURL").mockReturnValueOnce("blob:kept").mockReturnValueOnce("blob:removed")
    const revoked = vi.spyOn(URL, "revokeObjectURL").mockReturnValue()
    const { registry, attach, attached } = composer()
    const [kept, removed] = [slowFile("kept.png", "image/png"), slowFile("removed.png", "image/png")]
    const done = attach(kept, removed)
    kept.finish()
    await expect.poll(attached).toEqual(["kept.png"])
    registry.set(preparingUploads(chat), [])
    removed.finish()
    await done
    expect(attached()).toEqual(["kept.png"])
    expect(created).toHaveBeenCalledTimes(2)
    expect(revoked.mock.calls).toEqual([["blob:removed"]])
  })

  it("sends the draft as it is at that moment, not one from before a file was chosen or joined", async () => {
    const { registry, attach, write } = composer()
    write("Summarise")
    expect(draftToSend(registry, chat)?.text).toBe("Summarise")
    const log = slowFile("slow.log")
    const done = attach(log)
    expect(draftToSend(registry, chat)).toBeUndefined()
    log.finish()
    await done
    expect(draftToSend(registry, chat)).toBe(registry.get(sessionDraft(chat)))
    expect(draftToSend(registry, chat)?.uploads.map((upload) => upload.name)).toEqual(["slow.log"])
    registry.set(sessionDraft(chat), emptyDraft)
    expect(draftToSend(registry, chat)).toBeUndefined()
  })
})
