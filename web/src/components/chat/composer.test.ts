import { Registry } from "@effect-atom/atom-react"
import { describe, expect, it } from "vitest"
import { SessionId } from "@magnitudedev/sdk"
import { draftSendable, preparingUploads, sessionDraft } from "@magnitudedev/client-common"
import { attachFiles } from "./composer"

/** A file whose read ends when the test says so. */
const slowFile = (name: string) => {
  let finish!: () => void
  let fail!: () => void
  const read = new Promise<ArrayBuffer>((resolve, reject) => {
    finish = () => resolve(new Uint8Array([97]).buffer)
    fail = () => reject(new Error("read failed"))
  })
  const file = new File(["a"], name, { type: "text/plain" })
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

describe("attaching files to a message", () => {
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
})
