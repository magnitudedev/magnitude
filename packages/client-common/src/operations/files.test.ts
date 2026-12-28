import { Equal, Option } from "effect"
import { expect, it } from "vitest"
import { Files, matchesFile } from "./files"

it("matches every cached page and resolution of the saved file, without invalidating other paths", () => {
  const file = { cwd: "~", path: "notes.md" }
  const page = (offset: number) => Files.ReadFile.match({ ...file, offset, limit: Option.some(1024), format: "text" }).key
  expect(Equal.equals(page(0), page(0))).toBe(true)
  expect(Equal.equals(page(0), page(1024))).toBe(false)
  for (const key of [page(0), page(1024), Files.ResolvePath.match({ ...file, checkExists: true }).key]) {
    expect(matchesFile(key, file)).toBe(true)
    expect(matchesFile(key, { ...file, cwd: "/other" })).toBe(false)
    expect(matchesFile(key, { ...file, path: "draft.md" })).toBe(false)
  }
})
