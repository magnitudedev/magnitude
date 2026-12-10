import { join } from "node:path"
import { describe, expect, it } from "vitest"
import { makeProjectStoragePaths } from "./project-paths"

const paths = makeProjectStoragePaths(join("tmp", "work"))

describe("project storage paths", () => {
  it("keeps normal ids where they belong", () => {
    expect(paths.taskDateDir("2026-12-10")).toBe(join("tmp", "work", ".magnitude", "tasks", "2026-12-10"))
    expect(paths.taskFile("2026-12-10", "t1")).toBe(join("tmp", "work", ".magnitude", "tasks", "2026-12-10", "t1.md"))
    expect(paths.projectSkillDir("s")).toBe(join("tmp", "work", ".magnitude", "skills", "s"))
  })

  it("refuses ids that escape their folder", () => {
    for (const evil of ["..", join("..", "..", "x"), join("2026-12-10", "..", "..", "y")]) {
      expect(() => paths.taskDateDir(evil)).toThrow(/escapes storage root/)
      expect(() => paths.projectSkillDir(evil)).toThrow(/escapes storage root/)
      expect(() => paths.projectSkillFile(evil)).toThrow(/escapes storage root/)
    }
    // Task ids gain a `.md` suffix, so only a traversal that survives it escapes.
    expect(() => paths.taskFile("2026-12-10", join("..", "..", "evil"))).toThrow(/escapes storage root/)
  })
})
