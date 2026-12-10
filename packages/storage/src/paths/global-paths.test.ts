import { join, resolve } from "node:path"
import { describe, expect, it } from "vitest"
import { insideRoot } from "./containment"
import { makeGlobalStoragePaths } from "./global-paths"

const paths = makeGlobalStoragePaths(join("tmp", "magnitude-test"))

describe("global storage paths", () => {
  it("keeps normal ids where they belong", () => {
    expect(paths.sessionDir("abc123")).toBe(join("tmp", "magnitude-test", "sessions", "abc123"))
    expect(paths.sessionMetaFile("abc123")).toBe(join("tmp", "magnitude-test", "sessions", "abc123", "meta.json"))
    expect(paths.traceDir("t1")).toBe(join("tmp", "magnitude-test", "traces", "t1"))
    expect(paths.globalSkillFile("my-skill")).toBe(join("tmp", "magnitude-test", "skills", "my-skill", "SKILL.md"))
    expect(paths.pendingMemoryJobFile("job1")).toBe(
      join("tmp", "magnitude-test", "sessions", ".pending-memory-extraction", "job1.json"),
    )
  })

  it("refuses ids that escape their folder", () => {
    for (const evil of ["..", join("..", "config"), join("a", "..", "..", "x")]) {
      expect(() => paths.sessionDir(evil)).toThrow(/escapes storage root/)
      expect(() => paths.sessionMetaFile(evil)).toThrow(/escapes storage root/)
      expect(() => paths.sessionAddressedEntryFile(evil, "ns", "addr")).toThrow(/escapes storage root/)
      expect(() => paths.traceDir(evil)).toThrow(/escapes storage root/)
      expect(() => paths.globalSkillDir(evil)).toThrow(/escapes storage root/)
    }
    // Job ids gain a `.json` suffix, so only a traversal that survives it escapes.
    expect(() => paths.pendingMemoryJobFile(join("..", "evil"))).toThrow(/escapes storage root/)
  })

  it("still allows subfolders inside the root", () => {
    expect(paths.globalSkillDir(join("org", "skill"))).toBe(
      join("tmp", "magnitude-test", "skills", "org", "skill"),
    )
  })
})

describe("insideRoot", () => {
  const root = resolve("tmp", "magnitude-test", "sessions")

  it("returns inside paths unchanged", () => {
    const inside = join(root, "abc123", "meta.json")
    expect(insideRoot(root, inside)).toBe(inside)
    expect(insideRoot(root, root)).toBe(root)
  })

  it("rejects paths outside the root", () => {
    expect(() => insideRoot(root, resolve("tmp", "elsewhere", "x"))).toThrow(/escapes storage root/)
    expect(() => insideRoot(root, resolve("etc", "passwd"))).toThrow(/escapes storage root/)
  })

  it("is not fooled by sibling prefixes", () => {
    expect(() => insideRoot(root, `${root}-other`)).toThrow(/escapes storage root/)
  })
})
