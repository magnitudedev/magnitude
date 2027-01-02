import { describe, expect, it } from "vitest"
import { displayFolderPath, folderKey, groupSessionsByFolder, recentFoldersOf, sameFolder } from "./folder"

describe("folder path case sensitivity", () => {
  it("preserves case-distinct folders on Linux", () => {
    expect(sameFolder("/home/sam/Work", "/home/sam/work", "/home/sam", "linux")).toBe(false)
    expect(folderKey("/home/sam/Work", "/home/sam", "linux")).toBe("/home/sam/Work")
    expect(folderKey("/home/sam/work", "/home/sam", "linux")).toBe("/home/sam/work")

    const groups = groupSessionsByFolder(
      [{ cwd: "/home/sam/Work" }, { cwd: "/home/sam/work" }],
      "/home/sam",
      "linux",
    )
    expect(groups).toHaveLength(2)
    expect(groups.map((g) => g.cwd)).toEqual(["/home/sam/Work", "/home/sam/work"])
    expect(recentFoldersOf([{ cwd: "/home/sam/work" }], "/home/sam/Work", "/home/sam", "linux")).toEqual([
      "/home/sam/Work",
      "/home/sam/work",
      "/home/sam",
    ])
    expect(displayFolderPath("/home/Sam/Work", "/home/sam", "linux")).toBe("/home/Sam/Work")
  })

  it("shortens paths under a filesystem root home without crossing drives", () => {
    expect(displayFolderPath("/work/app", "/", "linux")).toBe("~/work/app")
    expect(displayFolderPath("C:\\Work", "c:\\", "win32")).toBe("~/Work")
    expect(displayFolderPath("D:\\Work", "C:\\", "win32")).toBe("D:\\Work")
  })

  it("folds case on macOS and Windows", () => {
    expect(sameFolder("/Users/Sam/Work", "/Users/sam/work", "/Users/sam", "darwin")).toBe(true)
    expect(sameFolder("C:\\Users\\Sam\\Work", "c:\\users\\sam\\work", "C:\\Users\\Sam", "win32")).toBe(true)
    expect(groupSessionsByFolder(
      [{ cwd: "/Users/Sam/Work" }, { cwd: "/Users/sam/work" }],
      "/Users/sam",
      "darwin",
    )).toHaveLength(1)
    expect(displayFolderPath("/Users/Sam/Work", "/Users/sam", "darwin")).toBe("~/Work")
  })
})
