import { readdirSync, readFileSync } from "node:fs"
import { join, relative } from "node:path"
import { fileURLToPath } from "node:url"
import { expect, it } from "vitest"

const root = fileURLToPath(new URL("./", import.meta.url))
const sources = (directory: string): string[] => readdirSync(directory, { withFileTypes: true }).flatMap(entry => {
  const path = join(directory, entry.name)
  if (entry.isDirectory()) return sources(path)
  return /\.tsx?$/.test(entry.name) && !/\.test\.tsx?$/.test(entry.name) ? [path] : []
})

// Remote access serves this app over plain HTTP, where browsers leave these undefined.
it("never uses Web Crypto that only exists in secure contexts", () => {
  expect(sources(root).filter(file => /\bcrypto\s*\??\.\s*(randomUUID|subtle)\b/.test(readFileSync(file, "utf8"))).map(file => relative(root, file))).toEqual([])
})
