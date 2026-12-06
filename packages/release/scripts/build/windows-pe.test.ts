import { mkdtempSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { afterEach, describe, expect, it } from "vitest"
import { inspectWindowsPeBuffer, verifyWindowsPeBinary } from "./windows-pe"

const tempRoots: string[] = []

afterEach(() => {
  for (const root of tempRoots.splice(0)) rmSync(root, { recursive: true, force: true })
})

const align4 = (n: number) => (n + 3) & ~3

const makeVersionString = (key: string, value: string): Buffer => {
  const keyBuf = Buffer.concat([Buffer.from(key, "utf16le"), Buffer.from([0, 0])])
  const valBuf = value.length > 0 ? Buffer.concat([Buffer.from(value, "utf16le"), Buffer.from([0, 0])]) : Buffer.alloc(0)
  const headerAndKey = 6 + keyBuf.length
  const padLen = align4(headerAndKey) - headerAndKey
  const totalLen = headerAndKey + padLen + valBuf.length
  const out = Buffer.alloc(align4(totalLen))
  out.writeUInt16LE(totalLen, 0)
  out.writeUInt16LE(value.length > 0 ? value.length + 1 : 0, 2)
  out.writeUInt16LE(1, 4)
  keyBuf.copy(out, 6)
  valBuf.copy(out, headerAndKey + padLen)
  return out
}

const buildSyntheticPe = (options: {
  readonly signed?: boolean
  readonly rsrc?: Buffer
  readonly bun?: Buffer
} = {}): Buffer => {
  const sections: Array<{ readonly name: string; readonly data: Buffer }> = []
  if (options.rsrc) sections.push({ name: ".rsrc", data: options.rsrc })
  if (options.bun) sections.push({ name: ".bun", data: options.bun })

  const peOff = 0x80
  const optHeaderSize = 240 // PE32+ with 16 data directories
  const secTableOff = peOff + 24 + optHeaderSize
  let cursor = Math.max(0x400, align4(secTableOff + sections.length * 40))

  const sectionRecords = sections.map((sec) => {
    const rawPtr = cursor
    const rawSize = sec.data.length
    cursor = align4(cursor + rawSize)
    return { ...sec, rawPtr, rawSize }
  })
  const certSize = options.signed ? 128 : 0
  const certOff = options.signed ? cursor : 0
  const totalSize = cursor + certSize

  const buf = Buffer.alloc(totalSize)
  buf[0] = 0x4d // M
  buf[1] = 0x5a // Z
  buf[2] = 0x90
  buf[3] = 0x00
  buf.writeUInt32LE(peOff, 0x3c)
  buf.writeUInt32LE(0x00004550, peOff) // PE\0\0
  buf.writeUInt16LE(0x8664, peOff + 4) // x64
  buf.writeUInt16LE(sectionRecords.length, peOff + 6)
  buf.writeUInt16LE(optHeaderSize, peOff + 20)

  const optOff = peOff + 24
  buf.writeUInt16LE(0x20b, optOff) // PE32+
  buf.writeUInt32LE(16, optOff + 108) // NumberOfRvaAndSizes
  if (options.signed) {
    buf.writeUInt32LE(certOff, optOff + 112 + 4 * 8)
    buf.writeUInt32LE(certSize, optOff + 112 + 4 * 8 + 4)
  }

  for (const [i, sec] of sectionRecords.entries()) {
    const s = secTableOff + i * 40
    Buffer.from(sec.name, "latin1").copy(buf, s, 0, Math.min(8, sec.name.length))
    buf.writeUInt32LE(sec.rawSize, s + 8)
    buf.writeUInt32LE(sec.rawSize, s + 16)
    buf.writeUInt32LE(sec.rawPtr, s + 20)
    sec.data.copy(buf, sec.rawPtr)
  }
  return buf
}

describe("Windows PE binary hygiene validator", () => {
  it("accepts a signed PE with complete VersionInfo, manifest, and signed embedded .bun PE", async () => {
    const rsrc = Buffer.concat([
      Buffer.from("VS_VERSION_INFO", "utf16le"),
      makeVersionString("CompanyName", "Magnitude AI Inc."),
      makeVersionString("InternalName", "magnitude-service"),
      makeVersionString("OriginalFilename", "magnitude-service.exe"),
      Buffer.from('<requestedExecutionLevel level="asInvoker" uiAccess="false"/>', "ascii"),
    ])
    const embeddedSigned = buildSyntheticPe({ signed: true })
    const bun = Buffer.concat([Buffer.from("bundle-header"), embeddedSigned, Buffer.from("---- Bun! ----")])
    const binary = buildSyntheticPe({ signed: true, rsrc, bun })

    const dir = mkdtempSync(join(tmpdir(), "magnitude-pe-test-"))
    tempRoots.push(dir)
    const file = join(dir, "magnitude-service.exe")
    writeFileSync(file, binary)

    const result = await verifyWindowsPeBinary(file, {
      requireSigned: true,
      requireEmbeddedSigned: true,
      requireVersionInfo: true,
      requireManifest: true,
      expectedOriginalFilename: "magnitude-service.exe",
    })
    expect(result.signed).toBe(true)
    expect(result.hasManifest).toBe(true)
    expect(result.versionStrings.CompanyName).toBe("Magnitude AI Inc.")
    expect(result.versionStrings.InternalName).toBe("magnitude-service")
    expect(result.embeddedPesInBun).toHaveLength(1)
    expect(result.embeddedPesInBun[0]!.signed).toBe(true)
  })

  it("rejects an unsigned PE embedded inside .bun (e.g. unsigned rg.exe or desktop-host.node)", async () => {
    const embeddedUnsigned = buildSyntheticPe({ signed: false })
    const binary = buildSyntheticPe({ signed: true, bun: Buffer.concat([Buffer.from("hdr"), embeddedUnsigned]) })
    const dir = mkdtempSync(join(tmpdir(), "magnitude-pe-test-"))
    tempRoots.push(dir)
    const file = join(dir, "magnitude-service.exe")
    writeFileSync(file, binary)

    await expect(verifyWindowsPeBinary(file, { requireSigned: true, requireEmbeddedSigned: true }))
      .rejects.toThrow("unsigned embedded PE binary")
  })

  it("rejects InternalName=bun, blank OriginalFilename, and missing manifest", async () => {
    const rsrc = Buffer.concat([
      Buffer.from("VS_VERSION_INFO", "utf16le"),
      makeVersionString("CompanyName", "Magnitude"),
      makeVersionString("InternalName", "bun"),
      makeVersionString("OriginalFilename", ""),
    ])
    const binary = buildSyntheticPe({ signed: true, rsrc })
    const dir = mkdtempSync(join(tmpdir(), "magnitude-pe-test-"))
    tempRoots.push(dir)
    const file = join(dir, "magnitude-cli.exe")
    writeFileSync(file, binary)

    const parsed = inspectWindowsPeBuffer(binary)
    expect(parsed.versionStrings.InternalName).toBe("bun")
    expect(parsed.versionStrings.OriginalFilename).toBe("")
    expect(parsed.hasManifest).toBe(false)

    await expect(verifyWindowsPeBinary(file, { requireVersionInfo: true }))
      .rejects.toThrow("invalid VS_VERSION_INFO InternalName")
    await expect(verifyWindowsPeBinary(file, { requireManifest: true }))
      .rejects.toThrow("missing an embedded Windows application manifest")
  })
})
