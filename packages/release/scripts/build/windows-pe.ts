import { readFile } from "node:fs/promises"

export type WindowsPeArchitecture = "x86" | "x64" | "arm64"

export interface EmbeddedPeSummary {
  readonly offset: number
  readonly architecture: WindowsPeArchitecture
  readonly signed: boolean
  readonly certTableSize: number
}

export interface WindowsPeInspection {
  readonly architecture: WindowsPeArchitecture
  readonly signed: boolean
  readonly certTableSize: number
  readonly hasResourceSection: boolean
  readonly hasVersionInfo: boolean
  readonly hasManifest: boolean
  readonly versionStrings: Readonly<Record<string, string>>
  readonly embeddedPesInBun: readonly EmbeddedPeSummary[]
}

const decodeCoffMachine = (machine: number): WindowsPeArchitecture | undefined => {
  switch (machine) {
    case 0x014c: return "x86"
    case 0x8664: return "x64"
    case 0xaa64: return "arm64"
    default: return undefined
  }
}

const VERSION_KEYS = [
  "CompanyName",
  "ProductName",
  "FileDescription",
  "FileVersion",
  "ProductVersion",
  "InternalName",
  "OriginalFilename",
  "LegalCopyright",
] as const

const utf16leBuffer = (text: string): Buffer => Buffer.from(text, "utf16le")

const readVersionString = (rsrc: Buffer, key: string): string | undefined => {
  const needle = Buffer.concat([utf16leBuffer(key), Buffer.from([0, 0])])
  const keyStart = rsrc.indexOf(needle)
  if (keyStart < 6) return undefined
  // VS_VERSION_INFO String structure: wLength (u16), wValueLength (u16, in UTF-16 code units),
  // wType (u16, 1 = text), szKey (UTF-16LE + NUL), padding to 32-bit boundary, Value.
  const valueLength = rsrc.readUInt16LE(keyStart - 4)
  const valueType = rsrc.readUInt16LE(keyStart - 2)
  if (valueType !== 1 || valueLength === 0) return ""
  let valueStart = keyStart + needle.length
  // Padding is aligned relative to the start of the String header (keyStart - 6).
  const headerOffset = keyStart - 6
  const rel = valueStart - headerOffset
  if (rel % 4 !== 0) valueStart += 4 - (rel % 4)
  const byteLen = Math.min(valueLength * 2, rsrc.length - valueStart)
  if (byteLen <= 0) return ""
  const raw = rsrc.subarray(valueStart, valueStart + byteLen).toString("utf16le")
  return raw.replace(/\0+$/, "")
}

const scanEmbeddedPes = (section: Buffer): readonly EmbeddedPeSummary[] => {
  const found: EmbeddedPeSummary[] = []
  const marker = Buffer.from([0x4d, 0x5a, 0x90, 0x00]) // MZ\x90\x00
  let pos = 0
  while (pos < section.length - 0x40) {
    const idx = section.indexOf(marker, pos)
    if (idx === -1 || idx + 0x40 >= section.length) break
    const peOff = section.readUInt32LE(idx + 0x3c)
    if (peOff >= 0x40 && peOff < 0x400 && idx + peOff + 26 < section.length) {
      if (section.readUInt32LE(idx + peOff) === 0x00004550) {
        const architecture = decodeCoffMachine(section.readUInt16LE(idx + peOff + 4))
        const optOff = idx + peOff + 24
        const magic = section.readUInt16LE(optOff)
        if (architecture !== undefined && (magic === 0x10b || magic === 0x20b) && (architecture === "x86") !== (magic === 0x20b)) {
          const isPe32Plus = magic === 0x20b
          const ddOff = optOff + (isPe32Plus ? 112 : 96)
          const numRvaOff = optOff + (isPe32Plus ? 108 : 92)
          const numRva = numRvaOff + 4 <= section.length ? section.readUInt32LE(numRvaOff) : 0
          const certSize = numRva > 4 && ddOff + 40 <= section.length ? section.readUInt32LE(ddOff + 4 * 8 + 4) : 0
          found.push({
            offset: idx,
            architecture,
            signed: certSize > 0,
            certTableSize: certSize,
          })
        }
      }
    }
    pos = idx + 4
  }
  return found
}

/** Parse PE structure, Authenticode table presence, `.rsrc` metadata, and embedded `.bun` PEs. */
export const inspectWindowsPeBuffer = (data: Buffer): WindowsPeInspection => {
  if (data.length < 0x40 || data[0] !== 0x4d || data[1] !== 0x5a) {
    throw new Error("Not a valid Windows PE binary (missing MZ header)")
  }
  const peOff = data.readUInt32LE(0x3c)
  if (peOff < 0x40 || peOff + 24 > data.length || data.readUInt32LE(peOff) !== 0x00004550) {
    throw new Error("Not a valid Windows PE binary (missing PE signature)")
  }
  const machine = data.readUInt16LE(peOff + 4)
  const architecture = decodeCoffMachine(machine)
  if (architecture === undefined) {
    throw new Error(`Unsupported Windows PE COFF machine: 0x${machine.toString(16).padStart(4, "0")}`)
  }
  const numSections = data.readUInt16LE(peOff + 6)
  const optHeaderSize = data.readUInt16LE(peOff + 20)
  const optOff = peOff + 24
  if (optOff + optHeaderSize > data.length) {
    throw new Error("Truncated Windows PE optional header")
  }
  const magic = data.readUInt16LE(optOff)
  if (magic !== 0x10b && magic !== 0x20b) {
    throw new Error(`Unsupported Windows PE optional header magic: 0x${magic.toString(16)}`)
  }
  const isPe32Plus = magic === 0x20b
  if ((architecture === "x86") === isPe32Plus) {
    throw new Error(`Windows PE COFF machine ${architecture} does not match optional header magic 0x${magic.toString(16)}`)
  }
  const numRva = data.readUInt32LE(optOff + (isPe32Plus ? 108 : 92))
  const ddOff = optOff + (isPe32Plus ? 112 : 96)
  const certTableSize = numRva > 4 && ddOff + 40 <= data.length ? data.readUInt32LE(ddOff + 4 * 8 + 4) : 0

  const secOff = optOff + optHeaderSize
  let rsrc: Uint8Array = Buffer.alloc(0)
  let bun: Uint8Array = Buffer.alloc(0)
  for (let i = 0; i < numSections; i += 1) {
    const s = secOff + i * 40
    if (s + 40 > data.length) break
    const name = data.subarray(s, s + 8).toString("latin1").replace(/\0+$/, "")
    const rawSize = data.readUInt32LE(s + 16)
    const rawPtr = data.readUInt32LE(s + 20)
    if (rawPtr + rawSize > data.length) continue
    if (name === ".rsrc") rsrc = data.subarray(rawPtr, rawPtr + rawSize)
    if (name === ".bun") bun = data.subarray(rawPtr, rawPtr + rawSize)
  }
  const rsrcBuf = Buffer.from(rsrc.buffer, rsrc.byteOffset, rsrc.byteLength)
  const bunBuf = Buffer.from(bun.buffer, bun.byteOffset, bun.byteLength)

  const hasVersionInfo = rsrcBuf.length > 0 && rsrcBuf.includes(utf16leBuffer("VS_VERSION_INFO"))
  const hasManifest = rsrcBuf.length > 0 && (
    rsrcBuf.includes(Buffer.from("requestedExecutionLevel", "ascii")) ||
    rsrcBuf.includes(Buffer.from("assemblyIdentity", "ascii"))
  )
  const versionStrings: Record<string, string> = {}
  if (hasVersionInfo) {
    for (const key of VERSION_KEYS) {
      const value = readVersionString(rsrcBuf, key)
      if (value !== undefined) versionStrings[key] = value
    }
  }

  return {
    architecture,
    signed: certTableSize > 0,
    certTableSize,
    hasResourceSection: rsrcBuf.length > 0,
    hasVersionInfo,
    hasManifest,
    versionStrings,
    embeddedPesInBun: bunBuf.length > 0 ? scanEmbeddedPes(bunBuf) : [],
  }
}

export interface WindowsPeExpectations {
  readonly expectedArchitecture?: WindowsPeArchitecture
  readonly requireSigned?: boolean
  readonly requireEmbeddedSigned?: boolean
  readonly requireVersionInfo?: boolean
  readonly requireManifest?: boolean
  readonly expectedOriginalFilename?: string
}

/** Assert AV-hygiene and Authenticode invariants on a built Windows PE binary. */
export const verifyWindowsPeBinary = async (
  filePath: string,
  expectations: WindowsPeExpectations,
): Promise<WindowsPeInspection> => {
  const inspection = inspectWindowsPeBuffer(await readFile(filePath))
  if (expectations.expectedArchitecture && inspection.architecture !== expectations.expectedArchitecture) {
    throw new Error(`${filePath} PE architecture is ${inspection.architecture}, expected ${expectations.expectedArchitecture}`)
  }
  if (expectations.requireSigned && !inspection.signed) {
    throw new Error(`${filePath} is missing an Authenticode signature`)
  }
  if (expectations.requireEmbeddedSigned) {
    const unsignedEmbedded = inspection.embeddedPesInBun.filter(pe => !pe.signed)
    if (unsignedEmbedded.length > 0) {
      throw new Error(
        `${filePath} contains ${unsignedEmbedded.length} unsigned embedded PE binary(ies) inside .bun ` +
        `(offsets: ${unsignedEmbedded.map(pe => `0x${pe.offset.toString(16)}`).join(", ")})`,
      )
    }
  }
  if (expectations.requireVersionInfo) {
    if (!inspection.hasVersionInfo) {
      throw new Error(`${filePath} is missing Windows VS_VERSION_INFO resources`)
    }
    if (!inspection.versionStrings.CompanyName) {
      throw new Error(`${filePath} is missing VS_VERSION_INFO CompanyName`)
    }
    if (!inspection.versionStrings.InternalName || inspection.versionStrings.InternalName.toLowerCase() === "bun") {
      throw new Error(`${filePath} has invalid VS_VERSION_INFO InternalName: ${JSON.stringify(inspection.versionStrings.InternalName ?? "")}`)
    }
    if (!inspection.versionStrings.OriginalFilename) {
      throw new Error(`${filePath} is missing VS_VERSION_INFO OriginalFilename`)
    }
    if (expectations.expectedOriginalFilename && inspection.versionStrings.OriginalFilename !== expectations.expectedOriginalFilename) {
      throw new Error(
        `${filePath} OriginalFilename is ${JSON.stringify(inspection.versionStrings.OriginalFilename)}, expected ${JSON.stringify(expectations.expectedOriginalFilename)}`,
      )
    }
  }
  if (expectations.requireManifest && !inspection.hasManifest) {
    throw new Error(`${filePath} is missing an embedded Windows application manifest (RT_MANIFEST)`)
  }
  return inspection
}
