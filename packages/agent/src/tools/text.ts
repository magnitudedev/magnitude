import { Either } from "effect"

/** The byte order mark some editors (Excel, Notepad) put at the start of text. */
const BOM = "﻿"

/** Whether every line of the text ends in CRLF: such a file is written back with CRLF; a mixed one is left as it is. */
const usesCrlf = (text: string) => text.includes("\r\n") && !/(^|[^\r])\n/.test(text)

/** How a text file is stored, so a change writes it back the same way. */
export interface TextFormat {
  readonly encoding: "utf-8" | "utf-16le" | "utf-16be" | "windows-1252"
  readonly bom: boolean
  readonly crlf: boolean
}

export const PLAIN_TEXT: TextFormat = { encoding: "utf-8", bom: false, crlf: false }

// Windows-1252 decodes each of the 256 bytes to a different character, so a file in it (or in another single-byte
// encoding read as it) is written back byte for byte wherever it was not changed.
const CP1252 = new TextDecoder("windows-1252").decode(Uint8Array.from({ length: 256 }, (_, byte) => byte))
const CP1252_BYTES = new Map([...CP1252].map((character, byte) => [character, byte]))

/** The encoding a file's byte order mark names: UTF-16 in either byte order, else UTF-8. */
const encodingOf = (bytes: Uint8Array): TextFormat["encoding"] =>
  bytes[0] === 0xff && bytes[1] === 0xfe ? "utf-16le" : bytes[0] === 0xfe && bytes[1] === 0xff ? "utf-16be" : "utf-8"

/**
 * A file's text, without its BOM, and its format: UTF-8, UTF-16 with a BOM (what Windows PowerShell 5.1 writes by
 * default), or else Windows-1252 (an older Windows or Latin-1 file). None for a binary file.
 */
export const decodeTextFile = (bytes: Uint8Array): { readonly text: string; readonly format: TextFormat } | undefined => {
  let encoding = encodingOf(bytes)
  let decoded: string
  try {
    decoded = new TextDecoder(encoding, { fatal: true, ignoreBOM: true }).decode(bytes)
  } catch {
    if (encoding !== "utf-8" || bytes.subarray(0, 8192).includes(0)) return undefined
    encoding = "windows-1252"
    decoded = new TextDecoder(encoding).decode(bytes)
  }
  const bom = decoded.startsWith(BOM)
  const text = bom ? decoded.slice(1) : decoded
  return { text, format: { encoding, bom, crlf: usesCrlf(text) } }
}

/**
 * Text as file bytes in the given format: in a CRLF file, each line break that is a bare LF becomes CRLF. Fails with
 * the first character a Windows-1252 file cannot hold.
 */
export const encodeTextFile = (text: string, format: TextFormat): Either.Either<Uint8Array, string> => {
  const lined = format.crlf ? text.replace(/(?<!\r)\n/g, "\r\n") : text
  const full = format.bom && !lined.startsWith(BOM) ? `${BOM}${lined}` : lined
  switch (format.encoding) {
    case "utf-8":
      return Either.right(new TextEncoder().encode(full))
    case "windows-1252": {
      const bytes = new Uint8Array(full.length)
      for (let i = 0; i < full.length; i++) {
        const byte = CP1252_BYTES.get(full[i]!)
        if (byte === undefined) return Either.left(String.fromCodePoint(full.codePointAt(i)!))
        bytes[i] = byte
      }
      return Either.right(bytes)
    }
    case "utf-16le":
    case "utf-16be": {
      const bytes = new Uint8Array(Buffer.from(full, "utf16le"))
      if (format.encoding === "utf-16be") for (let i = 0; i + 1 < bytes.length; i += 2) [bytes[i], bytes[i + 1]] = [bytes[i + 1]!, bytes[i]!]
      return Either.right(bytes)
    }
  }
}

/** Why text could not be stored in a file's encoding, for the model. */
export const unencodable = (target: string, character: string) => `${target} is stored as Windows-1252, which has no "${character}".`

export const UNENCODABLE_HINT = "Use characters it has, or ask the user whether to convert the file to UTF-8."

const ESCAPES = /\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b[@-Z\\-_]/g

/**
 * Whether showing the output as a terminal leaves it hides text that is not a redraw: a progress bar redraws the
 * same line with a shared start or at the same width, while lines that merely end in a lone carriage return (an old
 * Mac CSV) differ.
 */
export const redrawsHideText = (raw: string) => raw
  .replace(ESCAPES, "")
  .replace(/\r+\n/g, "\n")
  .split("\n")
  .some((line) => {
    const states = line.split("\r").map((state) => state.trimEnd()).filter((state) => state.length > 0)
    return states.some((state, index) => {
      if (index === 0) return false
      const before = states[index - 1]!
      let shared = 0
      while (shared < Math.min(before.length, state.length) && before[shared] === state[shared]) shared++
      return shared < 2 && before.length !== state.length
    })
  })

/**
 * A command's output as a terminal would leave it: colour and cursor codes and NUL bytes removed, CRLF as LF, and a
 * line redrawn with carriage returns (a progress bar) as its last state.
 */
export const terminalText = (raw: string) => raw
  .replace(ESCAPES, "")
  .replace(/\0/g, "")
  .replace(/\r+\n/g, "\n")
  .split("\n")
  .map((line) => {
    const trimmed = line.replace(/\r+$/, "")
    return trimmed.slice(trimmed.lastIndexOf("\r") + 1)
  })
  .join("\n")
