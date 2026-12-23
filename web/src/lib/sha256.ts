import { sha256 as digest } from "@noble/hashes/sha2.js"
import { bytesToHex, utf8ToBytes } from "@noble/hashes/utils.js"

/** A text's SHA-256 in hex. Not Web Crypto's digest: remote access serves plain HTTP, where browsers leave it undefined. */
export const sha256 = (text: string): string => bytesToHex(digest(utf8ToBytes(text)))
