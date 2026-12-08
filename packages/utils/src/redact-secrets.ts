const HUGGING_FACE_TOKEN = /hf_[A-Za-z0-9_]+/g
const BEARER_CREDENTIAL = /\b(authorization["']?\s*[:=]\s*["']?(?:bearer|basic)\s+)[^\s"',;]+/gi
const KEY_VALUE_CREDENTIAL =
  /((?:api[_-]?key|access[_-]?token|auth[_-]?token|password|secret)["']?\s*[:=]\s*["']?)[^\s"',;}]+/gi

/**
 * Replaces credentials in diagnostic text before logs are copied into an issue
 * or support message.
 *
 * Covers Hugging Face tokens, `Authorization: Bearer ...` headers, and common
 * key/token/password assignments in JSON, TOML, and environment output.
 */
export const redactSecrets = (text: string): string =>
  text
    .replace(BEARER_CREDENTIAL, "$1***")
    .replace(KEY_VALUE_CREDENTIAL, "$1***")
    .replace(HUGGING_FACE_TOKEN, "hf_***")
