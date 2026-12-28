const BINARY_KIBI = 1_024
const BINARY_MEBI = 1_048_576

/**
 * Formats a context length in tokens as a copy-pasteable CLI argument that parses back to the
 * exact token count. Exact binary multiples use `m` / `k` shorthand (`1m`, `128k`, `32k`);
 * non-binary values (such as `131000`, `100000`, `1000000`) use the exact integer token count so
 * binary suffix parsing never drifts away from the rung's exact token count.
 */
export const formatContextArgument = (tokens: number): string =>
  Number.isSafeInteger(tokens) && tokens > 0
    ? tokens % BINARY_MEBI === 0
      ? `${tokens / BINARY_MEBI}m`
      : tokens % BINARY_KIBI === 0
        ? `${tokens / BINARY_KIBI}k`
        : String(tokens)
    : String(tokens)
