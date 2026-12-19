import { isAbsolute, join, relative, resolve, sep } from 'node:path'

// Reject ASCII control characters, path separators, and ':' (Windows drive-relative
// paths such as `C:foo` and alternate data streams).
const UNSAFE_SEGMENT_RE = /[\x00-\x1f\x7f/\\:]/

/**
 * Validates that a dynamic storage identifier (`sessionId`, `traceId`, `jobId`,
 * `skillName`, `date`, `taskId`) is a single, non-empty path segment with no
 * directory separators, traversal markers, or control characters.
 */
export function assertSafePathSegment(segment: string, label: string): string {
  if (
    typeof segment !== 'string' ||
    segment.length === 0 ||
    segment === '.' ||
    segment === '..' ||
    UNSAFE_SEGMENT_RE.test(segment)
  ) {
    throw new Error(`Invalid ${label}: must be a single safe path segment`)
  }
  return segment
}

/**
 * Joins a validated single path segment (with optional filename suffix) onto `baseDir`
 * and verifies that the resolved target remains strictly inside `baseDir`.
 */
export function joinContainedPath(
  baseDir: string,
  segment: string,
  label: string,
  suffix = ''
): string {
  assertSafePathSegment(segment, label)
  const resolvedBase = resolve(baseDir)
  const target = join(baseDir, `${segment}${suffix}`)
  const resolvedTarget = resolve(target)
  const rel = relative(resolvedBase, resolvedTarget)

  if (
    rel === '' ||
    rel === '.' ||
    rel === '..' ||
    rel.startsWith(`..${sep}`) ||
    rel.startsWith('../') ||
    rel.startsWith('..\\') ||
    isAbsolute(rel)
  ) {
    throw new Error(`Invalid ${label}: path escapes base directory`)
  }

  return target
}
