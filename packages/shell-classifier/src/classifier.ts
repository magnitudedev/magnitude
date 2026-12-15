/**
 * Shell Command Classifier
 *
 * Tiers:
 * - readonly: positive allowlist of read-only commands
 * - normal: everything else that isn't mass-destructive/forbidden
 * - mass-destructive: bulk/recursive deletion operations
 * - forbidden: catastrophic patterns + non-allowlisted git commands
 */

import { resolve } from 'path'
import { parseShellCommand, type SimpleCommand } from './parser'
import { isGitReadOnly } from './tools/git'
import { isContainerForbidden } from './tools/container'
import { isKubectlForbidden, isHelmForbidden } from './tools/kubernetes'
import { isCloudCliForbidden } from './tools/cloud-cli'
import { isIacForbidden } from './tools/iac'
import { isDatabaseForbidden, isDatabaseUtilityForbidden } from './tools/database'
import {
  SYSADMIN_ALWAYS_FORBIDDEN,
  SYSADMIN_BLOCKLIST,
  PACKAGE_MANAGERS,
  isSysadminForbidden,
  getSysadminAlwaysForbiddenReason,
  isPackageManagerForbidden,
} from './tools/sysadmin'
import { isLangPackageManagerForbidden } from './tools/package-managers'
import type { ClassificationResult, ShellSafetyTier } from './types'

export function classifyShellCommand(command: string): ClassificationResult {
  const commands = parseShellCommand(command)
  let worst: ShellSafetyTier = 'readonly'
  let forbiddenReason: string | null = null

  for (const cmd of commands) {
    const result = classifyCommand(cmd)
    worst = worstTier(worst, result.tier)
    if (result.reason) forbiddenReason = result.reason
    if (worst === 'forbidden') return { tier: 'forbidden', reason: forbiddenReason }
  }

  return { tier: worst, reason: null }
}

export function isGitAllowed(command: string): boolean {
  return gitAllowedIn(parseShellCommand(command))
}

function gitAllowedIn(commands: readonly SimpleCommand[]): boolean {
  for (const cmd of commands) {
    if (cmd.name) {
      const name = baseName(cmd.name)
      if (name === 'git' && !isGitReadOnly(cmd.args)) return false
    }
    for (const substitution of commandSubstitutions(cmd)) {
      if (!gitAllowedIn(parseShellCommand(substitution))) return false
    }
  }

  return true
}

/** Every command substitution in a command: assignments, command name, arguments, and redirect targets. */
function commandSubstitutions(cmd: SimpleCommand): readonly string[] {
  const sources = [
    ...cmd.assignments.map((assignment) => assignment.value),
    ...(cmd.name === null ? [] : [cmd.name]),
    ...cmd.args,
    ...cmd.redirects.map((redirect) => redirect.target),
  ]
  return sources.flatMap(extractCommandSubstitutions)
}

interface WriteCheckState {
  cwd: string
  previousCwd: string | null
}

export function writesStayWithin(command: string, env: Record<string, string>, ...allowedRoots: string[]): boolean {
  return writesWithin(parseShellCommand(command), env, allowedRoots, {
    cwd: allowedRoots[0] ?? process.cwd(),
    previousCwd: null,
  })
}

function writesWithin(
  commands: readonly SimpleCommand[],
  env: Record<string, string>,
  allowedRoots: readonly string[],
  state: WriteCheckState,
): boolean {
  for (const cmd of commands) {
    // Substitutions run in subshells at this point in the command sequence, so their own
    // writes are checked from the current directory without letting their `cd` leak out.
    for (const substitution of commandSubstitutions(cmd)) {
      if (!writesWithin(parseShellCommand(substitution), env, allowedRoots, { ...state })) return false
    }

    if (cmd.name) {
      // A substituted command name resolves to a command we cannot see here.
      if (hasCommandSubstitution(cmd.name)) return false
      const name = baseName(cmd.name)
      if (name === 'cd') {
        const target = cmd.args[0]

        let resolvedTarget: string
        if (!target) {
          const home = env.HOME ?? env.USERPROFILE
          if (!home) return false
          resolvedTarget = expandAndResolve(home, env, state.cwd)
        } else if (target === '-') {
          if (!state.previousCwd) return false
          resolvedTarget = state.previousCwd
        } else {
          // A substituted directory is not a path whose expansion this check can bound.
          if (hasCommandSubstitution(target)) return false
          if (hasUndefinedEnvVars(target, env)) return false
          if (target.startsWith('~') && !env.HOME && !env.USERPROFILE) return false
          resolvedTarget = expandAndResolve(target, env, state.cwd)
        }

        state.previousCwd = state.cwd
        state.cwd = resolvedTarget
        continue
      }
    }

    for (const redir of cmd.redirects) {
      if (hasCommandSubstitution(redir.target)) return false
      const resolvedTarget = expandAndResolve(redir.target, env, state.cwd)
      if (!isPathWithin(resolvedTarget, env, ...allowedRoots)) return false
    }

    if (cmd.name) {
      const name = baseName(cmd.name)
      if (WRITE_PATH_COMMANDS.has(name)) {
        for (const arg of cmd.args) {
          if (arg.startsWith('-')) continue
          if (hasCommandSubstitution(arg)) return false
          const resolvedArg = expandAndResolve(arg, env, state.cwd)
          if (!isPathWithin(resolvedArg, env, ...allowedRoots)) return false
        }
      }
    }
  }

  return true
}

function hasCommandSubstitution(value: string): boolean {
  return extractCommandSubstitutions(value).length > 0
}

// ─── Classification ─────────────────────────────────────────

const TIER_ORDER: Record<ShellSafetyTier, number> = {
  readonly: 0,
  normal: 1,
  'mass-destructive': 2,
  forbidden: 3
}

function worstTier(a: ShellSafetyTier, b: ShellSafetyTier): ShellSafetyTier {
  return TIER_ORDER[a] >= TIER_ORDER[b] ? a : b
}

function classifyCommand(cmd: SimpleCommand): ClassificationResult {
  let result: ClassificationResult = { tier: 'readonly', reason: null }

  if (cmd.name) {
    if (cmd.assignments.length > 0) {
      result = { tier: 'normal', reason: null }
    } else {
      const hasRedirects = cmd.redirects.length > 0
      const name = baseName(cmd.name)
      const args = cmd.args

      if ((name === 'bash' || name === 'sh' || name === 'zsh') && isShellCInvocation(name, args)) {
        const innerCommand = extractShellCCommand(args)
        result = innerCommand ? classifyShellCommand(innerCommand) : { tier: 'normal', reason: null }
      } else if (name === 'sudo') {
        const innerCmd: SimpleCommand = { assignments: [], name: args[0] ?? null, args: args.slice(1), redirects: cmd.redirects }
        const innerResult = classifyCommand(innerCmd)
        result = innerResult.tier === 'forbidden' || innerResult.tier === 'mass-destructive'
          ? innerResult
          : { tier: 'normal', reason: null }
      } else {
        const forbiddenReason = isForbidden(name, args)
        if (forbiddenReason) result = { tier: 'forbidden', reason: forbiddenReason }
        else if (isMassDestructive(name, args)) result = { tier: 'mass-destructive', reason: null }
        else if (isReadOnly(name, args)) result = { tier: hasRedirects ? 'normal' : 'readonly', reason: null }
        else result = { tier: 'normal', reason: null }
      }
    }
  }

  for (const substitution of commandSubstitutions(cmd)) {
    result = worseResult(result, classifyShellCommand(substitution))
  }

  return result
}

function worseResult(a: ClassificationResult, b: ClassificationResult): ClassificationResult {
  if (TIER_ORDER[b.tier] > TIER_ORDER[a.tier]) return b
  if (TIER_ORDER[b.tier] === TIER_ORDER[a.tier] && a.reason === null && b.reason !== null) return b
  return a
}

function findClosingParen(value: string, openParen: number): number {
  let i = openParen + 1
  let single = false
  let double = false

  while (i < value.length) {
    const c = value[i]!

    if (c === '\\') {
      i += 2
      continue
    }
    if (single) {
      if (c === "'") single = false
      i++
      continue
    }
    if (c === '`') {
      i++
      while (i < value.length) {
        if (value[i] === '\\') i += 2
        else if (value[i] === '`') { i++; break }
        else i++
      }
      continue
    }
    if (double) {
      if (c === '"') double = false
      else if (c === '$' && value[i + 1] === '(') {
        const end = findClosingParen(value, i + 1)
        if (end === -1) return -1
        i = end + 1
        continue
      }
      i++
      continue
    }
    if (c === "'") {
      single = true
      i++
      continue
    }
    if (c === '"') {
      double = true
      i++
      continue
    }
    if (c === '$' && value[i + 1] === '(') {
      // Arithmetic expansion `$((...))` is not a command substitution.
      if (value[i + 2] === '(') {
        let depth = 2
        let j = i + 3
        while (j < value.length && depth > 0) {
          if (value[j] === '(') depth++
          else if (value[j] === ')') depth--
          j++
        }
        if (depth > 0) return -1
        i = j
        continue
      }
      const end = findClosingParen(value, i + 1)
      if (end === -1) return -1
      i = end + 1
      continue
    }
    if (c === '(') {
      const end = findClosingParen(value, i)
      if (end === -1) return -1
      i = end + 1
      continue
    }
    if (c === ')') return i
    i++
  }

  return -1
}

/** Inner command text of every `$()` and backtick substitution in a word. */
function extractCommandSubstitutions(value: string): string[] {
  const results: string[] = []
  let i = 0

  while (i < value.length) {
    const c = value[i]!

    if (c === '\\') {
      i += 2
      continue
    }

    if (c === '`') {
      let j = i + 1
      let body = ''
      let closed = false
      while (j < value.length) {
        const d = value[j]!
        if (d === '\\' && j + 1 < value.length) {
          body += d + value[j + 1]!
          j += 2
          continue
        }
        if (d === '`') {
          closed = true
          break
        }
        body += d
        j++
      }
      results.push(body)
      if (!closed) break
      i = j + 1
      continue
    }

    if (c === '$' && value[i + 1] === '(') {
      // Arithmetic expansion `$((...))` is not a command substitution.
      if (value[i + 2] === '(') {
        let depth = 2
        let j = i + 3
        while (j < value.length && depth > 0) {
          if (value[j] === '(') depth++
          else if (value[j] === ')') depth--
          j++
        }
        i = j
        continue
      }
      const close = findClosingParen(value, i + 1)
      if (close === -1) {
        results.push(value.slice(i + 2))
        break
      }
      results.push(value.slice(i + 2, close))
      i = close + 1
      continue
    }

    i++
  }

  return results
}

function isShellCInvocation(_name: string, args: string[]): boolean {
  if (args.length < 2) return false
  if (args[0] === '-lc' || args[0] === '-c') return true
  if (args[0] === '-l' && args[1] === '-c') return true
  return false
}

function extractShellCCommand(args: string[]): string | null {
  if (args[0] === '-lc' || args[0] === '-c') return args[1] ?? null
  if (args[0] === '-l' && args[1] === '-c') return args[2] ?? null
  return null
}

const READONLY_COMMANDS = new Set([
  'cat', 'cd', 'cut', 'echo', 'expr', 'false', 'grep', 'head', 'id', 'ls',
  'nl', 'paste', 'pwd', 'rev', 'seq', 'stat', 'tail', 'tr', 'true', 'uname',
  'uniq', 'wc', 'which', 'whoami', 'tac', 'numfmt', 'less', 'more', 'file',
  'du', 'df', 'env', 'printenv', 'date', 'hostname', 'sort', 'dirname',
  'basename', 'realpath', 'readlink', 'test', '[', 'type', 'command',
  'jq', 'awk', 'gawk', 'mawk', 'nawk',
  'column', 'fmt', 'fold', 'comm', 'diff', 'strings', 'od', 'hexdump', 'tree',
])

function isMassDestructive(cmd: string, args: string[]): boolean {
  if (cmd === 'rm') return hasRecursiveRmFlag(args)
  if (cmd === 'find') return isFindMassDestructive(args)
  if (cmd === 'rsync') return isRsyncMassDestructive(args)
  return false
}

function hasRecursiveRmFlag(args: string[]): boolean {
  let optionsEnded = false
  for (const arg of args) {
    if (optionsEnded) continue
    if (arg === '--') {
      optionsEnded = true
      continue
    }
    if (arg === '--recursive') return true
    if (!arg.startsWith('-') || arg === '-') continue
    if (arg.startsWith('--')) continue
    const flags = arg.slice(1)
    if (flags.includes('r') || flags.includes('R')) return true
  }
  return false
}

function isFindMassDestructive(args: string[]): boolean {
  for (let i = 0; i < args.length; i++) {
    const arg = args[i]
    if (arg === '-delete') return true
    if (arg !== '-exec' && arg !== '-execdir') continue

    const command = args[i + 1]
    if (!command) continue
    if (baseName(command) === 'rm') return true
  }
  return false
}

function isRsyncMassDestructive(args: string[]): boolean {
  return args.some(arg =>
    arg === '--delete' ||
    arg === '--delete-before' ||
    arg === '--delete-during' ||
    arg === '--delete-delay' ||
    arg === '--delete-after'
  )
}

function isReadOnly(cmd: string, args: string[]): boolean {
  if (READONLY_COMMANDS.has(cmd)) return true

  if (cmd === 'find') return isFindSafe(args)
  if (cmd === 'git') return isGitReadOnly(args)
  if (cmd === 'rg') return isRipgrepSafe(args)
  if (cmd === 'sed') return isSedSafe(args)
  if (cmd === 'base64') return isBase64Safe(args)
  if (cmd === 'yq') return isYqSafe(args)
  if (cmd === 'fd' || cmd === 'fdfind') return isFdSafe(args)
  if (cmd === 'ag') return true

  return false
}

function isFindSafe(args: string[]): boolean {
  const unsafeOptions = new Set(['-exec', '-execdir', '-ok', '-okdir', '-delete', '-fls', '-fprint', '-fprint0', '-fprintf'])
  return !args.some(arg => unsafeOptions.has(arg))
}

function isRipgrepSafe(args: string[]): boolean {
  const unsafeNoArg = new Set(['--search-zip', '-z'])
  const unsafeWithArg = ['--pre', '--hostname-bin']

  return !args.some(arg =>
    unsafeNoArg.has(arg) ||
    unsafeWithArg.some(opt => arg === opt || arg.startsWith(`${opt}=`))
  )
}

function isSedSafe(args: string[]): boolean {
  for (const arg of args) {
    if (!arg.startsWith('-')) continue
    if (arg === '--in-place' || arg.startsWith('--in-place=')) return false
    if (arg === '--file' || arg.startsWith('--file=')) return false
    if (arg.startsWith('--')) continue
    const flags = arg.slice(1)
    if (containsUnsafeSedFlag(flags)) return false
  }
  return true
}

function containsUnsafeSedFlag(flags: string): boolean {
  for (let i = 0; i < flags.length; i++) {
    const ch = flags[i]
    if (ch === 'i') return true
    if (ch === 'f') return true
    if (ch === 'e') return false
  }
  return false
}

function isBase64Safe(args: string[]): boolean {
  return !args.some(arg =>
    arg === '-o' || arg === '--output' ||
    arg.startsWith('--output=') ||
    (arg.startsWith('-o') && arg !== '-o')
  )
}

function isYqSafe(args: string[]): boolean {
  return !args.some(arg => arg === '-i' || arg === '--inplace' || arg.startsWith('--inplace='))
}

function isFdSafe(args: string[]): boolean {
  const unsafeOptions = new Set(['-x', '--exec', '-X', '--exec-batch'])
  return !args.some(arg => unsafeOptions.has(arg))
}

const SYSTEM_DIRS = new Set(['/etc', '/usr', '/System', '/bin', '/sbin', '/boot', '/var', '/lib', '/dev', '/proc', '/sys'])

const CONTAINER_TOOLS = new Set(['docker', 'podman', 'nerdctl'])
const CLOUD_CLIS = new Set(['aws', 'gcloud', 'az'])
const IAC_TOOLS = new Set(['terraform', 'terragrunt', 'pulumi', 'sst', 'cdk'])
const DB_SHELLS_FORBIDDEN = new Set(['psql', 'mysql', 'mariadb', 'mongosh', 'mongo', 'redis-cli', 'sqlcmd'])
const DB_UTILITY_TOOLS = new Set(['pg_dump', 'mysqldump', 'createdb', 'createuser', 'dropdb', 'dropuser', 'pg_restore'])
const LANG_PACKAGE_MANAGERS = new Set(['npm', 'pnpm', 'yarn', 'bun', 'twine', 'poetry', 'uv', 'cargo', 'gem', 'mvn', 'gradle', 'gradlew', 'dotnet', 'mix', 'swift'])

function isForbidden(cmd: string, args: string[]): string | null {
  if (cmd === ':') return 'This command is blocked as a shell-control sentinel, not a useful task action. Use a read-only check like `pwd` or `ls` instead.'
  if (cmd === 'mkfs') return 'Formatting filesystems can irreversibly erase disk data. Use read-only disk inspection like `lsblk` or `diskutil list` instead.'
  if (cmd === 'dd' && args.some(a => a.startsWith('if=') || a.startsWith('of=/dev'))) {
    return 'Raw device copy/write can destroy entire disks quickly. Use file-level copy commands on workspace files only.'
  }

  if (cmd === 'rm') {
    const hasForce = args.some(a => a === '-rf' || a === '-fr' || a === '-f')
    const targetsSystem = args.some(a => {
      if (a.startsWith('-')) return false
      return a === '/' || SYSTEM_DIRS.has(a) || Array.from(SYSTEM_DIRS).some(d => a.startsWith(d + '/'))
    })
    if (hasForce && targetsSystem) {
      return 'Force-deleting system paths can break the host environment irrecoverably. Delete only explicit project-local paths after listing them first.'
    }
  }

  if (cmd === 'git' && !isGitReadOnly(args)) {
    return 'Mutating git actions can permanently discard or rewrite history. Use read-only git commands like `git status`, `git log`, or `git diff`.'
  }

  return isForbiddenByToolPolicy(cmd, args)
}

function isForbiddenByToolPolicy(base: string, args: readonly string[]): string | null {
  if (CONTAINER_TOOLS.has(base)) return isContainerForbidden(base, args)
  if (base === 'kubectl') return isKubectlForbidden(args)
  if (base === 'helm') return isHelmForbidden(args)
  if (CLOUD_CLIS.has(base)) return isCloudCliForbidden(base, args)
  if (IAC_TOOLS.has(base)) return isIacForbidden(base, args)
  if (DB_SHELLS_FORBIDDEN.has(base)) return isDatabaseForbidden(base, args)
  if (DB_UTILITY_TOOLS.has(base)) return isDatabaseUtilityForbidden(base, args)
  if (SYSADMIN_ALWAYS_FORBIDDEN.has(base)) return getSysadminAlwaysForbiddenReason(base)
  if (SYSADMIN_BLOCKLIST.has(base)) return isSysadminForbidden(base, args)
  if (LANG_PACKAGE_MANAGERS.has(base)) {
    const result = isLangPackageManagerForbidden(base, args)
    if (result) return result
  }
  if (PACKAGE_MANAGERS.has(base)) return isPackageManagerForbidden(base, args)
  return null
}

const WRITE_PATH_COMMANDS = new Set(['rm', 'cp', 'mv', 'tee', 'mkdir', 'touch', 'chmod', 'chown', 'ln', 'install', 'rsync'])

function baseName(cmd: string): string {
  const i = cmd.lastIndexOf('/')
  return i === -1 ? cmd : cmd.slice(i + 1)
}

const ALLOWED_OUTSIDE_PREFIXES = ['/tmp/', '/dev/null']

function hasUndefinedEnvVars(str: string, env: Record<string, string>): boolean {
  const refs = str.matchAll(/\$\{(\w+)\}|\$(\w+)/g)
  for (const match of refs) {
    const key = match[1] ?? match[2]
    if (!(key in env)) return true
  }
  return false
}

function expandEnvVars(p: string, env: Record<string, string>): string {
  return p.replace(/\$\{(\w+)\}|\$(\w+)/g, (_, braced, bare) => {
    const key = braced ?? bare
    return env[key] ?? ''
  })
}

function expandAndResolve(path: string, env: Record<string, string>, baseCwd: string): string {
  const expanded = expandEnvVars(path, env)
  if (expanded.startsWith('~')) {
    const home = env.HOME ?? env.USERPROFILE ?? ''
    return resolve(home, expanded.slice(expanded.startsWith('~/') ? 2 : 1))
  }

  const baseCwdNoSlash = baseCwd.endsWith('/') ? baseCwd.slice(0, -1) : baseCwd
  return resolve(baseCwdNoSlash, expanded)
}

export function isPathWithin(path: string, env: Record<string, string>, ...allowedRoots: string[]): boolean {
  if (!path || path.startsWith('-')) return true

  const [primaryRoot, ...additionalRoots] = allowedRoots
  const cwd = primaryRoot ?? process.cwd()
  const normalizedCwd = cwd.endsWith('/') ? cwd : cwd + '/'
  const cwdNoSlash = cwd.endsWith('/') ? cwd.slice(0, -1) : cwd

  const resolved = expandAndResolve(path, env, cwdNoSlash)

  if (resolved === cwdNoSlash || resolved.startsWith(normalizedCwd)) return true

  const explicitRoots = [cwd, ...additionalRoots]
  if (explicitRoots.some(root => {
    const normalizedRoot = root.endsWith('/') ? root : `${root}/`
    const rootNoSlash = root.endsWith('/') ? root.slice(0, -1) : root
    return resolved === rootNoSlash || resolved.startsWith(normalizedRoot)
  })) return true

  const builtInAllowlist = ALLOWED_OUTSIDE_PREFIXES
  if (builtInAllowlist.some(p => resolved === p.slice(0, -1) || resolved.startsWith(p))) return true

  return false
}