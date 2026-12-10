import { Buffer } from 'node:buffer'
import { createHash } from 'node:crypto'
import { homedir } from 'node:os'
import { join, resolve } from 'node:path'
import { insideRoot } from './containment'

export interface GlobalStoragePaths {
  readonly root: string

  readonly configFile: string
  readonly authFile: string
  readonly huggingFaceFile: string

  readonly stateRoot: string
  readonly modelsFile: string
  readonly projectsFile: string

  readonly sessionsRoot: string
  readonly indexRoot: string
  readonly pendingMemoryExtractionRoot: string

  readonly tracesRoot: string

  readonly logsRoot: string
  readonly cliLogFile: string
  readonly eventLogFile: string

  readonly skillsRoot: string

  readonly sessionDir: (sessionId: string) => string
  readonly sessionMetaFile: (sessionId: string) => string
  readonly sessionEventsFile: (sessionId: string) => string
  readonly sessionProjectionSnapshotFile: (sessionId: string) => string
  readonly sessionAddressedEntriesRoot: (sessionId: string) => string
  readonly sessionAddressedEntryFile: (
    sessionId: string,
    namespace: string,
    address: string
  ) => string
  readonly sessionLogFile: (sessionId: string) => string
  readonly sessionScratchpad: (sessionId: string) => string

  readonly cwdIndexFile: (cwd: string) => string
  readonly pendingMemoryJobFile: (jobId: string) => string

  readonly traceDir: (traceId: string) => string
  readonly traceMetaFile: (traceId: string) => string
  readonly traceEventsFile: (traceId: string) => string

  readonly globalSkillDir: (skillName: string) => string
  readonly globalSkillFile: (skillName: string) => string
}

export function defaultGlobalStorageRoot(): string {
  return join(homedir(), '.magnitude')
}

export function makeGlobalStoragePaths(root: string): GlobalStoragePaths {
  const sessionsRoot = join(root, 'sessions')
  const stateRoot = join(root, 'state')
  const tracesRoot = join(root, 'traces')
  const logsRoot = join(root, 'logs')
  const skillsRoot = join(root, 'skills')
  const pendingMemoryExtractionRoot = join(
    sessionsRoot,
    '.pending-memory-extraction'
  )

  const indexRoot = join(sessionsRoot, 'index')

  function hashCwd(cwd: string): string {
    return createHash('sha256').update(resolve(cwd)).digest('hex')
  }

  function encodeAddressedPathPart(value: string): string {
    return Buffer.from(value, 'utf8').toString('base64url')
  }

  return {
    root,

    configFile: join(root, 'config.json'),
    authFile: join(root, 'auth.json'),
    huggingFaceFile: join(root, 'huggingface.json'),

    stateRoot,
    modelsFile: join(stateRoot, 'models.json'),
    projectsFile: join(stateRoot, 'projects.json'),

    sessionsRoot,
    indexRoot,
    pendingMemoryExtractionRoot,

    tracesRoot,

    logsRoot,
    cliLogFile: join(logsRoot, 'cli.jsonl'),
    eventLogFile: join(logsRoot, 'events.jsonl'),

    skillsRoot,

    sessionDir: (sessionId: string) => insideRoot(sessionsRoot, join(sessionsRoot, sessionId)),
    sessionMetaFile: (sessionId: string) =>
      insideRoot(sessionsRoot, join(sessionsRoot, sessionId, 'meta.json')),
    sessionEventsFile: (sessionId: string) =>
      insideRoot(sessionsRoot, join(sessionsRoot, sessionId, 'events.jsonl')),
    sessionProjectionSnapshotFile: (sessionId: string) =>
      insideRoot(sessionsRoot, join(sessionsRoot, sessionId, 'projections.json')),
    sessionAddressedEntriesRoot: (sessionId: string) =>
      insideRoot(sessionsRoot, join(sessionsRoot, sessionId, 'addressed')),
    sessionAddressedEntryFile: (
      sessionId: string,
      namespace: string,
      address: string
    ) =>
      insideRoot(
        sessionsRoot,
        join(
          sessionsRoot,
          sessionId,
          'addressed',
          encodeAddressedPathPart(namespace),
          `${encodeAddressedPathPart(address)}.json`
        )
      ),
    sessionLogFile: (sessionId: string) =>
      insideRoot(sessionsRoot, join(sessionsRoot, sessionId, 'logs.jsonl')),
    sessionScratchpad: (sessionId: string) =>
      insideRoot(sessionsRoot, join(sessionsRoot, sessionId, 'scratchpad')),

    cwdIndexFile: (cwd: string) => join(indexRoot, `${hashCwd(cwd)}.json`),

    pendingMemoryJobFile: (jobId: string) =>
      insideRoot(pendingMemoryExtractionRoot, join(pendingMemoryExtractionRoot, `${jobId}.json`)),

    traceDir: (traceId: string) => insideRoot(tracesRoot, join(tracesRoot, traceId)),
    traceMetaFile: (traceId: string) => insideRoot(tracesRoot, join(tracesRoot, traceId, 'meta.json')),
    traceEventsFile: (traceId: string) =>
      insideRoot(tracesRoot, join(tracesRoot, traceId, 'traces.jsonl')),

    globalSkillDir: (skillName: string) => insideRoot(skillsRoot, join(skillsRoot, skillName)),
    globalSkillFile: (skillName: string) =>
      insideRoot(skillsRoot, join(skillsRoot, skillName, 'SKILL.md')),
  }
}
