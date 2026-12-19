import { Buffer } from 'node:buffer'
import { createHash } from 'node:crypto'
import { homedir } from 'node:os'
import { join, resolve } from 'node:path'

import { joinContainedPath } from './containment'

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

  const sessionDir = (sessionId: string) =>
    joinContainedPath(sessionsRoot, sessionId, 'sessionId')
  const traceDir = (traceId: string) =>
    joinContainedPath(tracesRoot, traceId, 'traceId')
  const globalSkillDir = (skillName: string) =>
    joinContainedPath(skillsRoot, skillName, 'skillName')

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

    sessionDir,
    sessionMetaFile: (sessionId: string) =>
      join(sessionDir(sessionId), 'meta.json'),
    sessionEventsFile: (sessionId: string) =>
      join(sessionDir(sessionId), 'events.jsonl'),
    sessionProjectionSnapshotFile: (sessionId: string) =>
      join(sessionDir(sessionId), 'projections.json'),
    sessionAddressedEntriesRoot: (sessionId: string) =>
      join(sessionDir(sessionId), 'addressed'),
    sessionAddressedEntryFile: (
      sessionId: string,
      namespace: string,
      address: string
    ) =>
      join(
        sessionDir(sessionId),
        'addressed',
        encodeAddressedPathPart(namespace),
        `${encodeAddressedPathPart(address)}.json`
      ),
    sessionLogFile: (sessionId: string) =>
      join(sessionDir(sessionId), 'logs.jsonl'),
    sessionScratchpad: (sessionId: string) =>
      join(sessionDir(sessionId), 'scratchpad'),

    cwdIndexFile: (cwd: string) => join(indexRoot, `${hashCwd(cwd)}.json`),

    pendingMemoryJobFile: (jobId: string) =>
      joinContainedPath(pendingMemoryExtractionRoot, jobId, 'jobId', '.json'),

    traceDir,
    traceMetaFile: (traceId: string) => join(traceDir(traceId), 'meta.json'),
    traceEventsFile: (traceId: string) =>
      join(traceDir(traceId), 'traces.jsonl'),

    globalSkillDir,
    globalSkillFile: (skillName: string) =>
      join(globalSkillDir(skillName), 'SKILL.md'),
  }
}
