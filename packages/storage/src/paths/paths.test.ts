import { join } from 'node:path'
import { describe, expect, test } from 'vitest'

import { makeGlobalStoragePaths, makeProjectStoragePaths } from './index'

const TRAVERSAL_INPUTS = [
  '',
  '.',
  '..',
  '../config.json',
  '..\\auth.json',
  'a/b',
  'a\\b',
  '/etc/passwd',
  'bad\0id',
  'line\nbreak',
  'C:evil',
  'name:stream',
]

describe('storage path containment', () => {
  test('global path helpers accept legitimate identifiers', () => {
    const root = join('/tmp', 'magnitude-global-paths-test')
    const paths = makeGlobalStoragePaths(root)

    expect(paths.sessionDir('abc123')).toBe(join(root, 'sessions', 'abc123'))
    expect(paths.sessionDir('session-1')).toBe(
      join(root, 'sessions', 'session-1')
    )
    expect(paths.sessionMetaFile('2026-12-09T13-45-50Z')).toBe(
      join(root, 'sessions', '2026-12-09T13-45-50Z', 'meta.json')
    )
    expect(
      paths.sessionAddressedEntryFile('session-1', 'ns', 'addr')
    ).toContain(join(root, 'sessions', 'session-1', 'addressed'))
    expect(
      paths.pendingMemoryJobFile('job_123e4567-e89b-12d3-a456-426614174000')
    ).toBe(
      join(
        root,
        'sessions',
        '.pending-memory-extraction',
        'job_123e4567-e89b-12d3-a456-426614174000.json'
      )
    )
    expect(paths.traceEventsFile('trace-01.run')).toBe(
      join(root, 'traces', 'trace-01.run', 'traces.jsonl')
    )
    expect(paths.globalSkillFile('my-skill.v1')).toBe(
      join(root, 'skills', 'my-skill.v1', 'SKILL.md')
    )
  })

  test('global path helpers reject traversal and unsafe segments', () => {
    const root = join('/tmp', 'magnitude-global-paths-test')
    const paths = makeGlobalStoragePaths(root)

    const globalHelpers: ReadonlyArray<readonly [string, (id: string) => string]> = [
      ['sessionDir', paths.sessionDir],
      ['sessionMetaFile', paths.sessionMetaFile],
      ['sessionEventsFile', paths.sessionEventsFile],
      ['sessionProjectionSnapshotFile', paths.sessionProjectionSnapshotFile],
      ['sessionAddressedEntriesRoot', paths.sessionAddressedEntriesRoot],
      [
        'sessionAddressedEntryFile',
        (id) => paths.sessionAddressedEntryFile(id, 'ns', 'addr'),
      ],
      ['sessionLogFile', paths.sessionLogFile],
      ['sessionScratchpad', paths.sessionScratchpad],
      ['pendingMemoryJobFile', paths.pendingMemoryJobFile],
      ['traceDir', paths.traceDir],
      ['traceMetaFile', paths.traceMetaFile],
      ['traceEventsFile', paths.traceEventsFile],
      ['globalSkillDir', paths.globalSkillDir],
      ['globalSkillFile', paths.globalSkillFile],
    ]

    for (const [name, fn] of globalHelpers) {
      for (const bad of TRAVERSAL_INPUTS) {
        expect(() => fn(bad), `${name}(${JSON.stringify(bad)})`).toThrow()
      }
    }
  })

  test('project path helpers accept legitimate identifiers and reject traversal', () => {
    const cwd = join('/tmp', 'magnitude-project-paths-test')
    const paths = makeProjectStoragePaths(cwd)

    expect(paths.taskDateDir('2026-12-09')).toBe(
      join(cwd, '.magnitude', 'tasks', '2026-12-09')
    )
    expect(paths.taskFile('2026-12-09', 'task-1')).toBe(
      join(cwd, '.magnitude', 'tasks', '2026-12-09', 'task-1.md')
    )
    expect(paths.projectSkillFile('review-pr')).toBe(
      join(cwd, '.magnitude', 'skills', 'review-pr', 'SKILL.md')
    )

    for (const bad of TRAVERSAL_INPUTS) {
      expect(() => paths.taskDateDir(bad)).toThrow()
      expect(() => paths.taskFile(bad, 'task-1')).toThrow()
      expect(() => paths.taskFile('2026-12-09', bad)).toThrow()
      expect(() => paths.projectSkillDir(bad)).toThrow()
      expect(() => paths.projectSkillFile(bad)).toThrow()
    }
  })
})
