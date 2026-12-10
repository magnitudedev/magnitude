import { join } from 'node:path'
import { insideRoot } from './containment'

export interface ProjectStoragePaths {
  readonly cwd: string
  readonly root: string

  readonly memoryFile: string
  readonly tasksDir: string
  readonly taskDateDir: (date: string) => string
  readonly taskFile: (date: string, taskId: string) => string

  readonly skillsRoot: string
  readonly projectSkillDir: (skillName: string) => string
  readonly projectSkillFile: (skillName: string) => string
}

export function makeProjectStoragePaths(cwd: string): ProjectStoragePaths {
  const root = join(cwd, '.magnitude')
  const skillsRoot = join(root, 'skills')
  const tasksRoot = join(root, 'tasks')

  return {
    cwd,
    root,
    memoryFile: join(root, 'memory.md'),
    tasksDir: tasksRoot,
    taskDateDir: (date: string) => insideRoot(tasksRoot, join(tasksRoot, date)),
    taskFile: (date: string, taskId: string) =>
      insideRoot(tasksRoot, join(tasksRoot, date, `${taskId}.md`)),
    skillsRoot,
    projectSkillDir: (skillName: string) => insideRoot(skillsRoot, join(skillsRoot, skillName)),
    projectSkillFile: (skillName: string) =>
      insideRoot(skillsRoot, join(skillsRoot, skillName, 'SKILL.md')),
  }
}