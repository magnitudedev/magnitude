import { join } from 'node:path'

import { joinContainedPath } from './containment'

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
  const tasksDir = join(root, 'tasks')
  const skillsRoot = join(root, 'skills')
  const taskDateDir = (date: string) =>
    joinContainedPath(tasksDir, date, 'date')
  const projectSkillDir = (skillName: string) =>
    joinContainedPath(skillsRoot, skillName, 'skillName')

  return {
    cwd,
    root,
    memoryFile: join(root, 'memory.md'),
    tasksDir,
    taskDateDir,
    taskFile: (date: string, taskId: string) =>
      joinContainedPath(taskDateDir(date), taskId, 'taskId', '.md'),
    skillsRoot,
    projectSkillDir,
    projectSkillFile: (skillName: string) =>
      join(projectSkillDir(skillName), 'SKILL.md'),
  }
}