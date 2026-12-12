import { test, expect, describe } from 'bun:test'
import { classifyShellCommand, isGitAllowed, isPathWithin, writesStayWithin } from '../classifier'

describe('shell-classifier', () => {

  describe('tier classification', () => {
    test('readonly commands classify as readonly', () => {
      expect(classifyShellCommand('cat file.txt').tier).toBe('readonly')
      expect(classifyShellCommand('ls -la').tier).toBe('readonly')
      expect(classifyShellCommand('grep pattern file').tier).toBe('readonly')
      expect(classifyShellCommand('git status').tier).toBe('readonly')
      expect(classifyShellCommand('git log --oneline').tier).toBe('readonly')
    })

    test('normal commands (unrecognized) classify as normal', () => {
      expect(classifyShellCommand('npm test').tier).toBe('normal')
      expect(classifyShellCommand('npm install').tier).toBe('normal')
      expect(classifyShellCommand('python script.py').tier).toBe('normal')
      expect(classifyShellCommand('make build').tier).toBe('normal')
    })

    test('formerly dangerous commands now classify as normal/forbidden', () => {
      expect(classifyShellCommand('rm -rf foo').tier).toBe('mass-destructive')
      expect(classifyShellCommand('git push --force').tier).toBe('forbidden')
      expect(classifyShellCommand('git reset --hard').tier).toBe('forbidden')
      expect(classifyShellCommand('git clean -f').tier).toBe('forbidden')
      expect(classifyShellCommand('kill -9 1234').tier).toBe('normal')
      expect(classifyShellCommand('killall node').tier).toBe('normal')
      expect(classifyShellCommand('chmod 777 file').tier).toBe('normal')
      expect(classifyShellCommand('chown root file').tier).toBe('normal')
    })

    test('forbidden commands classify as forbidden', () => {
      expect(classifyShellCommand('mkfs /dev/sda').tier).toBe('forbidden')
      expect(classifyShellCommand('rm -rf /usr').tier).toBe('forbidden')
      expect(classifyShellCommand('rm -rf /').tier).toBe('forbidden')
    })
  })

  describe('mass-destructive tier', () => {
    test('mass-destructive cases classify as mass-destructive', () => {
      for (const cmd of [
        'rm -r dir',
        'rm -R dir',
        'rm -rf dir',
        'rm -fr dir',
        'rm -Rf dir',
        'rm --recursive dir',
        'find . -type f -delete',
        'find . -name "*.tmp" -exec rm {} \\;',
        'find . -execdir rm {} +',
        'rsync -a --delete src/ dst/',
        'rsync --delete-before src/ dst/',
        'rsync --delete-during src/ dst/',
        'rsync --delete-delay src/ dst/',
        'rsync --delete-after src/ dst/',
        'rsync -a --delete-excluded --exclude=*.tmp src/ dst/',
        'rsync --delete-missing-args src/ dst/',
        'sudo rm -rf dir',
      ]) {
        expect(classifyShellCommand(cmd).tier).toBe('mass-destructive')
      }
    })

    test('non-mass-destructive cases remain normal', () => {
      for (const cmd of [
        'rm file',
        'rm -f file',
        'rm -i file',
        'truncate -s 0 file',
        'shred file',
        'mv -f a b',
        'cp --remove-destination a b',
        'ln -sf a b',
        'echo hi > file',
        'rsync -a src/ dst/',
      ]) {
        expect(classifyShellCommand(cmd).tier).toBe('normal')
      }

      expect(classifyShellCommand('find . -type f -name "*.log"').tier).toBe('readonly')
    })

    test('forbidden takes priority over mass-destructive', () => {
      expect(classifyShellCommand('rm -rf /usr').tier).toBe('forbidden')
      expect(classifyShellCommand('rm -rf /').tier).toBe('forbidden')
    })

    test('pipeline and substitution bubble up mass-destructive tier', () => {
      expect(classifyShellCommand('echo hi | rm -rf dir').tier).toBe('mass-destructive')
      expect(classifyShellCommand('x=$(rm -rf dir)').tier).toBe('mass-destructive')
    })
  })

  describe('git forbidden cases', () => {
    for (const cmd of [
      'git commit -m "msg"',
      'git push',
      'git reset --hard',
      'git checkout main',
      'git merge main',
      'git stash',
      'git rebase main',
      'git add .',
      'git clean -f',
    ]) {
      test(`${cmd} is forbidden`, () => {
        expect(classifyShellCommand(cmd).tier).toBe('forbidden')
      })
    }
  })

  describe('sed', () => {
    test('sed -n Np is readonly', () => {
      expect(classifyShellCommand('sed -n 5p').tier).toBe('readonly')
      expect(classifyShellCommand('sed -n 1,10p').tier).toBe('readonly')
    })

    test('sed substitution is readonly', () => {
      expect(classifyShellCommand("sed 's/foo/bar/'").tier).toBe('readonly')
      expect(classifyShellCommand("sed 's#^./##'").tier).toBe('readonly')
    })