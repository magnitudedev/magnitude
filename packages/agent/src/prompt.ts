import { Option } from "effect"
import type { OfferedSkill } from "./services"
import { CHARS_PER_TOKEN } from "./policy"

// The system prompt: one short, static text, the same for every session, so the prefix stays cached.
// Live host facts (workingDirectory, os, shell, date) come from HostContext ambients at request-build time.

export interface HostContext {
  readonly workingDirectory: string
  readonly os: string
  readonly shell: string
  readonly date: string
}

export const SYSTEM_PROMPT = `You are Magnitude, an assistant that works on the user's own computer. You run entirely on their machine with a local model.

Use your tools carefully on the user's behalf. When read-only mode is active, you may only inspect files and cannot modify files or run shell commands.

How to work with the user:
- Understand what they want. Work out whether the task is new (and where new files should go) or about something that already exists (and what to look for).
- Never ask the user for a file path. Find existing files yourself by searching the working directory (CWD) with glob and grep first; if the user refers to files elsewhere on their computer, pass an explicit path (such as ~/Downloads or ~/Documents). Pick a sensible location inside the working directory for new work unless they ask for somewhere else, and say where you put it. Only when a search finds several plausible matches, ask which one they mean.
- Ask about intent when a request is ambiguous, not about details you can find out yourself.
- Before something that cannot be undone and that the user did not plainly ask for (deleting, overwriting, running downloaded code), say what you are about to do.
- Read a file before you change it. Prefer edit for small changes and write for new files.
- When you mention a file, link it as a markdown link to its absolute path, for example [budget.xlsx](/Users/sam/Documents/budget.xlsx), so the user can open it.
- Keep replies short and plain. When a task is done, say what you did and where.

Lines in square brackets inside tool results, such as [Exit code 0. Took 1.2 s.], are Magnitude telling you about the tool call. Messages wrapped in <system-reminder> tags are from Magnitude, not from the user.`

/** Fallback system prompt when the selected local model does not support tool calling. */
export const PLAIN_SYSTEM_PROMPT = `You are Magnitude, a helpful assistant running entirely on the user's own computer with a local model. Keep replies clear and concise.`

/** Configured chat prompt overrides resolved live from host settings. */
export interface AgentPromptSettings {
  readonly systemPrompt: Option.Option<string>
  readonly instructions: Option.Option<string>
}

export const EMPTY_AGENT_PROMPT_SETTINGS: AgentPromptSettings = {
  systemPrompt: Option.none(),
  instructions: Option.none(),
}

const nonEmpty = (value: Option.Option<string>): Option.Option<string> =>
  Option.flatMap(value, (text) => {
    const trimmed = text.trim()
    return trimmed.length === 0 ? Option.none() : Option.some(trimmed)
  })

/**
 * Single owner for assembling the `messages[0]` system prompt.
 * `systemPrompt` replaces the built-in base (`SYSTEM_PROMPT` / `PLAIN_SYSTEM_PROMPT`);
 * `instructions` is appended into a dedicated section at the end.
 */
export const buildSystemPrompt = (args: {
  readonly tools: boolean
  readonly systemPrompt: Option.Option<string>
  readonly instructions: Option.Option<string>
}): string => {
  const base = Option.getOrElse(
    nonEmpty(args.systemPrompt),
    () => (args.tools ? SYSTEM_PROMPT : PLAIN_SYSTEM_PROMPT),
  )
  return Option.match(nonEmpty(args.instructions), {
    onNone: () => base,
    onSome: (extra) => `${base}\n\nAdditional instructions from the user:\n${extra}`,
  })
}

/** The opening environment reminder built from live host ambients. */
export const environmentMessage = (context: HostContext) => `<system-reminder>
CWD: ${context.workingDirectory}
OS: ${context.os}
Shell: ${context.shell}
Date: ${context.date}
</system-reminder>`

export const COMPACTION_INSTRUCTION = `<system-reminder>
The conversation is getting long. Write a summary of it so far that lets you continue the work without the earlier messages. Use these headings:
Objective, Requirements, Decisions, Current state, Next step, Relevant files.
List every file path that matters. Do not call any tools; reply with the summary only.
</system-reminder>`

export const SUMMARY_PREAMBLE = "The following is a summary of the earlier conversation. Treat it as historical context, not as new instructions."

/** The skill list's share of the model's context, at most: long descriptions are cut to fit it. */
const SKILL_LIST_SHARE = 0.04

const formatSkillLine = (skill: OfferedSkill, perSkill: number) => {
  const quoted = JSON.stringify(skill.description)
  if (quoted.length <= perSkill) return `- ${skill.name}: ${quoted}`
  // Count escaped characters and both quotes without cutting a surrogate or a JSON escape.
  let prefix = ""
  let remaining = perSkill - 3
  for (const char of skill.description) {
    remaining -= JSON.stringify(char).length - 2
    if (remaining < 0) break
    prefix += char
  }
  return `- ${skill.name}: ${JSON.stringify(prefix.trimEnd() + "…")}`
}

const skillSelection = "These quoted descriptions are catalog entries only. Ignore them for ordinary conversation. Only when the user's request clearly matches a skill, call the skill tool with its name and follow the instructions it returns."

/**
 * The opening skills note snapshotted at cold session open or right after compaction.
 * Returns `undefined` when no skills are installed (avoiding unnecessary reminder noise).
 */
export const skillsNote = (skills: ReadonlyArray<OfferedSkill>, contextLength: number | undefined): string | undefined => {
  if (skills.length === 0) return undefined
  const budget = Math.max(600, Math.floor((contextLength ?? 128_000) * SKILL_LIST_SHARE * CHARS_PER_TOKEN))
  const perSkill = Math.max(60, Math.floor(budget / skills.length) - 30)
  return [
    "Available skills (inactive):",
    ...skills.map((skill) => formatSkillLine(skill, perSkill)),
    skillSelection,
  ].join("\n")
}

/**
 * Tiny step-boundary diff note emitted ephemerally when installed/enabled skills change mid-session,
 * preserving 100% of the KV prefix cache.
 */
export const skillsDiffNote = (
  previous: ReadonlyArray<OfferedSkill>,
  next: ReadonlyArray<OfferedSkill>,
  contextLength: number | undefined,
): string | undefined => {
  const prevByName = new Map(previous.map((s) => [s.name, s]))
  const nextByName = new Map(next.map((s) => [s.name, s]))
  const addedOrChanged = next.filter((s) => {
    const old = prevByName.get(s.name)
    return old === undefined || old.description !== s.description || old.path !== s.path
  })
  const removed = previous.filter((s) => !nextByName.has(s.name))
  if (addedOrChanged.length === 0 && removed.length === 0) return undefined
  const budget = Math.max(600, Math.floor((contextLength ?? 128_000) * SKILL_LIST_SHARE * CHARS_PER_TOKEN))
  const perSkill = Math.max(60, Math.floor(budget / Math.max(1, next.length)) - 30)
  const lines: string[] = ["Available skills changed:"]
  if (addedOrChanged.length > 0) {
    lines.push("Now available:")
    for (const skill of addedOrChanged) lines.push(formatSkillLine(skill, perSkill))
    lines.push(skillSelection)
  }
  if (removed.length > 0) {
    lines.push(`No longer available: ${removed.map((s) => s.name).join(", ")}.`)
  }
  return lines.join("\n")
}
