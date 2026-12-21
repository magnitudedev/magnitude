import { Atom, Result, useAtomValue } from "@effect-atom/atom-react"
import { Option } from "effect"
import { useAgentClient } from "@magnitudedev/client-common"
import type { Skill, SkillsSnapshot } from "@magnitudedev/sdk"

const unwatched = Atom.make({
  result: Result.initial<SkillsSnapshot, never>(),
  fetchStatus: "idle" as const,
  isStale: false,
  dataUpdatedAt: Option.none<number>(),
  failureCount: 0,
})

/** Skills the user can pick for a message: on, readable, the one used for their name, and not reserved for the agent. */
export const pickable = (skills: ReadonlyArray<Skill>) => skills.filter((skill) =>
  skill.use !== "Off" && skill.invocation !== "AgentOnly" && Option.isNone(skill.problem) && Option.isNone(skill.shadowedBy))

export function usePickableSkills(enabled = true): ReadonlyArray<Skill> {
  const client = useAgentClient()
  const snapshot = useAtomValue(enabled ? client.Skills.WatchSkills({}) : unwatched).result
  return Result.isSuccess(snapshot) ? pickable(snapshot.value.skills) : []
}

/** Skills whose name or description contains every word of the query, names that start with it first. */
export const matchingSkills = (skills: ReadonlyArray<Skill>, query: string) => {
  const words = query.toLowerCase().split(/\s+/).filter(Boolean)
  const lowerQuery = query.toLowerCase().trim()
  return skills
    .filter((skill) => words.every((word) => `${skill.name} ${skill.description}`.toLowerCase().includes(word)))
    .sort((a, b) => Number(b.name.toLowerCase().startsWith(lowerQuery)) - Number(a.name.toLowerCase().startsWith(lowerQuery)))
}
