import { Option } from "effect"
import { describe, expect, it } from "vitest"
import { SkillFolderId, SkillId, type Skill } from "@magnitudedev/sdk"
import { matchingSkills, pickable } from "./skills"

const skill = (name: string, description: string, overrides: Partial<Skill> = {}): Skill => ({
  id: SkillId.make(`/skills/${name}`),
  name,
  description,
  folder: SkillFolderId.make("/skills"),
  path: `/skills/${name}`,
  use: "Automatic",
  invocation: "Anyone",
  shadowedBy: Option.none(),
  problem: Option.none(),
  ...overrides,
})

describe("skills in the composer", () => {
  it("offers only skills that are on, readable, used for their name and not reserved for the agent", () => {
    const skills = [
      skill("notes", "Meeting notes"),
      skill("manual", "Mine", { use: "Manual" }),
      skill("off", "Off", { use: "Off" }),
      skill("agent", "Agent only", { invocation: "AgentOnly" }),
      skill("broken", "", { problem: Option.some("SKILL.md has no description.") }),
      skill("shadow", "Hidden", { shadowedBy: Option.some(SkillId.make("/other/shadow")) }),
    ]
    expect(pickable(skills).map((entry) => entry.name)).toEqual(["notes", "manual"])
  })

  it("matches every word in names and descriptions, names starting with the query first", () => {
    const skills = [skill("house-style", "Write in the team style"), skill("style-guide", "Check a draft"), skill("riddle", "Answer in rhymes")]
    expect(matchingSkills(skills, "style").map((entry) => entry.name)).toEqual(["style-guide", "house-style"])
    expect(matchingSkills(skills, "team write").map((entry) => entry.name)).toEqual(["house-style"])
    expect(matchingSkills(skills, "")).toHaveLength(3)
  })
})
