import { Schema } from "effect"

/** A skill folder Magnitude reads from: one of the built-in folders, or one the user added. */
export const SkillFolderId = Schema.NonEmptyTrimmedString.pipe(Schema.brand("SkillFolderId"))
export type SkillFolderId = typeof SkillFolderId.Type

/** A skill, by the absolute path of its folder. */
export const SkillId = Schema.NonEmptyTrimmedString.pipe(Schema.brand("SkillId"))
export type SkillId = typeof SkillId.Type

/**
 * How a skill is used: the agent may start it when a task fits (`Automatic`), only the user may pick it
 * (`Manual`), or neither (`Off`).
 */
export const SkillUse = Schema.Literal("Automatic", "Manual", "Off")
export type SkillUse = typeof SkillUse.Type

/** Who a skill's own file lets start it: everyone, only the user, or only the agent. */
export const SkillInvocation = Schema.Literal("Anyone", "UserOnly", "AgentOnly")
export type SkillInvocation = typeof SkillInvocation.Type

/**
 * A folder skills are read from. A folder that `holds` "Skills" has one skill per subfolder and is watched for
 * skills added later; one that holds a single "Skill" is that skill's own folder.
 */
export const SkillFolder = Schema.Struct({
  id: SkillFolderId,
  path: Schema.String,
  kind: Schema.Literal("BuiltIn", "Added"),
  holds: Schema.Literal("Skills", "Skill"),
  enabled: Schema.Boolean,
  skillCount: Schema.NonNegativeInt,
  problem: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
})
export type SkillFolder = typeof SkillFolder.Type

/** A skill: `path` is its folder, which holds its SKILL.md; `shadowedBy` is the skill of the same name used instead of it. */
export const Skill = Schema.Struct({
  id: SkillId,
  name: Schema.String,
  description: Schema.String,
  folder: SkillFolderId,
  path: Schema.String,
  use: SkillUse,
  invocation: SkillInvocation,
  shadowedBy: Schema.optionalWith(SkillId, { as: "Option", exact: true }),
  problem: Schema.optionalWith(Schema.String, { as: "Option", exact: true }),
})
export type Skill = typeof Skill.Type

export const SkillsSnapshot = Schema.Struct({
  folders: Schema.Array(SkillFolder),
  skills: Schema.Array(Skill),
})
export type SkillsSnapshot = typeof SkillsSnapshot.Type

export class SkillsFailed extends Schema.TaggedError<SkillsFailed>()("SkillsFailed", {
  message: Schema.String,
}) {}

/** A skill currently offered to the agent (live ambient; never persisted as an event). */
export interface OfferedSkill {
  readonly name: string
  readonly description: string
  readonly path: string
}
