import { Rpc } from "@effect/rpc"
import { Schema } from "effect"
import { atMostOnce, replaySafe } from "../transport/recovery"
import { SkillFolderId, SkillId, SkillsFailed, SkillsSnapshot, SkillUse } from "../schemas/skills"

/** The skill folders and every skill in them: on subscribe, and again whenever a folder or a skill changes. */
const WatchSkills = Rpc.make("WatchSkills", {
  payload: Schema.Struct({}),
  success: SkillsSnapshot,
  stream: true,
})

/** Adds a folder of skills, which is watched, or a single skill's folder (one holding a SKILL.md). */
const AddSkillFolder = Rpc.make("AddSkillFolder", {
  payload: Schema.Struct({ path: Schema.String }),
  success: Schema.Struct({}),
  error: SkillsFailed,
}).pipe(replaySafe)

/** Removes a folder the user added; the built-in folders can only be switched off. */
const RemoveSkillFolder = Rpc.make("RemoveSkillFolder", {
  payload: Schema.Struct({ folder: SkillFolderId }),
  success: Schema.Struct({}),
  error: SkillsFailed,
}).pipe(replaySafe)

const SetSkillFolderEnabled = Rpc.make("SetSkillFolderEnabled", {
  payload: Schema.Struct({ folder: SkillFolderId, enabled: Schema.Boolean }),
  success: Schema.Struct({}),
  error: SkillsFailed,
}).pipe(replaySafe)

const SetSkillUse = Rpc.make("SetSkillUse", {
  payload: Schema.Struct({ skill: SkillId, use: SkillUse }),
  success: Schema.Struct({}),
  error: SkillsFailed,
}).pipe(atMostOnce)

export const Skills = {
  watch: WatchSkills,
  addFolder: AddSkillFolder,
  removeFolder: RemoveSkillFolder,
  setFolderEnabled: SetSkillFolderEnabled,
  setUse: SetSkillUse,
}
