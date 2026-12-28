import { Skills as Rpcs, type SkillsSnapshot } from "@magnitudedev/sdk";
import { Group } from "@magnitudedev/effect-query";
import { mutation, streamQuery } from "./bind";

/** The skill folders Magnitude reads from and every skill in them, kept current while watched. */
// A stream holds one of the few HTTP/1.1 connections a browser keeps to the service, so end it promptly once no skill view is open.
const WatchSkills = streamQuery(
  Rpcs.watch,
  (client) => client.skills.watch,
  {
    reduce: (_, snapshot): SkillsSnapshot => snapshot,
    gcTime: "1 second",
  },
);

// The watch reads the folders again after every change, so mutations need no query synchronization.
const AddSkillFolder = mutation(Rpcs.addFolder, (client) => client.skills.addFolder);
const RemoveSkillFolder = mutation(Rpcs.removeFolder, (client) => client.skills.removeFolder);
const SetSkillFolderEnabled = mutation(Rpcs.setFolderEnabled, (client) => client.skills.setFolderEnabled);
const SetSkillUse = mutation(Rpcs.setUse, (client) => client.skills.setUse);

export const Skills = Group.make({
  WatchSkills,
  AddSkillFolder,
  RemoveSkillFolder,
  SetSkillFolderEnabled,
  SetSkillUse,
});
