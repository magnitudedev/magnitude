import { Group } from "@magnitudedev/effect-query";
import { Application } from "./application";
import { Changes } from "./changes";
import { Configuration } from "./configuration";
import { Connection } from "./connection";
import { Connections } from "./connections";
import { Files } from "./files";
import { HuggingFace } from "./hugging-face";
import { Models } from "./models";
import { Session } from "./session";
import { Skills } from "./skills";

export const AcnQueries = Group.make({
  Session,
  Application,
  Connection,
  Connections,
  Models,
  Files,
  Changes,
  Configuration,
  HuggingFace,
  Skills,
});
export {
  Session,
  Application,
  Changes,
  Configuration,
  Connection,
  Connections,
  Files,
  HuggingFace,
  Models,
  Skills,
};
