import { Files as Rpcs } from "@magnitudedev/sdk";
import { Group } from "@magnitudedev/effect-query";
import { mutation, query, subscription } from "./bind";

const ListFiles = query(Rpcs.listFiles, (client) => client.files.listFiles);

const ReadFile = query(Rpcs.readFile, (client) => client.files.readFile);

const ListDirectory = query(Rpcs.listDirectory, (client) => client.files.listDirectory, { gcTime: "30 seconds" });

const WriteFile = mutation(Rpcs.writeFile, (client) => client.files.writeFile);

const CheckFileExists = query(
  Rpcs.checkFileExists,
  (client) => client.files.checkFileExists
);

// A watch holds one of the few connections a browser keeps to the service, so it ends as soon as no file view uses it.
const WatchFile = subscription(
  Rpcs.watchFile,
  (client) => client.files.watchFile,
  { gcTime: "1 second" }
);

const ResolvePath = query(
  Rpcs.resolvePath,
  (client) => client.files.resolvePath
);

const SearchMentions = query(
  Rpcs.searchMentions,
  (client) => client.files.searchMentions,
  { gcTime: "30 seconds" }
);

const SearchDirectories = query(
  Rpcs.searchDirectories,
  (client) => client.files.searchDirectories,
  { gcTime: "30 seconds" }
);

const OpenPath = mutation(Rpcs.openPath, (client) => client.files.openPath);

const RevealPath = mutation(Rpcs.revealPath, (client) => client.files.revealPath);

export const Files = Group.make({
  ListFiles,
  ReadFile,
  ListDirectory,
  WriteFile,
  CheckFileExists,
  WatchFile,
  ResolvePath,
  SearchMentions,
  SearchDirectories,
  OpenPath,
  RevealPath,
});
