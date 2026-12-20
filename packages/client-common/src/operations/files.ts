import { Files as Rpcs } from "@magnitudedev/sdk";
import { Data, Option } from "effect";
import { Group, QueryClient } from "@magnitudedev/effect-query";
import { mutation, query, subscription } from "./bind";

const ListFiles = query(Rpcs.listFiles, (client) => client.files.listFiles);

// The watch invalidates all formats and pages of one path. Keep the path addressable on the key.
export const matchesFile = (key: unknown, input: { readonly cwd: string; readonly path: string }) =>
  typeof key === "object" && key !== null && "cwd" in key && "path" in key
    && key.cwd === input.cwd && key.path === input.path;

const ReadFile = query(Rpcs.readFile, (client) => client.files.readFile, {
  key: input => Data.struct({ ...input, limit: Option.getOrNull(input.limit) }),
});

const ListDirectory = query(Rpcs.listDirectory, (client) => client.files.listDirectory, { gcTime: "30 seconds" });

const WriteFile = mutation(Rpcs.writeFile, (client) => client.files.writeFile, {
  synchronize: (_, input) => QueryClient.invalidate({ ...ReadFile.match(), predicate: entry => matchesFile(entry.key, input) }),
});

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
  (client) => client.files.resolvePath,
  { key: input => Data.struct({ ...input }) }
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
